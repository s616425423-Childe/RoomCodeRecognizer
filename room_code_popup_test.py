"""房间代码弹窗测试器（Windows）

直接运行：python room_code_popup_test.py
默认启动 5 秒后，在 (598,447) 显示 66x24 的随机房间码，持续 30 秒。

更多示例：
    python room_code_popup_test.py --code ODO000
    python room_code_popup_test.py --x 598 --y 447 --width 66 --height 24
    python room_code_popup_test.py --delay 5 --duration 60
    python room_code_popup_test.py --interval 3 --duration 30

运行期间，无论你在哪个窗口，按一次 F8 就终止测试程序。

无需安装第三方依赖；仅使用 Python 标准库。
"""

import argparse
import ctypes
import re
import secrets
import string
import sys
import tkinter as tk
import tkinter.font as tkfont
import threading
from ctypes import wintypes

DEFAULT_X = 572
DEFAULT_Y = 458
DEFAULT_WIDTH = 90
DEFAULT_HEIGHT = 43
DEFAULT_DELAY = 5.0
DEFAULT_DURATION = 30.0


def make_code():
    """前三位大写英文字母，后三位数字。"""
    return "".join(secrets.choice(string.ascii_uppercase) for _ in range(3)) + "".join(
        secrets.choice(string.digits) for _ in range(3)
    )


def set_windows_no_activate(window, x, y, width, height):
    """Windows：尽量让测试弹窗置顶，但不夺取游戏输入框的键盘焦点。"""
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        hwnd = user32.GetParent(window.winfo_id()) or window.winfo_id()

        get_style = getattr(user32, "GetWindowLongPtrW", None)
        set_style = getattr(user32, "SetWindowLongPtrW", None)
        if get_style is None or set_style is None:
            get_style = user32.GetWindowLongW
            set_style = user32.SetWindowLongW

        get_style.argtypes = [wintypes.HWND, ctypes.c_int]
        get_style.restype = ctypes.c_ssize_t
        set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_style.restype = ctypes.c_ssize_t

        GWL_EXSTYLE = -20
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        old = get_style(hwnd, GWL_EXSTYLE)
        set_style(hwnd, GWL_EXSTYLE, old | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)

        user32.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL
        HWND_TOPMOST = -1
        SWP_NOACTIVATE = 0x0010
        SWP_SHOWWINDOW = 0x0040
        user32.SetWindowPos(
            hwnd, HWND_TOPMOST, x, y, width, height,
            SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )
    except (OSError, AttributeError, TypeError) as exc:
        print(f"提示：未能设置不抢焦点模式：{exc}", flush=True)


def best_fit_font(window, text, width, height):
    """自动选择可在指定矩形内放下六字符的字体字号。"""
    for px in range(max(10, height - 2), 8, -1):
        font = tkfont.Font(window, family="Consolas", size=-px, weight="bold")
        if font.measure(text) <= width - 4 and font.metrics("linespace") <= height - 2:
            return font
    return tkfont.Font(window, family="Consolas", size=-9, weight="bold")


def enable_f8_quit(root):
    """
    注册 Windows 全局 F8 快捷键。
    即使 Tkinter 弹窗没有焦点，也可以按 F8 退出。
    """

    stop_event = threading.Event()

    def hotkey_listener():

        user32 = ctypes.WinDLL(
            "user32",
            use_last_error=True
        )

        HOTKEY_ID = 1001
        VK_F8 = 0x77
        WM_HOTKEY = 0x0312
        MOD_NOREPEAT = 0x4000

        user32.RegisterHotKey.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT
        ]
        user32.RegisterHotKey.restype = wintypes.BOOL

        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT
        ]
        user32.GetMessageW.restype = ctypes.c_int

        success = user32.RegisterHotKey(
            None,
            HOTKEY_ID,
            MOD_NOREPEAT,
            VK_F8
        )

        if not success:
            print("F8 注册失败，可能被其他软件占用")
            return

        print("F8 全局退出快捷键已启用")

        try:
            msg = wintypes.MSG()

            while user32.GetMessageW(
                ctypes.byref(msg),
                None,
                0,
                0
            ) > 0:

                if (
                    msg.message == WM_HOTKEY
                    and msg.wParam == HOTKEY_ID
                ):
                    stop_event.set()
                    break

        finally:
            user32.UnregisterHotKey(
                None,
                HOTKEY_ID
            )

    threading.Thread(
        target=hotkey_listener,
        daemon=True
    ).start()

    def check_exit():

        if stop_event.is_set():
            print("检测到 F8，程序退出")
            root.destroy()
            return

        root.after(50, check_exit)

    root.after(50, check_exit)


def main():
    parser = argparse.ArgumentParser(description="5秒后在指定坐标显示6位房间码")
    parser.add_argument("--x", type=int, default=DEFAULT_X, help="窗口左上角x（像素）")
    parser.add_argument("--y", type=int, default=DEFAULT_Y, help="窗口左上角y（像素）")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="弹窗宽度")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="弹窗高度")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="出现前等待秒数")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help="显示持续秒数；0表示一直显示直到关闭程序")
    parser.add_argument("--code", type=str, default=None,
                        help="固定测试码，如 ODO000；默认随机")
    parser.add_argument("--interval", type=float, default=0,
                        help="每隔多少秒随机更换代码；0表示不更换")
    args = parser.parse_args()

    if args.width < 20 or args.height < 15:
        parser.error("窗口建议至少 20×15 像素")
    if args.delay < 0 or args.duration < 0 or args.interval < 0:
        parser.error("时间参数不能为负数")
    if args.code is not None and not re.fullmatch(r"[A-Z]{3}[0-9]{3}", args.code):
        parser.error("--code 必须为前三位大写英文字母、后三位数字，如 ODO000")
    if args.code is not None and args.interval > 0:
        parser.error("固定 --code 和自动更换 --interval 不能同时使用")

    # 避免 Windows 缩放使屏幕像素坐标偏移。
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass

    root = tk.Tk()
    root.withdraw()

    # 启用 F8 全局一键退出
    enable_f8_quit(root)

    popup = None
    value_label = None

    def update_code(code=None):
        nonlocal value_label
        if popup is None or not popup.winfo_exists():
            return
        new_code = code if code is not None else make_code()
        value_label.configure(text=new_code)
        value_label.configure(font=best_fit_font(popup, new_code, args.width, args.height))
        print(f"当前显示的房间码：{new_code}", flush=True)
        if args.interval > 0:
            root.after(round(args.interval * 1000), update_code)

    def show_popup():
        nonlocal popup, value_label
        popup = tk.Toplevel(root)
        popup.withdraw()
        popup.overrideredirect(True)
        popup.configure(bg="white")
        popup.geometry(f"{args.width}x{args.height}+{args.x}+{args.y}")
        popup.attributes("-topmost", True)
        value_label = tk.Label(
            popup, bg="white", fg="black", bd=0, padx=0, pady=0,
            anchor="center", highlightthickness=0,
        )
        value_label.pack(fill="both", expand=True)
        popup.update_idletasks()
        set_windows_no_activate(popup, args.x, args.y, args.width, args.height)
        popup.deiconify()
        set_windows_no_activate(popup, args.x, args.y, args.width, args.height)
        update_code(args.code)
        if args.duration > 0:
            root.after(round(args.duration * 1000), root.destroy)

    print(f"将在 {args.delay:g} 秒后显示房间码……", flush=True)
    print(f"显示位置：x={args.x}, y={args.y}, 宽={args.width}, 高={args.height}", flush=True)
    print("提示：独占全屏游戏可能遮住普通置顶窗口，建议先在桌面或无边框窗口测试。", flush=True)
    root.after(round(args.delay * 1000), show_popup)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        root.destroy()


if __name__ == "__main__":
    main()



# 三、还支持几个测试功能
# 测试指定房间码，例如专门测试 O/D/0：
# python room_code_popup_test.py --code ODO000
#
#
# 每隔 3 秒自动更换一个随机房间码：
# python room_code_popup_test.py --interval 3 --duration 60
#
#
# 自定义显示坐标和尺寸：
# python room_code_popup_test.py --x 600 --y 450 --width 100 --height 30