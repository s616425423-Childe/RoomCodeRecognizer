# 管理员终端
# cd F:\RoomCodeRecognizer
# conda activate room-code-ocr
# python main.py

import ctypes
import os
import re
import threading
import time
import zlib
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox
from ctypes import wintypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import cv2
import mss
import numpy as np
import pyperclip
from rapidocr import RapidOCR
from fast_adaptive_ocr import AdaptiveRoomOCR
from direct_tiny_ocr import DirectTinyOCR


CAPTURE_INTERVAL = 0.0  # 检测到新帧后不再额外等待；无新帧仍按 DXCAM_UNCHANGED_POLL_MS 休眠
MIN_CONFIDENCE = 0.85  # 极速模式不使用 Small 兜底时，自动提交阈值提高以降低误操作风险

# 新增：优先使用从真实屏幕 OCR 结果学习的快速字符模板。
# 未学会的字符或 O/D 相似字符区分不明确时，会自动退回模型推理。
ADAPTIVE_TEMPLATE_ENABLED = True
ADAPTIVE_TEMPLATE_FILENAME = "roomcode_live_templates.npz"

# RapidOCR 回退时优先使用官方提供的更轻量 Tiny 识别模型。
# Tiny 识别不确定时再用原始 Small 模型兜底，尽可能保留现有可用性。
TINY_RECOGNIZER_ENABLED = True
DIRECT_TINY_ENABLED = True  # 调用已加载的 Tiny ONNX/CTC，减少通用流水线开销；失败自动回退
TINY_MIN_CONFIDENCE = 0.85
FULL_MODEL_FALLBACK = False  # 性能优先：Tiny 低分或无效结果不再额外运行耗时的 Small
# 在主窗口打开时后台预热，防止第一次有效房间码触发 1 秒左右的 ONNX 冷启动。
OCR_WARMUP_ON_LAUNCH = True
# RapidOCR 默认识别宽度为 320；尝试 160 以缩短 6 位单行文本推理。
# 如有漏字/误字，改回 320。该参数的实际收益与准确率需要在 Windows 上验证。
TINY_REC_WIDTH = 112
STABLE_REQUIRED = 1  # 极速优先：一帧符合规则就确认，误识别风险高于两帧确认


DEFAULT_REGION = {
    "left": 572,
    "top": 458,
    "width": 90,
    "height": 43,
}


AUTO_CLICK_AFTER_PASTE = True

# 粘贴成功后等待多少毫秒再点击
AUTO_CLICK_DELAY_MS = 0  # 极速模式：粘贴事件发送后立即发送首次鼠标按下；不保证游戏处理完毕
CLICK_HOLD_MS = 5        # 每次点击的按压保持时间，太短可能漏点击
FAST_ACTION_CHAIN = True # True: 在识别线程直接完成粘贴→点击；False: 使用旧Tk定时方式
OD_RECHECK_ENABLED = False  # 极速：禁用 O/D 复核；可改 True 以降低误识别概率
CONTINUOUS_CLICK_DEFAULT = True
CLICK_INTERVAL_MS_DEFAULT = 35
# Windows 精确计时：只在连续点击线程存活时请求 1ms 计时器分辨率。
# 这可能改善 Event.wait 的迟到，但不保证完全精准；停止后必须恢复。
PRECISE_CLICK_TIMER = True
CLICK_TIMER_RESOLUTION_MS = 1
CLICK_INTERVAL_MIN_MS = 15
CLICK_INTERVAL_MAX_MS = 2000
FAST_CLIPBOARD_ENABLED = True
# 将 Ctrl+V 与首次 LEFTDOWN 打包进同一次 SendInput；出现漏粘贴时改为 False。
FAST_BATCH_PASTE_CLICK = False

# 截图后端：dxcam 后台捕获、只处理变化帧；如果未安装/初始化失败则回退 MSS
CAPTURE_BACKEND = "dxcam"  # 修改为 "mss" 可直接进行 A/B 对比
DXCAM_TARGET_FPS = 120      # 60Hz屏幕并不因此变成120Hz，仅用于后台轮询目标
DXCAM_UNCHANGED_POLL_MS = 1 # 未出现新像素时避免忙等占满一个CPU核心

# 性能测量（仅统计，不改变截图、识别、复制、粘贴和连点行为）
METRICS_MAX_SAMPLES = 1000
METRICS_REPORT_EVERY_SEC = 2.0


def percentile_ms(values, percent):
    """计算以毫秒为单位的百分位，样本很少时也可以用。"""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent / 100.0
    low = int(index)
    high = min(len(ordered) - 1, low + 1)
    alpha = index - low
    return ordered[low] * (1 - alpha) + ordered[high] * alpha


def format_stats_ms(values):
    if not values:
        return "暂无有效样本"
    return (
        f"n={len(values)} P50={percentile_ms(values,50):.2f}ms "
        f"P95={percentile_ms(values,95):.2f}ms "
        f"最大={max(values):.2f}ms"
    )


class ScreenCapture:
    """DXcam 后台捕获 + 帧内容去重；失败则回退 MSS。

    返回统一 BGR ndarray。DXcam 缓存帧并不等于新帧；
    当画面像素未变化时返回 None，避免重复OCR已知画面。
    """
    def __init__(self, region):
        self.region = region.copy()
        self.camera = None
        self.mss_handle = None
        self.backend = "mss"
        self.last_digest = None
        self.skipped = 0
        self.captured = 0
        # 最近一次已处理图像对应的显示帧时间戳：为 DXcam 的后台帧时间，不是 Python 截图函数耗时。
        self.last_frame_timestamp_s = None
        self.last_frame_age_ms = None
        self.timestamp_supported = None

    def __enter__(self):
        if CAPTURE_BACKEND.lower() == "dxcam":
            try:
                import dxcam
                r = self.region
                box = (r["left"], r["top"], r["left"] + r["width"], r["top"] + r["height"])
                self.camera = dxcam.create(output_color="BGR", backend="dxgi")
                self.camera.start(region=box, target_fps=DXCAM_TARGET_FPS, video_mode=False)
                self.backend = "dxcam"
                print(f"[截图] DXcam 后台捕获已启动：{box}；目标 {DXCAM_TARGET_FPS} FPS", flush=True)
                return self
            except Exception as exc:
                print(f"[截图] DXcam 初始化失败，回退 MSS：{exc!r}", flush=True)
                if self.camera is not None:
                    try:
                        self.camera.release()
                    except Exception:
                        pass
                    self.camera = None
        # mss.mss() 为老别名，优先用较新版 MSS()
        factory = getattr(mss, "MSS", mss.mss)
        self.mss_handle = factory()
        self.backend = "mss"
        print("[截图] 使用 MSS", flush=True)
        return self

    def grab(self, force_process=False):
        if self.backend == "dxcam":
            frame = self.camera.grab(copy=True)
            if frame is None:
                self.skipped += 1
                return None
            # 固定尺寸非常小，计算一次快速校验和成本远低于执行10ms的OCR。
            # 内容不变则可以跳过，避免识别缓存中的同一帧。
            digest = zlib.adler32(frame.tobytes())
            if digest == self.last_digest and not force_process:
                self.skipped += 1
                return None
            self.last_digest = digest
            self.captured += 1
            self.last_frame_timestamp_s = None
            self.last_frame_age_ms = None
            # DXcam 官方的 latest_frame_time 表示最近缓冲帧的显示时间。
            # grab() 和读取该属性不是原子操作，遇到并发帧更新时该值只是近似测量。
            # 需要逐帧严格同步时间戳的场合应使用 get_latest_frame(with_timestamp=True)。
            try:
                frame_ts = getattr(self.camera, "latest_frame_time", None)
                if isinstance(frame_ts, (int, float)):
                    age_ms = (time.perf_counter() - frame_ts) * 1000.0
                    if -1.0 <= age_ms < 30000.0:
                        self.last_frame_timestamp_s = frame_ts
                        self.last_frame_age_ms = max(0.0, age_ms)
                        self.timestamp_supported = True
                    elif self.timestamp_supported is None:
                        print("[帧时间戳] 与 perf_counter() 时基不一致，停止报告显示帧年龄", flush=True)
                        self.timestamp_supported = False
                elif self.timestamp_supported is None:
                    self.timestamp_supported = False
                    print("[帧时间戳] 当前 DXcam 未提供 latest_frame_time，跳过帧年龄统计", flush=True)
            except Exception as exc:
                if self.timestamp_supported is None:
                    self.timestamp_supported = False
                    print(f"[帧时间戳] 读取失败：{exc!r}", flush=True)
            return frame
        shot = self.mss_handle.grab(self.region)
        self.captured += 1
        self.last_frame_timestamp_s = None
        self.last_frame_age_ms = None
        return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)

    def __exit__(self, exc_type, exc, tb):
        if self.camera is not None:
            try:
                self.camera.stop()
            finally:
                self.camera.release()
            self.camera = None
        if self.mss_handle is not None:
            self.mss_handle.close()
            self.mss_handle = None
        print(f"[截图] 后端={self.backend}，处理帧={self.captured}，跳过旧帧/重复像素={self.skipped}", flush=True)


class RegionSelector:
    def __init__(self, parent, on_selected):
        self.parent = parent
        self.on_selected = on_selected
        self.start_x = None
        self.start_y = None
        self.rect_id = None

        self.win = tk.Toplevel(parent)
        self.win.attributes("-fullscreen", True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.28)
        self.win.configure(bg="black")
        self.win.config(cursor="crosshair")

        self.canvas = tk.Canvas(
            self.win,
            bg="black",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill="both", expand=True)

        self.canvas.create_text(
            self.win.winfo_screenwidth() // 2,
            40,
            text="按住鼠标左键拖拽框选识别区域；Esc 取消",
            fill="white",
            font=("Microsoft YaHei UI", 18, "bold"),
        )

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.win.bind("<Escape>", lambda _e: self.cancel())
        self.win.focus_force()

    def on_press(self, event):
        self.start_x = event.x
        self.start_y = event.y

        if self.rect_id is not None:
            self.canvas.delete(self.rect_id)

        self.rect_id = self.canvas.create_rectangle(
            self.start_x,
            self.start_y,
            self.start_x,
            self.start_y,
            outline="red",
            width=3,
        )

    def on_drag(self, event):
        if self.rect_id is not None:
            self.canvas.coords(
                self.rect_id,
                self.start_x,
                self.start_y,
                event.x,
                event.y,
            )

    def on_release(self, event):
        x1 = min(self.start_x, event.x)
        y1 = min(self.start_y, event.y)
        x2 = max(self.start_x, event.x)
        y2 = max(self.start_y, event.y)

        width = x2 - x1
        height = y2 - y1

        if width < 10 or height < 10:
            messagebox.showwarning("框选区域过小", "请重新框选一个更大的矩形区域。")
            return

        region = {
            "left": int(x1),
            "top": int(y1),
            "width": int(width),
            "height": int(height),
        }

        self.win.destroy()
        self.on_selected(region)

    def cancel(self):
        self.win.destroy()



class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", wintypes.WPARAM),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", wintypes.WPARAM),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", INPUT_UNION),
    ]



class RoomCodeRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("房间代码识别器")
        self.root.geometry("780x610")
        self.root.resizable(False, False)

        self.region = None
        self.running = False
        self.worker_thread = None
        self.ocr_engine = None
        self.tiny_ocr_engine = None
        self.direct_tiny = None
        self.fast_template = None
        self.ocr_ready = threading.Event()
        self.ocr_prepare_error = None

        self.last_candidate = ""
        self.stable_count = 0
        self.last_copied = ""

        self.last_pasted = ""

        # 防止旧的延时点击在停止或重新开始后触发
        self.run_generation = 0
        self.pending_click_job = None
        self.last_action_capture_at = None

        self.auto_paste_enabled = True
        self.auto_paste_var = tk.BooleanVar(value=True)

        # 连续点击在独立线程运行；首次鼠标按下直接在识别线程内发送。
        self.continuous_click_enabled = CONTINUOUS_CLICK_DEFAULT
        self.continuous_click_var = tk.BooleanVar(value=CONTINUOUS_CLICK_DEFAULT)
        self.click_interval_ms = CLICK_INTERVAL_MS_DEFAULT
        self.click_interval_var = tk.StringVar(value=str(CLICK_INTERVAL_MS_DEFAULT))
        self.click_stop_event = None
        self.click_thread = None
        self.click_stream_paused = False
        self.last_f8_down = False
        self.clipboard_hwnd = None
        self.click_first_latency_ms = deque(maxlen=METRICS_MAX_SAMPLES)
        self.present_to_first_ms = deque(maxlen=METRICS_MAX_SAMPLES)
        self.new_frame_age_ms = deque(maxlen=METRICS_MAX_SAMPLES)

        self.status_var = tk.StringVar(value="请先设置识别区域")
        self.region_var = tk.StringVar(value="未设置")
        self.result_var = tk.StringVar(value="暂无")
        self.conf_var = tk.StringVar(value="-")

        self.x_var = tk.StringVar()
        self.y_var = tk.StringVar()
        self.width_var = tk.StringVar()
        self.height_var = tk.StringVar()

        self.build_ui()
        self.clipboard_hwnd = self.root.winfo_id()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        # F8 全局快速停止：停止识别与连续点击，不需要窗口获得焦点。
        self.root.after(20, self.poll_f8_stop)

        # 程序启动时自动使用默认识别区域
        self.set_region(DEFAULT_REGION.copy())
        if OCR_WARMUP_ON_LAUNCH:
            threading.Thread(target=self._prepare_ocr_models, daemon=True).start()

    def _prepare_ocr_models(self):
        """后台加载并真正执行一次 OCR，防止正式扫描时碰到首轮推理初始化。"""
        try:
            from rapidocr import ModelType
            # 画一个示例单行代码，确保模型前处理/推理链路被完整执行。
            warm = np.full((43, 90, 3), (58, 77, 92), dtype=np.uint8)
            cv2.putText(warm, "ABC123", (5, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (245, 245, 245), 1, cv2.LINE_AA)
            if TINY_RECOGNIZER_ENABLED:
                cfg = {"Rec.model_type": ModelType.TINY,
                       "Rec.rec_img_shape": [3, 48, TINY_REC_WIDTH]}
                try:
                    self.tiny_ocr_engine = RapidOCR(params=cfg)
                    started = time.perf_counter()
                    self.tiny_ocr_engine(warm, use_det=False, use_cls=False, use_rec=True)
                    print(f"[预热] Tiny 首次推理已完成，耗时 {(time.perf_counter()-started)*1000:.1f}ms；宽度 {TINY_REC_WIDTH}", flush=True)
                except Exception as exc:
                    print(f"[预热] Tiny 优化参数不可用，尝试默认识别宽度：{exc!r}", flush=True)
                    self.tiny_ocr_engine = RapidOCR(params={"Rec.model_type": ModelType.TINY})
                    started = time.perf_counter()
                    self.tiny_ocr_engine(warm, use_det=False, use_cls=False, use_rec=True)
                    print(f"[预热] Tiny 默认模型准备完成：{(time.perf_counter()-started)*1000:.1f}ms", flush=True)
            if DIRECT_TINY_ENABLED and self.tiny_ocr_engine is not None:
                try:
                    self.direct_tiny = DirectTinyOCR(self.tiny_ocr_engine)
                    t_direct = time.perf_counter()
                    direct_text, direct_conf = self.direct_tiny.recognize(warm)
                    direct_ms = (time.perf_counter() - t_direct) * 1000.0
                    print(f"[Direct Tiny] 预热成功 {direct_ms:.2f}ms, 输出={direct_text!r}, conf={direct_conf:.3f}", flush=True)
                except Exception as exc:
                    self.direct_tiny = None
                    print(f"[Direct Tiny] 不兼容，保留原 RapidOCR 路径：{exc!r}", flush=True)
            if FULL_MODEL_FALLBACK or self.tiny_ocr_engine is None:
                self.ocr_engine = RapidOCR()
                started = time.perf_counter()
                self.ocr_engine(warm, use_det=False, use_cls=False, use_rec=True)
                print(f"[预热] Small 回退模型准备完成：{(time.perf_counter()-started)*1000:.1f}ms", flush=True)
        except Exception as exc:
            self.ocr_prepare_error = exc
            print(f"[预热] 出错，将在识别任务中尝试回退：{exc!r}", flush=True)
        finally:
            self.ocr_ready.set()

    @staticmethod
    def _read_foreground_window():
        """正确声明 Win32 HWND / 窗口标题函数签名，避免 64 位句柄传参错误。"""
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowTextW.argtypes = [
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        ]
        user32.GetWindowTextW.restype = ctypes.c_int
        hwnd = user32.GetForegroundWindow()
        title_buf = ctypes.create_unicode_buffer(256)
        if hwnd:
            user32.GetWindowTextW(hwnd, title_buf, len(title_buf))
        return hwnd, title_buf.value

    @staticmethod
    def click_current_mouse_position():
        """不移动光标，发送左键按下和松开。返回 (成功, 诊断信息)。"""
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = [
            wintypes.UINT,
            ctypes.POINTER(INPUT),
            ctypes.c_int,
        ]
        user32.SendInput.restype = wintypes.UINT

        def send_mouse_event(flags):
            event = INPUT()
            event.type = 0  # INPUT_MOUSE
            event.mi = MOUSEINPUT(0, 0, 0, flags, 0, 0)
            ctypes.set_last_error(0)
            sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))
            return sent == 1, ctypes.get_last_error()

        down_ok, down_error = send_mouse_event(0x0002)  # MOUSEEVENTF_LEFTDOWN
        if not down_ok:
            return False, f"鼠标按下事件发送失败；Windows错误码={down_error}"

        # 保留可配置的短按压时间；若游戏漏点击，可提高到 20–40 ms。
        time.sleep(CLICK_HOLD_MS / 1000.0)
        up_ok, up_error = send_mouse_event(0x0004)  # MOUSEEVENTF_LEFTUP
        if not up_ok:
            return False, f"鼠标松开事件发送失败；Windows错误码={up_error}"

        return True, "Windows 已接收左键按下与松开事件"

    def _click_status(self, message):
        print(f"[自动点击] {message}", flush=True)
        self.status_var.set(message)

    def _cancel_pending_click(self):
        if self.pending_click_job is not None:
            try:
                self.root.after_cancel(self.pending_click_job)
            except tk.TclError:
                pass
            self.pending_click_job = None

    def schedule_click(self, code, target_hwnd, generation):
        """始终在 Tkinter 主线程中安排延迟点击。"""
        if not self.running or generation != self.run_generation:
            self._click_status("取消自动点击：识别已停止或已重新开始")
            return
        self._cancel_pending_click()
        self._click_status(f"代码 {code} 已发送粘贴；{AUTO_CLICK_DELAY_MS}ms 后尝试左键点击")
        self.pending_click_job = self.root.after(
            AUTO_CLICK_DELAY_MS,
            lambda: self.auto_click_if_ready(code, target_hwnd, generation),
        )

    def auto_click_if_ready(self, code, target_hwnd, generation):
        """仅当前台还是原目标窗口且是同一轮识别时才点击。"""
        self.pending_click_job = None
        if not AUTO_CLICK_AFTER_PASTE:
            self._click_status("自动点击已关闭")
            return
        if not self.running or generation != self.run_generation:
            self._click_status("取消自动点击：识别任务已经停止或重启")
            return
        if self.last_pasted != code:
            self._click_status(f"取消自动点击：最近粘贴代码已变化 ({code} → {self.last_pasted})")
            return

        hwnd, title = self._read_foreground_window()
        print(
            f"[自动点击] 前台标题={title!r}，当前HWND={hwnd!r}，粘贴时HWND={target_hwnd!r}",
            flush=True,
        )
        if not hwnd or hwnd != target_hwnd:
            self._click_status("取消自动点击：前台窗口已经切换")
            return
        if "VALORANT" not in title.upper():
            self._click_status(f"取消自动点击：前台窗口标题不是 VALORANT ({title!r})")
            return

        ok, details = self.click_current_mouse_position()
        if ok:
            capture_elapsed = ""
            if self.last_action_capture_at is not None:
                capture_elapsed = (
                    f"；从开始截图到发出点击 "
                    f"{(time.perf_counter()-self.last_action_capture_at)*1000:.1f}ms"
                )
            self._click_status(f"已发送自动左键单击：{code}；{details}{capture_elapsed}")
        else:
            self._click_status(f"自动左键单击失败：{details}")

    def click_after_paste_fast(self, code, target_hwnd, generation, capture_started):
        """OCR 工作线程内接续粘贴→点击，绕开 Tk after(5) 的调度等待。

        只检查窗口是否仍是原游戏窗口，不移动光标，不主动切换前台。
        SendInput 成功代表事件进入输入队列，不等于游戏已处理。
        """
        start = time.perf_counter()
        if AUTO_CLICK_DELAY_MS > 0:
            time.sleep(AUTO_CLICK_DELAY_MS / 1000.0)

        if (not self.running or generation != self.run_generation
                or self.last_pasted != code or not self.auto_paste_enabled):
            reason = "取消点击：识别任务/自动粘贴状态已变化"
            self.safe_ui(self.status_var.set, reason)
            print(f"[快速动作链] {code} | {reason}", flush=True)
            return False

        hwnd, title = self._read_foreground_window()
        if not hwnd or hwnd != target_hwnd or "VALORANT" not in title.upper():
            reason = f"取消点击：前台窗口不符 ({title!r})"
            self.safe_ui(self.status_var.set, reason)
            print(f"[快速动作链] {code} | {reason}", flush=True)
            return False

        ok, details = self.click_current_mouse_position()
        total_ms = (time.perf_counter() - capture_started) * 1000
        action_ms = (time.perf_counter() - start) * 1000
        status = ("已发送自动点击" if ok else "自动点击失败") + f"：{code}"
        self.safe_ui(self.status_var.set, status)
        print(
            f"[快速动作链] {code} | {'发送成功' if ok else '发送失败'} | "
            f"粘贴→点击段 {action_ms:.1f}ms | "
            f"本帧截图→点击 {total_ms:.1f}ms | {details}",
            flush=True,
        )
        return ok

    @staticmethod
    def _send_mouse_flag(flag):
        """发送单个鼠标键事件，不移动光标。"""
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT
        evt = INPUT()
        evt.type = 0
        evt.mi = MOUSEINPUT(0, 0, 0, flag, 0, 0)
        ctypes.set_last_error(0)
        return user32.SendInput(1, ctypes.byref(evt), ctypes.sizeof(INPUT)) == 1

    def stop_click_stream(self):
        """F8、停止识别、前台窗口切换或新房间码出现时终止连点。"""
        event = self.click_stop_event
        if event is not None:
            event.set()
        self.click_stop_event = None

    def pause_click_stream(self):
        """手动停止连续点击：直到再次点击开始运行才重新允许自动点击。"""
        self.click_stream_paused = True
        self.stop_click_stream()
        self.status_var.set("已停止连续点击；下一次开始识别时重新启用")

    def _repeat_click_worker(self, stop_event, target_hwnd, generation, first_down_at, continuous):
        """首击已经发送；负责首击松开、后续连点和延迟统计。

        相邻 LEFTDOWN 的间隔以实际的上一次 LEFTDOWN 时间为起点计算，
        不把按压保持时间重复计入间隔。所有睡眠都可被停止信号中断。
        """
        down_held = True
        last_down_at = first_down_at
        click_count = 1
        click_intervals_ms = []
        wake_late_ms = []
        hold_durations_ms = []
        interval_target_at_start = self.click_interval_ms

        # 可选的 Windows 文档化定时器分辨率请求；与 timeEndPeriod 成对调用。
        # Windows 11 在窗口完全被遮挡等条件下不保证始终应用该分辨率。
        winmm = None
        timer_enabled = False
        if continuous and PRECISE_CLICK_TIMER:
            try:
                winmm = ctypes.WinDLL("winmm", use_last_error=True)
                winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
                winmm.timeBeginPeriod.restype = wintypes.UINT
                winmm.timeEndPeriod.argtypes = [wintypes.UINT]
                winmm.timeEndPeriod.restype = wintypes.UINT
                timer_enabled = winmm.timeBeginPeriod(CLICK_TIMER_RESOLUTION_MS) == 0
                print(
                    f"[连点计时] Windows {CLICK_TIMER_RESOLUTION_MS}ms 分辨率请求："
                    + ("成功" if timer_enabled else "未获支持，使用默认计时器"),
                    flush=True,
                )
            except Exception as exc:
                print(f"[连点计时] 请求失败，使用默认计时器：{exc!r}", flush=True)

        try:
            while True:
                # 首击/当前点击松开之前保持 CLICK_HOLD_MS 毫秒。
                # 用上次按下的真实时间计算，避免新线程启动延迟额外拉长按压。
                desired_release_at = last_down_at + CLICK_HOLD_MS / 1000.0
                wait_release = max(0.0, desired_release_at - time.perf_counter())
                stop_event.wait(wait_release)
                if down_held:
                    released_at = time.perf_counter()
                    self._send_mouse_flag(0x0004)  # LEFTUP
                    down_held = False
                    hold_durations_ms.append((released_at - last_down_at) * 1000.0)

                if not continuous:
                    break
                if stop_event.is_set() or not self.running or generation != self.run_generation:
                    break

                # 每次目标均为「上次真实按下时间 + 用户设置的间隔」。
                # 限制每次等待块为 10ms 让运行期间改间隔能较快生效。
                # 不做 CPU 忙等待，实时性仍依赖 Windows 线程调度。
                while True:
                    if stop_event.is_set() or not self.running or generation != self.run_generation:
                        break
                    target_down_at = last_down_at + self.click_interval_ms / 1000.0
                    remaining = target_down_at - time.perf_counter()
                    if remaining <= 0:
                        break
                    if stop_event.wait(min(remaining, 0.010)):
                        break

                if stop_event.is_set() or not self.running or generation != self.run_generation:
                    break
                hwnd, _ = self._read_foreground_window()
                if hwnd != target_hwnd:
                    break
                if not self._send_mouse_flag(0x0002):
                    break
                next_down_at = time.perf_counter()
                click_intervals_ms.append((next_down_at - last_down_at) * 1000.0)
                wake_late_ms.append(max(0.0, (next_down_at - target_down_at) * 1000.0))
                last_down_at = next_down_at
                down_held = True
                click_count += 1
        finally:
            if down_held:
                self._send_mouse_flag(0x0004)
            if timer_enabled and winmm is not None:
                winmm.timeEndPeriod(CLICK_TIMER_RESOLUTION_MS)
            if self.click_stop_event is stop_event:
                self.click_stop_event = None
            print(
                f"[连续点击] 结束；累计成功按下 {click_count} 次；"
                f"开始时间隔 {interval_target_at_start}ms；结束时间隔 {self.click_interval_ms}ms；"
                f"实际按下间隔：{format_stats_ms(click_intervals_ms)}",
                flush=True,
            )
            if wake_late_ms:
                print(f"[连点精度] 超过计划按下时刻的偏差：{format_stats_ms(wake_late_ms)}", flush=True)
            if hold_durations_ms:
                print(f"[按压时间] 实际左键保持：{format_stats_ms(hold_durations_ms)}", flush=True)
            if len(click_intervals_ms) >= 2:
                above_target = sum(x > self.click_interval_ms * 1.5 for x in click_intervals_ms)
                print(
                    f"[连续点击] 大于结束时目标间隔1.5倍的次数：{above_target}/{len(click_intervals_ms)}"
                    "（如果中途调整过间隔，该指标仅供参考）", flush=True,
                )

    def _finish_first_down(self, code, target_hwnd, generation, capture_started,
                           first_down_at, frame_present_at=None, mode="separate"):
        """首次左键已发送；计时并启动原有松开/连点线程。"""
        click_latency_ms = (first_down_at - capture_started) * 1000.0
        self.click_first_latency_ms.append(click_latency_ms)
        present_text = ""
        if frame_present_at is not None:
            present_to_click_ms = (first_down_at - frame_present_at) * 1000.0
            if 0.0 <= present_to_click_ms < 30000.0:
                self.present_to_first_ms.append(present_to_click_ms)
                present_text = f" | 显示帧时间戳→首次按下≈{present_to_click_ms:.1f}ms"
        print(
            f"[首次点击] {code} | 模式={mode} | 本帧截图→首次按下 {click_latency_ms:.1f}ms{present_text}",
            flush=True,
        )
        stop_event = threading.Event()
        self.click_stop_event = stop_event
        thread = threading.Thread(
            target=self._repeat_click_worker,
            args=(stop_event, target_hwnd, generation, first_down_at, self.continuous_click_enabled),
            daemon=True,
            name="RoomCodeClickStream",
        )
        self.click_thread = thread
        thread.start()
        return True

    @staticmethod
    def _send_paste_click_batch():
        """依次插入 Ctrl-down、V-down/up、Ctrl-up、左键按下（Windows 正常输入 API）。

        成功仅代表 Windows 已接收输入事件，不能断言游戏已完成粘贴。
        若部分发送失败，尽力释放修饰键及鼠标，避免残留按下状态。
        """
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT
        KEYUP = 0x0002
        def key(vk, flags=0):
            evt = INPUT()
            evt.type = 1
            evt.ki = KEYBDINPUT(vk, 0, flags, 0, 0)
            return evt
        evt_mouse = INPUT()
        evt_mouse.type = 0
        evt_mouse.mi = MOUSEINPUT(0, 0, 0, 0x0002, 0, 0)
        events = (INPUT * 5)(
            key(0x11), key(0x56), key(0x56, KEYUP), key(0x11, KEYUP), evt_mouse
        )
        ctypes.set_last_error(0)
        sent = user32.SendInput(5, events, ctypes.sizeof(INPUT))
        error = ctypes.get_last_error()
        if sent != 5:
            # 不向目标重复粘贴；仅释放可能残留的 Ctrl、V、鼠标。
            release_mouse = INPUT()
            release_mouse.type = 0
            release_mouse.mi = MOUSEINPUT(0, 0, 0, 0x0004, 0, 0)
            releases = (INPUT * 3)(key(0x56, KEYUP), key(0x11, KEYUP), release_mouse)
            user32.SendInput(3, releases, ctypes.sizeof(INPUT))
            return False, f"SendInput只接收{sent}/5个事件；错误码={error}"
        return True, "Windows已接收5个顺序输入事件"

    def paste_click_batch(self, code, generation, capture_started, frame_present_at=None):
        """新代码已复制：检查一次前台，然后将粘贴+首次按下合并发送。"""
        if not self.running or generation != self.run_generation or self.click_stream_paused:
            return False, "识别已停止或连续点击被暂停"
        hwnd, title = self._read_foreground_window()
        if not hwnd or "VALORANT" not in title.upper():
            return False, "NOT_VALORANT"
        self.stop_click_stream()
        ok, info = self._send_paste_click_batch()
        if not ok:
            print(f"[批量动作] 失败：{info}", flush=True)
            return False, info
        first_down_at = time.perf_counter()
        self.last_pasted = code
        self.last_action_capture_at = capture_started
        self._finish_first_down(code, hwnd, generation, capture_started,
                                first_down_at, frame_present_at, mode="batch")
        return True, info

    def start_clicks_fast(self, code, target_hwnd, generation, capture_started, frame_present_at=None):
        """保留原来的分开粘贴/点击方案供失败时恢复。"""
        self.stop_click_stream()
        if not self.running or generation != self.run_generation or self.click_stream_paused:
            return False
        if not self.auto_paste_enabled or self.last_pasted != code:
            return False
        hwnd, title = self._read_foreground_window()
        if not hwnd or hwnd != target_hwnd or "VALORANT" not in title.upper():
            print(f"[首次点击] 已取消，前台窗口不符：{title!r}", flush=True)
            return False
        if AUTO_CLICK_DELAY_MS:
            time.sleep(AUTO_CLICK_DELAY_MS / 1000)
        if not self._send_mouse_flag(0x0002):
            print("[首次点击] LEFTDOWN 未被 Windows 接收", flush=True)
            return False
        first_down_at = time.perf_counter()
        return self._finish_first_down(code, target_hwnd, generation,
                                       capture_started, first_down_at, frame_present_at)

    def fast_copy_to_clipboard(self, code):
        """直接写入 CF_UNICODETEXT；失败则退回已验证的 pyperclip。"""
        if not FAST_CLIPBOARD_ENABLED:
            pyperclip.copy(code)
            return
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL
        data = (code + "\0").encode("utf-16-le")
        # Tk 主窗口是真实 HWND；OpenClipboard(NULL) 后直接 EmptyClipboard
        # 可能导致 clipboard owner=NULL，不适合随后 SetClipboardData。
        opened = False
        hmem = None
        ownership_transferred = False
        try:
            for attempt in range(3):
                if user32.OpenClipboard(self.clipboard_hwnd):
                    opened = True
                    break
                time.sleep(0.001)
            if not opened:
                raise OSError("OpenClipboard failed")
            hmem = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
            if not hmem:
                raise MemoryError("GlobalAlloc failed")
            ptr = kernel32.GlobalLock(hmem)
            if not ptr:
                raise OSError("GlobalLock failed")
            try:
                ctypes.memmove(ptr, data, len(data))
            finally:
                kernel32.GlobalUnlock(hmem)
            if not user32.EmptyClipboard():
                raise OSError("EmptyClipboard failed")
            if not user32.SetClipboardData(13, hmem):  # CF_UNICODETEXT
                raise OSError("SetClipboardData failed")
            ownership_transferred = True
        except Exception:
            # 若 EmptyClipboard 已执行而 SetClipboardData 失败，后备路径可恢复内容。
            if opened:
                user32.CloseClipboard()
                opened = False
            pyperclip.copy(code)
        finally:
            if opened:
                user32.CloseClipboard()
            if hmem and not ownership_transferred:
                kernel32.GlobalFree(hmem)

    def apply_click_interval(self):
        try:
            value = int(self.click_interval_var.get().strip())
        except ValueError:
            messagebox.showerror("点击间隔", "请输入整数毫秒。")
            return
        if not CLICK_INTERVAL_MIN_MS <= value <= CLICK_INTERVAL_MAX_MS:
            messagebox.showerror(
                "点击间隔", f"请输入 {CLICK_INTERVAL_MIN_MS}–{CLICK_INTERVAL_MAX_MS} ms 之间的整数。"
            )
            return
        self.click_interval_ms = value
        self.status_var.set(f"连续点击间隔设为 {value} ms；运行中也会生效")

    def update_continuous_click_mode(self):
        self.continuous_click_enabled = bool(self.continuous_click_var.get())
        if not self.continuous_click_enabled:
            self.stop_click_stream()

    def poll_f8_stop(self):
        """通过全局按键状态检测 F8；仅在按下沿触发，保持 Ctrl+V 不受影响。"""
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            user32.GetAsyncKeyState.restype = ctypes.c_short
            pressed = bool(user32.GetAsyncKeyState(0x77) & 0x8000)
            if pressed and not self.last_f8_down and self.running:
                self.stop_recognition()
                self.status_var.set("已通过 F8 停止识别及连续点击")
            self.last_f8_down = pressed
            self.root.after(20, self.poll_f8_stop)
        except tk.TclError:
            pass

    def test_mouse_click(self):
        """独立诊断按钮：3秒后对游戏中的鼠标当前位置发送一次点击。"""
        self._click_status("鼠标点击测试：3 秒内切换到 VALORANT 并将鼠标移到测试位置")
        self.root.after(3000, self._run_mouse_click_test)

    def _run_mouse_click_test(self):
        hwnd, title = self._read_foreground_window()
        print(f"[点击测试] 前台窗口={title!r} HWND={hwnd!r}", flush=True)
        if not hwnd or "VALORANT" not in title.upper():
            self._click_status(f"点击测试未执行：前台不是 VALORANT ({title!r})")
            return
        ok, details = self.click_current_mouse_position()
        self._click_status(("点击测试已发送：" if ok else "点击测试失败：") + details)

    def build_ui(self):
        outer = ttk.Frame(self.root, padding=20)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="房间代码识别器",
            font=("Microsoft YaHei UI", 20, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            outer,
            text="可以鼠标框选，也可以直接输入 x、y、宽、高来确定识别区域。",
        ).pack(anchor="w", pady=(6, 16))

        region_box = ttk.LabelFrame(outer, text="识别区域设置", padding=12)
        region_box.pack(fill="x")

        self.select_btn = ttk.Button(
            region_box,
            text="鼠标框选区域",
            command=self.select_region,
        )
        self.select_btn.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        ttk.Label(region_box, text="X：").grid(row=1, column=0, sticky="e")
        ttk.Entry(region_box, textvariable=self.x_var, width=12).grid(
            row=1, column=1, sticky="w", padx=(5, 20)
        )

        ttk.Label(region_box, text="Y：").grid(row=1, column=2, sticky="e")
        ttk.Entry(region_box, textvariable=self.y_var, width=12).grid(
            row=1, column=3, sticky="w", padx=(5, 20)
        )

        ttk.Label(region_box, text="宽：").grid(row=2, column=0, sticky="e", pady=(10, 0))
        ttk.Entry(region_box, textvariable=self.width_var, width=12).grid(
            row=2, column=1, sticky="w", padx=(5, 20), pady=(10, 0)
        )

        ttk.Label(region_box, text="高：").grid(row=2, column=2, sticky="e", pady=(10, 0))
        ttk.Entry(region_box, textvariable=self.height_var, width=12).grid(
            row=2, column=3, sticky="w", padx=(5, 20), pady=(10, 0)
        )

        self.apply_region_btn = ttk.Button(
            region_box,
            text="应用数值区域",
            command=self.apply_manual_region,
        )
        self.apply_region_btn.grid(row=1, column=4, rowspan=2, padx=(10, 0))

        ttk.Label(
            region_box,
            text="x、y 表示矩形左上角坐标；宽、高表示识别区域尺寸。",
            foreground="#555555",
        ).grid(row=3, column=0, columnspan=5, sticky="w", pady=(12, 0))

        info = ttk.LabelFrame(outer, text="当前状态", padding=12)
        info.pack(fill="x", pady=(16, 0))

        ttk.Label(info, text="当前区域：").grid(row=0, column=0, sticky="w")
        ttk.Label(info, textvariable=self.region_var).grid(row=0, column=1, sticky="w")

        ttk.Label(info, text="识别结果：").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Label(
            info,
            textvariable=self.result_var,
            font=("Consolas", 16, "bold"),
        ).grid(row=1, column=1, sticky="w", pady=(8, 0))

        ttk.Label(info, text="置信度：").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Label(info, textvariable=self.conf_var).grid(row=2, column=1, sticky="w", pady=(8, 0))

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=18)

        self.start_btn = ttk.Button(
            buttons,
            text="开始运行",
            command=self.start_recognition,
            state="disabled",
        )
        self.start_btn.pack(side="left")

        self.stop_btn = ttk.Button(
            buttons,
            text="停止",
            command=self.stop_recognition,
            state="disabled",
        )
        self.stop_btn.pack(side="left", padx=10)

        self.test_click_btn = ttk.Button(
            buttons,
            text="测试左键点击（3秒）",
            command=self.test_mouse_click,
        )
        self.test_click_btn.pack(side="left", padx=8)

        ttk.Checkbutton(
            outer,
            text="识别成功后自动粘贴到当前输入框",
            variable=self.auto_paste_var,
            command=self.update_auto_paste_mode
        ).pack(anchor="w", pady=(0, 10))

        click_settings = ttk.Frame(outer)
        click_settings.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(
            click_settings, text="识别后持续左键点击（F8 立即停止）",
            variable=self.continuous_click_var, command=self.update_continuous_click_mode,
        ).pack(side="left")
        ttk.Label(click_settings, text="间隔(ms)：").pack(side="left", padx=(15, 4))
        ttk.Spinbox(
            click_settings, from_=CLICK_INTERVAL_MIN_MS, to=CLICK_INTERVAL_MAX_MS,
            textvariable=self.click_interval_var, increment=5, width=6,
        ).pack(side="left")
        ttk.Button(click_settings, text="应用间隔", command=self.apply_click_interval).pack(side="left", padx=6)
        ttk.Button(click_settings, text="停止连续点击", command=self.pause_click_stream).pack(side="left", padx=6)

        ttk.Separator(outer).pack(fill="x", pady=(2, 12))

        ttk.Label(outer, text="状态：").pack(anchor="w")
        ttk.Label(
            outer,
            textvariable=self.status_var,
            wraplength=660,
        ).pack(anchor="w", pady=(4, 0))

        ttk.Label(
            outer,
            text="鼠标框选后，坐标会自动回填到输入框；也可以直接修改数值后点“应用数值区域”。",
            foreground="#555555",
            wraplength=660,
        ).pack(anchor="w", pady=(14, 0))

    def update_auto_paste_mode(self):
        self.auto_paste_enabled = self.auto_paste_var.get()

    def set_region(self, region):
        self.region = region

        self.x_var.set(str(region["left"]))
        self.y_var.set(str(region["top"]))
        self.width_var.set(str(region["width"]))
        self.height_var.set(str(region["height"]))

        self.region_var.set(
            f"x={region['left']}, y={region['top']}, "
            f"宽={region['width']}, 高={region['height']}"
        )

        self.start_btn.config(state="normal")
        self.status_var.set("识别区域设置完成，可以点击“开始运行”")

    def apply_manual_region(self):
        if self.running:
            messagebox.showinfo("正在运行", "请先停止识别，再修改识别区域。")
            return

        try:
            x = int(self.x_var.get().strip())
            y = int(self.y_var.get().strip())
            width = int(self.width_var.get().strip())
            height = int(self.height_var.get().strip())
        except ValueError:
            messagebox.showerror("输入错误", "x、y、宽、高必须全部填写整数。")
            return

        if width <= 0 or height <= 0:
            messagebox.showerror("输入错误", "宽和高必须大于 0。")
            return

        region = {
            "left": x,
            "top": y,
            "width": width,
            "height": height,
        }

        self.set_region(region)

    def select_region(self):
        if self.running:
            messagebox.showinfo("正在运行", "请先停止识别，再重新框选区域。")
            return

        self.root.withdraw()

        def selected(region):
            self.set_region(region)
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()

        selector = RegionSelector(self.root, selected)

        def recover_window(_event=None):
            self.root.after(100, self.restore_main_window_if_needed)

        selector.win.bind("<Destroy>", recover_window)

    def restore_main_window_if_needed(self):
        try:
            if not self.root.winfo_viewable():
                self.root.deiconify()
        except tk.TclError:
            pass

    def start_recognition(self):
        if not self.region:
            messagebox.showwarning("尚未设置区域", "请先设置识别区域。")
            return

        if self.running:
            return

        self._cancel_pending_click()
        self.stop_click_stream()
        self.click_stream_paused = False
        self.last_action_capture_at = None
        self.run_generation += 1
        self.running = True
        self.last_candidate = ""
        self.stable_count = 0
        self.last_copied = ""
        self.last_pasted = ""
        self.click_first_latency_ms.clear()
        self.present_to_first_ms.clear()
        self.new_frame_age_ms.clear()

        self.start_btn.config(state="disabled")
        self.select_btn.config(state="disabled")
        self.apply_region_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("正在初始化 OCR 模型……")

        self.worker_thread = threading.Thread(
            target=self.recognition_loop,
            daemon=True,
        )
        self.worker_thread.start()

    @staticmethod
    def paste_to_active_window():
        """
        将剪贴板内容粘贴到当前获得焦点的窗口。
        如果当前焦点仍在识别器自身，则不粘贴。
        """

        user32 = ctypes.windll.user32

        user32.GetForegroundWindow.restype = ctypes.c_void_p

        hwnd = user32.GetForegroundWindow()

        if not hwnd:
            return False

        # 获取当前前台窗口所属进程
        pid = ctypes.c_ulong()

        user32.GetWindowThreadProcessId(
            ctypes.c_void_p(hwnd),
            ctypes.byref(pid)
        )

        # 防止粘贴到识别器自身
        if pid.value == os.getpid():
            return False

        VK_CONTROL = 0x11
        VK_V = 0x56
        KEYEVENTF_KEYUP = 0x0002

        # 模拟 Ctrl+V
        user32.keybd_event(VK_CONTROL, 0, 0, 0)

        try:
            user32.keybd_event(VK_V, 0, 0, 0)

            user32.keybd_event(
                VK_V, 0, KEYEVENTF_KEYUP, 0
            )

        finally:
            user32.keybd_event(
                VK_CONTROL, 0, KEYEVENTF_KEYUP, 0
            )

        return True

    def stop_recognition(self):
        self.running = False
        self.stop_click_stream()
        self.run_generation += 1
        self._cancel_pending_click()
        self.last_action_capture_at = None
        if self.click_first_latency_ms:
            print(f"[会话统计] 截图开始→首次按下：{format_stats_ms(self.click_first_latency_ms)}", flush=True)
        if self.present_to_first_ms:
            print(f"[会话统计] 显示帧→首次按下(近似)：{format_stats_ms(self.present_to_first_ms)}", flush=True)

        # 清空当前识别状态
        self.result_var.set("暂无")
        self.conf_var.set("-")

        # 清空内部识别缓存
        self.last_candidate = ""
        self.stable_count = 0
        self.last_copied = ""
        self.last_pasted = ""

        self.start_btn.config(
            state="normal" if self.region else "disabled"
        )
        self.select_btn.config(state="normal")
        self.apply_region_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

        self.status_var.set("已停止，识别结果已清空")

    @staticmethod
    def clean_text(text):
        # 先删除所有非字母数字字符
        text = re.sub(r"[^A-Za-z0-9]", "", text or "")

        # 房间码固定为 6 位
        if len(text) != 6:
            return text

        chars = list(text)

        # -------------------------
        # 前三位必须是大写字母
        # -------------------------
        letter_map = {
            "0": "O",
            "1": "I",
        }

        for i in range(3):
            chars[i] = letter_map.get(chars[i], chars[i])
            chars[i] = chars[i].upper()

        # -------------------------
        # 后三位必须是数字
        # -------------------------
        digit_map = {
            "O": "0",
            "o": "0",
            "I": "1",
            "i": "1",
            "l": "1",
        }

        for i in range(3, 6):
            chars[i] = digit_map.get(chars[i], chars[i])

        return "".join(chars)

    @staticmethod
    def parse_ocr_result(result):
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)

        if not txts:
            return "", 0.0

        normalized_txts = []
        for item in txts:
            if isinstance(item, (tuple, list)) and item:
                normalized_txts.append(str(item[0]))
            else:
                normalized_txts.append(str(item))

        text = "".join(normalized_txts)

        valid_scores = []
        if scores:
            for score in scores:
                try:
                    if isinstance(score, (tuple, list)):
                        score = score[-1]
                    valid_scores.append(float(score))
                except (TypeError, ValueError):
                    pass

        confidence = min(valid_scores) if valid_scores else 1.0
        return text, confidence

    @staticmethod
    def make_ocr_variants(frame):
        """
        生成多个 OCR 图像版本。
        专门提高 O / D 等相似字符的识别能力。
        """

        # 原图放大 4 倍
        enlarged = cv2.resize(
            frame,
            None,
            fx=4.0,
            fy=4.0,
            interpolation=cv2.INTER_CUBIC,
        )

        # 灰度
        gray = cv2.cvtColor(
            enlarged,
            cv2.COLOR_BGR2GRAY
        )

        # 增强局部对比度
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        # Otsu 二值化
        _, binary = cv2.threshold(
            enhanced,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # RapidOCR 使用 BGR 图像更保险
        enhanced_bgr = cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2BGR
        )

        binary_bgr = cv2.cvtColor(
            binary,
            cv2.COLOR_GRAY2BGR
        )

        return enlarged, enhanced_bgr, binary_bgr

    @staticmethod
    def is_valid_room_code(text):
        if len(text) != 6:
            return False

        # 前三位必须是大写字母
        if not text[:3].isalpha():
            return False

        if not text[:3].isupper():
            return False

        # 后三位必须是数字
        if not text[3:].isdigit():
            return False

        return True

    def recognize_high_accuracy(self, frame, fast_text, fast_confidence):
        """针对 O/D 使用自适应复核：通常只额外做 1 次 OCR，出现冲突才做第 3 次。"""
        # 与原版的三种高清图逐一 OCR 不同，通常仅需一次额外推理。
        enlarged = cv2.resize(
            frame, None, fx=2.0, fy=2.0,
            interpolation=cv2.INTER_CUBIC,
        )
        result = self.ocr_engine(
            enlarged, use_det=False, use_cls=False, use_rec=True,
        )
        raw, conf = self.parse_ocr_result(result)
        second = self.clean_text(raw)

        if not self.is_valid_room_code(second) or conf < MIN_CONFIDENCE:
            # 二次识别失败时不能证明第一次是错的，保留原候选。
            return fast_text, fast_confidence, 1

        if second == fast_text:
            # 两种分辨率一致时立即通过，无须执行第 3 次。
            return fast_text, max(fast_confidence, conf), 1

        # 两次识别不一致时，才尝试不同的图像预处理进行第 3 次投票。
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        enhanced = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        third_result = self.ocr_engine(
            enhanced, use_det=False, use_cls=False, use_rec=True,
        )
        third_raw, third_conf = self.parse_ocr_result(third_result)
        third = self.clean_text(third_raw)
        if self.is_valid_room_code(third) and third_conf >= MIN_CONFIDENCE:
            if third == fast_text:
                return fast_text, max(fast_confidence, third_conf), 2
            if third == second:
                return second, max(conf, third_conf), 2

        # 全部结果互相冲突时不自动提交，等待下一帧。
        return "", 0.0, 2

    def recognition_loop(self):
        """尽量减少新房间码出现到复制/粘贴之间的路径长度。"""
        generation = self.run_generation
        last_ui_code = None
        last_ui_conf = None
        last_ui_update = 0.0
        profile_frames = 0
        profile_reviews = 0
        profile_capture_ms = 0.0
        profile_fast_ms = 0.0
        profile_review_ms = 0.0
        profile_cycle_ms = 0.0
        profile_last_print = time.perf_counter()
        profile_frame_ages = []
        profile_template_hits = 0
        profile_tiny_hits = 0
        profile_original_hits = 0
        last_review_key = None
        last_review_result = None

        try:
            if OCR_WARMUP_ON_LAUNCH:
                print("[OCR] 等待后台模型预热结束，再启动 DXcam 识别", flush=True)
                while not self.ocr_ready.wait(0.05):
                    if not self.running or generation != self.run_generation:
                        return
                if not self.running or generation != self.run_generation:
                    return
            if ADAPTIVE_TEMPLATE_ENABLED and self.fast_template is None:
                template_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    ADAPTIVE_TEMPLATE_FILENAME,
                )
                self.fast_template = AdaptiveRoomOCR(template_path)
                print(f"[极速模板] {self.fast_template.summary()}", flush=True)

            # Tiny 是一种实际模型算法切换，不只是降低线程等待时间。
            if TINY_RECOGNIZER_ENABLED and self.tiny_ocr_engine is None:
                try:
                    from rapidocr import ModelType
                    self.tiny_ocr_engine = RapidOCR(
                        params={"Rec.model_type": ModelType.TINY,
                                "Rec.rec_img_shape": [3, 48, TINY_REC_WIDTH]}
                    )
                    print("[OCR] 已选择 Tiny 识别模型（未识别时可回退原模型）", flush=True)
                except Exception as exc:
                    print(f"[OCR] Tiny 模型不可用，回退原模型：{exc}", flush=True)
                    self.tiny_ocr_engine = None

            # Tiny 不能工作时，或者 Tiny 不确定需要兜底时，才建立原模型。
            if self.tiny_ocr_engine is None and self.ocr_engine is None:
                self.ocr_engine = RapidOCR()

            # 如模型是在预热完成后才重新创建，在这里建立 Direct Tiny 路径。
            if DIRECT_TINY_ENABLED and self.tiny_ocr_engine is not None and self.direct_tiny is None:
                try:
                    self.direct_tiny = DirectTinyOCR(self.tiny_ocr_engine)
                    print("[Direct Tiny] 已接入当前 Tiny 识别模型", flush=True)
                except Exception as exc:
                    print(f"[Direct Tiny] 已回退 RapidOCR：{exc!r}", flush=True)
            self.safe_ui(self.status_var.set, "正在持续识别……")
            with ScreenCapture(self.region) as sct:
                while self.running and generation == self.run_generation:
                    started = time.perf_counter()
                    # 尚未完成连续确认或目标粘贴时，即使帧相同也继续尝试。
                    # 避免用户切回目标窗口后因图像没变化而永久不执行粘贴。
                    pending_confirmation = bool(self.last_candidate) and self.stable_count < STABLE_REQUIRED
                    pending_paste = bool(self.last_candidate) and self.auto_paste_enabled and self.last_candidate != self.last_pasted
                    frame = sct.grab(force_process=(pending_confirmation or pending_paste))
                    if frame is None:
                        # dxcam没有捕获到新像素；不识别旧帧并短睡眠。
                        time.sleep(DXCAM_UNCHANGED_POLL_MS / 1000.0)
                        continue
                    capture_ms = (time.perf_counter() - started) * 1000
                    frame_present_at = sct.last_frame_timestamp_s
                    # 来自 DXcam 展示时间戳，非 OCR 开始时间；可用于估计后台缓冲陈旧程度。
                    if sct.last_frame_age_ms is not None:
                        profile_frame_ages.append(sct.last_frame_age_ms)
                        self.new_frame_age_ms.append(sct.last_frame_age_ms)

                    # 第一优先：逐步从真实画面学习的 6 字符模板，典型耗时远低于模型推理。
                    # 如模板不足/无法明确区分 O 和 D，则走 Tiny → 原模型回退。
                    ocr_start = time.perf_counter()
                    recognized_by = "template"
                    matched = (
                        self.fast_template.predict(frame)
                        if self.fast_template is not None else None
                    )
                    if matched is not None:
                        cleaned, confidence = matched
                        profile_template_hits += 1
                    else:
                        recognized_by = "tiny" if self.tiny_ocr_engine is not None else "small"
                        engine = self.tiny_ocr_engine or self.ocr_engine
                        raw_text, confidence = "", 0.0
                        ran_direct = False
                        if recognized_by == "tiny" and self.direct_tiny is not None:
                            try:
                                raw_text, confidence = self.direct_tiny.recognize(frame)
                                recognized_by = "direct_tiny"
                                ran_direct = True
                            except Exception as exc:
                                # Don't repeatedly throw on every frame; use known-good path.
                                print(f"[Direct Tiny] 推理失败，自动回退 RapidOCR：{exc!r}", flush=True)
                                self.direct_tiny = None
                        if not ran_direct:
                            try:
                                result = engine(
                                    frame, use_det=False, use_cls=False, use_rec=True,
                                )
                            except Exception as exc:
                                if self.tiny_ocr_engine is None:
                                    raise
                                print(f"[OCR] Tiny 推理失败，改用原模型：{exc}", flush=True)
                                self.tiny_ocr_engine = None
                                self.direct_tiny = None
                                if self.ocr_engine is None:
                                    self.ocr_engine = RapidOCR()
                                recognized_by = "small"
                                result = self.ocr_engine(
                                    frame, use_det=False, use_cls=False, use_rec=True,
                                )
                            raw_text, confidence = self.parse_ocr_result(result)
                        cleaned = self.clean_text(raw_text)
                        tiny_needs_fallback = (
                            self.tiny_ocr_engine is not None
                            and FULL_MODEL_FALLBACK
                            and (
                                not self.is_valid_room_code(cleaned)
                                or confidence < TINY_MIN_CONFIDENCE
                            )
                        )
                        if tiny_needs_fallback:
                            if self.ocr_engine is None:
                                self.ocr_engine = RapidOCR()
                            result = self.ocr_engine(
                                frame, use_det=False, use_cls=False, use_rec=True,
                            )
                            raw_text, confidence = self.parse_ocr_result(result)
                            cleaned = self.clean_text(raw_text)
                            recognized_by = "small"
                        if recognized_by in ("tiny", "direct_tiny"):
                            profile_tiny_hits += 1
                        else:
                            profile_original_hits += 1
                        # 模板学习改为本轮动作完成后处理，减少首次点击前的计算。

                    fast_ms = (time.perf_counter() - ocr_start) * 1000

                    review_ms = 0.0
                    reviewed_calls = 0
                    # 无效字符串不再运行三次高清 OCR；等待下一帧即可。
                    # 仅在一个尚未完成粘贴的有效 O/D 候选码出现时复核。
                    if (
                        OD_RECHECK_ENABLED
                        and self.is_valid_room_code(cleaned)
                        and any(ch in ("O", "D") for ch in cleaned[:3])
                        and cleaned != self.last_pasted
                    ):
                        # 相同像素的画面与候选码，无需重复复核。
                        # 同一候选码但图像已变化时会立即重新复核，避免旧缓存误导。
                        review_key = (cleaned, zlib.adler32(frame.tobytes()))
                        if review_key == last_review_key and last_review_result is not None:
                            cleaned, confidence = last_review_result
                        else:
                            review_start = time.perf_counter()
                            if self.ocr_engine is None:
                                self.ocr_engine = RapidOCR()
                            cleaned, confidence, reviewed_calls = self.recognize_high_accuracy(
                                frame, cleaned, confidence
                            )
                            review_ms = (time.perf_counter() - review_start) * 1000
                            last_review_key = review_key
                            last_review_result = (cleaned, confidence)

                    profile_frames += 1
                    profile_reviews += reviewed_calls
                    profile_capture_ms += capture_ms
                    profile_fast_ms += fast_ms
                    profile_review_ms += review_ms

                    if (
                        self.is_valid_room_code(cleaned)
                        and confidence >= MIN_CONFIDENCE
                    ):
                        if cleaned == self.last_candidate:
                            self.stable_count += 1
                        else:
                            self.last_candidate = cleaned
                            self.stable_count = 1

                        if (
                            self.stable_count >= STABLE_REQUIRED
                            and self.running
                            and generation == self.run_generation
                        ):
                            copy_ms = 0.0
                            paste_ms = 0.0
                            if cleaned != self.last_copied:
                                # 房间码变化，立刻停止针对旧房间码的连续点击。
                                self.stop_click_stream()
                                t = time.perf_counter()
                                self.fast_copy_to_clipboard(cleaned)
                                copy_ms = (time.perf_counter() - t) * 1000
                                self.last_copied = cleaned
                                if not self.auto_paste_enabled:
                                    self.safe_ui(self.status_var.set, f"已复制：{cleaned}")

                            if (
                                self.auto_paste_enabled
                                and cleaned != self.last_pasted
                                and self.running
                                and generation == self.run_generation
                            ):
                                t = time.perf_counter()
                                mode_used = "separate"
                                # 极速批量方案：一次 SendInput 发送 Ctrl+V + 首次 LEFTDOWN。
                                # 若游戏不兼容，可在顶部把 FAST_BATCH_PASTE_CLICK 改为 False。
                                if FAST_BATCH_PASTE_CLICK and AUTO_CLICK_AFTER_PASTE and not self.click_stream_paused:
                                    success, detail = self.paste_click_batch(
                                        cleaned, generation, started, frame_present_at
                                    )
                                    mode_used = "batch"
                                    # 保留普通文本框自动粘贴：非游戏前台时采用旧方式。
                                    # 如果批量 SendInput 已尝试但失败，则不重复发送以免发生多余操作。
                                    if not success and detail == "NOT_VALORANT":
                                        success = self.paste_to_active_window()
                                        if success:
                                            self.last_pasted = cleaned
                                            self.last_action_capture_at = started
                                        mode_used = "separate-nongame"
                                else:
                                    success = self.paste_to_active_window()
                                    if success:
                                        self.last_pasted = cleaned
                                        self.last_action_capture_at = started
                                        if AUTO_CLICK_AFTER_PASTE:
                                            hwnd, title = self._read_foreground_window()
                                            self.start_clicks_fast(cleaned, hwnd, generation, started, frame_present_at)
                                        else:
                                            self.safe_ui(
                                                self.status_var.set, f"已发送自动粘贴：{cleaned}"
                                            )
                                paste_ms = (time.perf_counter() - t) * 1000
                                if success:
                                    print(
                                        f"[本次代码] {cleaned} | 模式={mode_used} | 截图 {capture_ms:.1f}ms | "
                                        f"识别方式 {recognized_by} | OCR {fast_ms:.2f}ms | O/D复核 {review_ms:.1f}ms "
                                        f"({reviewed_calls}次) | 复制 {copy_ms:.1f}ms | "
                                        f"输入提交段 {paste_ms:.1f}ms | "
                                        f"从截图到当前 {(time.perf_counter()-started)*1000:.1f}ms",
                                        flush=True,
                                    )
                    else:
                        self.last_candidate = ""
                        self.stable_count = 0

                    # 首次点击及自动粘贴动作完成后，才进行 UI 更新、模板学习。
                    # 这些操作不会再出现在首次点击的关键路径中。
                    if recognized_by != "template" and self.fast_template is not None:
                        self.fast_template.learn(frame, cleaned, confidence)

                    now = time.perf_counter()
                    if cleaned != last_ui_code or now - last_ui_update >= 0.2:
                        if cleaned != last_ui_code:
                            self.safe_ui(self.result_var.set, cleaned or "暂无")
                            last_ui_code = cleaned
                        shown_conf = f"{confidence:.1%}" if cleaned else "-"
                        if shown_conf != last_ui_conf:
                            self.safe_ui(self.conf_var.set, shown_conf)
                            last_ui_conf = shown_conf
                        last_ui_update = now

                    profile_cycle_ms += (time.perf_counter() - started) * 1000
                    now = time.perf_counter()
                    if now - profile_last_print >= 2.0 and profile_frames:
                        n = profile_frames
                        print(
                            f"[每2秒统计] {n}帧 | 平均截图 {profile_capture_ms/n:.1f}ms | "
                            f"平均识别 {profile_fast_ms/n:.2f}ms | "
                            f"平均复核 {profile_review_ms/n:.1f}ms "
                            f"(总复核推理 {profile_reviews}次) | "
                            f"平均整轮计算 {profile_cycle_ms/n:.1f}ms | "
                            f"模板命中={profile_template_hits} Tiny命中={profile_tiny_hits} "
                            f"Small回退={profile_original_hits} | "
                            f"后端={sct.backend} 跳过的旧帧/相同画面={sct.skipped}",
                            flush=True,
                        )
                        if profile_frame_ages:
                            print(
                                f"[帧新鲜度] 显示帧到读取的时间（近似）："
                                f"{format_stats_ms(profile_frame_ages)}",
                                flush=True,
                            )
                            profile_frame_ages.clear()
                        profile_frames = profile_reviews = 0
                        profile_template_hits = profile_tiny_hits = profile_original_hits = 0
                        profile_capture_ms = profile_fast_ms = 0.0
                        profile_review_ms = profile_cycle_ms = 0.0
                        profile_last_print = now

                    # 如果 OCR 已经超过 10ms，就不增加额外等待。
                    elapsed = time.perf_counter() - started
                    remaining = CAPTURE_INTERVAL - elapsed
                    if remaining > 0:
                        time.sleep(remaining)

        except Exception as exc:
            if generation == self.run_generation:
                self.running = False
                self.safe_ui(self.handle_worker_error, exc)
        finally:
            if self.fast_template is not None:
                self.fast_template.save()
                print(f"[极速模板] 结束：{self.fast_template.summary()}", flush=True)

    def handle_worker_error(self, exc):
        self.start_btn.config(state="normal" if self.region else "disabled")
        self.select_btn.config(state="normal")
        self.apply_region_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set(f"运行出错：{exc}")
        messagebox.showerror("运行出错", str(exc))

    def safe_ui(self, func, *args):
        self.root.after(0, func, *args)

    def on_close(self):
        self.running = False
        self.stop_click_stream()
        self.run_generation += 1
        self._cancel_pending_click()
        self.root.destroy()


def main():
    root = tk.Tk()
    RoomCodeRecognizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
