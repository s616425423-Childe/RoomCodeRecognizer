# 房间代码识别器

Windows 本地 Python 工具：

1. 点击“框选识别区域”
2. 鼠标拖拽选择直播画面中的房间代码
3. 点击“开始运行”
4. 程序持续识别字母/数字
5. 同一识别结果连续稳定出现两次后，自动复制到剪贴板

## 推荐环境

Python 3.11

## 安装

```powershell
pip install -r requirements.txt
```

## 运行

```powershell
python main.py
```

## 当前限制

- 第一版主要针对主显示器。
- 假设房间代码位于所选区域内，且基本是一行文本。
- 只保留英文字母 A-Z/a-z 和数字 0-9。
