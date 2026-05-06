# Whisper STT

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](https://www.python.org/downloads/)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-orange.svg)](https://www.microsoft.com/windows)

> **仅针对 Windows 10/11 优化**，100%本地运行，处理1小时以上长音频，集成语音情感识别。

## 功能特性

### 核心ASR
- **faster-whisper** C++实现，比openai-whisper快2-4倍
- 支持 `tiny` / `small` / `medium` / `large-v3` 模型
- GPU加速（自动检测 CUDA 版本并匹配对应的 PyTorch）
- 毫秒级时间戳精度

### 长音频优化
- **内存流式处理**：分块≤30秒，峰值内存≤2GB
- **断点续传**：.pkl检查点，中断后自动从断点继续
- **VAD静音检测**：Silero VAD v5，自动跳过无语音片段
- **SRT/VTT字幕**：支持带时间戳的字幕文件

### 情感识别
- **8类情感**：angry、calm、disgust、fearful、happy、neutral、sad、surprised
- **纯 transformers 实现**：无需 speechbrain 依赖，兼容性好
- **HuggingFace 镜像加速**：自动使用 hf-mirror.com 国内镜像
- **并行处理**：与ASR并行，不显著增加总时间
- **置信度评分**：每个情感标签附带0-1置信度分数
- **Emoji可视化**：SRT/VTT字幕显示情感emoji

### Windows专属
- 支持格式：WAV、MP3、M4A、AAC、FLAC、OGG、WebM、AMR
- 自动集成ffmpeg
- Rich进度条显示（处理速度、预估剩余时间、GPU显存占用）
- Windows通知提醒

## 系统要求

| 项目 | 最低要求 | 推荐配置 |
|------|----------|----------|
| 操作系统 | Windows 10/11 | Windows 11 |
| Python | 3.11+ | 3.11+ |
| 显存 | 4GB | 8GB+ (RTX 3060及以上) |
| 内存 | 8GB | 16GB+ |
| 磁盘 | 10GB可用空间 | 20GB+ (模型缓存) |

## 快速开始

### 1. 一键安装

```powershell
# 以管理员身份运行 PowerShell
cd D:\Desktop\team_project\STT-service
.\install.ps1
```

安装脚本会自动：
- 检测Python 3.11+版本
- 自动检测 CUDA 版本并匹配合适的 PyTorch
- 复用已安装的 FFmpeg（如果存在）
- 安装项目依赖
- 下载 Whisper 和情感识别模型到本地目录

**模型文件存储位置**：
- Whisper 模型：自动缓存到 HuggingFace 默认目录
- 情感识别模型：`models/emotion/` 目录（项目内）

**手动指定 CUDA 版本**（如需要）:
```powershell
.\install.ps1 -ForceCUDAVersion "cu121"
```

### 2. 命令行使用

```bash
# 基本用法
python src/transcribe.py audio.wav

# 指定输出格式
python src/transcribe.py audio.wav -o srt -o vtt -o json

# 指定语言
python src/transcribe.py audio.wav -l zh

# 禁用情感识别
python src/transcribe.py audio.wav --no-emotion
```

### 3. GUI图形界面

```bash
python transcribe_gui.py
```

## 项目结构

```
STT-service/
├── config.yaml                 # 配置文件
├── requirements-windows.txt     # 依赖清单
├── install.ps1                 # PowerShell一键安装脚本
├── download_model.py           # 情感模型下载脚本
├── build_exe.bat              # PyInstaller打包脚本
├── transcribe_gui.py          # 图形界面
├── README.md                  # 项目文档
├── API.md                     # API参考文档
├── models/                    # 本地模型缓存（情感识别）
│   └── emotion/              # 情感识别模型
└── src/
    ├── __init__.py
    ├── transcribe.py          # 主程序入口
    ├── asr/
    │   ├── __init__.py
    │   ├── faster_whisper_engine.py   # ASR引擎
    │   └── vad_engine.py               # VAD引擎
    ├── emotion/
    │   ├── __init__.py
    │   ├── emotion_recognizer.py      # 情感识别核心
    │   └── emotion_mapper.py          # 情感映射工具
    ├── audio/
    │   ├── __init__.py
    │   └── audio_chunk_processor.py  # 音频处理
    ├── checkpoint/
    │   ├── __init__.py
    │   └── checkpoint_manager.py      # 断点续传
    ├── output/
    │   ├── __init__.py
    │   └── output_writer.py           # 输出格式写入
    └── utils/
        ├── __init__.py
        └── progress_tracker.py        # 进度跟踪
```

## 配置说明

编辑 `config.yaml` 调整设置：

| 配置节 | 配置项 | 默认值 | 说明 |
|--------|--------|--------|------|
| **model** | `name` | `"large-v3"` | 模型: tiny/small/medium/large-v3 |
| | `device` | `"cuda"` | 设备: cuda/cpu |
| | `compute_type` | `"float16"` | 精度: float16/int8float16/int8 |
| **emotion** | `enabled` | `true` | 启用情感识别 |
| | `confidence_threshold` | `0.6` | 置信度阈值 (0-1) |
| | `show_emoji_in_srt` | `true` | SRT中显示emoji |
| **vad** | `enabled` | `true` | 启用VAD |
| | `threshold` | `0.5` | 语音检测阈值 (0-1) |
| | `min_silence_duration_ms` | `500` | 最小静音时长(毫秒) |
| **windows** | `chunk_duration` | `30` | 每块时长（秒） |
| | `notification_on_complete` | `true` | 完成时通知 |
| **checkpoint** | `enabled` | `true` | 启用断点续传 |
| | `save_interval` | `60` | 检查点保存间隔（秒） |

完整配置项说明请参考 [API.md](API.md)。

## 输出格式

### JSON输出

```json
{
  "audio_path": "D:/录音/会议.wav",
  "duration_seconds": 3600.0,
  "segments": [
    {
      "start": 0.0,
      "end": 3.5,
      "text": "今天的会议非常重要",
      "emotion": "happy",
      "emotion_score": 0.92,
      "emotion_emoji": "😊"
    }
  ],
  "emotion_summary": {
    "happy": 20,
    "neutral": 45,
    "angry": 15
  }
}
```

### SRT字幕输出

```
1
00:00:00,000 --> 00:00:03,500
[😊] 今天的会议非常重要

2
00:00:03,500 --> 00:00:06,200
[😠] 这个项目必须按时完成！
```

## 性能参考

| 模型 | 显存 | 内存 | 1小时音频处理时间 |
|------|------|------|------------------|
| large-v3 (GPU) | ~5GB | ~5.5GB | 10-15分钟 |
| large-v3 (CPU) | - | ~8GB | 30-40分钟 |
| medium (GPU) | ~3GB | ~3GB | 8-12分钟 |

## 情感标签

| 标签 | 中文 | Emoji |
|------|------|-------|
| `neutral` | 中性 | 😐 |
| `happy` | 高兴 | 😊 |
| `sad` | 悲伤 | 😢 |
| `angry` | 愤怒 | 😠 |
| `surprised` | 惊讶 | 😲 |
| `fearful` | 恐惧 | 😨 |
| `disgust` | 厌恶 | 🤢 |
| `calm` | 平静 | 😌 |

> 注意：情感识别模型使用纯 transformers 实现，下载到项目 `models/emotion/` 目录。

## 常见问题

### Q: 模型文件在哪里？
**A:** 情感识别模型保存在项目 `models/emotion/` 目录。Whisper 模型自动缓存在 HuggingFace 默认目录。

### Q: 如何清理旧模型缓存？
**A:** 删除 HuggingFace 默认缓存目录（可选，节省空间）：
```powershell
Remove-Item -Recurse "$env:USERPROFILE\.cache\huggingface\hub"
```
情感识别模型在项目目录，不会被删除。

### Q: 提示 "CUDA not available"
**A:** 确认安装了PyTorch的CUDA版本，并确保NVIDIA驱动已更新。

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### Q: 提示 "Library cublas64_12.dll is not found"
**A:** 此问题已自动解决。ctranslate2 预编译版本依赖 CUDA 12 库，但 PyTorch 2.11+ 使用 CUDA 13。

模块加载时自动将 PyTorch 的 `cublas64_13.dll` 和 `cublasLt64_13.dll` 复制到 ctranslate2 目录，无需手动处理。

如需手动处理：
```powershell
# 复制 PyTorch 的 CUDA 库到 ctranslate2 目录
$torchLib = "D:\Python\python313\Lib\site-packages\torch\lib"
$ct2Dir = "D:\Python\python313\Lib\site-packages\ctranslate2"
Copy-Item "$torchLib\cublas64_13.dll" "$ct2Dir\"
Copy-Item "$torchLib\cublasLt64_13.dll" "$ct2Dir\"
```

### Q: 提示 "ffmpeg not found"
**A:** `install.ps1` 会自动下载ffmpeg。手动安装：https://ffmpeg.org/download.html

### Q: 显存不足 (OutOfMemory)
**A:**
1. 使用更小的模型（如 `medium` 代替 `large-v3`）
2. 修改 `config.yaml`：`compute_type: "int8float16"`
3. 减小 `windows.chunk_duration`

### Q: 断点续传不生效
**A:** 检查 `checkpoint.enabled` 是否为 `true`。检查点文件保存在 `%TEMP%\whisper_stt\checkpoints`。

### Q: 情感识别结果全为 neutral
**A:**
1. 降低 `emotion.confidence_threshold`（如设为0.3）
2. 检查音频质量，确保人声清晰
3. 情感识别模型对录音质量敏感，嘈杂音频可能影响准确率

## 卸载

```powershell
# 删除模型缓存
Remove-Item -Recurse "$env:TEMP\whisper_stt"
Remove-Item -Recurse "$HOME\.cache\huggingface"
Remove-Item -Recurse "$HOME\.cache\speechbrain"

# 删除虚拟环境（如果使用了虚拟环境）
Remove-Item -Recurse "D:\Desktop\team_project\STT-service\venv"
```

## 开源协议

MIT License

## 更新日志

### v1.0.0 (2026-05-03)
- 初始版本
- 支持 faster-whisper 大模型
- 集成 speechbrain 情感识别
- Silero VAD 静音检测
- 断点续传
- Rich进度条
- SRT/VTT/JSON/CSV输出
