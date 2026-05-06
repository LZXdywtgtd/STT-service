# Whisper STT - Windows本地长时语音转文字 + 情感识别服务

> **仅针对 Windows 10/11 优化**，100%本地运行，处理1小时以上长音频，集成语音情感识别。

## 功能特性

### 核心ASR
- **faster-whisper** C++实现，比openai-whisper快2-4倍
- 支持 `tiny` / `small` / `medium` / `large-v3` 模型
- GPU加速（CUDA 11.8/12.x + cuBLAS）
- 毫秒级时间戳精度

### 长音频优化
- **内存流式处理**：分块≤30秒，峰值内存≤2GB
- **断点续传**：.pkl检查点，中断后自动从断点继续
- **VAD静音检测**：Silero VAD v5，自动跳过无语音片段
- **SRT/VTT字幕**：支持带时间戳的字幕文件

### 情感识别
- **7类情感**：neutral（中性）、happy（高兴）、sad（悲伤）、angry（愤怒）、surprised（惊讶）、fear（恐惧）、disgust（厌恶）
- **并行处理**：与ASR并行，不显著增加总时间
- **置信度评分**：每个情感标签附带0-1置信度分数
- **Emoji可视化**：SRT/VTT字幕显示情感emoji

### Windows专属
- 支持格式：WAV、MP3、M4A、FLAC、OGG、WebM、AMR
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
- 下载安装FFmpeg
- 安装PyTorch (CUDA版本)
- 安装项目依赖
- 下载Whisper和情感识别模型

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
├── build_exe.bat              # PyInstaller打包脚本
├── transcribe_gui.py          # 图形界面
├── README_Windows.md          # 本文档
└── src/
    ├── transcribe.py          # 主程序入口
    ├── asr/
    │   ├── faster_whisper_engine.py   # ASR引擎
    │   └── vad_engine.py               # VAD引擎
    ├── emotion/
    │   ├── emotion_recognizer.py      # 情感识别核心
    │   └── emotion_mapper.py          # 情感映射
    ├── audio/
    │   └── audio_chunk_processor.py  # 音频分块
    ├── checkpoint/
    │   └── checkpoint_manager.py      # 断点续传
    ├── output/
    │   └── output_writer.py           # 输出格式
    └── utils/
        └── progress_tracker.py        # 进度条
```

## 配置说明

编辑 `config.yaml` 调整设置：

```yaml
model:
  name: "large-v3"        # 模型: tiny/small/medium/large-v3
  device: "cuda"          # 设备: cuda/cpu
  compute_type: "float16" # 计算精度: float16/int8float16/int8

emotion:
  enabled: true
  model: "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
  confidence_threshold: 0.6
  show_emoji_in_srt: true

vad:
  enabled: true
  threshold: 0.5
  min_silence_duration_ms: 500

windows:
  chunk_duration: 30      # 每块时长（秒）
  notification_on_complete: true

checkpoint:
  enabled: true
  save_interval: 60       # 检查点保存间隔（秒）
```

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
    },
    {
      "start": 3.5,
      "end": 6.2,
      "text": "这个项目必须按时完成！",
      "emotion": "angry",
      "emotion_score": 0.88,
      "emotion_emoji": "😠"
    }
  ],
  "emotion_summary": {
    "happy": 20,
    "neutral": 45,
    "angry": 15,
    "sad": 10,
    "surprised": 10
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

## 常见问题

### Q: 提示 "CUDA not available"
**A:** 确认安装了PyTorch的CUDA版本，并确保NVIDIA驱动已更新。

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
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
