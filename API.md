# API 参考文档

> 本文档详细介绍 Whisper STT 服务的编程接口，供二次开发和集成使用。

## 目录

- [概述](#概述)
- [WhisperSTTService](#whispersttservice)
- [ProcessingResult](#processingresult)
- [TranscriptionEngine](#transcriptionengine)
- [VADEngine](#vadengine)
- [EmotionRecognizer](#emotionrecognizer)
- [EmotionResult](#emotionresult)
- [OutputWriter](#outputwriter)
- [TranscribedSegment](#transcribedsegment)
- [情感标签映射](#情感标签映射)
- [错误处理](#错误处理)

---

## 概述

Whisper STT 提供两种使用方式：

1. **命令行接口**：`python src/transcribe.py <audio_file>`
2. **Python API**：直接在代码中调用 `WhisperSTTService` 类

```python
from src.transcribe import WhisperSTTService

service = WhisperSTTService("config.yaml")
result = service.transcribe("audio.wav", output_formats=["srt", "json"])
service.unload()
```

---

## WhisperSTTService

主服务类，整合 ASR、情感识别、VAD、断点续传等功能。

### 构造函数

```python
def __init__(self, config_path: str = "config.yaml")
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `config_path` | `str` | `"config.yaml"` | 配置文件路径 |

### 方法

#### `transcribe()`

转录音频文件。

```python
def transcribe(
    self,
    audio_path: str,
    output_formats: Optional[List[str]] = None,
    language: Optional[str] = None,
    force_reload: bool = False
) -> ProcessingResult
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `audio_path` | `str` | - | 音频文件路径 |
| `output_formats` | `Optional[List[str]]` | `None` | 输出格式列表，可选: `srt`, `vtt`, `json`, `csv` |
| `language` | `Optional[str]` | `None` | 语言代码，覆盖配置。`auto` 为自动检测 |
| `force_reload` | `bool` | `False` | 强制重新加载模型 |

**返回值**: `ProcessingResult` 对象

**示例**:
```python
result = service.transcribe(
    audio_path="meeting.wav",
    output_formats=["srt", "json"],
    language="zh"
)
print(f"处理时间: {result.processing_time:.1f}秒")
for fmt, path in result.output_files.items():
    print(f"{fmt}: {path}")
```

#### `unload()`

卸载所有模型，释放资源。

```python
def unload(self) -> None
```

应在程序结束或不再需要服务时调用。

---

## ProcessingResult

转录结果数据类。

```python
@dataclass
class ProcessingResult:
    audio_path: str           # 音频文件路径
    total_duration: float     # 音频总时长（秒）
    segments: List[TranscribedSegment]  # 转录段落列表
    emotion_summary: Dict[str, int]    # 情感统计 {emotion: count}
    processing_time: float    # 处理总时长（秒）
    output_files: Dict[str, str]  # 输出文件路径 {format: path}
```

---

## TranscriptionEngine

ASR 引擎封装，基于 faster-whisper。

### 构造函数

```python
def __init__(
    self,
    model_name: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
    download_root: Optional[str] = None,
    cpu_threads: int = 8
)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_name` | `str` | `"large-v3"` | 模型名称: `tiny`, `small`, `medium`, `large-v3` |
| `device` | `str` | `"cuda"` | 设备: `cuda`, `cpu` |
| `compute_type` | `str` | `"float16"` | 计算精度: `float16`, `int8float16`, `int8` |
| `download_root` | `Optional[str]` | `None` | 模型下载目录 |
| `cpu_threads` | `int` | `8` | CPU 推理线程数 |

### 方法

#### `load()`

显式加载模型。通常不需要手动调用，`transcribe()` 会自动加载。

```python
def load(self) -> None
```

#### `transcribe()`

转录音频。

```python
def transcribe(
    self,
    audio_path: str,
    language: Optional[str] = None,
    beam_size: int = 5,
    best_of: int = 5,
    patience: float = 1.0,
    vad_filter: bool = True,
    vad_parameters: Optional[dict] = None,
    word_timestamps: bool = True,
    initial_prompt: Optional[str] = "",
    chunk_size: int = 30
) -> Tuple[List[SegmentResult], Dict]
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `audio_path` | `str` | - | 音频文件路径 |
| `language` | `Optional[str]` | `None` | 语言代码 |
| `beam_size` | `int` | `5` | Beam search 参数 |
| `best_of` | `int` | `5` | 采样数量 |
| `patience` | `float` | `1.0` | 耐心值 |
| `vad_filter` | `bool` | `True` | 启用 VAD 过滤 |
| `vad_parameters` | `Optional[dict]` | `None` | VAD 参数 |
| `word_timestamps` | `bool` | `True` | 输出词级时间戳 |
| `initial_prompt` | `Optional[str]` | `""` | 初始提示 |
| `chunk_size` | `int` | `30` | 分块大小（秒） |

**返回值**: `(List[SegmentResult], Dict)` - 段落列表和信息字典

#### `get_audio_duration()`

获取音频时长。

```python
def get_audio_duration(self, audio_path: str) -> float
```

#### `detect_language()`

检测音频语言。

```python
def detect_language(self, audio_path: str) -> Tuple[str, float]
```

**返回值**: `(语言代码, 置信度)`

#### `unload()`

卸载模型，释放显存。

```python
def unload(self) -> None
```

---

## VADEngine

语音活动检测（Voice Activity Detection）引擎，基于 Silero VAD。

### 构造函数

```python
def __init__(
    self,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 500,
    speech_pad_ms: int = 400,
    model_name: str = "silero_v5"
)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `threshold` | `float` | `0.5` | 语音检测阈值 (0.0-1.0) |
| `min_speech_duration_ms` | `int` | `250` | 最小语音时长（毫秒） |
| `min_silence_duration_ms` | `int` | `500` | 最小静音时长（毫秒） |
| `speech_pad_ms` | `int` | `400` | 语音填充时长（毫秒） |
| `model_name` | `str` | `"silero_v5"` | VAD 模型名称 |

### 方法

#### `get_speech_timestamps()`

获取语音片段时间戳。

```python
def get_speech_timestamps(
    self,
    audio_path: str,
    return_duration: bool = False
) -> List[SpeechSegment]
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `audio_path` | `str` | - | 音频文件路径 |
| `return_duration` | `bool` | `False` | 是否返回时长信息 |

**返回值**: `List[SpeechSegment]` - 语音片段列表

#### `filter_audio_by_speech()`

基于语音片段迭代过滤音频。

```python
def filter_audio_by_speech(
    self,
    audio_path: str,
    padding_ms: int = 0
) -> Iterator[Tuple[np.ndarray, float, float]]
```

**返回值**: `Iterator[(音频数据, 开始时间, 结束时间)]`

#### `is_speech()`

判断音频块是否包含语音。

```python
def is_speech(self, audio_chunk: np.ndarray, sample_rate: int) -> bool
```

---

## EmotionRecognizer

情感识别器，基于 `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`，纯 transformers 实现。

模型缓存目录：`models/emotion/`（项目本地目录）

### 构造函数

```python
def __init__(self, config: dict)
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `config` | `dict` | 情感识别配置节 |

### 配置项

config 中支持的键：

| 键 | 类型 | 默认值 | 说明 |
|---|------|--------|------|
| `model` | `str` | `"ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"` | HuggingFace 模型名称 |
| `device` | `str` | `"cuda"` | 设备：`cuda` 或 `cpu` |
| `batch_size` | `int` | `8` | 批处理大小 |
| `confidence_threshold` | `float` | `0.6` | 置信度阈值 |

### 方法

#### `predict()`

预测单个音频块的情感。

```python
def predict(
    self,
    audio_chunk: np.ndarray,
    sample_rate: int
) -> EmotionResult
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `audio_chunk` | `np.ndarray` | 音频数据（16kHz单声道） |
| `sample_rate` | `int` | 采样率（通常16000） |

**返回值**: `EmotionResult` 对象

#### `predict_batch()`

批量预测情感。

```python
def predict_batch(
    self,
    audio_chunks: List[np.ndarray],
    sample_rate: int
) -> List[EmotionResult]
```

#### `get_confident_emotion()`

获取高置信度的情感预测。

```python
def get_confident_emotion(
    self,
    audio_chunk: np.ndarray,
    sample_rate: int
) -> Tuple[str, float]
```

**返回值**: `(情感标签, 置信度)` - 仅返回置信度高于阈值的结果

#### `unload()`

卸载模型，释放显存。

```python
def unload(self) -> None
```

---

## EmotionResult

情感识别结果数据类。

```python
@dataclass
class EmotionResult:
    emotion: str              # 情感标签
    confidence: float         # 置信度 (0-1)
    all_scores: Dict[str, float]  # 所有情感的得分
```

---

## OutputWriter

输出格式写入器。

### 构造函数

```python
def __init__(
    self,
    output_dir: str = "",
    include_emotion: bool = True,
    include_speaker_labels: bool = True,
    include_word_timestamps: bool = True,
    show_emoji_in_srt: bool = True
)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `output_dir` | `str` | `""` | 输出目录（空则使用音频同目录） |
| `include_emotion` | `bool` | `True` | 包含情感信息 |
| `include_speaker_labels` | `bool` | `True` | 包含说话人标签 |
| `include_word_timestamps` | `bool` | `True` | 包含词级时间戳 |
| `show_emoji_in_srt` | `bool` | `True` | SRT中显示emoji |

### 方法

#### `write_all()`

按指定格式输出所有文件。

```python
def write_all(
    self,
    audio_path: str,
    segments: List[TranscribedSegment],
    total_duration: float,
    formats: List[str],
    emotion_summary: Optional[Dict[str, int]] = None
) -> Dict[str, str]
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `audio_path` | `str` | 音频文件路径 |
| `segments` | `List[TranscribedSegment]` | 转录段落列表 |
| `total_duration` | `float` | 音频总时长 |
| `formats` | `List[str]` | 输出格式列表 |
| `emotion_summary` | `Optional[Dict[str, int]]` | 情感统计 |

**返回值**: `Dict[str, str]` - `{格式: 文件路径}`

#### `write_srt()`

写入 SRT 字幕格式。

```python
def write_srt(
    self,
    audio_path: str,
    segments: List[TranscribedSegment]
) -> str
```

**返回值**: 输出文件路径

#### `write_json()`

写入 JSON 格式。

```python
def write_json(
    self,
    audio_path: str,
    segments: List[TranscribedSegment],
    total_duration: float,
    emotion_summary: Optional[Dict[str, int]] = None
) -> str
```

**返回值**: 输出文件路径

---

## TranscribedSegment

转录段落数据类。

```python
@dataclass
class TranscribedSegment:
    start: float            # 开始时间（秒）
    end: float              # 结束时间（秒）
    text: str               # 文本内容
    emotion: str = "neutral"           # 情感标签
    emotion_score: float = 0.0         # 情感置信度
    speaker: Optional[str] = None      # 说话人标签
```

---

## 情感标签映射

8类情感标签（基于 ehcalabres 模型）：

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

### 工具函数

`src/emotion/emotion_mapper.py` 提供以下工具函数：

```python
from src.emotion.emotion_mapper import (
    EMOJI_MAP,           # 情感 -> Emoji 映射字典
    EMOTION_LABELS_CN,   # 情感 -> 中文 映射字典
    EHCALABRES_LABELS,   # ehcalabres 模型标签映射
    IEMOCAP_LABELS,      # IEMOCAP 模型标签映射（备用）
    set_emotion_labels(model_name),  # 根据模型设置标签映射
    get_emoji(emotion),        # 获取 Emoji
    get_emotion_cn(emotion),  # 获取中文名称
    get_emotion_idx(label),   # 获取情感索引
    format_emotion_with_emoji(emotion, confidence)  # 格式化情感标签
)
```

---

## 错误处理

### 异常类型

| 异常 | 说明 |
|------|------|
| `FileNotFoundError` | 音频文件不存在 |
| `RuntimeError` | 模型加载或推理失败 |
| `ValueError` | 参数值不合法 |

### 示例

```python
from src.transcribe import WhisperSTTService

service = WhisperSTTService("config.yaml")

try:
    result = service.transcribe("audio.wav", output_formats=["srt"])
except FileNotFoundError as e:
    print(f"文件不存在: {e}")
except RuntimeError as e:
    print(f"处理失败: {e}")
finally:
    service.unload()
```

### 建议

1. **始终在 finally 中调用 `unload()`**：确保模型资源被释放
2. **检查音频文件存在性**：使用 `os.path.exists()` 验证
3. **处理长音频**：使用断点续传功能避免中断后重新开始
4. **显存不足时**：降低 `compute_type` 或使用更小的模型

---

## 配置参考

完整配置项说明：

| 配置节 | 配置项 | 类型 | 默认值 | 说明 |
|--------|--------|------|--------|------|
| **model** | `name` | `str` | `"large-v3"` | 模型名称 |
| | `device` | `str` | `"cuda"` | 设备 |
| | `compute_type` | `str` | `"float16"` | 计算精度 |
| **emotion** | `enabled` | `bool` | `true` | 启用情感识别 |
| | `model` | `str` | `"ehcalabres/..."` | 情感模型 |
| | `device` | `str` | `"cuda"` | 设备 |
| | `batch_size` | `int` | `8` | 批处理大小 |
| | `confidence_threshold` | `float` | `0.6` | 置信度阈值 |
| **vad** | `enabled` | `bool` | `true` | 启用VAD |
| | `threshold` | `float` | `0.5` | 语音检测阈值 |
| | `min_speech_duration_ms` | `int` | `250` | 最小语音时长 |
| | `min_silence_duration_ms` | `int` | `500` | 最小静音时长 |
| **recognition** | `language` | `str` | `"auto"` | 语言 |
| | `beam_size` | `int` | `5` | Beam size |
| | `best_of` | `int` | `5` | 采样数量 |
| | `word_timestamps` | `bool` | `true` | 词级时间戳 |
| **output** | `formats` | `list` | `["srt","vtt","json"]` | 输出格式 |
| | `include_emotion` | `bool` | `true` | 包含情感 |
| **checkpoint** | `enabled` | `bool` | `true` | 启用断点 |
| | `save_interval` | `int` | `60` | 保存间隔(秒) |
