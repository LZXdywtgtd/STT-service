"""
VAD（语音活动检测）引擎模块
Silero VAD v5 封装
"""

import gc
import torch
from dataclasses import dataclass
from typing import List, Dict, Optional, Iterator, Tuple

import numpy as np
import soundfile as sf


@dataclass
class SpeechSegment:
    """语音片段"""
    start: float   # 开始时间（秒）
    end: float     # 结束时间（秒）
    speech_prob: float = 0.0  # 语音概率


class VADEngine:
    """
    Silero VAD 语音活动检测引擎
    用于检测音频中的语音片段，跳过静音部分
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 400,
        model_name: str = "silero_v5"
    ):
        """
        初始化VAD引擎

        Args:
            threshold: 语音检测阈值 (0.0-1.0)
            min_speech_duration_ms: 最小语音时长（毫秒）
            min_silence_duration_ms: 最小静音时长（毫秒）
            speech_pad_ms: 语音片段前后padding（毫秒）
            model_name: 模型名称（保留，固定使用silero_v5）
        """
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms

        self._model = None
        self._model_initialized = False

    def _init_model(self):
        """初始化模型（延迟加载）"""
        if self._model_initialized:
            return

        try:
            import silero_vad
            self._get_speech_timestamps = silero_vad.get_speech_timestamps
            self._read_audio = silero_vad.read_audio
            self._VadModel = silero_vad.VADModel
        except ImportError:
            # 尝试从 faster-whisper 获取 VAD
            from faster_whisper.vad import get_speech_timestamps as faster_vad
            self._get_speech_timestamps = faster_vad
            self._use_faster_vad = True
        else:
            self._use_faster_vad = False

        self._model_initialized = True

    def load(self):
        """显式加载模型"""
        self._init_model()

    def get_speech_timestamps(
        self,
        audio_path: str,
        return_duration: bool = False
    ) -> List[SpeechSegment]:
        """
        获取语音片段时间戳

        Args:
            audio_path: 音频文件路径
            return_duration: 是否返回音频时长

        Returns:
            List[SpeechSegment]: 语音片段列表
        """
        self._init_model()

        if self._use_faster_vad:
            from faster_whisper import WhisperModel
            model = WhisperModel("small", device="cpu", compute_type="int8")
            timestamps = self._get_speech_timestamps(
                audio_path,
                model,
                threshold=self.threshold,
                min_speech_duration_ms=self.min_speech_duration_ms,
                min_silence_duration_ms=self.min_silence_duration_ms
            )
            segments = []
            for ts in timestamps:
                segments.append(SpeechSegment(
                    start=ts['start'] / 1000.0,
                    end=ts['end'] / 1000.0,
                    speech_prob=1.0
                ))
            return segments

        # 使用 Silero VAD
        audio_data, sr = sf.read(audio_path, dtype='float32')

        # 转换为 Silero VAD 需要的格式
        if sr != 16000:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
            sr = 16000

        # 获取语音时间戳
        timestamps = self._get_speech_timestamps(
            audio_data,
            sr=sr,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=self.speech_pad_ms
        )

        segments = []
        for ts in timestamps:
            segments.append(SpeechSegment(
                start=ts['start'] / 1000.0,
                end=ts['end'] / 1000.0,
                speech_prob=ts.get('speech_prob', 1.0)
            ))

        return segments

    def filter_audio_by_speech(
        self,
        audio_path: str,
        padding_ms: float = 0.0
    ) -> Iterator[Tuple[np.ndarray, float, float]]:
        """
        基于语音片段迭代过滤音频

        Args:
            audio_path: 音频文件路径
            padding_ms: 语音片段前后padding（毫秒）

        Yields:
            Tuple[np.ndarray, float, float]: (音频数据, 开始时间, 结束时间)
        """
        speech_segments = self.get_speech_timestamps(audio_path)

        audio_data, sr = sf.read(audio_path, dtype='float32')

        for segment in speech_segments:
            start_sample = max(0, int((segment.start - padding_ms / 1000) * sr))
            end_sample = min(len(audio_data), int((segment.end + padding_ms / 1000) * sr))

            yield audio_data[start_sample:end_sample], segment.start, segment.end

    def detect_speech_probability(
        self,
        audio_chunk: np.ndarray,
        sample_rate: int = 16000
    ) -> float:
        """
        检测音频块的语音概率

        Args:
            audio_chunk: 音频数据
            sample_rate: 采样率

        Returns:
            float: 语音概率 (0.0-1.0)
        """
        self._init_model()

        if self._use_faster_vad:
            # 使用简单能量检测作为备选
            energy = np.abs(audio_chunk).mean()
            return min(1.0, energy * 10)

        # 使用 Silero VAD 的概率预测
        try:
            import silero_vad
            model = self._VadModel()
            audio_tensor = torch.from_numpy(audio_chunk).float()
            prob = model.get_speech_prob(audio_tensor, sr=sample_rate)
            return float(prob)
        except Exception:
            # 备选：能量检测
            energy = np.abs(audio_chunk).mean()
            return min(1.0, energy * 10)

    def is_speech(
        self,
        audio_chunk: np.ndarray,
        sample_rate: int = 16000
    ) -> bool:
        """
        判断音频块是否包含语音

        Args:
            audio_chunk: 音频数据
            sample_rate: 采样率

        Returns:
            bool: 是否包含语音
        """
        prob = self.detect_speech_probability(audio_chunk, sample_rate)
        return prob >= self.threshold

    def unload(self):
        """卸载模型，释放内存"""
        self._model = None
        self._model_initialized = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
