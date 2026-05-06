"""
音频分块处理模块
支持流式读取长音频文件，分块处理
"""

from typing import Iterator, Tuple, Optional, NamedTuple
import soundfile as sf
import numpy as np
import os


class AudioChunk(NamedTuple):
    """音频块数据结构"""
    data: np.ndarray           # 音频数据
    chunk_index: int          # 块索引
    start_sec: float           # 开始时间（秒）
    end_sec: float            # 结束时间（秒）
    sample_rate: int          # 采样率


class AudioChunkIterator:
    """
    流式音频分块迭代器
    逐块读取音频文件，避免一次性加载整个文件到内存
    """

    def __init__(
        self,
        audio_path: str,
        chunk_duration_sec: float = 30.0,
        overlap_sec: float = 0.0,
        target_sr: int = 16000
    ):
        """
        初始化音频分块迭代器

        Args:
            audio_path: 音频文件路径
            chunk_duration_sec: 每块时长（秒）
            overlap_sec: 块之间重叠时长（秒）
            target_sr: 目标采样率
        """
        self.audio_path = audio_path
        self.chunk_duration_sec = chunk_duration_sec
        self.overlap_sec = overlap_sec
        self.target_sr = target_sr

        # 使用 pydub 读取音频（支持更多格式包括 AAC）
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)

        # 转换为 numpy 数组
        samples = np.array(audio.get_array_of_samples(), dtype='float32')

        # 立体声转单声道（取平均值）
        if audio.channels > 1:
            samples = samples.reshape(-1, audio.channels).mean(axis=1)

        # 归一化到 [-1, 1]
        self.audio_data = samples / 32768.0
        self.sample_rate = audio.frame_rate
        self.total_duration = len(self.audio_data) / self.sample_rate
        self.total_samples = len(self.audio_data)

        self.chunk_samples = int(chunk_duration_sec * self.sample_rate)
        self.overlap_samples = int(overlap_sec * self.sample_rate)
        self.hop_samples = self.chunk_samples - self.overlap_samples

        if self.hop_samples <= 0:
            raise ValueError("chunk_duration_sec must be greater than overlap_sec")

    def __len__(self) -> int:
        """返回总块数"""
        return int(np.ceil((self.total_samples - self.chunk_samples) / self.hop_samples)) + 1

    def __iter__(self) -> Iterator[AudioChunk]:
        """迭代器实现"""
        chunk_index = 0
        position = 0

        while position + self.chunk_samples <= self.total_samples:
            start_sample = position
            end_sample = position + self.chunk_samples

            chunk_data = self.audio_data[start_sample:end_sample]

            # 重采样（如需要）
            if self.sample_rate != self.target_sr:
                import librosa
                chunk_data = librosa.resample(
                    chunk_data,
                    orig_sr=self.sample_rate,
                    target_sr=self.target_sr
                )

            yield AudioChunk(
                data=chunk_data,
                chunk_index=chunk_index,
                start_sec=start_sample / self.sample_rate,
                end_sec=end_sample / self.sample_rate,
                sample_rate=self.target_sr
            )

            position += self.hop_samples
            chunk_index += 1

    def get_segment_audio(
        self,
        audio_data: np.ndarray,
        start_sec: float,
        end_sec: float
    ) -> np.ndarray:
        """
        从音频数据中提取指定时间段的音频

        Args:
            audio_data: 完整音频数据
            start_sec: 开始时间（秒）
            end_sec: 结束时间（秒）

        Returns:
            np.ndarray: 提取的音频片段
        """
        start_sample = int(start_sec * self.sample_rate)
        end_sample = int(end_sec * self.sample_rate)
        return audio_data[start_sample:end_sample]


class AudioStreamReader:
    """
    音频流读取器
    支持从文件或数组读取音频流
    """

    @staticmethod
    def read_audio(
        audio_path: str,
        target_sr: int = 16000,
        offset: float = 0.0,
        duration: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        """
        读取音频文件

        Args:
            audio_path: 音频文件路径
            target_sr: 目标采样率
            offset: 读取起始位置（秒）
            duration: 读取时长（秒），None表示读取全部

        Returns:
            Tuple[np.ndarray, int]: (音频数据, 实际采样率)
        """
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)

        # 转换为 numpy 数组
        samples = np.array(audio.get_array_of_samples(), dtype='float32')

        # 立体声转单声道（取平均值）
        if audio.channels > 1:
            samples = samples.reshape(-1, audio.channels).mean(axis=1)

        # 归一化到 [-1, 1]
        samples = samples / 32768.0

        sr = audio.frame_rate

        # 裁剪（如需要）
        if offset > 0 or duration:
            end = len(samples) if not duration else int(duration * sr)
            start = int(offset * sr)
            samples = samples[start:end]

        # 重采样（如需要）
        if sr != target_sr:
            import librosa
            samples = librosa.resample(samples, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        return samples, sr

    @staticmethod
    def get_audio_duration(audio_path: str) -> float:
        """获取音频时长（秒）"""
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0  # pydub 用毫秒

    @staticmethod
    def normalize_audio(audio_data: np.ndarray) -> np.ndarray:
        """
        归一化音频数据到 [-1, 1] 范围

        Args:
            audio_data: 音频数据

        Returns:
            np.ndarray: 归一化后的音频
        """
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            return audio_data / max_val
        return audio_data

    @staticmethod
    def resample_audio(
        audio_data: np.ndarray,
        orig_sr: int,
        target_sr: int
    ) -> np.ndarray:
        """
        重采样音频

        Args:
            audio_data: 音频数据
            orig_sr: 原始采样率
            target_sr: 目标采样率

        Returns:
            np.ndarray: 重采样后的音频
        """
        if orig_sr == target_sr:
            return audio_data
        import librosa
        return librosa.resample(audio_data, orig_sr=orig_sr, target_sr=target_sr)


def get_supported_audio_formats() -> list:
    """获取支持的音频格式列表"""
    return ['.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.webm', '.amr']


def is_audio_file(file_path: str) -> bool:
    """检查文件是否为支持的音频格式"""
    ext = os.path.splitext(file_path)[1].lower()
    return ext in get_supported_audio_formats()
