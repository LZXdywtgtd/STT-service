"""
ASR引擎模块
faster-whisper 封装，支持VAD、流式处理、断点续传
"""

import gc
import os
import torch
from dataclasses import dataclass
from typing import Iterator, List, Dict, Any, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel


def _setup_cuda_libraries():
    """设置CUDA库路径以解决ctranslate2与PyTorch的CUDA版本兼容问题

    问题：ctranslate2 预编译版本依赖 cublas64_12.dll，但 PyTorch 2.11+ 使用 CUDA 13。
    解决：将 PyTorch 的 cublas64_13.dll 复制到 ctranslate2 目录，并创建 cublas64_12.dll 别名。
    """
    if not torch.cuda.is_available():
        return

    import ctranslate2

    ct2_dir = os.path.dirname(ctranslate2.__file__)
    torch_lib = os.path.join(torch.__path__[0], "lib")

    # 复制 cublas 库到 ctranslate2 目录
    for dll_name in ("cublas64_13.dll", "cublasLt64_13.dll"):
        src = os.path.join(torch_lib, dll_name)
        dst = os.path.join(ct2_dir, dll_name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

        # 创建 cublas64_12.dll 别名（ctranslate2 预编译版本依赖此名称）
        dst_12 = os.path.join(ct2_dir, dll_name.replace("_13", "_12"))
        if not os.path.exists(dst_12) and os.path.exists(dst):
            shutil.copy2(dst, dst_12)


_setup_cuda_libraries()


@dataclass
class SegmentResult:
    """转录片段结果"""
    start: float       # 开始时间（秒）
    end: float         # 结束时间（秒）
    text: str          # 转录文本
    words: List[Dict[str, Any]]  # 词级时间戳


class TranscriptionEngine:
    """
    Faster-Whisper 转录引擎封装
    支持 GPU 加速、VAD 过滤、流式处理
    """

    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        download_root: Optional[str] = None,
        cpu_threads: int = 8
    ):
        """
        初始化转录引擎

        Args:
            model_name: 模型名称 (tiny/small/medium/large-v3)
            device: 设备 ('cuda'/'cpu')
            compute_type: 计算精度 ('float16'/'int8float16'/'int8')
            download_root: 模型缓存目录
            cpu_threads: CPU模式下的线程数
        """
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.download_root = download_root
        self.cpu_threads = cpu_threads

        self._model = None
        self._model_initialized = False

    def _init_model(self):
        """初始化模型（延迟加载）"""
        if self._model_initialized:
            return

        if self.device == "cuda" and not torch.cuda.is_available():
            print("CUDA不可用，自动切换到CPU模式")
            self.device = "cpu"
            self.compute_type = "int8"

        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            download_root=self.download_root,
            cpu_threads=self.cpu_threads
        )
        self._model_initialized = True

    def load(self):
        """显式加载模型"""
        self._init_model()

    def transcribe(
        self,
        audio_path: str,
        language: str = "auto",
        beam_size: int = 5,
        best_of: int = 5,
        patience: float = 1.0,
        vad_filter: bool = True,
        vad_parameters: Optional[Dict[str, Any]] = None,
        word_timestamps: bool = True,
        initial_prompt: str = "",
        chunk_size: int = 30
    ) -> Tuple[List[SegmentResult], Dict[str, Any]]:
        """
        转录音频

        Args:
            audio_path: 音频文件路径
            language: 语言 ('auto' 自动检测)
            beam_size: Beam search参数
            best_of: 采样数量
            patience: 耐心值
            vad_filter: 是否启用VAD过滤
            vad_parameters: VAD参数
            word_timestamps: 是否输出词级时间戳
            initial_prompt: 初始提示
            chunk_size: 分块大小（秒），用于长音频流式处理

        Returns:
            Tuple[List[SegmentResult], Dict]: (片段列表, 信息字典)
        """
        self._init_model()

        if vad_parameters is None:
            vad_parameters = dict(
                threshold=0.5,
                min_speech_duration_ms=250,
                min_silence_duration_ms=500
            )

        segments, info = self._model.transcribe(
            audio=audio_path,
            language=language if language != "auto" else None,
            beam_size=beam_size,
            best_of=best_of,
            patience=patience,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt if initial_prompt else None
        )

        # 转换结果
        results = []
        for segment in segments:
            words = []
            if segment.words:
                for word in segment.words:
                    words.append({
                        'word': word.word,
                        'start': word.start,
                        'end': word.end,
                        'probability': word.probability if hasattr(word, 'probability') else 1.0
                    })

            results.append(SegmentResult(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                words=words
            ))

        info_dict = {
            'language': info.language,
            'language_probability': info.language_probability,
            'duration': info.duration,
            'all_language_probs': dict(info.all_language_probs) if info.all_language_probs else {}
        }

        return results, info_dict

    def transcribe_with_checkpoint(
        self,
        audio_path: str,
        start_time: float,
        end_time: Optional[float],
        checkpoint_manager: Any,
        **kwargs
    ) -> Iterator[SegmentResult]:
        """
        带断点续传的转录

        Args:
            audio_path: 音频文件路径
            start_time: 开始时间（秒）
            end_time: 结束时间（秒），None表示处理到结尾
            checkpoint_manager: 检查点管理器
            **kwargs: transcribe的其他参数

        Yields:
            SegmentResult: 转录片段
        """
        self._init_model()

        from pydub import AudioSegment

        audio = AudioSegment.from_file(audio_path)
        total_duration = len(audio) / 1000.0

        # 分块处理
        chunk_duration_ms = kwargs.get('chunk_size', 30) * 1000
        current_time = start_time

        while current_time < (end_time or total_duration):
            chunk_start = current_time
            chunk_end = min(current_time + chunk_duration_ms, end_time or total_duration)

            # 提取音频块
            chunk = audio[chunk_start:chunk_end]
            chunk_path = f"{audio_path}.chunk_{int(current_time * 1000)}.wav"
            chunk.export(chunk_path, format="wav")

            try:
                for segment in self._model.transcribe(
                    chunk_path,
                    language=kwargs.get('language', 'auto'),
                    beam_size=kwargs.get('beam_size', 5),
                    vad_filter=kwargs.get('vad_filter', True),
                    vad_parameters=kwargs.get('vad_parameters'),
                    word_timestamps=kwargs.get('word_timestamps', True)
                ):
                    # 校正时间戳
                    segment.start += chunk_start / 1000.0
                    segment.end += chunk_start / 1000.0

                    yield SegmentResult(
                        start=segment.start,
                        end=segment.end,
                        text=segment.text.strip(),
                        words=[]
                    )
            finally:
                # 清理临时文件
                if os.path.exists(chunk_path):
                    os.remove(chunk_path)

            current_time = chunk_end

            # 内存清理
            gc.collect()

    def get_audio_duration(self, audio_path: str) -> float:
        """获取音频时长"""
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0

    def detect_language(self, audio_path: str) -> Tuple[str, float]:
        """
        检测音频语言

        Args:
            audio_path: 音频文件路径

        Returns:
            Tuple[str, float]: (语言代码, 置信度)
        """
        self._init_model()

        segments, info = self._model.transcribe(
            audio_path,
            language=None,
            beam_size=1,
            best_of=1,
            vad_filter=False
        )

        return info.language, info.language_probability

    def unload(self):
        """卸载模型，释放显存"""
        if self._model is not None:
            del self._model
            self._model = None
            self._model_initialized = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
