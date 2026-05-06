"""
Whisper STT 主程序
Windows本地长时语音转文字 + 情感识别服务
"""

import argparse
import gc
import os
import sys
import time

# 设置 HuggingFace 镜像站（国内加速）
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import yaml
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator

import numpy as np
import torch

# 导入项目模块
from .asr.faster_whisper_engine import TranscriptionEngine, SegmentResult
from .asr.vad_engine import VADEngine
from .emotion.emotion_recognizer import EmotionRecognizer, EmotionResult
from .audio.audio_chunk_processor import AudioChunkIterator, AudioStreamReader
from .checkpoint.checkpoint_manager import CheckpointManager, CheckpointState
from .output.output_writer import OutputWriter, TranscribedSegment, calculate_emotion_summary
from .utils.progress_tracker import ProgressTracker, RichPrinter


@dataclass
class ProcessingResult:
    """处理结果"""
    audio_path: str
    total_duration: float
    segments: List[TranscribedSegment]
    emotion_summary: Dict[str, int]
    processing_time: float
    output_files: Dict[str, str]


class EmotionRecognitionRunner:
    """
    情感识别并行运行器
    ASR和情感识别并行处理，不显著增加总时间
    """

    def __init__(self, emotion_recognizer: EmotionRecognizer, max_workers: int = 2):
        self.emotion_recognizer = emotion_recognizer
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._result_queue = queue.Queue()
        self._futures = []

    def submit_segment(self, segment: SegmentResult, audio_data: np.ndarray, sample_rate: int):
        """提交一个segment进行情感识别"""
        future = self._executor.submit(
            self._process_segment_emotion,
            segment,
            audio_data,
            sample_rate
        )
        self._futures.append(future)

    def _process_segment_emotion(
        self,
        segment: SegmentResult,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> tuple:
        """处理单个segment的情感"""
        # 提取segment对应的音频
        start_sample = int(segment.start * sample_rate)
        end_sample = int(segment.end * sample_rate)
        segment_audio = audio_data[start_sample:end_sample]

        # 情感识别
        emotion_result = self.emotion_recognizer.predict(segment_audio, sample_rate)

        return segment, emotion_result

    def get_results(self, timeout: Optional[float] = None) -> List[tuple]:
        """获取所有情感识别结果"""
        results = []
        for future in as_completed(self._futures, timeout=timeout):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"情感识别失败: {e}")
        return results

    def shutdown(self):
        """关闭线程池"""
        self._executor.shutdown(wait=True)


class WhisperSTTService:
    """
    Whisper STT 服务主类
    整合 ASR、情感识别、VAD、断点续传等功能
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化服务

        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self._init_components()

    def _load_config(self, config_path: str) -> dict:
        """加载配置"""
        if not os.path.exists(config_path):
            # 使用默认配置
            return self._get_default_config()

        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def _get_default_config(self) -> dict:
        """获取默认配置"""
        return {
            'model': {
                'name': 'large-v3',
                'device': 'cuda' if torch.cuda.is_available() else 'cpu',
                'compute_type': 'float16' if torch.cuda.is_available() else 'int8'
            },
            'emotion': {
                'enabled': True,
                'model': 'speechbrain/emotion-recognition-wav2vec2-IEMOCAP',
                'device': 'cuda' if torch.cuda.is_available() else 'cpu',
                'batch_size': 8,
                'confidence_threshold': 0.6,
                'show_emoji_in_srt': True
            },
            'vad': {
                'enabled': True,
                'threshold': 0.5,
                'min_speech_duration_ms': 250,
                'min_silence_duration_ms': 500
            },
            'recognition': {
                'language': 'auto',
                'beam_size': 5,
                'best_of': 5,
                'patience': 1.0,
                'word_timestamps': True
            },
            'windows': {
                'chunk_duration': 30,
                'progress_update_interval': 1,
                'notification_on_complete': True,
                'gpu_monitor_enabled': True
            },
            'checkpoint': {
                'enabled': True,
                'save_interval': 60
            },
            'output': {
                'formats': ['srt', 'vtt', 'json'],
                'include_emotion': True,
                'include_speaker_labels': True,
                'include_word_timestamps': True
            }
        }

    def _init_components(self):
        """初始化各组件"""
        # 解析配置
        model_config = self.config.get('model', {})
        emotion_config = self.config.get('emotion', {})
        vad_config = self.config.get('vad', {})
        recognition_config = self.config.get('recognition', {})
        windows_config = self.config.get('windows', {})
        checkpoint_config = self.config.get('checkpoint', {})

        # ASR引擎
        self.asr_engine = TranscriptionEngine(
            model_name=model_config.get('name', 'large-v3'),
            device=model_config.get('device', 'cuda'),
            compute_type=model_config.get('compute_type', 'float16')
        )

        # VAD引擎
        self.vad_engine = VADEngine(
            threshold=vad_config.get('threshold', 0.5),
            min_speech_duration_ms=vad_config.get('min_speech_duration_ms', 250),
            min_silence_duration_ms=vad_config.get('min_silence_duration_ms', 500)
        )

        # 情感识别器
        self.emotion_enabled = emotion_config.get('enabled', True)
        if self.emotion_enabled:
            self.emotion_recognizer = EmotionRecognizer(emotion_config)
        else:
            self.emotion_recognizer = None

        # 检查点管理器
        self.checkpoint_enabled = checkpoint_config.get('enabled', True)
        if self.checkpoint_enabled:
            self.checkpoint_manager = CheckpointManager(
                save_interval=checkpoint_config.get('save_interval', 60)
            )
        else:
            self.checkpoint_manager = None

        # 其他配置
        self.language = recognition_config.get('language', 'auto')
        self.beam_size = recognition_config.get('beam_size', 5)
        self.chunk_duration = windows_config.get('chunk_duration', 30)
        self.emotion_config = emotion_config
        self._printer = RichPrinter()

    def transcribe(
        self,
        audio_path: str,
        output_formats: Optional[List[str]] = None,
        language: Optional[str] = None,
        force_reload: bool = False
    ) -> ProcessingResult:
        """
        转录音频

        Args:
            audio_path: 音频文件路径
            output_formats: 输出格式列表
            language: 语言（覆盖配置）
            force_reload: 强制重新加载模型

        Returns:
            ProcessingResult: 处理结果
        """
        start_time = time.time()

        # 验证音频文件
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        # 获取音频时长
        total_duration = self.asr_engine.get_audio_duration(audio_path)
        self._printer.print_info(f"音频时长: {total_duration:.1f}秒")

        # 加载音频数据
        audio_data, sample_rate = AudioStreamReader.read_audio(audio_path, target_sr=16000)

        # 检查断点续传
        processed_duration = 0.0
        if self.checkpoint_manager and self.checkpoint_manager.exists(audio_path):
            checkpoint = self.checkpoint_manager.load(audio_path)
            if checkpoint:
                processed_duration = checkpoint.processed_duration
                self._printer.print_warning(f"从 {processed_duration:.1f}秒 处恢复...")

        # 加载模型
        self._printer.print_info("加载 Whisper 模型...")
        self.asr_engine.load()

        if self.emotion_recognizer and force_reload:
            self._printer.print_info("加载情感识别模型...")
            self.emotion_recognizer.load()

        # 启动进度跟踪
        progress = ProgressTracker(
            total_duration=total_duration,
            enabled=True
        )
        progress.start()

        # 开始转录
        self._printer.print_info("开始转录...")

        # 获取VAD参数
        vad_parameters = {
            'threshold': self.config.get('vad', {}).get('threshold', 0.5),
            'min_speech_duration_ms': self.config.get('vad', {}).get('min_speech_duration_ms', 250),
            'min_silence_duration_ms': self.config.get('vad', {}).get('min_silence_duration_ms', 500)
        }

        # 执行转录
        segments, info = self.asr_engine.transcribe(
            audio_path=audio_path,
            language=language or self.language,
            beam_size=self.beam_size,
            vad_filter=self.config.get('vad', {}).get('enabled', True),
            vad_parameters=vad_parameters,
            word_timestamps=True
        )

        all_segments = list(segments)

        processed_duration = total_duration

        # 更新进度
        progress.update(processed_duration)

        # 情感识别
        emotion_results = {}
        if self.emotion_enabled and self.emotion_recognizer:
            self._printer.print_info("情感识别进行中...")

            emotion_runner = EmotionRecognitionRunner(
                self.emotion_recognizer,
                max_workers=2
            )

            try:
                # 提交所有segments
                for seg in all_segments:
                    emotion_runner.submit_segment(seg, audio_data, sample_rate)

                # 获取情感结果
                emotion_result_list = emotion_runner.get_results()
            finally:
                emotion_runner.shutdown()

            # 按segment索引映射结果
            for seg, emotion_res in emotion_result_list:
                emotion_results[seg.start] = emotion_res

        # 构建最终结果
        transcribed_segments = []
        for seg in all_segments:
            emotion_res = emotion_results.get(seg.start)
            emotion_label = emotion_res.emotion if emotion_res else 'neutral'
            emotion_score = emotion_res.confidence if emotion_res else 0.0

            transcribed_segments.append(TranscribedSegment(
                start=seg.start,
                end=seg.end,
                text=seg.text,
                emotion=emotion_label,
                emotion_score=emotion_score
            ))

        # 计算情感统计
        emotion_summary = calculate_emotion_summary(transcribed_segments)

        # 停止进度跟踪
        progress.stop()

        # 清除检查点
        if self.checkpoint_manager:
            self.checkpoint_manager.clear(audio_path)

        # 输出文件
        output_formats = output_formats or self.config.get('output', {}).get('formats', ['srt', 'vtt', 'json'])

        output_writer = OutputWriter(
            include_emotion=self.config.get('output', {}).get('include_emotion', True),
            include_speaker_labels=self.config.get('output', {}).get('include_speaker_labels', True),
            show_emoji_in_srt=self.emotion_config.get('show_emoji_in_srt', True)
        )

        output_files = output_writer.write_all(
            audio_path=audio_path,
            segments=transcribed_segments,
            total_duration=total_duration,
            formats=output_formats,
            emotion_summary=emotion_summary if emotion_summary else None
        )

        # 计算处理时间
        processing_time = time.time() - start_time

        # 发送通知
        if self.config.get('windows', {}).get('notification_on_complete', True):
            self._send_notification(audio_path, processing_time)

        # 打印情感统计
        self._printer.print_header("处理完成")
        self._printer.print_success(f"总耗时: {processing_time:.1f}秒")
        if emotion_summary:
            self._printer.print_emotion_summary(emotion_summary)

        return ProcessingResult(
            audio_path=audio_path,
            total_duration=total_duration,
            segments=transcribed_segments,
            emotion_summary=emotion_summary,
            processing_time=processing_time,
            output_files=output_files
        )

    def _send_notification(self, audio_path: str, processing_time: float):
        """发送Windows通知"""
        try:
            from plyer import Notification
            notification = Notification()
            notification.title = "Whisper STT 转录完成"
            notification.message = f"文件: {Path(audio_path).name}\n耗时: {processing_time:.1f}秒"
            notification.notify()
        except Exception as e:
            print(f"发送通知失败: {e}")

    def unload(self):
        """卸载所有模型，释放资源"""
        self.asr_engine.unload()
        if self.emotion_recognizer:
            self.emotion_recognizer.unload()
        if self.vad_engine:
            self.vad_engine.unload()
        gc.collect()


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="Whisper STT - Windows本地长时语音转文字+情感识别服务"
    )
    parser.add_argument(
        'audio_path',
        nargs='?',
        help="音频文件路径"
    )
    parser.add_argument(
        '-c', '--config',
        default='config.yaml',
        help="配置文件路径"
    )
    parser.add_argument(
        '-o', '--output',
        action='append',
        choices=['srt', 'vtt', 'json', 'csv'],
        help="输出格式"
    )
    parser.add_argument(
        '-l', '--language',
        default=None,
        help="语言 (auto/zh/en/ja...)"
    )
    parser.add_argument(
        '--no-emotion',
        action='store_true',
        help="禁用情感识别"
    )

    args = parser.parse_args()

    # 如果没有提供音频文件，显示帮助
    if not args.audio_path:
        parser.print_help()
        print("\n示例:")
        print("  python -m src.transcribe audio.wav")
        print("  python -m src.transcribe audio.mp3 -o srt -o json")
        return

    # 创建服务
    service = WhisperSTTService(config_path=args.config)

    # 禁用情感识别
    if args.no_emotion:
        service.emotion_enabled = False

    try:
        # 执行转录
        result = service.transcribe(
            audio_path=args.audio_path,
            output_formats=args.output,
            language=args.language
        )

        print("\n输出文件:")
        for fmt, path in result.output_files.items():
            print(f"  {fmt}: {path}")

    finally:
        service.unload()


if __name__ == "__main__":
    main()
