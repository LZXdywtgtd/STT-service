"""
断点续传模块
管理和保存转录进度
"""

import os
import pickle
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class CheckpointState:
    """检查点状态数据结构"""
    audio_path: str
    total_duration: float
    processed_duration: float
    segments: List[Dict[str, Any]]
    emotion_results: List[Dict[str, Any]]
    last_save_time: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class CheckpointManager:
    """
    断点续传管理器
    管理转录进度，支持中断后自动恢复
    """

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        extension: str = ".pkl",
        save_interval: int = 60
    ):
        """
        初始化检查点管理器

        Args:
            checkpoint_dir: 检查点文件保存目录
            extension: 检查点文件扩展名
            save_interval: 保存间隔（秒）
        """
        if checkpoint_dir is None:
            checkpoint_dir = os.path.join(os.environ.get('TEMP', '/tmp'), 'whisper_stt', 'checkpoints')
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.extension = extension
        self.save_interval = save_interval
        self._last_save_time = 0

    def _get_checkpoint_path(self, audio_path: str) -> Path:
        """获取检查点文件路径"""
        stem = Path(audio_path).stem
        return self.checkpoint_dir / f"{stem}_checkpoint{self.extension}"

    def save(
        self,
        audio_path: str,
        total_duration: float,
        processed_duration: float,
        segments: List[Dict[str, Any]],
        emotion_results: List[Dict[str, Any]],
        force: bool = False
    ) -> bool:
        """
        保存检查点

        Args:
            audio_path: 音频文件路径
            total_duration: 总时长（秒）
            processed_duration: 已处理时长（秒）
            segments: 已完成的segments
            emotion_results: 已完成的情感识别结果
            force: 是否强制保存（忽略时间间隔）

        Returns:
            bool: 是否保存成功
        """
        current_time = time.time()

        # 检查是否需要保存
        if not force and (current_time - self._last_save_time) < self.save_interval:
            return False

        checkpoint = CheckpointState(
            audio_path=audio_path,
            total_duration=total_duration,
            processed_duration=processed_duration,
            segments=segments,
            emotion_results=emotion_results,
            last_save_time=current_time
        )

        checkpoint_path = self._get_checkpoint_path(audio_path)

        try:
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(asdict(checkpoint), f)
            self._last_save_time = current_time
            return True
        except Exception as e:
            print(f"保存检查点失败: {e}")
            return False

    def load(self, audio_path: str) -> Optional[CheckpointState]:
        """
        加载检查点

        Args:
            audio_path: 音频文件路径

        Returns:
            CheckpointState: 检查点状态，如果不存在则返回None
        """
        checkpoint_path = self._get_checkpoint_path(audio_path)

        if not checkpoint_path.exists():
            return None

        try:
            with open(checkpoint_path, 'rb') as f:
                data = pickle.load(f)
            return CheckpointState(**data)
        except Exception as e:
            print(f"加载检查点失败: {e}")
            return None

    def exists(self, audio_path: str) -> bool:
        """检查是否存在检查点"""
        return self._get_checkpoint_path(audio_path).exists()

    def clear(self, audio_path: str) -> bool:
        """
        清除检查点

        Args:
            audio_path: 音频文件路径

        Returns:
            bool: 是否清除成功
        """
        checkpoint_path = self._get_checkpoint_path(audio_path)

        try:
            if checkpoint_path.exists():
                checkpoint_path.unlink()
            return True
        except Exception as e:
            print(f"清除检查点失败: {e}")
            return False

    def get_progress(self, audio_path: str) -> Optional[float]:
        """
        获取处理进度百分比

        Args:
            audio_path: 音频文件路径

        Returns:
            float: 进度百分比 (0-100)，如果不存在检查点则返回None
        """
        checkpoint = self.load(audio_path)
        if checkpoint is None:
            return None

        if checkpoint.total_duration <= 0:
            return None

        return (checkpoint.processed_duration / checkpoint.total_duration) * 100

    def list_checkpoints(self) -> List[Path]:
        """列出所有检查点文件"""
        return list(self.checkpoint_dir.glob(f"*{self.extension}"))
