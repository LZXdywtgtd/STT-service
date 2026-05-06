"""
语音情感识别模块
使用 HuggingFace transformers 加载情感识别模型
支持纯 transformers，无 speechbrain 依赖
"""

import gc
import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .emotion_mapper import EMOTION_LABELS, EMOJI_MAP, get_emoji, set_emotion_labels

# 配置 HuggingFace 镜像站（国内加速）
HF_MIRROR = os.environ.get('HF_ENDPOINT') or os.environ.get('HF_MIRROR') or 'https://hf-mirror.com'
os.environ.setdefault('HF_ENDPOINT', HF_MIRROR)

# 模型本地缓存目录（项目目录下）
PROJECT_ROOT = Path(__file__).parent.parent.parent
LOCAL_MODEL_DIR = PROJECT_ROOT / "models" / "emotion"


@dataclass
class EmotionResult:
    """情感识别结果"""
    emotion: str          # 情感标签
    confidence: float     # 置信度 (0-1)
    all_scores: Dict[str, float]  # 所有情感的置信度分数


class EmotionRecognizer:
    """
    语音情感识别器
    使用 Wav2Vec2 模型进行情感分类（纯 transformers 实现）
    """

    def __init__(self, config: dict):
        """
        初始化情感识别器

        Args:
            config: 配置字典
        """
        self.config = config
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = config.get('model', 'speechbrain/emotion-recognition-wav2vec2-IEMOCAP')
        self.confidence_threshold = config.get('confidence_threshold', 0.6)
        self.batch_size = config.get('batch_size', 8)

        self._model = None
        self._feature_extractor = None
        self._use_transformers = True

        # 根据模型设置标签映射
        set_emotion_labels(self.model_name)
        self._label_map = EMOTION_LABELS.copy()

    def _load_model(self):
        """加载情感识别模型（纯 transformers）"""
        if self._model is not None:
            return

        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor

        # 优先使用本地模型，否则从 HF 下载
        cache_dir = str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else None

        self._feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            self.model_name,
            cache_dir=cache_dir
        )
        self._model = Wav2Vec2ForSequenceClassification.from_pretrained(
            self.model_name,
            cache_dir=cache_dir
        )
        self._model.to(self.device)
        self._model.eval()

        # Warmup
        with torch.no_grad():
            _ = self._feature_extractor(
                np.zeros(16000, dtype=np.float32),
                sampling_rate=16000,
                return_tensors="pt"
            )

    def load(self):
        """显式加载模型"""
        self._load_model()

    def predict(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> EmotionResult:
        """
        预测单个音频块的情感

        Args:
            audio_chunk: 音频数据，numpy数组，float32
            sample_rate: 采样率

        Returns:
            EmotionResult: 情感识别结果
        """
        self._load_model()

        with torch.no_grad():
            inputs = self._feature_extractor(
                audio_chunk,
                sampling_rate=sample_rate,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze()

            probs_np = probs.cpu().numpy()
            pred_idx = int(np.argmax(probs_np))
            confidence = float(probs_np[pred_idx])

            all_scores = {self._label_map[i]: float(probs_np[i]) for i in range(len(probs_np))}
            emotion = self._label_map.get(pred_idx, 'neutral')

        return EmotionResult(emotion=emotion, confidence=confidence, all_scores=all_scores)

    def predict_batch(
        self,
        audio_chunks: List[np.ndarray],
        sample_rate: int = 16000
    ) -> List[EmotionResult]:
        """
        批量预测情感

        Args:
            audio_chunks: 音频数据列表
            sample_rate: 采样率

        Returns:
            List[EmotionResult]: 情感识别结果列表
        """
        self._load_model()
        results = []

        for chunk in audio_chunks:
            if len(chunk) > 160:  # 至少10ms
                result = self.predict(chunk, sample_rate)
                results.append(result)

            gc.collect()

        return results

    def predict_with_segment(
        self,
        audio_data: np.ndarray,
        start_sec: float,
        end_sec: float,
        sample_rate: int = 16000
    ) -> EmotionResult:
        """
        从完整音频中提取指定时间段进行情感预测

        Args:
            audio_data: 完整音频数据
            start_sec: 开始时间（秒）
            end_sec: 结束时间（秒）
            sample_rate: 采样率

        Returns:
            EmotionResult: 情感识别结果
        """
        start_sample = int(start_sec * sample_rate)
        end_sample = int(end_sec * sample_rate)

        segment = audio_data[start_sample:end_sample]
        return self.predict(segment, sample_rate)

    def get_emoji(self, emotion: str) -> str:
        """获取情感对应的Emoji"""
        return get_emoji(emotion)

    def get_confident_emotion(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> Tuple[str, float]:
        """
        获取高置信度的情感预测

        Returns:
            Tuple[str, float]: (情感标签, 置信度)
        """
        result = self.predict(audio_chunk, sample_rate)
        if result.confidence >= self.confidence_threshold:
            return result.emotion, result.confidence
        else:
            sorted_scores = sorted(result.all_scores.items(), key=lambda x: x[1], reverse=True)
            if len(sorted_scores) > 1:
                return sorted_scores[1]
            return result.emotion, result.confidence

    def unload(self):
        """卸载模型，释放显存"""
        if self._model is not None:
            del self._model
            self._model = None
        if self._feature_extractor is not None:
            del self._feature_extractor
            self._feature_extractor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
