"""
语音情感识别模块
使用 speechbrain/emotion-recognition-wav2vec2-IEMOCAP 模型
支持流式处理和批处理，内存优化设计
"""

import gc
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .emotion_mapper import EMOTION_LABELS, EMOJI_MAP, get_emoji


@dataclass
class EmotionResult:
    """情感识别结果"""
    emotion: str          # 情感标签
    confidence: float     # 置信度 (0-1)
    all_scores: Dict[str, float]  # 所有情感的置信度分数


class EmotionRecognizer:
    """
    语音情感识别器
    使用 Wav2Vec2 模型进行情感分类
    """

    def __init__(self, config: dict):
        """
        初始化情感识别器

        Args:
            config: 配置字典，包含以下键:
                - model: HuggingFace模型ID
                - device: 设备名称 ('cuda'/'cpu')
                - batch_size: 批处理大小
                - confidence_threshold: 置信度阈值
        """
        self.config = config
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = config.get('model', 'speechbrain/emotion-recognition-wav2vec2-IEMOCAP')
        self.confidence_threshold = config.get('confidence_threshold', 0.6)
        self.batch_size = config.get('batch_size', 8)

        self._model = None
        self._feature_extractor = None
        self._label_map = EMOTION_LABELS

    def _load_model(self):
        """加载情感识别模型"""
        if self._model is not None:
            return

        try:
            from speechbrain.inference.EncoderClassifier import Pretrained
            self._model = Pretrained.from_hparams(
                source=self.model_name,
                savedir=f"pretrained_models/emotion-recognition-wav2vec2-IEMOCAP"
            )
        except Exception as e:
            # Fallback: 使用 transformers 直接加载
            self._load_transformers_model()
            self._use_transformers = True
        else:
            self._use_transformers = False

    def _load_transformers_model(self):
        """使用 transformers 加载模型（SpeechBrain加载失败时的备选方案）"""
        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor

        self._feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
        self._model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    def load(self):
        """显式加载模型（可调用此方法预热模型）"""
        self._load_model()
        if self._use_transformers:
            _ = self._feature_extractor(
                np.zeros(16000, dtype=np.float32),
                sampling_rate=16000,
                return_tensors="pt"
            )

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

        if self._use_transformers:
            return self._predict_transformers(audio_chunk, sample_rate)
        else:
            return self._predict_speechbrain(audio_chunk, sample_rate)

    def _predict_speechbrain(self, audio_chunk: np.ndarray, sample_rate: int) -> EmotionResult:
        """使用 SpeechBrain 模型预测"""
        with torch.no_grad():
            out_prob = self._model.downsampled_audio(audio_chunk, sample_rate)
            probs = torch.softmax(out_prob, dim=-1).squeeze()

            probs_np = probs.cpu().numpy() if hasattr(probs, 'cpu') else probs.numpy()
            pred_idx = int(np.argmax(probs_np))
            confidence = float(probs_np[pred_idx])

            all_scores = {self._label_map[i]: float(probs_np[i]) for i in range(len(probs_np))}
            emotion = self._label_map.get(pred_idx, 'neutral')

        return EmotionResult(emotion=emotion, confidence=confidence, all_scores=all_scores)

    def _predict_transformers(self, audio_chunk: np.ndarray, sample_rate: int) -> EmotionResult:
        """使用 Transformers 模型预测"""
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

        for i in range(0, len(audio_chunks), self.batch_size):
            batch = audio_chunks[i:i + self.batch_size]

            # 过滤过短的音频
            valid_batch = [chunk for chunk in batch if len(chunk) > 160]  # 至少10ms

            for chunk in valid_batch:
                result = self.predict(chunk, sample_rate)
                results.append(result)

            # 内存清理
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
            # 返回次高置信度结果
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
