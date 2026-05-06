"""
情感标签与可视化映射模块
支持多种情感识别模型的标签映射
"""

from typing import Dict, Optional, List

# ============================================================
# IEMOCAP 7类情感标签映射（speechbrain 模型）
# ============================================================
IEMOCAP_LABELS: Dict[int, str] = {
    0: 'neutral',
    1: 'happy',
    2: 'sad',
    3: 'angry',
    4: 'surprised',
    5: 'fear',
    6: 'disgust',
}

# ============================================================
# ehcalabres 8类情感标签映射（transformers 模型）
# ============================================================
EHCALABRES_LABELS: Dict[int, str] = {
    0: 'angry',
    1: 'calm',
    2: 'disgust',
    3: 'fearful',
    4: 'happy',
    5: 'neutral',
    6: 'sad',
    7: 'surprised',
}

# 默认使用 IEMOCAP 标签（向后兼容）
EMOTION_LABELS: Dict[int, str] = IEMOCAP_LABELS.copy()

# Emoji 映射（兼容两种模型）
EMOJI_MAP: Dict[str, str] = {
    'neutral': '😐',
    'happy': '😊',
    'sad': '😢',
    'angry': '😠',
    'surprised': '😲',
    'fear': '😨',
    'fearful': '😨',
    'disgust': '🤢',
    'calm': '😌',
}

# 英文标签 -> 中文标签
EMOTION_LABELS_CN: Dict[str, str] = {
    'neutral': '中性',
    'happy': '高兴',
    'sad': '悲伤',
    'angry': '愤怒',
    'surprised': '惊讶',
    'fear': '恐惧',
    'fearful': '恐惧',
    'disgust': '厌恶',
    'calm': '平静',
}


def set_emotion_labels(model_name: str):
    """
    根据模型名称设置情感标签映射
    直接修改 EMOTION_LABELS 字典内容，所有引用都会看到变化

    Args:
        model_name: HuggingFace 模型名称
    """
    global EMOTION_LABELS
    if 'ehcalabres' in model_name.lower():
        source = EHCALABRES_LABELS
    else:
        source = IEMOCAP_LABELS

    # 直接更新字典内容，而不是重新赋值
    EMOTION_LABELS.clear()
    EMOTION_LABELS.update(source)

# 英文标签 -> 中文标签
EMOTION_LABELS_CN: Dict[str, str] = {
    'neutral': '中性',
    'happy': '高兴',
    'sad': '悲伤',
    'angry': '愤怒',
    'surprised': '惊讶',
    'fear': '恐惧',
    'disgust': '厌恶',
}

# Emoji 映射
EMOJI_MAP: Dict[str, str] = {
    'neutral': '😐',
    'happy': '😊',
    'sad': '😢',
    'angry': '😠',
    'surprised': '😲',
    'fear': '😨',
    'disgust': '🤢',
}

# 所有情感标签列表（按IEMOCAP索引顺序）
ALL_EMOTIONS = list(EMOTION_LABELS.values())


def get_emotion_label(idx: int) -> str:
    """根据索引获取情感标签"""
    return EMOTION_LABELS.get(idx, 'neutral')


# 缓存 inverse 字典避免每次调用时重新创建
_EMOTION_IDX_CACHE: Dict[str, int] = {v: k for k, v in EMOTION_LABELS.items()}


def get_emotion_idx(label: str) -> int:
    """根据标签获取索引"""
    return _EMOTION_IDX_CACHE.get(label, 0)


def get_emoji(emotion: str) -> str:
    """获取情感对应的Emoji"""
    return EMOJI_MAP.get(emotion, '')


def get_emotion_cn(emotion: str) -> str:
    """获取情感对应的中文标签"""
    return EMOTION_LABELS_CN.get(emotion, emotion)


def format_emotion_with_emoji(emotion: str, confidence: float = None) -> str:
    """格式化情感标签，包含Emoji和可选的置信度"""
    emoji = get_emoji(emotion)
    if confidence is not None:
        return f"[{emoji}]{emotion}({confidence:.2f})"
    return f"[{emoji}]{emotion}"
