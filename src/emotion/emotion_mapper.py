"""
情感标签与可视化映射模块
IEMOCAP 7类情感标签映射
"""

from typing import Dict

# IEMOCAP 情感标签映射（索引 -> 英文标签）
EMOTION_LABELS: Dict[int, str] = {
    0: 'neutral',   # neu - 中性
    1: 'happy',     # hap - 高兴
    2: 'sad',       # sad - 悲伤
    3: 'angry',     # ang - 愤怒
    4: 'surprised', # sur - 惊讶
    5: 'fear',      # fea - 恐惧
    6: 'disgust',   # dis - 厌恶
}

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
