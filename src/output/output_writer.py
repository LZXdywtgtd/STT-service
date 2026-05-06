"""
输出格式模块
支持 SRT/VTT/JSON/CSV 输出，包含情感识别结果
"""

import csv
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional

from ..emotion.emotion_mapper import get_emoji, EMOJI_MAP


@dataclass
class TranscribedSegment:
    """转录片段（包含情感）"""
    start: float
    end: float
    text: str
    emotion: str = "neutral"
    emotion_score: float = 0.0
    speaker: str = ""


class OutputWriter:
    """
    输出格式写入器
    支持 SRT、VTT、JSON、CSV 格式
    """

    def __init__(
        self,
        output_dir: Optional[str] = None,
        include_emotion: bool = True,
        include_speaker_labels: bool = True,
        include_word_timestamps: bool = True,
        show_emoji_in_srt: bool = True
    ):
        """
        初始化输出写入器

        Args:
            output_dir: 输出目录，None表示与音频同目录
            include_emotion: 是否包含情感识别结果
            include_speaker_labels: 是否包含说话人标签
            include_word_timestamps: 是否包含词级时间戳
            show_emoji_in_srt: SRT中是否显示emoji
        """
        self.output_dir = output_dir
        self.include_emotion = include_emotion
        self.include_speaker_labels = include_speaker_labels
        self.include_word_timestamps = include_word_timestamps
        self.show_emoji_in_srt = show_emoji_in_srt

    def _get_output_path(self, audio_path: str, ext: str) -> Path:
        """获取输出文件路径"""
        audio_dir = Path(audio_path).parent
        audio_stem = Path(audio_path).stem

        output_dir = Path(self.output_dir) if self.output_dir else audio_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        return output_dir / f"{audio_stem}.{ext}"

    def write_srt(
        self,
        audio_path: str,
        segments: List[TranscribedSegment]
    ) -> str:
        """
        写入 SRT 字幕格式

        Args:
            audio_path: 音频文件路径
            segments: 转录片段列表

        Returns:
            str: 输出文件路径
        """
        output_path = self._get_output_path(audio_path, "srt")

        with open(output_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                # 时间码格式：HH:MM:SS,mmm
                start_time = self._format_srt_time(seg.start)
                end_time = self._format_srt_time(seg.end)

                # 构建文本行
                text_parts = []

                # 情感emoji
                if self.show_emoji_in_srt and self.include_emotion:
                    emoji = get_emoji(seg.emotion)
                    if emoji:
                        text_parts.append(f"[{emoji}]")

                # 说话人标签
                if self.include_speaker_labels and seg.speaker:
                    text_parts.append(f"{seg.speaker}: ")

                text_parts.append(seg.text)

                text = "".join(text_parts)

                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")

        return str(output_path)

    def _format_srt_time(self, seconds: float) -> str:
        """格式化 SRT 时间码"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    def write_vtt(
        self,
        audio_path: str,
        segments: List[TranscribedSegment]
    ) -> str:
        """
        写入 VTT 字幕格式

        Args:
            audio_path: 音频文件路径
            segments: 转录片段列表

        Returns:
            str: 输出文件路径
        """
        output_path = self._get_output_path(audio_path, "vtt")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")

            for i, seg in enumerate(segments, 1):
                start_time = self._format_vtt_time(seg.start)
                end_time = self._format_vtt_time(seg.end)

                text_parts = []

                if self.show_emoji_in_srt and self.include_emotion:
                    emoji = get_emoji(seg.emotion)
                    if emoji:
                        text_parts.append(f"<b>[{emoji}]</b> ")

                if self.include_speaker_labels and seg.speaker:
                    text_parts.append(f"<b>{seg.speaker}:</b> ")

                text_parts.append(seg.text)
                text = "".join(text_parts)

                # 添加cue identifier
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")

        return str(output_path)

    def _format_vtt_time(self, seconds: float) -> str:
        """格式化 VTT 时间码"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"

    def write_json(
        self,
        audio_path: str,
        segments: List[TranscribedSegment],
        total_duration: float,
        emotion_summary: Optional[Dict[str, int]] = None
    ) -> str:
        """
        写入 JSON 格式

        Args:
            audio_path: 音频文件路径
            segments: 转录片段列表
            total_duration: 总时长（秒）
            emotion_summary: 情感统计

        Returns:
            str: 输出文件路径
        """
        output_path = self._get_output_path(audio_path, "json")

        data = {
            "audio_path": str(Path(audio_path).resolve()),
            "duration_seconds": total_duration,
            "segment_count": len(segments),
            "segments": []
        }

        for seg in segments:
            seg_data = {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text
            }

            if self.include_emotion:
                seg_data["emotion"] = seg.emotion
                seg_data["emotion_score"] = round(seg.emotion_score, 4)
                seg_data["emotion_emoji"] = get_emoji(seg.emotion)

            if self.include_speaker_labels and seg.speaker:
                seg_data["speaker"] = seg.speaker

            data["segments"].append(seg_data)

        if self.include_emotion and emotion_summary:
            data["emotion_summary"] = emotion_summary

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return str(output_path)

    def write_csv(
        self,
        audio_path: str,
        segments: List[TranscribedSegment]
    ) -> str:
        """
        写入 CSV 格式

        Args:
            audio_path: 音频文件路径
            segments: 转录片段列表

        Returns:
            str: 输出文件路径
        """
        output_path = self._get_output_path(audio_path, "csv")

        headers = ["start", "end", "duration", "text"]
        if self.include_emotion:
            headers.extend(["emotion", "emotion_score", "emotion_emoji"])
        if self.include_speaker_labels:
            headers.append("speaker")

        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

            for seg in segments:
                row = [
                    f"{seg.start:.3f}",
                    f"{seg.end:.3f}",
                    f"{seg.end - seg.start:.3f}",
                    seg.text
                ]

                if self.include_emotion:
                    row.extend([
                        seg.emotion,
                        f"{seg.emotion_score:.4f}",
                        get_emoji(seg.emotion)
                    ])

                if self.include_speaker_labels:
                    row.append(seg.speaker)

                writer.writerow(row)

        return str(output_path)

    def write_all(
        self,
        audio_path: str,
        segments: List[TranscribedSegment],
        total_duration: float,
        formats: List[str],
        emotion_summary: Optional[Dict[str, int]] = None
    ) -> Dict[str, str]:
        """
        按指定格式输出所有文件

        Args:
            audio_path: 音频文件路径
            segments: 转录片段列表
            total_duration: 总时长（秒）
            formats: 输出格式列表 ["srt", "vtt", "json", "csv"]
            emotion_summary: 情感统计

        Returns:
            Dict[str, str]: 格式到文件路径的映射
        """
        output_files = {}

        format_methods = {
            "srt": self.write_srt,
            "vtt": self.write_vtt,
            "json": self.write_json,
            "csv": self.write_csv
        }

        for fmt in formats:
            if fmt in format_methods:
                try:
                    if fmt == "json":
                        path = format_methods[fmt](audio_path, segments, total_duration, emotion_summary)
                    else:
                        path = format_methods[fmt](audio_path, segments)
                    output_files[fmt] = path
                except Exception as e:
                    print(f"写入 {fmt} 格式失败: {e}")

        return output_files


def calculate_emotion_summary(segments: List[TranscribedSegment]) -> Dict[str, int]:
    """计算情感统计"""
    summary = {}
    for seg in segments:
        emotion = seg.emotion if seg.emotion else "neutral"
        summary[emotion] = summary.get(emotion, 0) + 1
    return summary
