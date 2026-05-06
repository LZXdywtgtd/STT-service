"""
进度跟踪模块
使用 rich 库显示 Windows 进度条
"""

import time
import torch
from dataclasses import dataclass
from typing import Optional

from rich.console import Console
from rich.progress import (
    Progress,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    MofNCompleteColumn,
    SpinnerColumn
)
from rich.table import Table
from rich.live import Live


@dataclass
class ProgressInfo:
    """进度信息"""
    processed_duration: float   # 已处理时长（秒）
    total_duration: float       # 总时长（秒）
    processed_chunks: int       # 已处理块数
    total_chunks: int           # 总块数
    speed: float                # 处理速度（实时倍率）
    eta: float                  # 预估剩余时间（秒）
    gpu_memory_used: float      # GPU显存占用（GB）
    gpu_memory_total: float     # GPU显存总量（GB）


class ProgressTracker:
    """
    进度跟踪器
    使用 rich 库显示美观的 Windows 进度条
    """

    def __init__(
        self,
        total_duration: float,
        total_chunks: int = 0,
        console: Optional[Console] = None,
        enabled: bool = True
    ):
        """
        初始化进度跟踪器

        Args:
            total_duration: 总时长（秒）
            total_chunks: 总块数
            console: Rich Console 对象
            enabled: 是否启用进度显示
        """
        self.total_duration = total_duration
        self.total_chunks = total_chunks
        self.enabled = enabled

        self._console = console or Console()
        self._progress: Optional[Progress] = None
        self._task_id: Optional[int] = None

        self._start_time = time.time()
        self._last_update_time = self._start_time
        self._last_processed_duration = 0.0

        # GPU监控
        self._gpu_available = torch.cuda.is_available()

    def start(self):
        """启动进度跟踪"""
        if not self.enabled:
            return

        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            console=self._console,
            auto_refresh=True
        )

        self._progress.start()
        self._task_id = self._progress.add_task(
            "[cyan]转录中...",
            total=int(self.total_duration * 1000),  # 转换为毫秒
            completed=0
        )

    def update(
        self,
        processed_duration: float,
        processed_chunks: int = 0,
        force: bool = False
    ):
        """
        更新进度

        Args:
            processed_duration: 已处理时长（秒）
            processed_chunks: 已处理块数
            force: 是否强制更新
        """
        if not self.enabled or self._progress is None or self._task_id is None:
            return

        current_time = time.time()
        elapsed_since_update = current_time - self._last_update_time

        # 控制更新频率
        if not force and elapsed_since_update < 1.0:
            return

        # 计算处理速度
        time_delta = current_time - self._last_update_time
        duration_delta = processed_duration - self._last_processed_duration

        if time_delta > 0:
            self._speed = duration_delta / time_delta if time_delta > 0 else 0
        else:
            self._speed = 0

        # 计算预估剩余时间
        remaining_duration = self.total_duration - processed_duration
        if self._speed > 0:
            self._eta = remaining_duration / self._speed
        else:
            self._eta = 0

        # 获取GPU显存信息
        gpu_info = self._get_gpu_memory_info()

        # 构建状态描述
        status_parts = [
            f"[cyan]已处理:[/cyan] {self._format_duration(processed_duration)} / {self._format_duration(self.total_duration)}",
            f"[green]速度:[/green] {self._speed:.2f}x"
        ]

        if self._eta > 0:
            status_parts.append(f"[yellow]剩余:[/yellow] {self._format_duration(self._eta)}")

        if gpu_info:
            status_parts.append(f"[magenta]GPU:[/magenta] {gpu_info}")

        status_text = " | ".join(status_parts)

        # 更新进度条
        self._progress.update(
            self._task_id,
            completed=int(processed_duration * 1000),
            description=status_text
        )

        self._last_update_time = current_time
        self._last_processed_duration = processed_duration

    def _get_gpu_memory_info(self) -> Optional[str]:
        """获取GPU显存信息"""
        if not self._gpu_available:
            return None

        try:
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return f"{allocated:.1f}GB / {total:.1f}GB"
        except Exception:
            return None

    def _format_duration(self, seconds: float) -> str:
        """格式化时长"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"

    def stop(self):
        """停止进度跟踪"""
        if not self.enabled or self._progress is None:
            return

        # 显示完成信息
        elapsed = time.time() - self._start_time
        status_text = f"[green]完成! 总耗时: {self._format_duration(elapsed)}[/green]"

        if self._task_id is not None:
            self._progress.update(
                self._task_id,
                completed=int(self.total_duration * 1000),
                description=status_text
            )

        self._progress.stop()

    def get_progress_info(self) -> ProgressInfo:
        """获取当前进度信息"""
        current_time = time.time()
        elapsed = current_time - self._start_time
        processed = self._last_processed_duration

        time_delta = current_time - self._last_update_time
        duration_delta = processed - self._last_processed_duration

        speed = duration_delta / time_delta if time_delta > 0 else 0
        remaining = self.total_duration - processed
        eta = remaining / speed if speed > 0 else 0

        gpu_allocated = 0.0
        gpu_total = 0.0
        if self._gpu_available:
            try:
                gpu_allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                gpu_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            except Exception:
                pass

        return ProgressInfo(
            processed_duration=processed,
            total_duration=self.total_duration,
            processed_chunks=0,
            total_chunks=self.total_chunks,
            speed=speed,
            eta=eta,
            gpu_memory_used=gpu_allocated,
            gpu_memory_total=gpu_total
        )


class RichPrinter:
    """
    Rich 打印机
    用于显示格式化的文本输出
    """

    def __init__(self, console: Optional[Console] = None):
        self._console = console or Console()

    def print_header(self, text: str):
        """打印标题"""
        self._console.print(f"\n[bold cyan]{text}[/bold cyan]\n")

    def print_info(self, text: str):
        """打印信息"""
        self._console.print(f"[blue]ℹ[/blue] {text}")

    def print_success(self, text: str):
        """打印成功信息"""
        self._console.print(f"[green]✓[/green] {text}")

    def print_warning(self, text: str):
        """打印警告信息"""
        self._console.print(f"[yellow]⚠[/yellow] {text}")

    def print_error(self, text: str):
        """打印错误信息"""
        self._console.print(f"[red]✗[/red] {text}")

    def print_table(self, data: list, headers: list):
        """打印表格"""
        table = Table(show_header=True)
        for header in headers:
            table.add_column(header)

        for row in data:
            table.add_row(*[str(cell) for cell in row])

        self._console.print(table)

    def print_emotion_summary(self, summary: dict):
        """打印情感统计"""
        table = Table(title="情感统计", show_header=True)
        table.add_column("情感", style="cyan")
        table.add_column("数量", style="green")
        table.add_column("占比", style="yellow")

        total = sum(summary.values())
        for emotion, count in sorted(summary.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total * 100) if total > 0 else 0
            table.add_row(emotion, str(count), f"{percentage:.1f}%")

        self._console.print(table)
