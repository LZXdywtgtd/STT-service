"""
Whisper STT 图形界面
基于 tkinter 的 Windows 桌面应用
"""

import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
except ImportError:
    print("错误: tkinter 未安装（Python内置库）")
    print("如果使用虚拟环境，请确保虚拟环境使用系统Python")
    sys.exit(1)

# 导入项目模块
from src.transcribe import WhisperSTTService, ProcessingResult
from src.emotion.emotion_mapper import EMOJI_MAP, get_emotion_cn, get_emoji


class WhisperSTTGUI:
    """Whisper STT 图形界面主类"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Whisper STT - 语音转文字 + 情感识别")
        self.root.geometry("900x700")
        self.root.resizable(True, True)

        # 变量
        self.audio_path = tk.StringVar()
        self.outputFormats = {
            'srt': tk.BooleanVar(value=True),
            'vtt': tk.BooleanVar(value=True),
            'json': tk.BooleanVar(value=True),
            'csv': tk.BooleanVar(value=False)
        }
        self.emotionEnabled = tk.BooleanVar(value=True)
        self.emotionThreshold = tk.DoubleVar(value=0.6)
        self.showEmoji = tk.BooleanVar(value=True)
        self.language = tk.StringVar(value="auto")
        self.modelName = tk.StringVar(value="large-v3")
        self.device = tk.StringVar(value="cuda")

        self.processing = False

        # 服务实例
        self.service: Optional[WhisperSTTService] = None

        # 创建界面
        self._create_widgets()

        # 初始化服务
        self._init_service()

    def _create_widgets(self):
        """创建界面组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # === 文件选择区域 ===
        file_frame = ttk.LabelFrame(main_frame, text="音频文件", padding="5")
        file_frame.pack(fill=tk.X, pady=(0, 10))

        file_input_frame = ttk.Frame(file_frame)
        file_input_frame.pack(fill=tk.X)

        self.file_entry = ttk.Entry(file_input_frame, textvariable=self.audio_path, width=60)
        self.file_entry.pack(side=tk.LEFT, padx=(0, 5))

        browse_btn = ttk.Button(file_input_frame, text="浏览...", command=self._browse_file)
        browse_btn.pack(side=tk.LEFT)

        # === 设置区域 ===
        settings_frame = ttk.LabelFrame(main_frame, text="设置", padding="5")
        settings_frame.pack(fill=tk.X, pady=(0, 10))

        # 模型设置
        model_frame = ttk.Frame(settings_frame)
        model_frame.pack(fill=tk.X, pady=5)

        ttk.Label(model_frame, text="模型:").pack(side=tk.LEFT)
        model_combo = ttk.Combobox(model_frame, textvariable=self.modelName, width=15,
                                   values=["tiny", "small", "medium", "large-v3"], state="readonly")
        model_combo.pack(side=tk.LEFT, padx=(5, 15))

        ttk.Label(model_frame, text="设备:").pack(side=tk.LEFT)
        device_combo = ttk.Combobox(model_frame, textvariable=self.device, width=10,
                                     values=["cuda", "cpu"], state="readonly")
        device_combo.pack(side=tk.LEFT, padx=(5, 15))

        ttk.Label(model_frame, text="语言:").pack(side=tk.LEFT)
        lang_combo = ttk.Combobox(model_frame, textvariable=self.language, width=10,
                                   values=["auto", "zh", "en", "ja", "ko"], state="readonly")
        lang_combo.pack(side=tk.LEFT, padx=(5, 0))

        # 情感识别设置
        emotion_frame = ttk.Frame(settings_frame)
        emotion_frame.pack(fill=tk.X, pady=5)

        emotion_check = ttk.Checkbutton(emotion_frame, text="启用情感识别",
                                        variable=self.emotionEnabled)
        emotion_check.pack(side=tk.LEFT)

        ttk.Label(emotion_frame, text="置信度阈值:").pack(side=tk.LEFT, padx=(20, 5))
        threshold_scale = ttk.Scale(emotion_frame, from_=0.1, to=1.0,
                                     variable=self.emotionThreshold, length=150,
                                     command=lambda v: self.emotionThreshold.set(round(float(v), 2)))
        threshold_scale.pack(side=tk.LEFT)
        ttk.Label(emotion_frame, textvariable=self.emotionThreshold,
                  width=4).pack(side=tk.LEFT)

        emoji_check = ttk.Checkbutton(emotion_frame, text="显示Emoji",
                                      variable=self.showEmoji)
        emoji_check.pack(side=tk.LEFT, padx=(20, 0))

        # 输出格式设置
        format_frame = ttk.Frame(settings_frame)
        format_frame.pack(fill=tk.X, pady=5)

        ttk.Label(format_frame, text="输出格式:").pack(side=tk.LEFT)

        for fmt, var in self.outputFormats.items():
            cb = ttk.Checkbutton(format_frame, text=fmt.upper(), variable=var)
            cb.pack(side=tk.LEFT, padx=(10, 0))

        # === 进度显示区域 ===
        progress_frame = ttk.LabelFrame(main_frame, text="处理进度", padding="5")
        progress_frame.pack(fill=tk.X, pady=(0, 10))

        self.progress_bar = ttk.Progressbar(progress_frame, length=300, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=5)

        self.progress_label = ttk.Label(progress_frame, text="就绪")
        self.progress_label.pack()

        # === 日志区域 ===
        log_frame = ttk.LabelFrame(main_frame, text="日志", padding="5")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.log_text = scrolledtext.ScrolledText(log_frame, height=15, width=80,
                                                  wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # 设置日志文本颜色标签
        self.log_text.tag_configure("info", foreground="blue")
        self.log_text.tag_configure("success", foreground="green")
        self.log_text.tag_configure("warning", foreground="orange")
        self.log_text.tag_configure("error", foreground="red")

        # === 按钮区域 ===
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)

        self.start_btn = ttk.Button(button_frame, text="开始转录", command=self._start_transcribe)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.stop_btn = ttk.Button(button_frame, text="停止", command=self._stop_transcribe, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 10))

        clear_btn = ttk.Button(button_frame, text="清除日志", command=self._clear_log)
        clear_btn.pack(side=tk.LEFT)

        # 右下角状态
        status_frame = ttk.Frame(main_frame)
        status_frame.pack(fill=tk.X)

        self.status_label = ttk.Label(status_frame, text="就绪", foreground="green")
        self.status_label.pack(side=tk.LEFT)

        ttk.Label(status_frame, text="  |  版本 1.0.0").pack(side=tk.RIGHT)

    def _init_service(self):
        """初始化服务（后台加载模型）"""
        def init():
            try:
                self._log("正在初始化服务...", "info")
                config_path = Path(__file__).parent / "config.yaml"
                if not config_path.exists():
                    config_path = Path("config.yaml")
                self.service = WhisperSTTService(str(config_path))
                self._log("服务初始化完成", "success")
            except Exception as e:
                self._log(f"服务初始化失败: {e}", "error")

        threading.Thread(target=init, daemon=True).start()

    def _browse_file(self):
        """浏览选择音频文件"""
        filetypes = [
            ("音频文件", "*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.webm *.amr"),
            ("所有文件", "*.*")
        ]
        filename = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=filetypes
        )
        if filename:
            self.audio_path.set(filename)

    def _start_transcribe(self):
        """开始转录"""
        if self.processing:
            return

        audio_file = self.audio_path.get()
        if not audio_file or not os.path.exists(audio_file):
            messagebox.showwarning("警告", "请选择有效的音频文件")
            return

        if not any(v.get() for v in self.outputFormats.values()):
            messagebox.showwarning("警告", "请至少选择一个输出格式")
            return

        self.processing = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.progress_bar['value'] = 0
        self.progress_label.config(text="开始处理...")

        # 后台线程执行转录
        thread = threading.Thread(target=self._transcribe_worker, daemon=True)
        thread.start()

    def _transcribe_worker(self):
        """转录工作线程"""
        try:
            audio_file = self.audio_path.get()
            formats = [fmt for fmt, var in self.outputFormats.items() if var.get()]

            self._log(f"开始转录: {audio_file}", "info")
            self._log(f"输出格式: {', '.join(formats)}", "info")

            # 构建配置
            if self.service:
                self.service.config['emotion']['enabled'] = self.emotionEnabled.get()
                self.service.config['emotion']['confidence_threshold'] = self.emotionThreshold.get()
                self.service.config['model']['name'] = self.modelName.get()
                self.service.config['model']['device'] = self.device.get()
                self.service.emotion_enabled = self.emotionEnabled.get()

            # 执行转录
            start_time = time.time()
            result = self.service.transcribe(
                audio_path=audio_file,
                output_formats=formats,
                language=self.language.get()
            )

            elapsed = time.time() - start_time

            # 显示结果
            self._log(f"转录完成！耗时: {elapsed:.1f}秒", "success")

            if result.emotion_summary:
                self._log("情感统计:", "info")
                for emotion, count in sorted(result.emotion_summary.items(), key=lambda x: x[1], reverse=True):
                    emoji = get_emoji(emotion)
                    cn_name = get_emotion_cn(emotion)
                    self._log(f"  {emoji} {cn_name}: {count}段", "info")

            self._log("输出文件:", "info")
            for fmt, path in result.output_files.items():
                self._log(f"  {fmt}: {path}", "success")

            # 更新进度
            self.progress_bar['value'] = 100
            self.progress_label.config(text="处理完成")

            messagebox.showinfo("完成", f"转录完成！\n耗时: {elapsed:.1f}秒")

        except Exception as e:
            self._log(f"转录失败: {e}", "error")
            messagebox.showerror("错误", f"转录失败: {e}")
        finally:
            self.processing = False
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)

    def _stop_transcribe(self):
        """停止转录"""
        if not self.processing:
            return

        self._log("正在停止...", "warning")
        # 注意：实际停止需要实现中断机制
        self.processing = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

    def _clear_log(self):
        """清除日志"""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _log(self, message: str, level: str = "info"):
        """写入日志"""
        def append():
            self.log_text.config(state=tk.NORMAL)
            timestamp = time.strftime("%H:%M:%S")
            self.log_text.insert(tk.END, f"[{timestamp}] ", "info")
            self.log_text.insert(tk.END, message + "\n", level)
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)

        self.root.after(0, append)

    def run(self):
        """运行GUI"""
        self.root.mainloop()

    def cleanup(self):
        """清理资源"""
        if self.service:
            self.service.unload()


def main():
    """GUI入口"""
    root = tk.Tk()
    app = WhisperSTTGUI(root)
    try:
        app.run()
    finally:
        app.cleanup()


if __name__ == "__main__":
    main()
