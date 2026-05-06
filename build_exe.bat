@echo off
REM ============================================================
REM Whisper STT PyInstaller 打包脚本
REM 版本: 1.0.0
REM 更新: 2026-05-03
REM ============================================================

setlocal enabledelayedexpansion

set "PROJECT_ROOT=%~dp0"
set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

echo ============================================================
echo Whisper STT 打包脚本
echo ============================================================
echo.

REM 检查Python
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未检测到Python
    echo 请确保已安装Python 3.11+
    exit /b 1
)

REM 检查依赖
echo [1/4] 检查依赖...
pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo [INFO] 安装PyInstaller...
    pip install pyinstaller
)

echo.
echo [2/4] 清理旧构建文件...
if exist "dist" (
    echo 删除旧dist目录...
    rmdir /s /q "dist" 2>nul
)
if exist "build" (
    echo 删除旧build目录...
    rmdir /s /q "build" 2>nul
)
if exist "*.spec" (
    echo 删除旧spec文件...
    del /q "*.spec" 2>nul
)

echo.
echo [3/4] 执行PyInstaller打包...
echo.

REM PyInstaller 命令
REM --onefile: 打包成单个exe
REM --windowed: 不显示控制台窗口（GUI模式）
REM --name: 输出文件名
REM --add-data: 添加配置文件
REM --hidden-import: 隐藏导入，确保所有依赖都被包含

pyinstaller ^
    --onefile ^
    --windowed ^
    --name "WhisperSTT" ^
    --add-data "config.yaml;." ^
    --hidden-import "torch" ^
    --hidden-import "faster_whisper" ^
    --hidden-import "speechbrain" ^
    --hidden-import "silero_vad" ^
    --hidden-import "soundfile" ^
    --hidden-import "pydub" ^
    --hidden-import "librosa" ^
    --hidden-import "rich" ^
    --hidden-import "plyer" ^
    --hidden-import "numpy" ^
    --collect-all "faster_whisper" ^
    --collect-all "speechbrain" ^
    --collect-all "silero_vad" ^
    --paths "." ^
    src\transcribe.py

echo.
echo [4/4] 打包完成...

if exist "dist\WhisperSTT.exe" (
    echo.
    echo ============================================================
    echo 打包成功！
    echo ============================================================
    echo.
    echo 输出文件: dist\WhisperSTT.exe
    echo.
    echo 使用方法:
    echo   dist\WhisperSTT.exe audio.wav
    echo   dist\WhisperSTT.exe audio.mp3 -o srt -o json
    echo.
    echo 提示: 首次运行时会自动下载模型
    echo.
) else (
    echo.
    echo ============================================================
    echo 打包失败！
    echo ============================================================
    echo.
    echo 请查看上方错误信息
    echo.
)

pause
