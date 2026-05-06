# Whisper STT Windows installer v1.2.0

param(
    [switch]$SkipPythonCheck,
    [switch]$SkipFFmpeg,
    [switch]$UseVirtualEnv,
    [string]$ForceCUDAVersion = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Whisper STT Windows Installer" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

function Get-CUDADSVersion {
    try {
        $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($nvidiaSmi) {
            $driverVersion = nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null
            if ($driverVersion -match "(\d+)\.(\d+)") {
                $major = [int]$Matches[1]
                if ($major -ge 535) { return "13.0" }
                elseif ($major -ge 530) { return "12.6" }
                elseif ($major -ge 450) { return "11.8" }
                else { return $null }
            }
        }
    } catch { }
    return $null
}

function Get-CompatibleCUDAVersion {
    param([string]$SystemCUDAVersion)
    $cudaMap = @{
        "13.0" = @{ url = "https://download.pytorch.org/whl/cu130"; desc = "CUDA 13.0"; pkg = "cu130" }
        "12.6" = @{ url = "https://download.pytorch.org/whl/cu126"; desc = "CUDA 12.6"; pkg = "cu126" }
        "12.4" = @{ url = "https://download.pytorch.org/whl/cu124"; desc = "CUDA 12.4"; pkg = "cu124" }
        "12.1" = @{ url = "https://download.pytorch.org/whl/cu121"; desc = "CUDA 12.1"; pkg = "cu121" }
        "12.0" = @{ url = "https://download.pytorch.org/whl/cu121"; desc = "CUDA 12.1"; pkg = "cu121" }
        "11.8" = @{ url = "https://download.pytorch.org/whl/cu118"; desc = "CUDA 11.8"; pkg = "cu118" }
    }
    if ($cudaMap.ContainsKey($SystemCUDAVersion)) { return $cudaMap[$SystemCUDAVersion] }
    return $null
}

function Get-ProgramVersion {
    param([string]$Command, [string]$VersionArg = "--version")
    try {
        $output = & $Command $VersionArg 2>&1 | Select-Object -First 1
        if ($output -match "(\d+)\.(\d+)") { return "v$($Matches[1]).$($Matches[2])" }
        return $output.ToString().Trim()
    } catch { return $null }
}

function Test-PythonVersion {
    Write-Host "[1/7] Checking Python..." -ForegroundColor Yellow
    if ($SkipPythonCheck) { Write-Host "  skip" -ForegroundColor Gray; return $true }
    try {
        $pythonVersion = python --version 2>&1
        Write-Host "  $pythonVersion" -ForegroundColor Green
        if ($pythonVersion -match "Python (\d+)\.(\d+)") {
            $major = [int]$Matches[1]; $minor = [int]$Matches[2]
            if ($major -ge 3 -and $minor -ge 11) { Write-Host "  OK (>=3.11)" -ForegroundColor Green; return $true }
            else { Write-Host "  ERROR: need 3.11+" -ForegroundColor Red; return $false }
        }
    } catch { Write-Host "  ERROR: Python not found" -ForegroundColor Red; return $false }
}

function Install-FFmpeg {
    Write-Host "[2/7] Checking FFmpeg..." -ForegroundColor Yellow
    if ($SkipFFmpeg) { Write-Host "  skip" -ForegroundColor Gray; return $true }
    $ffmpegPath = $null
    $pathDirs = $env:PATH -split ";"
    foreach ($dir in $pathDirs) {
        $testPath = Join-Path $dir "ffmpeg.exe"
        if (Test-Path $testPath) { $ffmpegPath = $testPath; break }
    }
    if (-not $ffmpegPath) {
        $possiblePaths = @(
            "$env:LOCALAPPDATA\Programs\ffmpeg\bin\ffmpeg.exe",
            "$env:ProgramFiles\ffmpeg\bin\ffmpeg.exe"
        )
        foreach ($path in $possiblePaths) { if (Test-Path $path) { $ffmpegPath = $path; break } }
    }
    if (-not $ffmpegPath) {
        $otherPaths = @(
            "$env:ProgramFiles\VideoLAN\VLC\ffmpeg.exe",
            "$env:ProgramFiles\HandBrake\ffmpeg.exe"
        )
        foreach ($path in $otherPaths) { if (Test-Path $path) { $ffmpegPath = $path; break } }
    }
    if ($ffmpegPath) { Write-Host "  found: $ffmpegPath" -ForegroundColor Green; return $true }
    Write-Host "  downloading..." -ForegroundColor Yellow
    try {
        $url = "https://github.com/GyanD/codexffmpeg/releases/download/2024-01-15/ffmpeg-master-latest-win64-gpl.zip"
        $tempZip = "$env:TEMP\ffmpeg.zip"
        $installDir = "$env:LOCALAPPDATA\Programs\ffmpeg"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $tempZip -UseBasicParsing
        Expand-Archive -Path $tempZip -DestinationPath $installDir -Force
        $ffmpegDir = Get-ChildItem -Path $installDir -Directory | Where-Object { $_.Name -like "ffmpeg*" } | Select-Object -First 1
        if ($ffmpegDir) {
            $ffmpegBin = Join-Path $ffmpegDir.FullName "bin\ffmpeg.exe"
            if (Test-Path $ffmpegBin) {
                $binPath = Join-Path $ffmpegDir.FullName "bin"
                $env:PATH = "$binPath;$env:PATH"
                Write-Host "  installed: $ffmpegBin" -ForegroundColor Green
            }
        }
        Remove-Item $tempZip -Force -ErrorAction SilentlyContinue
        return $true
    } catch { Write-Host "  failed: $_" -ForegroundColor Red; return $false }
}

function Setup-VirtualEnvironment {
    param([bool]$Create)
    Write-Host "[3/7] venv..." -ForegroundColor Yellow
    if (-not $Create) { Write-Host "  skip" -ForegroundColor Gray; return $true }
    $venvPath = Join-Path $ProjectRoot "venv"
    if (Test-Path $venvPath) { Write-Host "  exists" -ForegroundColor Green }
    else { python -m venv $venvPath; Write-Host "  created" -ForegroundColor Green }
    return $true
}

function Install-PyTorch {
    param([string]$CUDAVersion)
    Write-Host "[4/7] PyTorch..." -ForegroundColor Yellow

    # Check if PyTorch is already installed and working
    try {
        $currentCuda = python -c "import torch; print(torch.version.cuda)" 2>$null
        if ($currentCuda) {
            Write-Host "  found CUDA $currentCuda" -ForegroundColor Green
            $testCuda = python -c "import torch; print(torch.cuda.is_available())" 2>$null
            if ($testCuda -eq "True") {
                Write-Host "  CUDA is available, skip install" -ForegroundColor Gray
                return $true
            }
        }
    } catch { }

    # Not installed or not working, install now
    $useCUDA = $CUDAVersion
    if ([string]::IsNullOrEmpty($useCUDA)) { $useCUDA = Get-CUDADSVersion }
    if ([string]::IsNullOrEmpty($useCUDA)) {
        Write-Host "  no CUDA, using CPU..." -ForegroundColor Yellow; $useCUDA = "cpu"
    } else { Write-Host "  CUDA: $useCUDA, installing..." -ForegroundColor Cyan }

    $torchInfo = Get-CompatibleCUDAVersion -SystemCUDAVersion $useCUDA
    if ($torchInfo) {
        Write-Host "  installing ($($torchInfo.desc))..." -ForegroundColor Cyan
        try {
            pip install torch torchaudio --index-url $torchInfo.url --extra-index-url https://download.pytorch.org/whl/$($torchInfo.pkg)
            $cudaVer = python -c "import torch; print(torch.version.cuda)" 2>$null
            if ($cudaVer) { Write-Host "  done (CUDA $cudaVer)" -ForegroundColor Green; return $true }
        } catch { Write-Host "  failed, fallback to CPU..." -ForegroundColor Yellow }
    }
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    Write-Host "  done (CPU)" -ForegroundColor Green
    return $true
}

function Install-Dependencies {
    Write-Host "[5/7] deps..." -ForegroundColor Yellow
    $req = Join-Path $ProjectRoot "requirements-windows.txt"
    if (-not (Test-Path $req)) { Write-Host "  $req not found" -ForegroundColor Red; return $false }
    pip install -r $req
    Write-Host "  done" -ForegroundColor Green
    return $true
}

function Install-Ctranslate2 {
    Write-Host "[5.5/7] ctranslate2..." -ForegroundColor Yellow
    # 重新安装 ctranslate2 以匹配 PyTorch CUDA 版本
    try {
        $cudaVersion = python -c "import torch; print(torch.version.cuda)" 2>$null
        if ($cudaVersion) {
            Write-Host "  detected CUDA $cudaVersion, reinstalling..." -ForegroundColor Cyan
            $pipArgs = "--extra-index-url https://download.pytorch.org/whl/cu${cudaVersion.Replace('.', '')}"
            pip uninstall ctranslate2 -y 2>$null | Out-Null
            pip install ctranslate2 $pipArgs 2>&1 | Out-Null
            Write-Host "  done" -ForegroundColor Green
        } else {
            Write-Host "  skip (CPU mode)" -ForegroundColor Gray
        }
    } catch {
        Write-Host "  skip" -ForegroundColor Gray
    }
    return $true
}

function Download-Models {
    Write-Host "[6/7] models..." -ForegroundColor Yellow

    # Whisper 模型
    python -c "from faster_whisper import WhisperModel; model = WhisperModel('large-v3', device='cpu', compute_type='int8')" 2>&1 | Out-Null
    Write-Host "  whisper done" -ForegroundColor Green

    if (Test-Path (Join-Path $ProjectRoot "src\emotion\emotion_recognizer.py")) {
        $modelDir = Join-Path $ProjectRoot "models\emotion"

        # 检查本地是否存在模型
        $hasModel = $false
        if (Test-Path $modelDir) {
            $snapshots = Get-ChildItem -Path $modelDir -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "*snapshots*" }
            if ($snapshots) { $hasModel = $true }
        }

        if ($hasModel) {
            Write-Host "  emotion done (cached)" -ForegroundColor Green
        } else {
            Write-Host "  downloading emotion model..." -ForegroundColor Cyan

            # 使用独立的 Python 脚本下载
            $downloadScript = Join-Path $ProjectRoot "download_model.py"
            if (Test-Path $downloadScript) {
                try {
                    $process = Start-Process -FilePath "python" -ArgumentList $downloadScript -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$env:TEMP\emotion_out.txt" -RedirectStandardError "$env:TEMP\emotion_err.txt"
                    if ($process.ExitCode -eq 0) {
                        Write-Host "  emotion done" -ForegroundColor Green
                    } else {
                        Write-Host "  emotion failed (exit code: $($process.ExitCode))" -ForegroundColor Red
                        $err = Get-Content "$env:TEMP\emotion_err.txt" -ErrorAction SilentlyContinue
                        if ($err) { Write-Host "    $err" -ForegroundColor Gray }
                    }
                } catch {
                    Write-Host "  emotion failed: $_" -ForegroundColor Red
                } finally {
                    Remove-Item "$env:TEMP\emotion_out.txt" -Force -ErrorAction SilentlyContinue
                    Remove-Item "$env:TEMP\emotion_err.txt" -Force -ErrorAction SilentlyContinue
                }
            } else {
                Write-Host "  emotion: download script not found" -ForegroundColor Yellow
            }
        }
    }

    return $true
}

function Test-Installation {
    Write-Host "[7/7] verify..." -ForegroundColor Yellow
    $tests = @(
        @{ name = "faster-whisper"; cmd = "from faster_whisper import WhisperModel" },
        @{ name = "silero-vad"; cmd = "import silero_vad" },
        @{ name = "torch"; cmd = "import torch" },
        @{ name = "rich"; cmd = "from rich import print" },
        @{ name = "soundfile"; cmd = "import soundfile" }
    )
    $ok = $true
    foreach ($t in $tests) {
        python -c $t.cmd 2>$null
        if ($LASTEXITCODE -eq 0) { Write-Host "  [$($t.name)] OK" -ForegroundColor Green }
        else { Write-Host "  [$($t.name)] FAIL" -ForegroundColor Red; $ok = $false }
    }
    return $ok
}

function Install-WhisperSTT {
    Write-Host "CUDA:" -ForegroundColor Cyan
    $detected = Get-CUDADSVersion
    if ($detected) { Write-Host "  $detected" } else { Write-Host "  none (CPU)" }
    Write-Host ""
    if (-not (Test-PythonVersion)) { exit 1 }
    Install-FFmpeg
    if ($UseVirtualEnv) { Setup-VirtualEnvironment -Create $true } else { Setup-VirtualEnvironment -Create $false }
    $cudaToUse = if ([string]::IsNullOrEmpty($ForceCUDAVersion)) { $detected } else { $ForceCUDAVersion }
    # Validate ForceCUDAVersion
    if (-not [string]::IsNullOrEmpty($ForceCUDAVersion) -and -not (Get-CompatibleCUDAVersion -SystemCUDAVersion $ForceCUDAVersion)) {
        Write-Host "  WARNING: Unknown CUDA version '$ForceCUDAVersion', using detected: $detected" -ForegroundColor Yellow
        $cudaToUse = $detected
    }
    Install-PyTorch -CUDAVersion $cudaToUse
    if (-not (Install-Dependencies)) { exit 1 }
    Install-Ctranslate2
    Download-Models
    if (Test-Installation) {
        Write-Host ""
        Write-Host "========================================" -ForegroundColor Green
        Write-Host "Installation Complete!" -ForegroundColor Green
        Write-Host "========================================" -ForegroundColor Green
        Write-Host "Usage: python src/transcribe.py <audio>" -ForegroundColor White
    }
}

Install-WhisperSTT
