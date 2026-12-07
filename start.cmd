@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo 未检测到 uv。请根据 README 安装 uv 后重新运行。
    pause
    exit /b 1
)
if /i "%~1"=="neural" (
    uv run --locked --extra neural dspstudio
) else (
    uv run --locked dspstudio
)
if errorlevel 1 pause
