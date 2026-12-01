@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "NEREZA_WHISPER_MODEL=small"
set "NEREZA_WHISPER_DEVICE=cpu"
set "NEREZA_WHISPER_COMPUTE=int8"
set "NEREZA_PIPER_MODEL=ru_RU-dmitri-medium.onnx"

powershell -NoProfile -Command "$c = Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue; if (-not $c) { Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Minimized }"
timeout /t 2 /nobreak >nul

start "Nereza Backend" cmd /k "python server.py"
timeout /t 2 /nobreak >nul

start "" "http://127.0.0.1:8000/"
start "" "http://127.0.0.1:8000/settings.html"