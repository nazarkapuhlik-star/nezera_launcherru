@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHONUTF8=1"

echo ==================================================
echo   Nereza: установка зависимостей Python
echo ==================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ОШИБКА] Python не найден в PATH. Установите Python и перезапустите скрипт.
    pause
    exit /b 1
)

echo [1/2] Установка av==18.1.0 и основных библиотек (STT, Piper TTS, аудио, парсинг)...
python -m pip install --upgrade pip
python -m pip install "av==18.1.0" faster-whisper piper-tts sounddevice soundfile numpy beautifulsoup4
if errorlevel 1 (
    echo [ОШИБКА] Ошибка при установке зависимостей.
    pause
    exit /b 1
)

echo.
echo [2/2] Проверка голоса Piper (ru_RU-dmitri-medium)...
if not exist "ru_RU-dmitri-medium.onnx" (
    echo Скачиваю голос ru_RU-dmitri-medium...
    python -m piper.download_voices ru_RU-dmitri-medium
) else (
    echo Голос ru_RU-dmitri-medium.onnx уже найден в папке проекта.
)

echo.
echo ==================================================
echo   Установка завершена.
echo ==================================================
pause