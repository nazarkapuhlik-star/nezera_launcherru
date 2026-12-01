@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

title Nereza — Установка Python 3.14.10, pip 26.2.2 и зависимостей
cd /d "%~dp0"

set "PYTHON_TARGET_VER=3.14.10"
set "PYTHON_INSTALLER_URL=https://www.python.org/ftp/python/3.14.10/python-3.14.10-amd64.exe"
set "PYTHON_INSTALLER_FILE=%TEMP%\python-3.14.10-amd64.exe"
set "PIP_TARGET_VER=26.2.2"
set "PIPER_VOICE=ru_RU-dmitri-medium"
set "OLLAMA_MODEL=dzgg/Qwen3.5-Uncensored-HauhauCS-Aggressive:4b"

echo ============================================================
echo   NEREZA — ПОЭТАПНАЯ УСТАНОВКА БИБЛИОТЕК И ГОЛОСОВ
echo   Целевые версии: Python %PYTHON_TARGET_VER%, pip %PIP_TARGET_VER%
echo   Рабочая папка: %cd%
echo ============================================================
echo.

:MENU
echo Выберите режим установки:
echo   [1] Полная установка поэтапно (все шаги по очереди) (ENG: Install All)
echo   [2] Шаг 1: Установка Python %PYTHON_TARGET_VER% и pip %PIP_TARGET_VER%
echo   [3] Шаг 2: Базовые аудио и парсинг (numpy, sounddevice, soundfile, av, bs4)
echo   [4] Шаг 3: Распознавание речи — Faster-Whisper (STT)
echo   [5] Шаг 4: Синтез речи — Piper TTS + голос %PIPER_VOICE%
echo   [6] Шаг 5: Проверка Ollama и модели %OLLAMA_MODEL% (опционально)
echo   [0] Выход
echo.
set /p "CHOICE=Введите номер пункта [1]: "
if "%CHOICE%"=="" set "CHOICE=1"

if "%CHOICE%"=="1" goto RUN_ALL
if "%CHOICE%"=="2" goto STEP_1_ONLY
if "%CHOICE%"=="3" goto STEP_2_ONLY
if "%CHOICE%"=="4" goto STEP_3_ONLY
if "%CHOICE%"=="5" goto STEP_4_ONLY
if "%CHOICE%"=="6" goto STEP_5_ONLY
if "%CHOICE%"=="0" goto END
echo Неверный выбор, попробуйте снова.
echo.
goto MENU

:RUN_ALL
call :STEP1_PYTHON_AND_PIP
if errorlevel 1 goto FAIL
echo.
call :STEP2_BASE_LIBS
if errorlevel 1 goto FAIL
echo.
call :STEP3_WHISPER
if errorlevel 1 goto FAIL
echo.
call :STEP4_PIPER_AND_VOICE
if errorlevel 1 goto FAIL
echo.
call :STEP5_OLLAMA_CHECK
echo.
goto SUCCESS

:STEP_1_ONLY
call :STEP1_PYTHON_AND_PIP
if errorlevel 1 goto FAIL
goto PAUSE_MENU

:STEP_2_ONLY
call :STEP1_PYTHON_AND_PIP
if errorlevel 1 goto FAIL
call :STEP2_BASE_LIBS
if errorlevel 1 goto FAIL
goto PAUSE_MENU

:STEP_3_ONLY
call :STEP1_PYTHON_AND_PIP
if errorlevel 1 goto FAIL
call :STEP3_WHISPER
if errorlevel 1 goto FAIL
goto PAUSE_MENU

:STEP_4_ONLY
call :STEP1_PYTHON_AND_PIP
if errorlevel 1 goto FAIL
call :STEP4_PIPER_AND_VOICE
if errorlevel 1 goto FAIL
goto PAUSE_MENU

:STEP_5_ONLY
call :STEP5_OLLAMA_CHECK
goto PAUSE_MENU

:: ============================================================
:: ШАГ 1: УСТАНОВКА PYTHON 3.14.10 И PIP 26.2.2
:: ============================================================
:STEP1_PYTHON_AND_PIP
echo ------------------------------------------------------------
echo [Шаг 1/5] Установка Python %PYTHON_TARGET_VER% и pip %PIP_TARGET_VER%...
echo ------------------------------------------------------------
set "PY_CMD="
call :DETECT_TARGET_PYTHON

if "%PY_CMD%"=="" (
    echo Python %PYTHON_TARGET_VER% не найден. Пробую установить через winget...
    where winget >nul 2>nul
    if !errorlevel!==0 (
        winget install -e --id Python.Python.3.14 -v %PYTHON_TARGET_VER% --accept-package-agreements --accept-source-agreements
        if !errorlevel! neq 0 (
            winget install -e --id Python.Python.3.14 --accept-package-agreements --accept-source-agreements
        )
        call :REFRESH_PATH
        call :DETECT_TARGET_PYTHON
    )
)

if "%PY_CMD%"=="" (
    echo Скачиваю официальный установщик Python %PYTHON_TARGET_VER%...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%PYTHON_INSTALLER_URL%' -OutFile '%PYTHON_INSTALLER_FILE%'"
    if !errorlevel! neq 0 (
        echo [ОШИБКА] Не удалось скачать установщик Python %PYTHON_TARGET_VER%.
        exit /b 1
    )

    echo Запускаю тихую установку Python %PYTHON_TARGET_VER%...
    "%PYTHON_INSTALLER_FILE%" /passive InstallAllUsers=0 PrependPath=1 Include_test=0 Include_pip=1
    if !errorlevel! neq 0 (
        echo [ОШИБКА] Установка Python %PYTHON_TARGET_VER% завершилась с ошибкой.
        exit /b 1
    )

    del /q "%PYTHON_INSTALLER_FILE%" >nul 2>nul
    call :REFRESH_PATH
    call :DETECT_TARGET_PYTHON
)

if "%PY_CMD%"=="" (
    echo [ОШИБКА] Python %PYTHON_TARGET_VER% не обнаружен после установки.
    echo Перезапустите окно терминала или проверьте установку Python вручную.
    exit /b 1
)

echo Используется интерпретатор:
%PY_CMD% --version

echo Обновляю pip до версии %PIP_TARGET_VER%...
%PY_CMD% -m pip install --upgrade "pip==%PIP_TARGET_VER%" setuptools wheel
if errorlevel 1 (
    echo [ОШИБКА] Не удалось установить pip %PIP_TARGET_VER%.
    exit /b 1
)

%PY_CMD% -m pip --version
echo [OK] Шаг 1 завершён (Python %PYTHON_TARGET_VER% и pip %PIP_TARGET_VER% готовы).
exit /b 0

:DETECT_TARGET_PYTHON
set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    for /f "tokens=*" %%V in ('py -3.14 --version 2^>nul') do (
        echo %%V | findstr /C:"3.14.10" >nul
        if !errorlevel!==0 set "PY_CMD=py -3.14"
    )
)
if "%PY_CMD%"=="" (
    if exist "%LocalAppData%\Programs\Python\Python314\python.exe" (
        for /f "tokens=*" %%V in ('"%LocalAppData%\Programs\Python\Python314\python.exe" --version 2^>nul') do (
            echo %%V | findstr /C:"3.14.10" >nul
            if !errorlevel!==0 set "PY_CMD=\"%LocalAppData%\Programs\Python\Python314\python.exe\""
        )
    )
)
if "%PY_CMD%"=="" (
    where python >nul 2>nul
    if %errorlevel%==0 (
        for /f "tokens=*" %%V in ('python --version 2^>nul') do (
            echo %%V | findstr /C:"3.14.10" >nul
            if !errorlevel!==0 set "PY_CMD=python"
        )
    )
)
exit /b 0

:REFRESH_PATH
for /f "tokens=2*" %%A in ('reg query "HKCU\Environment" /v Path 2^>nul') do set "USER_PATH=%%B"
for /f "tokens=2*" %%A in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v Path 2^>nul') do set "SYS_PATH=%%B"
set "PATH=%USER_PATH%;%SYS_PATH%;%LocalAppData%\Programs\Python\Python314;%LocalAppData%\Programs\Python\Python314\Scripts;%PATH%"
exit /b 0

:: ============================================================
:: ШАГ 2: БАЗОВЫЕ БИБЛИОТЕКИ АУДИО И ВЕБ-ПАРСИНГА
:: ============================================================
:STEP2_BASE_LIBS
echo ------------------------------------------------------------
echo [Шаг 2/5] Установка numpy, sounddevice, soundfile, av, beautifulsoup4...
echo ------------------------------------------------------------
%PY_CMD% -m pip install --upgrade numpy sounddevice soundfile av==18.1.0 beautifulsoup4
if errorlevel 1 (
    echo [ОШИБКА] Ошибка при установке базовых библиотек.
    exit /b 1
)
echo [OK] Шаг 2 завершён.
exit /b 0

:: ============================================================
:: ШАГ 3: FASTER-WHISPER (ЛОКАЛЬНЫЙ STT)
:: ============================================================
:STEP3_WHISPER
echo ------------------------------------------------------------
echo [Шаг 3/5] Установка faster-whisper (и зависимостей ctranslate2/tokenizers/huggingface_hub)...
echo ------------------------------------------------------------
%PY_CMD% -m pip install --upgrade faster-whisper
if errorlevel 1 (
    echo [ОШИБКА] Ошибка при установке faster-whisper.
    exit /b 1
)
echo [OK] Шаг 3 завершён.
exit /b 0

:: ============================================================
:: ШАГ 4: PIPER TTS + СКАЧИВАНИЕ ГОЛОСА
:: ============================================================
:STEP4_PIPER_AND_VOICE
echo ------------------------------------------------------------
echo [Шаг 4/5] Установка piper-tts и загрузка голоса %PIPER_VOICE%...
echo ------------------------------------------------------------
%PY_CMD% -m pip install --upgrade piper-tts
if errorlevel 1 (
    echo [ОШИБКА] Ошибка при установке piper-tts.
    exit /b 1
)

echo Скачивание голосовой модели %PIPER_VOICE% в текущую папку...
%PY_CMD% -m piper.download_voices --download-dir "%cd%" %PIPER_VOICE%
if errorlevel 1 (
    echo [ПРЕДУПРЕЖДЕНИЕ] Автозагрузка через piper.download_voices вернула ошибку.
    echo Проверьте подключение к сети или скачайте %PIPER_VOICE%.onnx и %PIPER_VOICE%.onnx.json вручную в "%cd%".
) else (
    echo [OK] Голос %PIPER_VOICE% загружен.
)

echo [OK] Шаг 4 завершён.
exit /b 0

:: ============================================================
:: ШАГ 5: ПРОВЕРКА OLLAMA И МОДЕЛИ (ОПЦИОНАЛЬНО)
:: ============================================================
:STEP5_OLLAMA_CHECK
echo ------------------------------------------------------------
echo [Шаг 5/5] Проверка Ollama и модели %OLLAMA_MODEL%...
echo ------------------------------------------------------------
where ollama >nul 2>nul
if %errorlevel% neq 0 (
    echo [ИНФО] Команда 'ollama' не найдена в PATH.
    echo Если Ollama ещё не установлена, установите её с https://ollama.com
    exit /b 0
)

ollama list
echo.
set /p "PULL_MODEL=Скачать/проверить модель %OLLAMA_MODEL% через 'ollama pull'? [y/N]: "
if /i "%PULL_MODEL%"=="y" (
    ollama pull %OLLAMA_MODEL%
)
echo [OK] Шаг 5 завершён.
exit /b 0

:PAUSE_MENU
echo.
pause
echo.
goto MENU

:SUCCESS
echo ============================================================
echo   ВСЕ ЭТАПЫ УСПЕШНО ЗАВЕРШЕНЫ!
echo   Запуск сервера: %PY_CMD% server.py
echo   Интерфейс:      http://127.0.0.1:8000
echo   Настройки:      http://127.0.0.1:8000/settings.html
echo ============================================================
pause
goto END

:FAIL
echo.
echo ============================================================
echo   УСТАНОВКА ОСТАНОВЛЕНА ИЗ-ЗА ОШИБКИ НА ТЕКУЩЕМ ШАГЕ.
echo   Исправьте ошибку выше и перезапустите install_nereza.bat.
echo ============================================================
pause
goto END

:END
endlocal
exit /b 0