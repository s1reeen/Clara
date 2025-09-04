@echo off
setlocal ENABLEDELAYEDEXPANSION
cd /d "%~dp0"


REM === API ключи (только для этой сессии) ===
setx OPENAI_API_KEY "sk_649b6fd18066b28671c54698882625d5d88e9620de54bb37"
setx ELEVEN_API_KEY "sk_d00828dbf3f7a2baa964e1085fc48b772841ebad04ede3e3"
setx ELEVENLABS_API_KEY="sk_d00828dbf3f7a2baa964e1085fc48b772841ebad04ede3e3"




REM 1) Готовим виртуалку
if not exist ".venv" (
    echo Creating venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv
        goto :end
    )
)

echo Opening venv...
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate venv
    goto :end
)

REM 2) Зависимости для Python
echo Downloading dependencies...
python -m pip install --upgrade pip
if errorlevel 1 echo [WARN] Failed to upgrade pip
python -m pip install omegaconf sounddevice soundfile vosk PyQt5 torch requests psutil
if errorlevel 1 echo [WARN] Some deps failed to install

REM 3) Запускаем Ollama НЕ блокируя батник
echo Starting up Ollama ...
REM --- Вариант А: если ollama в PATH ---
REM start "Ollama" /MIN /B ollama serve
REM --- Вариант Б: если не в PATH — укажи полный путь ---
start "Ollama" /MIN "" "C:\Program Files\Ollama\ollama.exe" serve

REM 4) Ждём, пока Ollama поднимется на 11434 (до ~30 сек)
echo Waiting for Ollama to be ready...
for /l %%i in (1,1,30) do (
    >nul 2>&1 curl http://127.0.0.1:11434/api/tags
    if not errorlevel 1 (
        echo Ollama is ready.
        goto :run_klara
    )
    timeout /t 1 >nul
)
echo [WARN] Ollama did not respond in time, continuing anyway...

:run_klara
echo Starting up Klara ^<3 ...
python klara.py
if errorlevel 1 (
    echo [ERROR] Klara crashed or failed to start
)

:end
echo.
echo Done.
pause
