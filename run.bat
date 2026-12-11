@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)
if not exist ".env" (
    echo ERROR: .env file not found. Copy .env.example to .env and fill in your tokens first.
    exit /b 1
)
.venv\Scripts\python.exe -m bot.main
