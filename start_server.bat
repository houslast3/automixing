@echo off
setlocal ENABLEEXTENSIONS ENABLEDELAYEDEXPANSION

REM Detect Python
where python >nul 2>nul
if errorlevel 1 (
  echo Python nao encontrado no PATH. Instale o Python 3.13 e tente novamente.
  pause
  exit /b 1
)

REM Change to script directory
cd /d "%~dp0"

REM Create venv if not exists
if not exist .venv (
  echo Criando ambiente virtual .venv ...
  python -m venv .venv
)

REM Activate venv
call .venv\Scripts\activate

REM Upgrade pip
python -m pip install --upgrade pip

REM Install deps
if exist requirements.txt (
  echo Instalando dependencias...
  pip install -r requirements.txt
) else (
  echo requirements.txt nao encontrado!
)

REM Start server
python run_server.py

endlocal