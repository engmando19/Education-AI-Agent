@echo off
setlocal
REM One-time setup for the AI Agents Lab project. Needs Python 3.11.
REM Put this file next to app.py and double-click it.
cd /d "%~dp0"
echo ============================================
echo  AI Agents Lab - one-time setup
echo ============================================
echo.
py -3.11 --version >nul 2>&1
if errorlevel 1 goto nopy
goto run

:nopy
echo Python 3.11 was not found.
echo Install it first with this command:
echo     winget install -e --id Python.Python.3.11
echo Then close this window, open it again and run this file once more.
echo.
pause
exit /b 1

:run
echo Python found:
py -3.11 --version
echo.
echo [1/5] Rebuilding the virtual environment with Python 3.11...
if exist ".venv" rmdir /s /q ".venv"
py -3.11 -m venv .venv
call ".venv\Scripts\activate.bat"
echo [2/5] Upgrading pip...
python -m pip install --upgrade pip
echo [3/5] Installing CPU-only torch...
pip install torch --index-url https://download.pytorch.org/whl/cpu
echo [4/5] Installing the rest of the requirements...
pip install -r requirements.txt
echo [5/5] Creating the .env file...
if not exist ".env" copy ".env.example" ".env"
echo.
echo Checking the setup...
python scripts\check_setup.py
echo.
echo Done. Now double-click run_windows.bat to start the app.
echo.
pause
exit /b 0
