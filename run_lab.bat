@echo off
setlocal
REM Starts the AI Agents Lab app. Put this file next to app.py.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto novenv
echo Starting the app. Keep this window open while you use it.
echo Close this window or press Ctrl+C to stop it.
echo.
echo Open http://localhost:8501 in your browser if it does not open by itself.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
echo.
echo The app stopped.
pause
exit /b 0

:novenv
echo The virtual environment was not found in this folder.
echo Run setup_lab.bat first, then run this file again.
echo.
pause
exit /b 1
