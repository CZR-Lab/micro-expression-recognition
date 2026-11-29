@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\python.exe" (
  "%USERPROFILE%\miniconda3\python.exe" video_server.py
) else (
  python video_server.py
)
pause
