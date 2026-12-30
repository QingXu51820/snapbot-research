@echo off
setlocal
cd /d "%~dp0"

if not exist "dist\SNAP自动对战\SNAP自动对战.exe" (
  echo Launcher not found: dist\SNAP自动对战\SNAP自动对战.exe
  echo Build it with dotnet publish.
  pause
  exit /b 1
)

start "" "dist\SNAP自动对战\SNAP自动对战.exe"
exit /b 0
