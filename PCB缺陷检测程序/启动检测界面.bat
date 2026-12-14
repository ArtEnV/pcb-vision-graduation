@echo off
rem ---------------------------------------------------------------
rem  PCB defect detection - GUI launcher.
rem  KEEP THIS FILE PURE ASCII. cmd.exe parses .bat with the OEM code
rem  page (cp936 here); UTF-8 Chinese text gets mis-decoded and can
rem  break the "( ... )" block parsing (that made v1 exit silently).
rem
rem  Flow: try detached start with pythonw (no console window).
rem        If no pythonw shows up after ~2s, fall back to console mode
rem        so the real error is visible instead of "nothing happens".
rem ---------------------------------------------------------------
chcp 65001 >nul
setlocal
set "HERE=%~dp0"
set "PYW=%HERE%.venv\Scripts\pythonw.exe"
set "PY=%HERE%.venv\Scripts\python.exe"
set "APP=%HERE%gui.py"

if not exist "%PYW%" if not exist "%PY%" goto :noenv

if not exist "%PYW%" goto :console

start "" /d "%HERE%" "%PYW%" "%APP%"
ping -n 3 127.0.0.1 >nul
tasklist /fi "imagename eq pythonw.exe" 2>nul | find /i "pythonw.exe" >nul
if not errorlevel 1 goto :done

echo.
echo [WARN] The window did not show up in detached mode.
echo        Starting in console mode so you can see any error message.
echo.
"%PY%" "%APP%"
echo.
echo [INFO] The program has exited. Read the message above.
pause
exit /b 0

:console
start "" /d "%HERE%" "%PY%" "%APP%"
exit /b 0

:noenv
echo.
echo [ERROR] Project environment not found: "%HERE%.venv"
echo Build it first:
echo     cd /d "%HERE%"
echo     python -m venv .venv
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://pypi.org/simple
echo.
pause
exit /b 1

:done
exit /b 0
