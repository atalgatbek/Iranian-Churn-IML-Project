@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
for %%V in (3.14 3.13 3.12) do (
    py -%%V -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .venv || goto failed
        goto install
    )
)
python -c "import sys; sys.exit(not (312 <= sys.version_info.major*100+sys.version_info.minor <= 314))" >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.12, 3.13 or 3.14 and add it to PATH.
    goto failed
)
python -m venv .venv || goto failed
:install
if exist ".venv\installed.txt" (
    fc /b requirements.txt .venv\installed.txt >nul
    if not errorlevel 1 goto run
)
echo Installing dependencies. First launch requires internet.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y requirements.txt .venv\installed.txt >nul
:run
".venv\Scripts\python.exe" launch_relay.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Relay could not start. See the error above.
pause
exit /b 1
