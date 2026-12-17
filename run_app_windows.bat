@echo off
rem Team 25 - runs the churn app on this laptop (backup for the exam).
rem First run needs internet (installs the libraries, 2-3 minutes). After that it works offline.
cd /d "%~dp0"
set "ENV=%USERPROFILE%\team25_churn_env"

if not exist "%ENV%\Scripts\python.exe" (
    echo First run: creating a Python environment in %ENV% ...
    "%USERPROFILE%\anaconda3\python.exe" -m venv "%ENV%" || goto :error
    echo Installing streamlit, scikit-learn, pandas, numpy, joblib ...
    "%ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto :error
)

rem Skip Streamlit's first-run e-mail question
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" 2>nul
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

echo.
echo Starting the app. It opens in the browser at http://localhost:8501
echo Keep this window open. Close it to stop the app.
"%ENV%\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
pause
exit /b

:error
echo.
echo Something went wrong. Take a screenshot of this window and send it to Claude.
pause
