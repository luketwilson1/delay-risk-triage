@echo off
cd /d "%~dp0\.."
".venv\Scripts\python.exe" -m streamlit run app/dashboard.py --server.headless=true --server.port=8501 --browser.gatherUsageStats=false
