@echo off
REM Klik dua kali file ini untuk menjalankan dashboard PilahPintar di Windows
cd /d "%~dp0"
python -m pip install -r requirements.txt
python -m streamlit run app.py
pause
