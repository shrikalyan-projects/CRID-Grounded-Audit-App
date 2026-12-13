@echo off
title CRID-Grounded Audit Application
cd /d "%~dp0"
python -m streamlit run src\app\main.py
pause