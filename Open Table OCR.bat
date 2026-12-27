@echo off
cd /d "%~dp0"
python launch_table_ui.py
if errorlevel 1 pause
