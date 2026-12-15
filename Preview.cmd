@echo off
call "%~dp0run.cmd" app.py
if errorlevel 1 pause
