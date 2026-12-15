@echo off
call "%~dp0run.cmd" app.py --live
if errorlevel 1 pause
