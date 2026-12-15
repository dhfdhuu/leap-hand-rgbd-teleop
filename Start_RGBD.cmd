@echo off
call "%~dp0run.cmd" rgbd_lab.py --live --port COM13
if errorlevel 1 pause
