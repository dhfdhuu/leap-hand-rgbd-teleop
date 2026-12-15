@echo off
call "%~dp0run.cmd" rgbd_lab.py --control-preview
if errorlevel 1 pause
