@echo off
setlocal
cd /d "%~dp0"
set "PATH=%~dp0runtime\Library\bin;%~dp0runtime;%~dp0runtime\Scripts;%PATH%"
set "PYTHONPATH=%~dp0deps;%~dp0torch_cpu;%~dp0source\dex-retargeting-3f56141bc8bd2760d5e452e382937269554ebb21\src"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
"%~dp0runtime\python.exe" -u %*
exit /b %errorlevel%
