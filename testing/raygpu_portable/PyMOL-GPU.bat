@echo off
rem Starts the portable PyMOL with GPU ray tracing. Nothing is installed:
rem everything stays in this folder, and other PyMOL installs are not touched.
setlocal
set "HERE=%~dp0"
if not exist "%HERE%env\python.exe" (
  echo Please unzip the whole folder first ^(right-click the zip, Extract All^).
  pause
  exit /b 1
)
set PYTHONHOME=
set PYTHONPATH=
set PYMOL_PATH=
set PYMOL_DATA=
if not exist "%HERE%env\.unpacked" (
  echo First start: preparing PyMOL, this happens only once...
  "%HERE%env\Scripts\conda-unpack.exe" || (pause & exit /b 1)
  type nul > "%HERE%env\.unpacked"
)
set "PATH=%HERE%env;%HERE%env\Library\bin;%HERE%env\Scripts;%PATH%"
if "%~1"=="" (
  start "" "%HERE%env\pythonw.exe" -m pymol
) else (
  "%HERE%env\python.exe" -m pymol %*
)
