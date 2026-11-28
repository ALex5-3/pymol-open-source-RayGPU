@echo off
rem GPU ray tracing test for PyMOL. Double-click this file.
cd /d "%~dp0"
set "PATH=%CD%\env;%CD%\env\Library\bin;%CD%\env\Scripts;%PATH%"
if not exist env\unpacked.txt (
  echo First start: preparing the bundled Python, this takes a minute...
  env\Scripts\conda-unpack.exe
  echo done> env\unpacked.txt
)
env\python.exe testing\raygpu_volunteer\volunteer_test.py %*
echo.
echo Finished. The report opens in Notepad now.
if exist testing\raygpu_volunteer\out\report.md start notepad testing\raygpu_volunteer\out\report.md
pause
