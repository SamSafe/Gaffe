@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "GAFFE_PGDATA=%LOCALAPPDATA%\Gaffe\pgdata"
if not exist "%GAFFE_PGDATA%\PG_VERSION" goto serve
set "GAFFE_PGCTL=%ProgramFiles%\PostgreSQL\18\bin\pg_ctl.exe"
"%GAFFE_PGCTL%" -D "%GAFFE_PGDATA%" status >nul 2>&1
if not errorlevel 1 goto serve
"%GAFFE_PGCTL%" -D "%GAFFE_PGDATA%" -l "%LOCALAPPDATA%\Gaffe\postgres.log" -o "-p 55432 -h 127.0.0.1" -w start
if errorlevel 1 exit /b 1
:serve
".venv\Scripts\gaffe.exe" serve %*
exit /b %ERRORLEVEL%
