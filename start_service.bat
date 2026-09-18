@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "DIFY_START_EXIT=1"
set "DIFY_START_NO_PAUSE="
set "DIFY_INSTALL_REQUIRED="
if /i "%~1"=="--no-pause" set "DIFY_START_NO_PAUSE=1"

pushd "%~dp0"
if errorlevel 1 goto directory_error

echo ============================================================
echo Dify External Knowledge Service
echo ============================================================
echo Project: "%CD%"
echo.

if not exist "main.py" goto project_error
if not exist "requirements.txt" goto project_error
if exist ".env" goto environment
if defined DIFY_API_KEY if defined DASHSCOPE_API_KEY goto environment
if not exist ".env.example" goto project_error
copy /-Y ".env.example" ".env" >nul
if errorlevel 1 goto config_copy_error
echo [SETUP] Created .env from .env.example.
echo Edit .env and set DASHSCOPE_API_KEY and DIFY_API_KEY.
echo Then double-click start_service.bat again.
set "DIFY_START_EXIT=2"
goto finish

:environment
if exist ".venv\Scripts\python.exe" goto check_python
if exist ".venv" goto broken_environment
echo [SETUP] Creating .venv with Python 3.10 or newer...
py -3.12 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto create_py312
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto create_py
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto create_python
echo [ERROR] Python 3.10 or newer was not found. Python 3.12 is recommended.
echo Install Python with the launcher or Add Python to PATH enabled.
goto finish

:create_py312
py -3.12 -m venv .venv
goto environment_created

:create_py
py -3 -m venv .venv
goto environment_created

:create_python
python -m venv .venv

:environment_created
if errorlevel 1 goto environment_error
set "DIFY_INSTALL_REQUIRED=1"

:check_python
".venv\Scripts\python.exe" -c "import sys; print('Python:', sys.version.split()[0]); sys.exit(sys.version_info < (3, 10))"
if errorlevel 1 goto broken_environment
if defined DIFY_INSTALL_REQUIRED goto install_dependencies
".venv\Scripts\python.exe" -c "import fastapi, pydantic, uvicorn, dotenv, openai, httpx, numpy, yaml" >nul 2>&1
if not errorlevel 1 goto run_service

:install_dependencies
echo [SETUP] Installing runtime dependencies. Internet access is required.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto dependency_error

:run_service
echo.
echo Starting service using HOST and PORT from .env or environment variables.
echo Keep this window open. Press Ctrl+C to stop the service.
echo The listening address will appear in the server log below.
echo.
".venv\Scripts\python.exe" -u main.py
set "DIFY_START_EXIT=%ERRORLEVEL%"
echo.
if "%DIFY_START_EXIT%"=="0" goto stopped
echo [ERROR] Service exited with code %DIFY_START_EXIT%.
echo Check the error above, .env settings, and whether the port is already in use.
goto finish

:stopped
echo Service stopped.
goto finish

:project_error
echo [ERROR] Required project files are missing.
echo Keep this script in the project root alongside main.py and requirements.txt.
goto finish

:config_copy_error
echo [ERROR] Could not create .env. Check directory write permissions.
goto finish

:broken_environment
echo [ERROR] The existing .venv is incomplete or its Python version is unsupported.
echo Prepare a valid Python 3.10+ virtual environment in .venv, then run again.
echo Virtual environments copied from another machine may need to be recreated.
goto finish

:environment_error
echo [ERROR] Failed to create .venv. Check Python and directory write permissions.
goto finish

:dependency_error
echo [ERROR] Dependency installation failed. Check the pip output and network access.
echo After fixing the issue, run this script again.
goto finish

:finish
popd
if not defined DIFY_START_NO_PAUSE pause
exit /b %DIFY_START_EXIT%

:directory_error
echo [ERROR] Cannot open the project directory.
if not defined DIFY_START_NO_PAUSE pause
exit /b 1
