@echo off
setlocal EnableExtensions
title HandAnthro setup (Windows)

rem ===========================================================================
rem  HandAnthro - Windows setup and demo launcher
rem
rem  Double-click this file, or run it from Anaconda Prompt, Command Prompt,
rem  PowerShell, or Windows Terminal. It switches to its own folder before
rem  doing anything, so it works wherever the package was extracted, including
rem  when the ZIP extractor added an extra parent folder. Nothing to edit.
rem
rem    setup_windows.bat          install, verify, then ask before the sample run
rem    setup_windows.bat setup    install and verify only
rem    setup_windows.bat run      install, verify, and run the sample
rem    setup_windows.bat check    report the environment; install nothing
rem
rem  Add "nopause" as a second argument to skip the closing prompt, which is
rem  there so a double-clicked window does not vanish before you can read it.
rem ===========================================================================

set "ENV_NAME=handanthro"
set "OUT_DIR=..\handanthro_demo_outputs"

set "PAUSE_AT_END=1"
if /i "%~2"=="nopause" set "PAUSE_AT_END="
if /i "%~1"=="nopause" set "PAUSE_AT_END="

set "ACTION=%~1"
if /i "%ACTION%"=="nopause" set "ACTION="
if not defined ACTION set "ACTION=ask"
if /i "%ACTION%"=="ask"   goto :action_ok
if /i "%ACTION%"=="setup" goto :action_ok
if /i "%ACTION%"=="run"   goto :action_ok
if /i "%ACTION%"=="check" goto :action_ok
echo Unknown action "%ACTION%". Use one of: setup, run, check, or no argument.
goto :fail
:action_ok

rem --- 1. Work from this script's own folder, whatever the extracted path. ---
cd /d "%~dp0"

echo.
echo ===========================================================================
echo  HandAnthro - Windows setup
echo ===========================================================================
echo   Folder : %CD%
echo   Action : %ACTION%
echo.

rem --- 2. Confirm this really is the repository folder. ----------------------
if not exist "main.py"          goto :wrong_folder
if not exist "requirements.txt" goto :wrong_folder
if not exist "sample_input"     goto :wrong_folder
echo [1/6] Package files found: main.py, requirements.txt, sample_input.

rem  The extracted path must contain only ASCII characters, because OpenCV
rem  cannot open image files outside the system code page. cmd cannot test that
rem  reliably, so check_setup.py verifies it once Python is available.

rem --- 3. Locate a conda installation. ---------------------------------------
set "CONDA_ROOT="
set "CONDA_CMD="
for /f "delims=" %%P in ('where conda 2^>nul') do if not defined CONDA_CMD set "CONDA_CMD=%%P"
if defined CONDA_CMD call :root_from_exe "%CONDA_CMD%"
if not defined CONDA_ROOT if defined CONDA_EXE call :root_from_exe "%CONDA_EXE%"
if not defined CONDA_ROOT for %%R in (
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniconda3"
    "%USERPROFILE%\miniforge3"
    "%USERPROFILE%\mambaforge"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\miniconda3"
    "%LOCALAPPDATA%\miniforge3"
    "%LOCALAPPDATA%\Continuum\anaconda3"
    "%ProgramData%\anaconda3"
    "%ProgramData%\Miniconda3"
    "%ProgramData%\miniforge3"
    "%SystemDrive%\Anaconda3"
    "%SystemDrive%\Miniconda3"
  ) do if not defined CONDA_ROOT if exist "%%~R\Scripts\activate.bat" set "CONDA_ROOT=%%~R"

if not defined CONDA_ROOT goto :use_venv
echo [2/6] conda found: %CONDA_ROOT%

call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"
if errorlevel 1 goto :conda_broken

rem --- 5. Create or reuse the conda environment. -----------------------------
set "ENV_EXISTS="
for /f "usebackq tokens=1" %%E in (`conda env list 2^>nul`) do if /i "%%E"=="%ENV_NAME%" set "ENV_EXISTS=1"

if /i "%ACTION%"=="check" goto :report_conda
if defined ENV_EXISTS goto :env_ready

echo [3/6] Creating conda environment "%ENV_NAME%" with Python 3.10 ...
call conda create -n "%ENV_NAME%" -c conda-forge --override-channels python=3.10 pip -y
if errorlevel 1 goto :create_failed
goto :env_configure

:env_ready
echo [3/6] Reusing the existing conda environment "%ENV_NAME%".

:env_configure
call conda env config vars set PYTHONUTF8=1 -n "%ENV_NAME%" >nul 2>&1
call conda activate "%ENV_NAME%"
if errorlevel 1 goto :activate_failed
echo [4/6] Environment active: %CONDA_PREFIX%
goto :install

rem --- Fallback: no conda, so use a plain Python 3.10 virtual environment. ---
:use_venv
echo [2/6] No conda installation found; falling back to a Python 3.10 venv.
py -3.10 --version >nul 2>&1
if errorlevel 1 goto :no_python
if /i "%ACTION%"=="check" goto :report_venv
if exist "..\handanthro-env\Scripts\activate.bat" goto :venv_ready
echo [3/6] Creating a virtual environment in "..\handanthro-env" ...
py -3.10 -m venv "..\handanthro-env"
if errorlevel 1 goto :create_failed
goto :venv_activate
:venv_ready
echo [3/6] Reusing the existing virtual environment "..\handanthro-env".
:venv_activate
call "..\handanthro-env\Scripts\activate.bat"
if errorlevel 1 goto :activate_failed
echo [4/6] Environment active: %VIRTUAL_ENV%

rem --- 6. Install the pinned dependencies. -----------------------------------
:install
set "PYTHONUTF8=1"
echo.
echo [5/6] Installing the pinned dependencies from requirements.txt.
echo       This downloads roughly 2-3 GB of wheels and takes a while.
echo.
python -m pip install --upgrade pip
if errorlevel 1 goto :pip_failed
python -m pip install -r requirements.txt
if errorlevel 1 goto :pip_failed

echo.
echo [6/6] Verifying the installation.
python test_installation.py
python check_setup.py
echo.

if /i "%ACTION%"=="setup" goto :done_setup
if /i "%ACTION%"=="run"   goto :run_sample

:ask_run
echo The sample run downloads several gigabytes of model checkpoints the first
echo time and takes a few minutes per image on CPU.
set "REPLY="
set /p "REPLY=Run the sample now? [Y/n] "
if /i "%REPLY%"=="n"  goto :done_setup
if /i "%REPLY%"=="no" goto :done_setup

:run_sample
echo.
echo === A3: geometry-constrained refinement enabled ===========================
python main.py --input sample_input --output "%OUT_DIR%" --device cpu
if errorlevel 1 goto :run_failed
echo.
echo === A2: landmark corrections disabled =====================================
python main.py --input sample_input --output "%OUT_DIR%" --device cpu --no-pp
if errorlevel 1 goto :run_failed

echo.
echo ===========================================================================
echo  Done. Results were written to:
for %%D in ("%OUT_DIR%") do echo    %%~fD
echo ===========================================================================
goto :end

:done_setup
echo ===========================================================================
echo  Environment ready. To run the sample later, open this folder and run:
echo.
echo    setup_windows.bat run
echo ===========================================================================
goto :end

rem --- Reporting for the "check" action --------------------------------------
:report_conda
if defined ENV_EXISTS goto :report_conda_present
echo [3/6] conda environment "%ENV_NAME%": not created yet.
goto :report_done
:report_conda_present
echo [3/6] conda environment "%ENV_NAME%": present.
goto :report_done
:report_venv
if exist "..\handanthro-env\Scripts\activate.bat" goto :report_venv_present
echo [3/6] Virtual environment "..\handanthro-env": not created yet.
goto :report_done
:report_venv_present
echo [3/6] Virtual environment "..\handanthro-env": present.
:report_done
echo [4/6] check mode: nothing was installed and nothing was run.
goto :end

rem --- Helper: walk up from a conda executable to its installation root. -----
:root_from_exe
set "_D=%~dp1"
if "%_D%"=="" goto :eof
set "_D=%_D:~0,-1%"
:root_probe
if "%_D%"=="" goto :eof
if exist "%_D%\Scripts\activate.bat" goto :root_found
for %%Q in ("%_D%") do set "_P=%%~dpQ"
if "%_P%"=="" goto :eof
set "_P=%_P:~0,-1%"
if /i "%_P%"=="%_D%" goto :eof
set "_D=%_P%"
goto :root_probe
:root_found
set "CONDA_ROOT=%_D%"
goto :eof

rem --- Failure paths ---------------------------------------------------------
:wrong_folder
echo   ERROR: main.py, requirements.txt, or sample_input is missing here.
echo.
echo   This script must stay next to main.py, in the repository folder.
echo   If you moved it, put it back and run it again. If a ZIP download was
echo   only partly extracted, extract the whole archive and retry.
goto :fail

:conda_broken
echo   ERROR: found conda at "%CONDA_ROOT%" but could not initialise it.
echo   Open the Anaconda Prompt from the Start menu and run this script there.
goto :fail

:create_failed
echo   ERROR: could not create the environment. This is usually a network or
echo   disk-space problem. Check your connection and free space, then retry.
goto :fail

:activate_failed
echo   ERROR: could not activate the environment "%ENV_NAME%".
echo   Open the Anaconda Prompt from the Start menu and run this script there.
goto :fail

:pip_failed
echo   ERROR: dependency installation failed. Scroll up for the first pip error.
echo   Re-running this script resumes from the cached downloads.
goto :fail

:run_failed
echo   ERROR: the pipeline exited with an error. Scroll up for the message.
goto :fail

:no_python
echo   ERROR: no conda installation and no Python 3.10 were found.
echo.
echo   Install Miniconda from https://www.anaconda.com/download/success or
echo   Python 3.10 from https://www.python.org/downloads/windows/, then run
echo   this script again.
goto :fail

:fail
echo.
echo Setup did not complete.
if defined PAUSE_AT_END pause
exit /b 1

:end
if defined PAUSE_AT_END pause
exit /b 0
