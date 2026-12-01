@echo off
REM ======================================================================
REM  Online Shopper Purchase Prediction - one click runner (Windows)
REM  Double-click this file. The first time it sets everything up.
REM  Optional argument for automation: 1 = notebook, 2 = quick run, 3 = full run
REM ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title Online Shopper Purchase Prediction
if "%VENV_DIR%"=="" set "VENV_DIR=.venv"
set "PY=%VENV_DIR%\Scripts\python.exe"
set "ARG=%~1"

echo ==============================================================
echo   Online Shopper Purchase Prediction  -  ML course project
echo   Ahmad Raza Hassan (70148590)  and  Abdul Rehman Ch (70149114)
echo ==============================================================

if exist "%PY%" goto check_packages
echo.
echo [setup] First time only: creating a Python environment in %VENV_DIR% ...
where py >nul 2>nul
if %errorlevel%==0 (py -3 -m venv "%VENV_DIR%") else (python -m venv "%VENV_DIR%")
if not exist "%PY%" goto no_python

:check_packages
"%PY%" -c "import sklearn, xgboost, shap, nbclient, notebook" >nul 2>nul
if %errorlevel%==0 goto menu
echo.
echo [setup] Installing the required libraries (first time only, a few minutes) ...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r Code\requirements.txt
if errorlevel 1 goto install_failed

:menu
if not "%ARG%"=="" (set "CHOICE=%ARG%" & goto dispatch)
echo.
echo   1  Open the notebook in Jupyter     (for the demo or the viva)
echo   2  Quick run of the whole project   (about 3 to 4 minutes, uses saved tuning)
echo   3  Full run including tuning        (about 7 minutes or more)
echo   4  Exit
echo.
set "CHOICE="
set /p "CHOICE=Type 1, 2, 3 or 4 and press Enter: "

:dispatch
if "%CHOICE%"=="1" goto notebook
if "%CHOICE%"=="2" goto quick
if "%CHOICE%"=="3" goto full
goto end

:notebook
echo.
echo Opening Jupyter in your web browser. Keep this window open while you work;
echo close it when you are finished. In Jupyter use: Kernel ^> Restart ^& Run All.
"%PY%" -m jupyter notebook "Code\ML_Project.ipynb"
goto end

:quick
echo.
"%PY%" Code\Python_Files\run_notebook.py --mode quick
goto finished

:full
echo.
"%PY%" Code\Python_Files\run_notebook.py --mode full
goto finished

:finished
if errorlevel 1 (
  echo.
  echo The run stopped with an error. Please read the message above.
) else (
  echo.
  echo Done. All figures and tables were regenerated in the Results folder.
  echo Note: lines mentioning "joblib_memmapping ... KeyError" are harmless Windows clean-up messages.
)
goto end

:no_python
echo.
echo Python was not found on this computer.
echo Install Python 3.11 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during installation. Then run this file again.
goto end

:install_failed
echo.
echo Installing the libraries failed. Check the internet connection and run this file again.
goto end

:end
if "%ARG%"=="" pause
endlocal
