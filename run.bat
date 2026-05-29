@echo off
setlocal

cd /d "%~dp0"

set "PYTHONDONTWRITEBYTECODE=1"
call :clean_project_pycache

where python >nul 2>nul
if errorlevel 1 (
    echo Python is not installed or not available in PATH.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 exit /b 1

python -m pip install --upgrade pip
if errorlevel 1 exit /b 1

python -c "from pathlib import Path; req=Path('requirements.txt').read_text(encoding='utf-8').splitlines(); filtered=[line for line in req if not line.strip().lower().startswith('torch')]; Path('%TEMP%/can_ids_requirements_no_torch.txt').write_text('\n'.join(filtered) + '\n', encoding='utf-8')"
if errorlevel 1 exit /b 1

python -m pip install --no-compile -r "%TEMP%\can_ids_requirements_no_torch.txt"
if errorlevel 1 exit /b 1

set "PYTHONPATH=%cd%;%PYTHONPATH%"

if "%~1"=="" (
    python -B main.py --dry-run
) else (
    python -B main.py %*
)

call :clean_project_pycache
endlocal
exit /b %errorlevel%

:clean_project_pycache
python -B -c "from pathlib import Path; import shutil; root=Path('.').resolve(); skip={'.venv', '.git'}; [shutil.rmtree(p, ignore_errors=True) for p in root.rglob('__pycache__') if not any(part in skip for part in p.relative_to(root).parts)]; [p.unlink() for p in root.rglob('*.pyc') if not any(part in skip for part in p.relative_to(root).parts)]" >nul 2>nul
exit /b 0
