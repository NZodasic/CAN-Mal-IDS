# Windows setup script for CAN-IDS.
#
# Run from Command Prompt:
#   setup_windows.bat -DatasetPath "D:\datasets\road_multi_label.csv"
#
# Run a short training command after setup:
#   setup_windows.bat -DatasetPath "D:\datasets\road_multi_label.csv" -RunTraining -SingleScenario 10 -NumRounds 5

#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$DatasetPath = "",
    [string]$ProjectDataset = "datasets\road_multi_label.csv",
    [ValidateSet("cu118", "cu121", "cu124", "cu126", "cu128", "cpu")]
    [string]$TorchBackend = "cu128",
    [ValidateSet("3.10", "3.11", "3.12")]
    [string]$PythonVersion = "3.11",
    [switch]$SkipPythonInstall,
    [switch]$SkipCudaToolkit,
    [switch]$SkipVCRedist,
    [switch]$ForceRecreateVenv,
    [switch]$SkipDryRun,
    [switch]$RunTraining,
    [int]$SingleScenario = 0,
    [int]$NumRounds = 0
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Info {
    param([string]$Message)
    Write-Host "    $Message"
}

function Write-Warn {
    param([string]$Message)
    Write-Host "WARNING: $Message" -ForegroundColor Yellow
}

function Test-Command {
    param([string]$Name)
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [switch]$AllowFailure
    )

    Write-Info ("$FilePath " + ($Arguments -join " "))
    & $FilePath @Arguments
    $exitCode = $LASTEXITCODE
    if (($null -ne $exitCode) -and ($exitCode -ne 0) -and (-not $AllowFailure)) {
        throw "Command failed with exit code ${exitCode}: $FilePath $($Arguments -join ' ')"
    }
    return $exitCode
}

function Update-ProcessPath {
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = @($machinePath, $userPath) -join ";"

    $pythonFolder = "Python" + ($PythonVersion -replace "\.", "")
    $candidateRoots = @(
        (Join-Path $env:LocalAppData "Programs\Python\$pythonFolder"),
        (Join-Path $env:ProgramFiles $pythonFolder)
    )

    foreach ($root in $candidateRoots) {
        if (Test-Path $root) {
            $env:Path = "$root;$(Join-Path $root 'Scripts');$env:Path"
        }
    }
}

function Assert-Windows {
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
        throw "This setup script must be run on Windows."
    }
}

function Assert-Winget {
    if (-not (Test-Command "winget")) {
        throw "winget was not found. Install 'App Installer' from Microsoft Store, then run this script again."
    }
}

function Invoke-WingetInstall {
    param(
        [Parameter(Mandatory = $true)][string]$PackageId,
        [string]$Scope = ""
    )

    Assert-Winget
    $wingetArgs = @(
        "install",
        "--id", $PackageId,
        "-e",
        "--source", "winget",
        "--accept-source-agreements",
        "--accept-package-agreements",
        "--disable-interactivity",
        "--silent"
    )

    if ($Scope) {
        $scopedArgs = $wingetArgs + @("--scope", $Scope)
        Write-Info ("winget " + ($scopedArgs -join " "))
        & winget @scopedArgs
        $scopedExitCode = $LASTEXITCODE
        if ($scopedExitCode -eq 0) {
            Update-ProcessPath
            return
        }

        Write-Warn "winget install with --scope $Scope failed. Retrying without --scope."
    }

    Invoke-Native "winget" $wingetArgs | Out-Null
    Update-ProcessPath
}

function Find-Python {
    $versionArg = "-$PythonVersion"
    if (Test-Command "py") {
        $path = & py $versionArg -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $path -and (Test-Path $path.Trim())) {
            return $path.Trim()
        }
    }

    foreach ($cmd in @("python", "python3")) {
        if (Test-Command $cmd) {
            $probe = & $cmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}'); print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $probe.Count -ge 2 -and $probe[0].Trim() -eq $PythonVersion) {
                return $probe[1].Trim()
            }
        }
    }

    $pythonFolder = "Python" + ($PythonVersion -replace "\.", "")
    $candidates = @(
        (Join-Path $env:LocalAppData "Programs\Python\$pythonFolder\python.exe"),
        (Join-Path $env:ProgramFiles "$pythonFolder\python.exe")
    )

    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    return $null
}

function Ensure-Python {
    Write-Step "Checking Python $PythonVersion"
    Update-ProcessPath
    $pythonExe = Find-Python

    if ($pythonExe) {
        Write-Info "Using Python: $pythonExe"
        return $pythonExe
    }

    if ($SkipPythonInstall) {
        throw "Python $PythonVersion was not found and -SkipPythonInstall was set."
    }

    Write-Info "Installing Python $PythonVersion with winget."
    Invoke-WingetInstall -PackageId "Python.Python.$PythonVersion" -Scope "user"

    $pythonExe = Find-Python
    if (-not $pythonExe) {
        throw "Python $PythonVersion was installed but could not be found in this shell. Open a new CMD and rerun setup_windows.bat."
    }

    Write-Info "Using Python: $pythonExe"
    return $pythonExe
}

function Ensure-VCRedist {
    if ($SkipVCRedist) {
        Write-Info "Skipping Microsoft Visual C++ Redistributable."
        return
    }

    Write-Step "Installing Microsoft Visual C++ Redistributable"
    Invoke-WingetInstall -PackageId "Microsoft.VCRedist.2015+.x64"
}

function Get-NvidiaGpuNames {
    try {
        $gpus = Get-CimInstance Win32_VideoController |
            Where-Object { $_.Name -match "NVIDIA" } |
            Select-Object -ExpandProperty Name
        return @($gpus)
    }
    catch {
        return @()
    }
}

function Ensure-CudaToolkit {
    if ($SkipCudaToolkit -or $TorchBackend -eq "cpu") {
        Write-Info "Skipping full CUDA Toolkit install."
        return
    }

    Write-Step "Checking NVIDIA CUDA Toolkit"
    $gpuNames = Get-NvidiaGpuNames
    if ($gpuNames.Count -eq 0) {
        Write-Warn "No NVIDIA GPU was detected through Windows video controllers. PyTorch will still be installed for $TorchBackend, but CUDA may not be usable."
        return
    }

    Write-Info ("Detected NVIDIA GPU: " + ($gpuNames -join ", "))

    if (Test-Command "nvidia-smi") {
        Invoke-Native "nvidia-smi" @("--query-gpu=name,driver_version", "--format=csv") -AllowFailure | Out-Null
    }
    else {
        Write-Warn "nvidia-smi was not found. CUDA Toolkit can install NVIDIA CUDA components, but a current NVIDIA driver is still required."
    }

    if (Test-Command "nvcc") {
        Invoke-Native "nvcc" @("--version") -AllowFailure | Out-Null
        return
    }

    Write-Info "Installing NVIDIA CUDA Toolkit with winget. This is large and can take several minutes."
    Write-Warn "If this step fails, rerun CMD as Administrator and try again."
    Invoke-WingetInstall -PackageId "Nvidia.CUDA"

    if (Test-Command "nvcc") {
        Invoke-Native "nvcc" @("--version") -AllowFailure | Out-Null
    }
    else {
        Write-Warn "CUDA Toolkit installed, but nvcc is not visible in this CMD yet. Open a new CMD after setup if you need nvcc."
    }
}

function Ensure-Venv {
    param([Parameter(Mandatory = $true)][string]$PythonExe)

    Write-Step "Creating Python virtual environment"
    $venvDir = Join-Path $RepoRoot ".venv"
    $venvPython = Join-Path $venvDir "Scripts\python.exe"

    if ($ForceRecreateVenv -and (Test-Path $venvDir)) {
        Write-Info "Removing existing .venv."
        Remove-Item $venvDir -Recurse -Force
    }

    if (-not (Test-Path $venvPython)) {
        Invoke-Native $PythonExe @("-m", "venv", $venvDir) | Out-Null
    }

    if (-not (Test-Path $venvPython)) {
        throw "Virtual environment was not created correctly: $venvPython"
    }

    Invoke-Native $venvPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel") | Out-Null
    return $venvPython
}

function Install-PythonDependencies {
    param([Parameter(Mandatory = $true)][string]$VenvPython)

    Write-Step "Installing PyTorch backend: $TorchBackend"
    $torchIndex = "https://download.pytorch.org/whl/$TorchBackend"
    Invoke-Native $VenvPython @("-m", "pip", "install", "--upgrade", "--index-url", $torchIndex, "torch") | Out-Null

    Write-Step "Installing project Python packages"
    $requirementsPath = Join-Path $RepoRoot "requirements.txt"
    if (-not (Test-Path $requirementsPath)) {
        throw "requirements.txt was not found at $requirementsPath"
    }

    $tempRequirements = Join-Path $env:TEMP ("can_ids_requirements_no_torch_{0}.txt" -f ([Guid]::NewGuid().ToString("N")))
    try {
        Get-Content $requirementsPath |
            Where-Object { $_ -notmatch "^\s*torch(\s|[<>=!~].*)?$" } |
            Set-Content -Path $tempRequirements -Encoding ASCII

        Invoke-Native $VenvPython @("-m", "pip", "install", "--upgrade", "--no-compile", "-r", $tempRequirements) | Out-Null
    }
    finally {
        if (Test-Path $tempRequirements) {
            Remove-Item $tempRequirements -Force
        }
    }
}

function Install-Dataset {
    Write-Step "Checking dataset"
    $targetDataset = Join-Path $RepoRoot $ProjectDataset
    $targetDir = Split-Path $targetDataset -Parent
    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null

    if ($DatasetPath) {
        $sourceDataset = Resolve-Path $DatasetPath
        Write-Info "Copying dataset from $sourceDataset"
        Copy-Item -Path $sourceDataset -Destination $targetDataset -Force
    }

    if (Test-Path $targetDataset) {
        $sizeMb = [Math]::Round((Get-Item $targetDataset).Length / 1MB, 2)
        Write-Info "Dataset ready: $targetDataset (${sizeMb} MB)"
    }
    else {
        Write-Warn "Dataset not found at $targetDataset. main.py will generate synthetic data unless you pass -DatasetPath."
    }
}

function Test-Torch {
    param([Parameter(Mandatory = $true)][string]$VenvPython)

    Write-Step "Verifying Python, PyTorch, and CUDA visibility"
    Invoke-Native $VenvPython @(
        "-c",
        "import sys, torch; print('python=' + sys.version.split()[0]); print('torch=' + torch.__version__); print('torch_cuda_runtime=' + str(torch.version.cuda)); print('cuda_available=' + str(torch.cuda.is_available())); print('gpu=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))"
    ) | Out-Null
}

function Invoke-ProjectCommand {
    param([Parameter(Mandatory = $true)][string]$VenvPython)

    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONPATH = "$RepoRoot;$env:PYTHONPATH"
    $mainPath = Join-Path $RepoRoot "main.py"

    if ($RunTraining) {
        Write-Step "Running training command"
        $trainingArgs = @("-B", $mainPath)
        if ($SingleScenario -ne 0) {
            if (@(10, 20, 50) -notcontains $SingleScenario) {
                throw "-SingleScenario must be 10, 20, or 50."
            }
            $trainingArgs += @("--single-scenario", [string]$SingleScenario)
        }
        if ($NumRounds -gt 0) {
            $trainingArgs += @("--num-rounds", [string]$NumRounds)
        }
        Invoke-Native $VenvPython $trainingArgs | Out-Null
        return
    }

    if (-not $SkipDryRun) {
        Write-Step "Running project dry run"
        Invoke-Native $VenvPython @("-B", $mainPath, "--dry-run") | Out-Null
    }
}

Assert-Windows

if ($RunTraining -and $SkipDryRun) {
    Write-Info "-SkipDryRun is ignored because -RunTraining was provided."
}

$RepoRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
Set-Location $RepoRoot
Write-Step "CAN-IDS Windows setup"
Write-Info "Project root: $RepoRoot"

$pythonExe = Ensure-Python
Ensure-VCRedist
Ensure-CudaToolkit
$venvPython = Ensure-Venv -PythonExe $pythonExe
Install-PythonDependencies -VenvPython $venvPython
Install-Dataset
Test-Torch -VenvPython $venvPython
Invoke-ProjectCommand -VenvPython $venvPython

Write-Step "Setup complete"
Write-Host "Use this CMD command for later runs:" -ForegroundColor Green
Write-Host "  .venv\Scripts\python.exe -B main.py --single-scenario 10 --num-rounds 5"
