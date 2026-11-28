$ErrorActionPreference = "Stop"

# Check that the virtual environment is active
if (-not $env:VIRTUAL_ENV) {
    Write-Error "Activate your virtual environment first."
    exit 1
}

# Detect the active Python executable
$python = (& python -c "import sys; print(sys.executable)").Trim()

# Detect the PySpark installation directory
$sparkHome = (& python -c "import pathlib, pyspark; print(pathlib.Path(pyspark.__file__).resolve().parent)").Trim()

# Verify the installation
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error "Python executable not found."
    exit 1
}

if (-not (Test-Path -LiteralPath "$sparkHome\bin")) {
    Write-Error "PySpark bin folder not found."
    exit 1
}

# Configure Spark for this PowerShell session
$env:PYSPARK_PYTHON = $python
$env:PYSPARK_DRIVER_PYTHON = $python
$env:SPARK_HOME = $sparkHome

Write-Host "Spark environment configured successfully!" -ForegroundColor Green
Write-Host "Python: $python"
Write-Host "Spark home: $sparkHome"
