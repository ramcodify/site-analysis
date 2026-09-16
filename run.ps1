# ==============================================================================
# BuildSight AI — Windows PowerShell Full Stack Launcher
# Runs Backend (FastAPI :8000) and Frontend (Vite :5173)
# ==============================================================================

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$BackendDir = Join-Path $ScriptDir "buildsight-ai\backend"
$FrontendDir = Join-Path $ScriptDir "buildsight-ai\frontend"

if (-not (Test-Path $BackendDir)) {
    $BackendDir = Join-Path $ScriptDir "backend"
    $FrontendDir = Join-Path $ScriptDir "frontend"
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "           🚀 Starting BuildSight AI Full Application             " -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

# 0. Check & Ensure Environment Configuration
$BackendEnv = Join-Path $BackendDir ".env"
$BackendEnvExample = Join-Path $BackendDir ".env.example"
if (-not (Test-Path $BackendEnv) -and (Test-Path $BackendEnvExample)) {
    Write-Host "  [i] Initializing backend/.env from .env.example..." -ForegroundColor Yellow
    Copy-Item $BackendEnvExample $BackendEnv
}

$FrontendEnv = Join-Path $FrontendDir ".env"
$FrontendEnvExample = Join-Path $FrontendDir ".env.example"
if (-not (Test-Path $FrontendEnv) -and (Test-Path $FrontendEnvExample)) {
    Write-Host "  [i] Initializing frontend/.env from .env.example..." -ForegroundColor Yellow
    Copy-Item $FrontendEnvExample $FrontendEnv
}

# 1. Virtual Environment & Backend Setup
$VenvPython = Join-Path $BackendDir "venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "  [i] Creating Python virtual environment..." -ForegroundColor Yellow
    python -m venv (Join-Path $BackendDir "venv")
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r (Join-Path $BackendDir "requirements.txt")
}

# 2. Frontend Setup
$NodeModules = Join-Path $FrontendDir "node_modules"
if (-not (Test-Path $NodeModules)) {
    Write-Host "  [i] Installing Frontend dependencies (npm install)..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

# 3. Start Backend & Frontend
Write-Host "  [1/2] Starting Backend API on http://localhost:8000 ..." -ForegroundColor Green
$backendProcess = Start-Process -FilePath $VenvPython -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload" -WorkingDirectory $BackendDir -PassThru

Write-Host "  [2/2] Starting Frontend UI on http://localhost:5173 ..." -ForegroundColor Green
Push-Location $FrontendDir
try {
    npm run dev -- --host 0.0.0.0 --port 5173
}
finally {
    Pop-Location
    if ($backendProcess -and -not $backendProcess.HasExited) {
        Write-Host "  🛑 Stopping Backend process..." -ForegroundColor Yellow
        Stop-Process -Id $backendProcess.Id -Force -ErrorAction SilentlyContinue
    }
}
