param(
    [switch]$Dev
)

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python"
    exit 1
}

Write-Host "Starting CausalTwin AI Engine..." -ForegroundColor Cyan

if ($Dev) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; $Python -m uvicorn app.main:app --reload --port 8000"
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev"
    Write-Host "Dev servers started: Frontend http://localhost:5173 | Backend http://127.0.0.1:8000" -ForegroundColor Green
} else {
    Write-Host "Serving CausalTwin UI + API at http://127.0.0.1:8000" -ForegroundColor Green
    Set-Location (Join-Path $Root "backend")
    & $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
}
