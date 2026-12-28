$ErrorActionPreference = 'Stop'
$trainingProject = Split-Path -Parent $PSScriptRoot
$dashboardAddress = 'http://127.0.0.1:8830/'
$dashboardRunning = $false
try {
    $dashboardState = Invoke-RestMethod -Uri ($dashboardAddress + 'api/status') -TimeoutSec 5
    $dashboardRunning = $dashboardState.application -eq 'football-vision-training'
} catch { }
if (-not $dashboardRunning) {
    $dashboardLogDirectory = Join-Path $trainingProject 'outputs/training-dashboard'
    New-Item -ItemType Directory -Path $dashboardLogDirectory -Force | Out-Null
    $dashboardPython = Join-Path $trainingProject '.venv/Scripts/python.exe'
    Start-Process -FilePath $dashboardPython -ArgumentList @('-u', 'scripts/training_dashboard.py', '--port', '8830') -WorkingDirectory $trainingProject -WindowStyle Hidden -RedirectStandardOutput (Join-Path $dashboardLogDirectory 'server.stdout.log') -RedirectStandardError (Join-Path $dashboardLogDirectory 'server.stderr.log') | Out-Null
    for ($dashboardAttempt = 0; $dashboardAttempt -lt 15; $dashboardAttempt++) {
        Start-Sleep -Milliseconds 1000
        try {
            $dashboardState = Invoke-RestMethod -Uri ($dashboardAddress + 'api/status') -TimeoutSec 5
            if ($dashboardState.application -eq 'football-vision-training') { break }
        } catch { }
    }
}
Start-Process $dashboardAddress
