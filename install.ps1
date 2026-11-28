# Install Jarvis into a virtual environment in this folder and build the web UI.
# Run it from PowerShell:  powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    $program, $rest = $args
    & $program @rest
    if ($LASTEXITCODE -ne 0) { throw "$program failed with exit code $LASTEXITCODE." }
}

$check = "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
$python = $null
foreach ($candidate in "py -3", "python", "python3") {
    $program, $options = $candidate.Split(" ")
    if (-not (Get-Command $program -ErrorAction SilentlyContinue)) { continue }
    try { & $program @options -c $check } catch { continue }
    if ($LASTEXITCODE -eq 0) { $python = $program; break }
}
if (-not $python) {
    throw "Jarvis needs Python 3.10 or newer. Get it from https://www.python.org/downloads/windows/"
}

Write-Host "Using $(& $python @options --version)"
Invoke-Checked $python @options -m venv .venv
$venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Invoke-Checked $venv -m pip install --quiet --upgrade pip
Invoke-Checked $venv -m pip install --quiet -e ".[all]"

# Set JARVIS_NO_VOICE_DOWNLOAD=1 to leave the voice out. A download that stops continues when Jarvis starts.
& (Join-Path $PSScriptRoot ".venv\Scripts\jarvis.exe") voice setup --auto
if ($LASTEXITCODE -ne 0) { Write-Host "The voice is not ready. Jarvis tries the download again when you start it." }

if (Get-Command npm.cmd -ErrorAction SilentlyContinue) {
    Push-Location web
    try {
        Invoke-Checked npm.cmd install --silent
        Invoke-Checked npm.cmd run build --silent
    } finally {
        Pop-Location
    }
} else {
    Write-Host "npm was not found, so the web UI and the desktop window are not built. The terminal UI works."
}

Write-Host ""
Write-Host "Done. Start with:"
Write-Host "  .venv\Scripts\Activate.ps1   # or call .venv\Scripts\jarvis.exe directly"
Write-Host "  jarvis providers    # see which models are ready"
Write-Host "  jarvis              # terminal UI"
Write-Host "  jarvis app          # desktop window"
