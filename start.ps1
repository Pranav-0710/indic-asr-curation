# One-step start on Windows. In PowerShell, from this folder:
#   powershell -ExecutionPolicy Bypass -File start.ps1
# Installs uv and ffmpeg if they are missing, then walks you through keys, audio and results.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Command($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Update-SessionPath {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
        [Environment]::GetEnvironmentVariable("Path", "User") + ";$env:USERPROFILE\.local\bin"
}

if (-not (Test-Command uv)) {
    Write-Host "Installing uv (installs Python and the project's packages)..."
    if (Test-Command winget) { winget install --id astral-sh.uv -e }
    else { powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" }
    Update-SessionPath
}
if (-not (Test-Command ffmpeg)) {
    Write-Host "Installing ffmpeg (reads every audio format)..."
    if (Test-Command winget) { winget install --id Gyan.FFmpeg -e }
    Update-SessionPath
}
foreach ($tool in "uv", "ffmpeg") {
    if (-not (Test-Command $tool)) {
        Write-Host "$tool is not available in this window yet. Install it, open a new PowerShell window and run start.ps1 again."
        exit 1
    }
}

Write-Host "Installing the project's packages (first time: a few minutes)..."
uv sync
uv run python -m curate start
