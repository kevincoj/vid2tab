# Vid2Tab on Windows: set up and start (Vid2Tab.bat), or update (Update Vid2Tab.bat). Windows PowerShell 5.1 or later.
#   vid2tab.ps1 start [options for python -m tabvid.web]      vid2tab.ps1 update [--zip FILE]
# Everything lives in this folder: uv and its Python in .uv\, the packages in .venv\, your sheets in sheets\.
# Nothing is installed system-wide and no admin rights are needed. The Mac uses install.sh and Vid2Tab.command.
# This script is read whole before it runs, so an update may replace it while it runs.

$ErrorActionPreference = 'Continue'
$Mode = if ($args.Count -gt 0) { [string]$args[0] } else { 'start' }
$Rest = @($args | Select-Object -Skip 1)

Set-Location -LiteralPath $PSScriptRoot
$Root = (Get-Location).Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Recover = Join-Path $Root '.update\recover.py'
$UvVersion = '0.13.8'
# The SHA-256 of uv-x86_64-pc-windows-msvc.zip 0.13.8 (the release's own .sha256): checked before uv ever runs.
$UvSha256 = '529e78a9cec6cd7e3e014f7ecd8bda0c113969d4ed0f2efeedb85c30943325b8'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root '.uv\python'
$env:UV_CACHE_DIR = Join-Path $Root '.uv\cache'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:PIP_CACHE_DIR = Join-Path $Root '.uv\cache\pip'

function Finish([int]$code) {
    if (-not $env:VID2TAB_NO_PAUSE) {
        Write-Host ''
        Read-Host 'Press Enter to close this window' | Out-Null
    }
    exit $code
}

function Fail([string]$text) {
    Write-Host ''
    Write-Host $text
    Finish 1
}

function PythonWorks {
    if (-not (Test-Path -LiteralPath $Python)) { return $false }
    & $Python -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' *> $null
    if ($LASTEXITCODE -ne 0) { return $false }
    & $Python -m pip --version *> $null
    return ($LASTEXITCODE -eq 0)
}

function RecoverUpdate {
    # An update that was interrupted (the PC switched off, a crash) is undone before anything reads the code.
    if ((Test-Path -LiteralPath $Recover) -and (Test-Path -LiteralPath $Python)) {
        Write-Host 'Finishing an interrupted update ...'
        & $Python $Recover --root $Root
        if ($LASTEXITCODE -ne 0) {
            Fail 'An interrupted update could not be undone yet (see above). Close other programs using this folder and start Vid2Tab again.'
        }
    }
}

function Sha1Prefix([byte[]]$bytes) {
    $sha1 = [System.Security.Cryptography.SHA1]::Create()
    $hex = -join ($sha1.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') })
    return $hex.Substring(0, 16)
}

# 1. The folder: OpenCV on Windows can't open paths with letters outside A-Z, so refuse before setting anything up.
if ($Root -match '[^\x00-\x7F]') {
    Fail ("Vid2Tab can't run from this folder, because its path has letters outside A-Z:`n  $Root`n" +
          "Move the whole Vid2Tab folder to a simple place such as C:\Vid2Tab and start it from there.")
}

# 2. Undo an interrupted update first.
RecoverUpdate

# 3. Python 3.13, provided by uv, in .uv\ and .venv\ (the same Python the pinned requirements were tested with).
if (-not (PythonWorks)) {
    $uv = Join-Path $Root '.uv\bin\uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) {
        Write-Host "Getting uv $UvVersion (it provides Python) ..."
        New-Item -ItemType Directory -Force -Path (Join-Path $Root '.uv\bin') | Out-Null
        $zip = Join-Path $Root '.uv\uv.zip'
        & curl.exe -LsSf -o $zip "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $zip)) {
            Fail 'Could not download uv (no internet?). Check the connection and start Vid2Tab again.'
        }
        $got = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower()
        if ($got -ne $UvSha256) {
            Remove-Item -LiteralPath $zip -Force
            Fail "The uv download is not the expected file (checksum $got), so it was not run. Try again later."
        }
        Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $Root '.uv\bin') -Force
        Remove-Item -LiteralPath $zip -Force
        if (-not (Test-Path -LiteralPath $uv)) { Fail 'Could not unpack uv (see above).' }
    }
    if (Test-Path -LiteralPath (Join-Path $Root '.venv')) {
        Write-Host 'The old .venv does not work; making a new one.'
        Remove-Item -LiteralPath (Join-Path $Root '.venv') -Recurse -Force
    }
    Write-Host 'Getting Python 3.13 and making .venv ...'
    & $uv venv --quiet --seed --python cpython-3.13-windows-x86_64-none (Join-Path $Root '.venv')
    if ($LASTEXITCODE -ne 0 -or -not (PythonWorks)) { Fail 'Could not make .venv with Python 3.13 (see above).' }
    RecoverUpdate
}

# 4. The requirements, only when they changed since the last install (the same stamp as install.sh and the updater).
$stamp = Join-Path $Root '.venv\.vid2tab-installed'
$previous = if (Test-Path -LiteralPath $stamp) { (Get-Content -LiteralPath $stamp -Raw).Trim() } else { '' }
$requirements = if ($previous.StartsWith('requirements-dev.txt ')) { 'requirements-dev.txt' } else { 'requirements.txt' }
[byte[]]$bytes = @()
foreach ($name in 'requirements.txt', 'requirements-dev.txt') {
    $path = Join-Path $Root $name
    if (Test-Path -LiteralPath $path) { $bytes += [System.IO.File]::ReadAllBytes($path) }
}
$wanted = "$requirements $(Sha1Prefix $bytes)"
if ($previous -ne $wanted) {
    Write-Host 'Installing the requirements (a few minutes the first time) ...'
    & $Python -m pip install --quiet --upgrade pip
    if ($LASTEXITCODE -ne 0) { Fail 'Could not update pip (no internet?).' }
    & $Python -m pip install --quiet -r (Join-Path $Root $requirements)
    if ($LASTEXITCODE -ne 0) { Fail 'Installing the requirements failed (see above).' }
    # No double quotes inside: Windows PowerShell 5.1 drops them from a native command's arguments.
    & $Python -c 'import subprocess; from tabvid.intake import ffmpeg_path; subprocess.run([ffmpeg_path(), ''-version''], check=True, capture_output=True)'
    if ($LASTEXITCODE -ne 0) { Fail 'FFmpeg does not run (see above). Delete the .venv folder and start Vid2Tab again.' }
    & $Python -m yt_dlp --version *> $null
    if ($LASTEXITCODE -ne 0) { Fail 'yt-dlp does not run (see above). Delete the .venv folder and start Vid2Tab again.' }
    [System.IO.File]::WriteAllText($stamp, "$wanted`n")
}

# 5a. Update: the updater stops this folder's running Vid2Tab itself, then swaps the code (docs in tabvid/update.py).
if ($Mode -eq 'update') {
    Write-Host 'Updating Vid2Tab (your sheets are not touched) ...'
    & $Python -m tabvid.update @Rest
    Finish $LASTEXITCODE
}

# 5b. Start: already running from this folder? Just open it in the browser.
if ($Rest.Count -eq 0) {
    $folder = [System.Text.Encoding]::UTF8.GetBytes($Root.ToLower())
    $sha1 = [System.Security.Cryptography.SHA1]::Create()
    $rootId = (-join ($sha1.ComputeHash($folder) | ForEach-Object { $_.ToString('x2') })).Substring(0, 12)
    foreach ($port in 8765..8784) {
        try {
            $hello = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/hello" -TimeoutSec 1 -ErrorAction Stop
            if ($hello.app -eq 'Vid2Tab' -and $hello.root_id -eq $rootId) {
                Write-Host "Vid2Tab is already running: opening http://127.0.0.1:$port/"
                Start-Process "http://127.0.0.1:$port/"
                exit 0
            }
        } catch { }
    }
}

Write-Host 'Starting Vid2Tab. Keep this window open while you use it; close it to stop Vid2Tab.'
$env:VID2TAB_LAUNCHER = '1'   # tells the app it can ask this window to update it (exit code 75)
& $Python -m tabvid.web @Rest
if ($LASTEXITCODE -eq 75) {
    # "Update" in the app: the app has exited, so no file is in use. Update here, then start the new launcher
    # (the page is already open in the browser and reconnects by itself). The updater writes the result.
    Write-Host ''
    Write-Host 'Updating Vid2Tab (your sheets are not touched) ...'
    $from = @()
    if ($env:VID2TAB_UPDATE_ZIP) { $from = @('--zip', $env:VID2TAB_UPDATE_ZIP) }   # tests: a local zip
    & $Python -m tabvid.update @from
    Write-Host ''
    Write-Host 'Starting Vid2Tab again ...'
    $again = @('start') + @($Rest | Where-Object { $_ -ne '--no-open' }) + @('--no-open')
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'vid2tab.ps1') @again
    exit $LASTEXITCODE
}
if ($LASTEXITCODE -ne 0) {
    Fail ('Vid2Tab stopped (see above). If an update just closed it, start Vid2Tab again. ' +
          'If it still does not start after an update, run Update Vid2Tab again.')
}
exit 0
