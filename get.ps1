# Keep settings inside this scope when pasted through Invoke-Expression.
& {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $ErrorActionPreference = 'Stop'
    $dir = if ($env:VID2TAB_GET_DIR) { $env:VID2TAB_GET_DIR } else { 'C:\Vid2Tab' }
    $dir = [System.IO.Path]::GetFullPath($dir)
    if (Get-Item -LiteralPath $dir -Force -ErrorAction SilentlyContinue) {
        Write-Host "Vid2Tab is already installed in $dir. To start it, use the Vid2Tab shortcut or double-click Vid2Tab.bat there."
        return
    }

    $temp = $null
    try {
        try {
            $parent = Split-Path -Parent $dir
            New-Item -ItemType Directory -Force -Path $parent | Out-Null
            $temp = Join-Path $parent ('.vid2tab-get.' + [Guid]::NewGuid().ToString('N'))
            New-Item -ItemType Directory -Path $temp | Out-Null
        } catch {
            Write-Host $_
            Write-Host "Could not create $dir (see above). Nothing was installed."
            return
        }

        Write-Host 'Downloading Vid2Tab ...'
        $zip = Join-Path $temp 'download.zip'
        try {
            if ($env:VID2TAB_GET_ZIP) {
                Copy-Item -LiteralPath $env:VID2TAB_GET_ZIP -Destination $zip
            } else {
                & curl.exe -LsSf -o $zip 'https://github.com/kevincoj/vid2tab/archive/refs/heads/main.zip'
                if ($LASTEXITCODE -ne 0) { throw 'curl.exe could not download the zip.' }
            }
        } catch {
            Write-Host 'Could not download Vid2Tab (no internet?). Nothing was installed.'
            return
        }

        try {
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            $unpacked = Join-Path $temp 'unpacked'
            [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $unpacked)
            $top = @(Get-ChildItem -LiteralPath $unpacked -Force)
            if ($top.Count -ne 1 -or -not $top[0].PSIsContainer -or
                -not (Test-Path -LiteralPath (Join-Path $top[0].FullName 'Vid2Tab.bat') -PathType Leaf) -or
                -not (Test-Path -LiteralPath (Join-Path $top[0].FullName 'vid2tab.ps1') -PathType Leaf)) {
                throw 'The zip does not hold the launchers in one folder.'
            }
        } catch {
            Write-Host 'The download is not a Vid2Tab zip. Nothing was installed.'
            return
        }
        try {
            Move-Item -LiteralPath $top[0].FullName -Destination $dir
        } catch {
            Write-Host $_
            Write-Host "Could not create $dir (see above). Nothing was installed."
            return
        }
    } finally {
        if ($temp -and (Test-Path -LiteralPath $temp)) {
            Remove-Item -Recurse -Force -LiteralPath $temp
        }
    }

    $folders = if ($env:VID2TAB_GET_SHORTCUTS) { @($env:VID2TAB_GET_SHORTCUTS) } else {
        @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))
    }
    foreach ($folder in $folders) {
        try {
            New-Item -ItemType Directory -Force -Path $folder | Out-Null
            $shell = New-Object -ComObject WScript.Shell
            $shortcut = $shell.CreateShortcut((Join-Path $folder 'Vid2Tab.lnk'))
            $shortcut.TargetPath = Join-Path $dir 'Vid2Tab.bat'
            $shortcut.WorkingDirectory = $dir
            $shortcut.Description = 'Start Vid2Tab'
            $icon = Join-Path $dir 'icons\vid2tab.ico'
            if (Test-Path -LiteralPath $icon -PathType Leaf) {
                $shortcut.IconLocation = "$icon,0"
            }
            $shortcut.Save()
        } catch {
            Write-Host "Note: could not create the Vid2Tab shortcut in $folder."
        }
    }

    if ($env:VID2TAB_GET_NO_START -ne '1') {
        try {
            Start-Process -FilePath (Join-Path $dir 'Vid2Tab.bat') -WorkingDirectory $dir
        } catch {
            Write-Host "Note: could not start Vid2Tab; double-click Vid2Tab.bat in $dir."
            return
        }
        Write-Host "Vid2Tab is installed in $dir. It is setting up and starting in a new window (a few minutes the first time). You can close this one. Next time, use the Vid2Tab shortcut on the Desktop or in the Start Menu."
    } else {
        Write-Host "Vid2Tab is installed in $dir. You can close this one. Next time, use the Vid2Tab shortcut on the Desktop or in the Start Menu."
    }
}
