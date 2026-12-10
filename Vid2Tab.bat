@echo off
rem Double-click to start Vid2Tab: it opens in your browser. The first start sets it up (a few minutes, needs the
rem internet). Keep this window open while you use Vid2Tab; close it to stop. Your sheets are in the "sheets" folder.
rem PSModulePath is cleared so Windows PowerShell finds its own modules (not PowerShell 7's).
rem "goto :eof" ends it without reading on and keeps PowerShell's exit code ("exit /b" lost it).
rem All on one line: an update may replace this file while it runs, and cmd.exe reads a .bat file as it goes.
cd /d "%~dp0" & set "PSModulePath=" & powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0vid2tab.ps1" start %* & goto :eof
