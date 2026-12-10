@echo off
rem Double-click to update Vid2Tab to the latest version (needs the internet). Your sheets are not touched; if
rem anything goes wrong, Vid2Tab stays the old version.
rem PSModulePath is cleared so Windows PowerShell finds its own modules (not PowerShell 7's).
rem "goto :eof" ends it without reading on and keeps PowerShell's exit code ("exit /b" lost it).
rem All on one line: the update replaces this file while it runs, and cmd.exe reads a .bat file as it goes.
cd /d "%~dp0" & set "PSModulePath=" & powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0vid2tab.ps1" update %* & goto :eof
