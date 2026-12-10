"""Make a local Python stand-in for subprocess tests."""
import os
import sys


def python_stand_in(folder, script) -> str:
    if os.name == 'nt':
        runner = folder / 'python.cmd'
        runner.write_text(f'@"{sys.executable}" "{script}" %*\n@exit /b %ERRORLEVEL%\n',
                          encoding='utf-8', newline='\r\n')
    else:
        runner = folder / 'python'
        runner.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n',
                          encoding='utf-8', newline='\n')
        runner.chmod(0o755)
    return str(runner)
