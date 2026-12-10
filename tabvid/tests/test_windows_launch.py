"""Windows launchers and the updater's last words (W5b). The launchers themselves run only on the Windows CI's install job."""
from pathlib import Path
import shutil

import pytest

from tabvid import intake

ROOT = Path(__file__).resolve().parents[2]
BATS = ('Vid2Tab.bat', 'Update Vid2Tab.bat')


@pytest.mark.parametrize('name', BATS)
def test_bat_survives_being_replaced_mid_run(name):
    """cmd.exe reads a .bat as it runs: an update replacing it must find nothing left to read (one command line)."""
    data = (ROOT / name).read_bytes()
    assert data.isascii()
    lines = data.split(b'\r\n')
    assert lines[-1] == b'' and all(b'\n' not in line and b'\r' not in line for line in lines), 'CRLF only'
    commands = [line for line in lines[:-1] if line and line != b'@echo off' and not line.startswith(b'rem ')]
    assert len(commands) == 1 and commands[0].endswith(b'& goto :eof'), commands
    assert lines[:-1][-1] == commands[0], 'the command is the last line'


def test_powershell_script_is_plain_ascii():
    """Windows PowerShell 5.1 reads a file without a BOM in the local code page: keep it ASCII."""
    text = (ROOT / 'vid2tab.ps1').read_text(encoding='utf-8')
    assert text.isascii()
    # Windows PowerShell 5.1 drops double quotes inside a native command's arguments (python -c '...').
    for line in text.splitlines():
        if "-c '" in line:
            assert '"' not in line.split("-c '", 1)[1], line


def test_windows_uses_the_bundled_ffmpeg_not_one_on_path(monkeypatch):
    pytest.importorskip('imageio_ffmpeg')
    from imageio_ffmpeg import get_ffmpeg_exe

    monkeypatch.setattr(intake, 'WINDOWS', True)
    monkeypatch.setattr(shutil, 'which', lambda name, *a, **k: r'C:\old\ffmpeg.exe')
    assert intake.ffmpeg_path() == get_ffmpeg_exe()


def test_rollback_to_code_that_does_not_start_says_to_update_again(tmp_path):
    """Packages are not rolled back (known limit): if the old code then won't start, the friend is told what to do."""
    from tabvid.tests import test_update

    install = test_update.Install(tmp_path).prepare()
    server = install.root / 'tabvid/web/server.py'
    server.write_text(server.read_text(encoding='utf-8') + "\nraise RuntimeError('cannot start')\n",
                      encoding='utf-8', newline='\n')
    done = install.run(install.archive(broken=True))
    test_update._plain_failure(done)
    assert 'Update Vid2Tab again' in test_update._output(done)


@pytest.mark.parametrize('windows', [True, False])
def test_settings_browsers_on_windows_firefox_first_no_safari(tmp_path, monkeypatch, windows):
    """W6: Chromium browsers on Windows usually can't share their sign-in; Safari doesn't exist there. Mac unchanged."""
    from tabvid.web.server import App

    monkeypatch.setattr(intake, 'WINDOWS', windows)
    app = App(tmp_path / 'sheets')
    browsers = app.settings()['browsers']
    if not windows:
        assert browsers == list(intake.BROWSERS)
        return
    assert browsers[0] == 'firefox' and 'safari' not in browsers and 'chrome' in browsers
    settings, problem = app.set_settings({'youtube_cookies': 'safari'})
    assert settings is None and problem
    (app.sheets / 'settings.json').write_text('{"youtube_cookies": "safari"}', encoding='utf-8')   # copied from a Mac
    assert app.settings()['youtube_cookies'] is None
