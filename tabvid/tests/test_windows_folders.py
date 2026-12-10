"""Windows path-length limits per kind of folder (W3 review, Claude): the install folder 100, the sheets folder 150,
one sheet's folder 210, so a sheet folder inside an accepted install folder is never called too long."""
import json
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import pytest

from tabvid import intake


def _path(length):
    return PureWindowsPath('C:\\' + 'a' * (length - 3))


@pytest.mark.parametrize('kind,length,too_long', [
    ('install', 100, False), ('install', 101, True),
    ('sheets', 150, False), ('sheets', 151, True),
    ('sheet', 210, False), ('sheet', 211, True),
])
def test_each_kind_of_folder_has_its_own_limit(kind, length, too_long):
    limit = intake.LIMITS[kind]
    problem = intake.folder_problem(_path(length), windows=True, limit=limit)
    if too_long:
        assert problem == (f"This folder's path is too long for Windows ({length} characters; at most {limit}). "
                           'Move the Vid2Tab folder to C:\\Vid2Tab.')
    else:
        assert problem is None


def test_the_cli_allows_a_sheet_folder_longer_than_the_install_limit(tmp_path, monkeypatch):
    from tabvid import __main__ as cli

    monkeypatch.setattr(intake, 'WINDOWS', True)
    run = tmp_path / ('s' * max(1, 160 - len(str(tmp_path)) - 1))        # about 160 characters: over 100, under 210
    assert 100 < len(str(run.resolve())) <= 210
    source = Path(__file__).with_name('data') / 'synthetic-tab.mp4'
    cli.run(str(source), run, 2, 'sheet', accept_guess=True, title='Long folder')
    report = json.loads((run / 'report.json').read_text(encoding='utf-8'))
    assert not [w for w in report['warnings'] if 'too long for Windows' in w['message']]


def test_the_web_app_allows_a_sheets_folder_longer_than_the_install_limit(tmp_path, monkeypatch, capsys):
    from tabvid.web import __main__ as web, server

    monkeypatch.setattr(intake, 'WINDOWS', True)
    root = PureWindowsPath('C:\\Vid2Tab')
    monkeypatch.setattr(server, 'ROOT', root)
    monkeypatch.setattr(web, 'ROOT', root)
    sheets = tmp_path / ('s' * max(1, 130 - len(str(tmp_path)) - 1))     # about 130 characters
    assert 100 < len(str(sheets.resolve())) <= 150

    class ServerReached(Exception):
        pass

    def stop(*args, **kwargs):
        assert 'too long for Windows' not in capsys.readouterr().out
        raise ServerReached

    monkeypatch.setattr(web, 'make_server', stop)
    with pytest.raises(ServerReached):
        web.main(['--no-open', '--sheets', str(sheets)])


# A non-ASCII folder (owner, 2026-12-09): on Windows the warning appears, then the run fails with one plain sentence,
# not a traceback. CJK, not "é": on a Western-language Windows OpenCV can often open "é" (it is in the code page).
UNUSABLE = 'Vid2Tab 夜'


def _sentence(part):
    return ("Vid2Tab can't work in a folder whose path has letters outside A-Z "
            f"(here: «{part}»). Move the Vid2Tab folder to C:\\Vid2Tab and start it from there.")


@pytest.mark.parametrize('windows', [True, False])
def test_a_failed_run_in_a_non_ascii_folder_ends_with_the_sentence(tmp_path, monkeypatch, capsys, windows):
    """On the Mac, with the Windows switch forced and OpenCV's failure simulated where Windows hits it."""
    from tabvid import __main__ as cli

    monkeypatch.setattr(intake, 'WINDOWS', windows)

    def opencv_fails(*args, **kwargs):
        raise AttributeError("'NoneType' object has no attribute 'shape'")       # cv2.imread gave None

    monkeypatch.setattr(intake, 'extract_frames', opencv_fails)
    run = tmp_path / UNUSABLE / 'run'
    source = Path(__file__).with_name('data') / 'synthetic-tab.mp4'
    if not windows:                                   # elsewhere: unchanged, the error goes up as before
        with pytest.raises(AttributeError):
            cli.main([str(source), '-o', str(run), '--accept-guess'])
        return
    assert cli.main([str(source), '-o', str(run), '--accept-guess']) == 1
    out = capsys.readouterr()
    assert f'Error: {_sentence(UNUSABLE)}' in out.err
    assert 'Traceback' not in out.out + out.err
    assert _sentence(UNUSABLE) in (run / 'report.md').read_text(encoding='utf-8')


@pytest.mark.skipif(os.name != 'nt', reason='a real Windows PC: OpenCV itself fails in a non-ASCII folder')
def test_on_windows_a_non_ascii_folder_warns_then_fails_plainly(tmp_path):
    run = tmp_path / UNUSABLE / 'run'
    source = Path(__file__).with_name('data') / 'synthetic-tab.mp4'
    done = subprocess.run([sys.executable, '-m', 'tabvid', str(source), '-o', str(run), '--accept-guess'],
                          capture_output=True, timeout=300)
    output = done.stdout.decode('utf-8', 'replace') + done.stderr.decode('utf-8', 'replace')
    assert done.returncode == 1, output
    assert f'Error: {_sentence(UNUSABLE)}' in output, output
    assert 'Traceback' not in output, output
    assert _sentence(UNUSABLE) in (run / 'report.md').read_text(encoding='utf-8'), output
