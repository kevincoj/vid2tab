"""Windows server contracts, using synthetic files and local process stand-ins."""
import csv
import io
import json
import os
from pathlib import Path, PureWindowsPath
import signal
import socket
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tabvid import edits, intake
from tabvid.tests.stand_in import python_stand_in
from tabvid.tests.test_edits import _make_run, _save_edits
from tabvid.tests.test_web import make_sheet, request, server
from tabvid.web import server as web_server


def _until(check, message, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(.05)
    pytest.fail(message)


def _alive(pid):
    if os.name == 'nt':
        result = subprocess.run(
            ['tasklist', '/FI', f'PID eq {pid}', '/NH', '/FO', 'CSV'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10,
        )
        assert result.returncode == 0, result.stderr
        return any(len(row) > 1 and row[1] == str(pid)
                   for row in csv.reader(io.StringIO(result.stdout)))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _tree(root):
    """On Windows, root and every process below it, from Windows' own process table (venv launchers included)."""
    result = subprocess.run(
        ['powershell', '-NoProfile', '-Command',
         'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId),$($_.ParentProcessId)" }'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    assert result.returncode == 0, result.stderr
    children = {}
    for line in result.stdout.split():
        pid, parent = (int(x) for x in line.split(','))
        children.setdefault(parent, []).append(pid)
    found, todo = [], [root]
    while todo:
        pid = todo.pop()
        if pid not in found:
            found.append(pid)
            todo.extend(children.get(pid, []))
    return found


def _cancel_chain(tmp_path, grandchild):
    folder = tmp_path / 'song'
    folder.mkdir()
    pids_file = tmp_path / 'pids.json'
    stub = tmp_path / 'pipeline.py'
    stub.write_text(
        'import json, os, signal, subprocess, time\n'
        'from pathlib import Path\n'
        f'child = subprocess.Popen({grandchild!r}, '
        'stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n'
        # Reap FFmpeg on POSIX so the PID check also catches a leaked child, not an unreaped zombie.
        'def stop(signum, frame):\n'
        '    child.wait(timeout=5)\n'
        '    raise SystemExit(0)\n'
        'if os.name != "nt":\n'
        '    signal.signal(signal.SIGTERM, stop)\n'
        f'Path({str(pids_file)!r}).write_text(json.dumps([os.getpid(), child.pid]), '
        'encoding="utf-8", newline="\\n")\n'
        'print("Stage 1/5: intake", flush=True)\n'
        'while True:\n'
        '    time.sleep(.1)\n',
        encoding='utf-8', newline='\n',
    )
    command = [python_stand_in(tmp_path, stub), '-u', '-m', 'tabvid', 'x', '-o', str(folder)]
    job = web_server.Job(folder, 'sheet', command)
    pids = [job.proc.pid]
    try:
        def read_pids():
            if not pids_file.exists():
                return False
            try:
                children = json.loads(pids_file.read_text(encoding='utf-8'))
            except ValueError:
                return False
            pids[:] = list(dict.fromkeys([job.proc.pid, *children]))
            return True

        _until(read_pids, 'the stub did not write its own and FFmpeg PIDs')
        assert len(pids) == (3 if os.name == 'nt' else 2), pids
        _until(lambda: 'Stage 1/5: intake' in job.lines, 'the job did not reach intake')
        if os.name == 'nt':
            # Every process below cmd.exe counts, including ones the stub cannot name (a venv launcher, a
            # sleeping grandchild's own interpreter); the grandchild has had time to start them.
            time.sleep(1)
            pids[:] = list(dict.fromkeys([*pids, *_tree(job.proc.pid)]))
        assert all(_alive(pid) for pid in pids), pids
        job.cancel()
        _until(lambda: all(not _alive(pid) for pid in pids), f'cancel left a process alive: {pids}')
        assert job.outcome == 'cancelled', job.lines
    finally:
        # Read again on startup failure so even children created just before failure are cleaned up.
        if pids_file.exists():
            try:
                pids = list(dict.fromkeys([*pids, *json.loads(pids_file.read_text(encoding='utf-8'))]))
            except ValueError:
                pass
        for pid in pids:
            if _alive(pid):
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'],
                                   capture_output=True, timeout=10)
                else:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        job.proc.wait(timeout=10)
        job.reader.join(10)
        job.proc.stdout.close()


FFMPEG = [intake.ffmpeg_path(), '-re', '-f', 'lavfi', '-i', 'testsrc', '-f', 'null', '-']


# must: real Windows; Cancel leaves nothing running: cmd.exe, the venv launcher, Python, FFmpeg (PIDs from Windows' process table)
@pytest.mark.skipif(os.name != 'nt', reason='Windows cmd.exe process tree')
def test_cancel_stops_windows_stand_in_python_and_ffmpeg(tmp_path):
    _cancel_chain(tmp_path, FFMPEG)


# must: Cancel on the Mac still stops the pipeline and FFmpeg
@pytest.mark.skipif(os.name == 'nt', reason='POSIX process group')
def test_cancel_stops_posix_stand_in_and_ffmpeg(tmp_path):
    _cancel_chain(tmp_path, FFMPEG)


# must (owner: the port check, on the Mac with the Windows switch)
def test_windows_server_binds_exclusively_without_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(intake, 'WINDOWS', True)
    exclusive = getattr(socket, 'SO_EXCLUSIVEADDRUSE', 0x7fff)
    monkeypatch.setattr(socket, 'SO_EXCLUSIVEADDRUSE', exclusive, raising=False)
    events = []

    def fake_init(self, address, handler, *args, **kwargs):
        self.server_address = address
        self.socket = SimpleNamespace(setsockopt=lambda *args: events.append(args))
        self.server_bind()

    def base_bind(self):
        events.append('bound')

    monkeypatch.setattr(web_server.ThreadingHTTPServer, '__init__', fake_init)
    monkeypatch.setattr(web_server.ThreadingHTTPServer, 'server_bind', base_bind)
    srv, app = web_server.make_server(tmp_path / 'sheets', port=8765)
    try:
        assert srv.allow_reuse_address is False
        assert (socket.SOL_SOCKET, exclusive, 1) in events
        assert events.index((socket.SOL_SOCKET, exclusive, 1)) < events.index('bound')
        assert not any(isinstance(event, tuple) and event[1] == socket.SO_REUSEADDR for event in events)
    finally:
        app.shutdown()


def _clock(monkeypatch):
    sleeps = []
    monkeypatch.setattr(time, 'monotonic', lambda: sum(sleeps))
    monkeypatch.setattr(time, 'sleep', sleeps.append)
    return sleeps


# must: a file that stays locked never loses the saved edits
def test_locked_edit_keeps_saved_bytes_and_removes_temp_file(tmp_path, monkeypatch):
    folder = tmp_path / 'song'
    _make_run(folder)
    _save_edits(folder, [])
    before = (folder / 'edits.json').read_bytes()
    revision = edits.targets(folder)['revision']
    prepared = edits.make_edit(folder, 'merge', measures=[1, 2])
    monkeypatch.setattr(intake, 'WINDOWS', True)
    monkeypatch.setattr(os, 'replace', Mock(side_effect=PermissionError('locked')))
    sleeps = _clock(monkeypatch)
    with pytest.raises(OSError) as error:
        edits.add(folder, prepared, revision)
    assert (folder / 'edits.json').read_bytes() == before
    assert not list(folder.glob('.edits-*.json'))
    assert isinstance(error.value, intake.FileBusy)
    assert 0 < sum(sleeps) <= 5, 'retries, then gives up instead of hanging'


# must: a busy sheet is never lost by Delete
def test_busy_delete_is_refused_and_keeps_sheet_listed(server, monkeypatch):
    srv, app = server
    folder = make_sheet(app.sheets)

    def locked(*args, **kwargs):
        raise intake.FileBusy('busy')

    monkeypatch.setattr(intake, 'move_folder', locked)
    status, answer, _ = request(srv, 'POST', '/api/sheets/song/delete', {})
    assert status >= 400 and answer.get('error'), (status, answer)
    assert folder.is_dir()
    assert [s['name'] for s in request(srv, 'GET', '/api/sheets')[1]] == ['song']


# must: too long / OneDrive only warn; the app still starts (OneDrive-synced Documents)
@pytest.mark.parametrize('problem', ['long', 'OneDrive'])
def test_windows_folder_warnings_still_reach_server(tmp_path, monkeypatch, capsys, problem):
    from tabvid.web import __main__ as web

    monkeypatch.setattr(intake, 'WINDOWS', True)
    root = PureWindowsPath('C:/Vid2Tab')
    monkeypatch.setattr(web_server, 'ROOT', root)
    monkeypatch.setattr(web, 'ROOT', root, raising=False)
    if problem == 'long':
        sheets = tmp_path / ('a' * max(1, 159 - len(str(tmp_path))))
        assert len(str(sheets)) == 160
    else:
        sheets = tmp_path / 'OneDrive' / 'sheets'
    assert intake.unusable_folder(sheets) is None

    class ServerReached(Exception):
        pass

    def reached(*args, **kwargs):
        assert capsys.readouterr().out.strip(), 'the warning is printed before the server starts'
        raise ServerReached

    monkeypatch.setattr(web, 'make_server', reached)
    with pytest.raises(ServerReached):
        web.main(['--no-open', '--sheets', str(sheets)])
