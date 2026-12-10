"""Zip updates in temporary installs; pip is a stand-in and imports run for real.

The first local update creates the old manifest, so these tests do not choose a
manifest format for the updater or the Windows installer.
"""
from contextlib import contextmanager
import hashlib
import http.client
import importlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import zipfile

import pytest


REPO = Path(__file__).resolve().parents[2]
THIS_FILE = Path(__file__).resolve()
MANIFEST = '.vid2tab-manifest.json'
PROTECTED = ('sheets', '.uv', '.venv', 'notes.txt')
COMMON_PATHS = ('tabvid', 'VERSION', 'Vid2Tab.bat', 'Update Vid2Tab.bat',
                'requirements.txt', 'requirements-dev.txt')
CRASH_POINTS = ['downloaded', 'extracted', 'swap', 'removed', 'installed',
                'manifest', 'committed']
SERVER_SKIP = pytest.mark.skipif(bool(os.environ.get('DELEGATE_IN_CODEX')),
                                 reason='no local ports in the Codex sandbox')
WINDOWS_ONLY = pytest.mark.skipif(os.name != 'nt', reason='Windows file locking')


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def _snapshot(root, ignored=()):
    """Keep directory names too, so an extra empty folder cannot pass unnoticed."""
    # These belong to the updater; their format and install stamp may change.
    ignored_files = {MANIFEST, '.venv/.vid2tab-installed'}
    return {path.relative_to(root).as_posix():
            ('directory',) if path.is_dir() else ('file', path.read_bytes())
            for path in sorted(root.rglob('*'))
            if path.relative_to(root).parts[0] not in ignored
            and path.relative_to(root).as_posix() not in ignored_files}


def _protected(root):
    return {name: value for name, value in _snapshot(root).items()
            if name.split('/')[0] in PROTECTED}


def _payload(version, *, broken=False):
    init = "raise RuntimeError('version 2 cannot start')\n" if broken else ''
    # Keep the real server and intake so the server cases use this install.
    files = {
        'tabvid/__init__.py': init.encode('utf-8'),
        'tabvid/intake.py': (REPO / 'tabvid/intake.py').read_bytes(),
        'tabvid/web/__init__.py': b'',
        'tabvid/web/server.py': (REPO / 'tabvid/web/server.py').read_bytes(),
        'tabvid/code.txt': f'code for version {version}\n'.encode('utf-8'),
        'VERSION': f'{version}.0 fixture\n'.encode('utf-8'),
        'Vid2Tab.bat': f'@echo version {version}\r\n'.encode('utf-8'),
        'Update Vid2Tab.bat': b'@echo update\r\n',
        'requirements.txt': b'# The test install needs no packages.\n',
        'requirements-dev.txt': b'-r requirements.txt\n',
    }
    if version <= 1:
        files['retired.txt'] = b'removed in version 2\n'
    if version == 2:
        files['added.txt'] = b'added in version 2, removed in version 3\n'
    updater = REPO / 'tabvid/update.py'
    if updater.exists():
        files['tabvid/update.py'] = updater.read_bytes()
    return files


def _zip(path, files):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr('vid2tab-main/' + name, data)
    return path


def _worker(root, action, source):
    """Run only in a child. Replace pip calls, keeping real process health checks."""
    root = Path(root)
    original_popen = subprocess.Popen
    interpreter = sys.executable
    original_urlopen = importlib.import_module('urllib.request').urlopen

    def local_sockets(event, arguments):
        if event == 'socket.connect':
            address = arguments[1]
            if isinstance(address, tuple) and address[0] not in ('127.0.0.1', '::1'):
                raise AssertionError('updater tests cannot connect outside loopback')
        elif event == 'socket.getaddrinfo' and arguments[0] not in ('127.0.0.1', 'localhost', '::1'):
            raise AssertionError('updater tests cannot look up an external address')

    def local_urlopen(url, *args, **kwargs):
        from urllib.parse import urlsplit
        address = url.full_url if hasattr(url, 'full_url') else str(url)
        if urlsplit(address).hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise AssertionError('updater tests allow local zips and loopback probes only')
        return original_urlopen(url, *args, **kwargs)

    def popen(command, *args, **kwargs):
        assert not isinstance(command, (str, bytes)), 'use a process argument list'
        command = list(map(str, command))
        pip = ('-m' in command and command[command.index('-m') + 1] == 'pip') or \
            Path(command[0]).name.lower() in ('pip', 'pip.exe', 'pip3')
        if pip:
            # A real child exits successfully without installing or fetching anything.
            command = [interpreter, '-c', 'pass']
        elif Path(command[0]).parent in (root / '.venv/bin', root / '.venv/Scripts'):
            # The fake venv contains markers, rather than another Python install.
            command[0] = interpreter
        return original_popen(command, *args, **kwargs)

    subprocess.Popen = popen
    importlib.import_module('urllib.request').urlopen = local_urlopen
    sys.addaudithook(local_sockets)
    sys.path.insert(0, str(root))
    standalone = root / '.update/recover.py'
    if action == 'recover' and standalone.is_file():
        # An interrupted update: the next start runs the standalone copy (tabvid/ may be missing).
        import runpy
        runpy.run_path(str(standalone))['recover'](root)
        return 0
    updater = importlib.import_module('tabvid.update')
    assert Path(updater.__file__).resolve().is_relative_to(root)
    if action == 'recover':
        updater.recover(root)
        return 0
    if action == 'update':
        updater.update(root, Path(source))
        return 0
    return updater.main(['--zip', source, '--root', str(root)])


def _invoke(root, notes, source=None, *, action='main', crash=None):
    # Fail each test clearly, instead of preventing the whole suite collecting.
    if not (REPO / 'tabvid/update.py').is_file():
        pytest.fail('tabvid.update is not implemented yet', pytrace=False)
    from tabvid import intake

    notes.mkdir(parents=True, exist_ok=True)
    env = {**intake.python_env(), 'PYTHONPATH': str(root),
           'PYTHONDONTWRITEBYTECODE': '1'}
    env.pop('VID2TAB_UPDATE_CRASH', None)
    env.pop('VID2TAB_UPDATE_CRASH_READY', None)
    ready = notes / 'crash-ready'
    ready.unlink(missing_ok=True)
    if crash:
        # The updater signals that it reached the point and waits there; the test then kills it
        # (SIGKILL / TerminateProcess), so no cleanup code of any kind can run: a power cut.
        env['VID2TAB_UPDATE_CRASH'] = crash
        env['VID2TAB_UPDATE_CRASH_READY'] = str(ready)
    script = ('import runpy, sys; tests = runpy.run_path(sys.argv[1]); '
              'sys.exit(tests["_worker"](*sys.argv[2:]))')
    args = [sys.executable, '-c', script, str(THIS_FILE), str(root), action, str(source or '')]
    proc = subprocess.Popen(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding='utf-8')
    killed = False
    # A hung updater (or one waiting at a crash point nobody kills) is killed and fails the test,
    # so it can never hang the check or the CI.
    deadline = time.monotonic() + 30
    while proc.poll() is None:
        if crash and ready.exists():
            proc.kill()
            killed = True
            break
        if time.monotonic() > deadline:
            proc.kill()
            proc.communicate()
            pytest.fail(f'the updater did not finish{f" or reach {crash}" if crash else ""} within 30 s')
        time.sleep(.01)
    stdout, stderr = proc.communicate()
    done = subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)
    done.killed = killed
    _write(notes / 'last-command.txt', ' '.join(map(str, done.args)) + '\n' +
           f'exit {done.returncode}{" (killed by the test)" if killed else ""}\n' + stdout + stderr)
    return done


def _output(done):
    return done.stdout + done.stderr


def _plain_failure(done):
    assert done.returncode != 0, _output(done)
    assert _output(done).strip(), 'expected a plain sentence'
    assert 'Traceback' not in _output(done), _output(done)


class Install:
    def __init__(self, folder):
        self.folder = folder
        self.root = folder / 'install'
        self.notes = folder / 'evidence'
        self.root.mkdir(parents=True)
        for name, data in _payload(0).items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for name, data in {
            'sheets/song/sheet.pdf': b'%PDF synthetic sheet\x00\xff',
            'sheets/settings.json': '{"title": "Étude 夜"}\n'.encode('utf-8'),
            '.uv/tool': b'installed uv and Python\x00',
            '.venv/marker': b'installed packages\xff',
            'notes.txt': b"a friend's own notes\n",
        }.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (self.root / 'sheets/empty').mkdir()
        payload = _payload(0)
        digest = hashlib.sha1(payload['requirements.txt'] +
                              payload['requirements-dev.txt']).hexdigest()[:16]
        _write(self.root / '.venv/.vid2tab-installed', f'requirements.txt {digest}\n')

    def archive(self, version=2, *, broken=False, extra=None):
        files = {**_payload(version, broken=broken), **(extra or {})}
        return _zip(self.folder / f'version-{version}-{len(list(self.folder.glob("*.zip")))}.zip', files)

    def prepare(self):
        # Generate a genuine v1 manifest through the public interface.
        before = _protected(self.root)
        done = _invoke(self.root, self.notes, self.archive(1))
        assert done.returncode == 0, _output(done)
        assert _protected(self.root) == before
        return self

    def run(self, source=None, **kwargs):
        return _invoke(self.root, self.notes, source, **kwargs)


@pytest.fixture
def install(tmp_path):
    return Install(tmp_path)


def _assert_version(install, version, before):
    root = install.root
    payload = _payload(version)
    managed = set(COMMON_PATHS) | {'retired.txt', 'added.txt'}
    expected = {name: value for name, value in before.items()
                if name.split('/')[0] not in managed}
    for name, data in payload.items():
        expected[name] = ('file', data)
        for parent in Path(name).parents:
            if parent != Path('.'):
                expected[parent.as_posix()] = ('directory',)
    assert _snapshot(root, ignored=('.update-failed.log',)) == expected
    assert not (root / '.update').exists()


def _assert_old(install, before):
    assert _snapshot(install.root, ignored=('.update-failed.log',)) == before
    assert not (install.root / '.update').exists()


@pytest.mark.parametrize('entry', ['main', 'update'])
def test_full_update_from_local_zip(install, entry):
    """1: Replace code, add and remove files through either public entry point."""
    install.prepare()
    before = _snapshot(install.root)
    done = install.run(install.archive(), action=entry)
    assert done.returncode == 0, _output(done)
    _assert_version(install, 2, before)


@pytest.mark.parametrize('outcome', ['success', 'bad-zip', 'rollback'])
def test_personal_files_and_installed_tools_are_untouched(install, outcome):
    """2: Keep names and bytes after success, validation failure and rollback."""
    install.prepare()
    before = _protected(install.root)
    if outcome == 'bad-zip':
        source = install.folder / 'bad.zip'
        source.write_bytes(b'not a zip')
    else:
        source = install.archive(broken=outcome == 'rollback', extra={
            'sheets/song/sheet.pdf': b'must never overwrite a sheet',
            '.uv/tool': b'must never replace uv',
            '.venv/marker': b'must never replace Python',
            '.update/untrusted.txt': b'must not be installed',
            '.git/config': b'must never create a git install',
            MANIFEST: b'{"untrusted": true}',
        })
    done = install.run(source)
    if outcome == 'success':
        assert done.returncode == 0, _output(done)
    else:
        _plain_failure(done)
    assert _protected(install.root) == before
    assert not (install.root / '.git').exists()
    assert not (install.root / '.update').exists()


def _recover_twice(install, before, *, committed=False, log=False):
    recovered = install.run(action='recover')
    assert recovered.returncode == 0, _output(recovered)
    if committed:
        _assert_version(install, 2, before)
    else:
        _assert_old(install, before)
    if log:
        assert (install.root / '.update-failed.log').read_bytes()
    recovered_once = _snapshot(install.root)
    again = install.run(action='recover')
    assert again.returncode == 0, _output(again)
    assert _snapshot(install.root) == recovered_once


@pytest.mark.parametrize('point', CRASH_POINTS)
def test_crash_at_each_point_recovers_exactly_and_twice(install, point):
    """4: A real process death leaves exactly old or exactly committed new code."""
    if point == 'swap':
        for number in range(1, 101):
            trial = Install(install.folder / f'swap-{number}').prepare()
            before = _snapshot(trial.root)
            done = trial.run(trial.archive(), crash=f'swap:{number}')
            if not done.killed:
                assert done.returncode == 0, _output(done)
                _assert_version(trial, 2, before)
                assert number > 3, 'at least three swap crash points must be reached'
                return
            _recover_twice(trial, before, log=True)
        pytest.fail('swap crash points did not finish before the cap of 100')

    install.prepare()
    before = _snapshot(install.root)
    done = install.run(install.archive(), crash=point)
    assert done.killed, f'the updater must reach {point} and be killed there: ' + _output(done)
    _recover_twice(install, before, committed=point == 'committed',
                   log=point not in ('downloaded', 'extracted', 'committed'))


def test_crash_during_rollback_is_finished_on_next_start(install):
    """5: Interrupt every reverse move, including the last, then finish recovery."""
    for number in range(1, 101):
        trial = Install(install.folder / f'rollback-{number}').prepare()
        before = _snapshot(trial.root)
        done = trial.run(trial.archive(), crash='installed')
        assert done.killed, 'the updater must reach installed and be killed there: ' + _output(done)
        interrupted = trial.run(action='recover', crash=f'rollback:{number}')
        if not interrupted.killed:
            assert interrupted.returncode == 0, _output(interrupted)
            _assert_old(trial, before)
            assert number > 1, 'a rollback crash point must be reached'
        _recover_twice(trial, before, log=True)
        if not interrupted.killed:
            return
    pytest.fail('rollback crash points did not finish before the cap of 100')


@pytest.mark.parametrize('kind', ['truncated', 'two-tops', 'no-version', 'no-package',
                                 'parent', 'absolute', 'link'])
def test_bad_zip_changes_nothing_and_prints_a_sentence(install, kind):
    """6: Reject incomplete, malformed and unsafe archives before touching code."""
    install.prepare()
    files = _payload(2)
    if kind == 'no-version':
        del files['VERSION']
    if kind == 'no-package':
        del files['tabvid/__init__.py']
    source = _zip(install.folder / 'bad.zip', files)
    if kind == 'truncated':
        source.write_bytes(source.read_bytes()[:-25])
    else:
        with zipfile.ZipFile(source, 'a') as archive:
            if kind == 'two-tops':
                archive.writestr('another-top/file.txt', b'extra')
            elif kind == 'parent':
                archive.writestr('vid2tab-main/../escaped.txt', b'escape')
            elif kind == 'absolute':
                archive.writestr((install.folder / 'escaped.txt').as_posix(), b'escape')
            elif kind == 'link':
                link = zipfile.ZipInfo('vid2tab-main/link')
                link.create_system = 3
                link.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(link, 'sheets/song/sheet.pdf')
    before = _snapshot(install.root)
    outside_before = _snapshot(install.folder, ignored=('install', 'evidence'))
    done = install.run(source)
    _plain_failure(done)
    assert _snapshot(install.root) == before
    assert _snapshot(install.folder, ignored=('install', 'evidence')) == outside_before
    assert not (install.root / '.update').exists()


def test_new_code_that_cannot_import_is_rolled_back(install):
    """7: Do not keep a release whose real import check fails."""
    install.prepare()
    before = _snapshot(install.root)
    done = install.run(install.archive(broken=True))
    _plain_failure(done)
    assert (install.root / '.update-failed.log').read_bytes()
    _assert_old(install, before)


def test_git_install_is_refused_without_changing_anything(install):
    """8: The Mac's git installs keep updating with git."""
    (install.root / '.git').mkdir()
    before = _snapshot(install.root)
    done = install.run(install.archive())
    _plain_failure(done)
    assert _snapshot(install.root) == before


@WINDOWS_ONLY
def test_windows_file_held_open_rolls_back_after_retries(install):
    """9: A Windows reader stays open for the entire attempted update."""
    install.prepare()
    before = _snapshot(install.root)
    with (install.root / 'tabvid/code.txt').open('rb'):
        done = install.run(install.archive())
        _plain_failure(done)
        _assert_old(install, before)


@contextmanager
def _server(install, *, hold=False):
    from tabvid import intake

    script = (
        'import sys; from pathlib import Path; from tabvid.web.server import make_server; '
        'root = Path.cwd(); '
        'held = (root / "tabvid/code.txt").open("rb") if sys.argv[1] == "hold" else None; '
        'srv, app = make_server(root / "sheets", port=8765); '
        'print(srv.server_address[1], flush=True); srv.serve_forever()'
    )
    proc = subprocess.Popen([sys.executable, '-u', '-c', script, 'hold' if hold else 'free'],
                            cwd=install.root, env={**intake.python_env(),
                            'PYTHONPATH': str(install.root), 'PYTHONDONTWRITEBYTECODE': '1'},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding='utf-8')
    try:
        folder = str(install.root.resolve())
        root_id = hashlib.sha1((folder.lower() if os.name == 'nt' else folder)
                               .encode('utf-8')).hexdigest()[:12]
        deadline = time.monotonic() + 15
        hello = None
        while time.monotonic() < deadline and proc.poll() is None:
            for port in range(8765, 8785):
                connection = http.client.HTTPConnection('127.0.0.1', port, timeout=.2)
                try:
                    connection.request('GET', '/api/hello')
                    response = connection.getresponse()
                    data = json.loads(response.read())
                    # Windows: the venv's python.exe is a launcher; the server is its child, so find
                    # the server by the install folder it reports (unique per test), not the pid.
                    if data.get('root_id') == root_id:
                        hello = data
                        break
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                finally:
                    connection.close()
            if hello:
                break
            time.sleep(.05)
        assert hello is not None, 'the real server must answer /api/hello within 15 seconds'
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=10)


@SERVER_SKIP
@WINDOWS_ONLY
def test_this_installs_windows_server_is_stopped_before_the_swap(install):
    """10: Stop the matching real server, releasing the file it holds."""
    install.prepare()
    before = _snapshot(install.root)
    with _server(install, hold=True) as proc:
        done = install.run(install.archive())
        assert done.returncode == 0, _output(done)
        proc.wait(timeout=10)
        _assert_version(install, 2, before)


@SERVER_SKIP
def test_another_copys_server_is_left_running(install, tmp_path):
    """11: Finding another install on the port is no reason to stop it."""
    install.prepare()
    other = Install(tmp_path / 'other-copy').prepare()
    before = _snapshot(other.root)
    with _server(other) as proc:
        done = install.run(install.archive())
        assert done.returncode == 0, _output(done)
        assert proc.poll() is None
        assert _snapshot(other.root) == before


def test_two_updates_remove_files_through_the_manifest_chain(install):
    """14: A file introduced in v2 goes when v3 removes it."""
    install.prepare()
    first = install.run(install.archive(2))
    assert first.returncode == 0, _output(first)
    assert (install.root / 'added.txt').is_file()
    before = _snapshot(install.root)
    second = install.run(install.archive(3))
    assert second.returncode == 0, _output(second)
    _assert_version(install, 3, before)
    assert not (install.root / 'retired.txt').exists()
    assert not (install.root / 'added.txt').exists()


def test_install_without_manifest_keeps_paths_absent_from_the_zip(install):
    """15: An older install does not lose its files outside the zip's paths."""
    before = _protected(install.root)
    retired = (install.root / 'retired.txt').read_bytes()
    done = install.run(install.archive())
    assert done.returncode == 0, _output(done)
    assert (install.root / 'VERSION').read_bytes() == _payload(2)['VERSION']
    assert (install.root / 'tabvid/code.txt').read_bytes() == _payload(2)['tabvid/code.txt']
    assert (install.root / 'added.txt').read_bytes() == _payload(2)['added.txt']
    assert (install.root / 'retired.txt').read_bytes() == retired
    assert _protected(install.root) == before
    assert not (install.root / '.update').exists()
