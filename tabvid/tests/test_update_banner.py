"""Update checks and outcomes, using temporary installs and local sources only."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from tabvid.tests import test_update as local_zips
from tabvid.tests.stand_in import python_stand_in
from tabvid.tests.test_web import FORM, request
from tabvid.web import server as web


LOCAL = '2026.12.09-1234567'
REMOTE = '2026.12.10-abcdef0'
LATER = '2026.12.11-abcdef1'
RESULT = '.vid2tab-update.json'
SOCKETS = pytest.mark.skipif(bool(os.environ.get('DELEGATE_IN_CODEX')),
                            reason='no local ports in the Codex sandbox')


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def _result(root, **fields):
    _write(root / RESULT, json.dumps(fields, ensure_ascii=False) + '\n')


def _read_result(root):
    return json.loads((root / RESULT).read_text(encoding='utf-8'))


def _version():
    # A missing feature fails its cases without preventing collection of the suite.
    if not Path(web.__file__).with_name('version.py').is_file():
        pytest.fail('tabvid.web.version is not implemented yet', pytrace=False)
    return importlib.import_module('tabvid.web.version')


def _until(predicate, message, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    pytest.fail(message)


def _track_checks(monkeypatch, version):
    checks = []
    original = version.Checker.start

    def start(checker, root, enabled):
        checks.append(checker)
        return original(checker, root, enabled)

    monkeypatch.setattr(version.Checker, 'start', start)
    return checks


class _Connection:
    """Run the real HTTP parser and handler without opening a socket."""

    def __init__(self, data):
        self.input = io.BytesIO(data)
        self.output = io.BytesIO()

    def makefile(self, mode, *args):
        assert mode == 'rb'
        return self.input

    def sendall(self, data):
        self.output.write(data)


def _route(server, method, path, body=None):
    data = json.dumps(body).encode('utf-8') if body is not None else b''
    headers = (f'{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{server.server_address[1]}\r\n'
               f'Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n')
    connection = _Connection(headers.encode('ascii') + data)
    server.RequestHandlerClass(connection, ('127.0.0.1', 1), server)
    head, payload = connection.output.getvalue().split(b'\r\n\r\n', 1)
    status = int(head.split(b'\r\n', 1)[0].split()[1])
    return status, json.loads(payload) if payload else None


@pytest.fixture
def app_factory(tmp_path, monkeypatch):
    """Use make_server's real App and routes; replace only socket ownership."""
    made = []

    def make(*, root=None, remote=REMOTE, settings=None, local=LOCAL, python=sys.executable):
        version = _version()
        root = root or tmp_path / 'install'
        root.mkdir(parents=True, exist_ok=True)
        if local is not None:
            _write(root / 'VERSION', local + '\n')
        sheets = root / 'sheets'
        if settings is not None:
            _write(sheets / 'settings.json', json.dumps(settings))
        source = tmp_path / 'published-VERSION'
        _write(source, remote + '\n')
        monkeypatch.setenv('VID2TAB_VERSION_URL', source.as_uri())
        monkeypatch.setenv('VID2TAB_LAUNCHER', '1')
        # No Windows socket options are needed by this socket-free stand-in.
        monkeypatch.setattr(web.intake, 'WINDOWS', False)

        class BoundServer:
            def __init__(self, address, handler):
                self.server_address = (address[0], 12345)
                self.RequestHandlerClass = handler
                self.stopped = threading.Event()
                self.closed = False

            def shutdown(self):
                self.stopped.set()

            def server_close(self):
                self.closed = True

        monkeypatch.setattr(web, 'ThreadingHTTPServer', BoundServer)
        checks = _track_checks(monkeypatch, version)
        server, app = web.make_server(sheets, port=0, root=root, python=python)
        made.append((server, app))
        if local is not None and app.settings()['update_check']:
            _until(lambda: checks and checks[-1].state['checked'], 'the version check did not finish')
        return server, app, root

    yield make
    for server, app in reversed(made):
        app.shutdown()
        server.server_close()


@contextmanager
def _version_source(mode):
    """A loopback VERSION endpoint; timeout mode never sends a response."""
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Source(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            calls.append(self.path)
            entered.set()
            release.wait(10)
            if mode == 'timeout':
                return
            body = b'not a version\n' if mode == 'garbage' else (REMOTE + '\n').encode('ascii')
            self.send_response(404 if mode == '404' else 200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    source = ThreadingHTTPServer(('127.0.0.1', 0), Source)
    source.daemon_threads = True
    worker = threading.Thread(target=source.serve_forever, daemon=True)
    worker.start()
    try:
        yield SimpleNamespace(url=f'http://127.0.0.1:{source.server_address[1]}/VERSION',
                              entered=entered, release=release, calls=calls)
    finally:
        release.set()
        source.shutdown()
        source.server_close()
        worker.join(5)


@SOCKETS
@pytest.mark.parametrize('failure', ['unreachable', 'timeout', '404', 'garbage'])
def test_failed_check_is_silent_and_does_not_delay_hello(tmp_path, monkeypatch, capsys, failure):
    version = _version()
    root = tmp_path / 'install'
    _write(root / 'VERSION', LOCAL + '\n')
    checks = _track_checks(monkeypatch, version)
    original_fetch = version.fetch
    fetching, allow_fetch = threading.Event(), threading.Event()
    threads = []

    def fetch(*args, **kwargs):
        threads.append(threading.current_thread())
        fetching.set()
        assert allow_fetch.wait(5), 'the server blocked on its VERSION request'
        return original_fetch(*args, **{**kwargs, 'timeout': .15})

    monkeypatch.setattr(version, 'fetch', fetch)
    with _version_source(failure) as source:
        if failure == 'unreachable':
            with socket.socket() as unused:
                unused.bind(('127.0.0.1', 0))
                url = f'http://127.0.0.1:{unused.getsockname()[1]}/VERSION'
        else:
            url = source.url
        monkeypatch.setenv('VID2TAB_VERSION_URL', url)
        bound, errors = [], []
        ready = threading.Event()

        def bind():
            try:
                bound.append(web.make_server(root / 'sheets', port=0, root=root))
            except BaseException as error:
                errors.append(error)
            finally:
                ready.set()

        binder = threading.Thread(target=bind, daemon=True)
        binder.start()
        serving = None
        try:
            assert ready.wait(2), 'make_server waited for the version check'
            assert not errors, errors
            server, app = bound[0]
            serving = threading.Thread(target=server.serve_forever, daemon=True)
            serving.start()
            assert fetching.wait(2)
            assert not allow_fetch.is_set()
            assert request(server, 'GET', '/api/hello')[0] == 200
            allow_fetch.set()
            if failure != 'unreachable':
                assert source.entered.wait(2)
            if failure != 'timeout':
                source.release.set()
            _until(lambda: checks and checks[-1].state['checked'], 'the failed check did not finish')
            status, info, _ = request(server, 'GET', '/api/update')
            assert status == 200 and info['remote'] is None and info['available'] is False
            assert len(threads) == 1 and threads[0].daemon
            assert len(source.calls) == (0 if failure == 'unreachable' else 1)
            output = capsys.readouterr()
            assert output.out == '' and output.err == ''
        finally:
            allow_fetch.set()
            source.release.set()
            binder.join(5)
            if bound:
                server, app = bound[0]
                app.shutdown()
                if serving:
                    server.shutdown()
                    serving.join(5)
                server.server_close()


@SOCKETS
@pytest.mark.parametrize('reason', ['no-VERSION', 'disabled'])
def test_no_check_means_no_request(tmp_path, monkeypatch, reason):
    _version()
    root = tmp_path / 'install'
    root.mkdir()
    if reason == 'disabled':
        _write(root / 'VERSION', LOCAL + '\n')
        _write(root / 'sheets/settings.json', '{"update_check": false}\n')
    with _version_source('version') as source:
        source.release.set()
        monkeypatch.setenv('VID2TAB_VERSION_URL', source.url)
        server, app = web.make_server(root / 'sheets', port=0, root=root)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        try:
            assert request(server, 'GET', '/api/hello')[0] == 200
            assert request(server, 'GET', '/api/update')[1]['remote'] is None
            assert not source.entered.wait(.2)
            assert source.calls == []
        finally:
            app.shutdown()
            server.shutdown()
            server.server_close()
            serving.join(5)


def test_update_settings_preserve_the_saved_browser_and_validate_booleans(tmp_path):
    app = web.App(tmp_path / 'sheets')
    try:
        assert app.settings()['update_check'] is True
        assert app.settings()['update_skip'] is None
        assert app.set_settings({'youtube_cookies': 'firefox'})[1] is None
        for enabled in (False, True):
            saved, error = app.set_settings({'update_check': enabled})
            assert error is None and saved['update_check'] is enabled
            assert saved['youtube_cookies'] == 'firefox'
        for invalid in (None, 0, 1, 'false', [], {}):
            saved, error = app.set_settings({'update_check': invalid})
            assert saved is None and error
            assert app.settings()['update_check'] is True
            assert app.cookies() == 'firefox'
    finally:
        app.shutdown()


def test_not_now_skips_only_the_current_remote(app_factory):
    server, app, root = app_factory()
    status, info = _route(server, 'GET', '/api/update')
    assert status == 200 and info['local'] == LOCAL and info['remote'] == REMOTE
    assert info['available'] is True
    assert _route(server, 'POST', '/api/update/skip', {'version': LATER})[0] == 400
    assert _route(server, 'GET', '/api/update')[1]['available'] is True
    assert _route(server, 'POST', '/api/update/skip', {'version': REMOTE})[0] == 200
    assert _route(server, 'GET', '/api/update')[1]['available'] is False
    assert app.settings()['update_skip'] == REMOTE
    restarted, _, _ = app_factory(root=root)
    assert _route(restarted, 'GET', '/api/update')[1]['available'] is False
    newer, _, _ = app_factory(root=root, remote=LATER)
    assert _route(newer, 'GET', '/api/update')[1]['available'] is True


@pytest.mark.parametrize('git, windows, launcher, busy, why', [
    (False, False, True, False, None),
    (True, False, True, False, None),
    (True, True, True, False, 'git-windows'),
    (True, True, True, True, 'git-windows'),
    (True, True, False, True, 'no-launcher'),
    (False, False, True, True, 'busy'),
])
def test_install_kind_and_update_reason(app_factory, monkeypatch, git, windows, launcher, busy, why):
    server, app, root = app_factory()
    if git:
        (root / '.git').mkdir()
    monkeypatch.setattr(web.intake, 'WINDOWS', windows)
    # Switch server platform checks without changing pathlib's host platform.
    monkeypatch.setattr(web, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt' if windows else 'posix'}))
    monkeypatch.setenv('VID2TAB_LAUNCHER', '1' if launcher else '0')
    if busy:
        monkeypatch.setattr(app, 'busy', lambda: True)
    status, info = _route(server, 'GET', '/api/update')
    assert status == 200 and info['kind'] == ('git' if git else 'zip')
    assert info['can_update'] is (why is None) and info['why'] == why


def test_no_launcher_refuses_update_and_keeps_serving(app_factory, monkeypatch):
    server, _, root = app_factory()
    monkeypatch.delenv('VID2TAB_LAUNCHER', raising=False)
    status, info = _route(server, 'GET', '/api/update')
    assert status == 200 and info['available'] is True
    assert info['can_update'] is False and info['why'] == 'no-launcher'
    assert _route(server, 'POST', '/api/update', {}) == (409, {'why': 'no-launcher'})
    assert not server.stopped.is_set() and not (root / RESULT).exists()
    assert _route(server, 'GET', '/api/hello')[0] == 200


def test_no_available_version_refuses_update(app_factory):
    server, _, root = app_factory(remote=LOCAL)
    assert _route(server, 'GET', '/api/update')[1]['available'] is False
    status, info = _route(server, 'POST', '/api/update', {})
    assert status == 409 and 'why' in info
    assert not server.stopped.is_set() and not (root / RESULT).exists()


def test_busy_job_is_not_cancelled_and_new_jobs_are_refused_during_update(app_factory, tmp_path):
    script = tmp_path / 'job.py'
    release = tmp_path / 'finish-job'
    _write(script, 'from pathlib import Path\nimport time\n'
                  f'while not Path({str(release)!r}).exists():\n    time.sleep(.01)\n')
    runner = python_stand_in(tmp_path, script)
    server, app, root = app_factory(python=runner)
    folder = app.sheets / 'synthetic-song'
    folder.mkdir()
    assert app.start(folder, 'edits') is True
    job = app.job
    try:
        assert _route(server, 'GET', '/api/update')[1]['why'] == 'busy'
        assert _route(server, 'POST', '/api/update', {}) == (409, {'why': 'busy'})
        assert app.job is job and job.running and not job.cancelled
        assert job.proc.poll() is None and not server.stopped.is_set()
        assert not (root / RESULT).exists()
        release.touch()
        job.reader.join(10)
        assert not job.reader.is_alive() and job.outcome == 'done'
        assert _route(server, 'POST', '/api/update', {})[0] == 202
        result = _read_result(root)
        assert result['state'] == 'running' and result['from'] == LOCAL and result['to'] == REMOTE
        assert isinstance(result['started'], (int, float))
        assert app.start(folder, 'edits') is False
        assert app.job is job
        status, error = _route(server, 'POST', '/api/sheets', FORM)
        assert status == 409 and error.get('error')
    finally:
        release.touch()
        app.shutdown()
        job.reader.join(10)
        job.proc.stdout.close()


@pytest.fixture
def banner_install(tmp_path, monkeypatch):
    # Add the new module to the minimal install without editing the frozen helper.
    payload = local_zips._payload

    def files(number, **kwargs):
        contents = payload(number, **kwargs)
        contents['VERSION'] = ({0: '2026.12.08-1234560', 1: LOCAL, 2: REMOTE, 3: LATER}[number]
                               + '\n').encode('ascii')
        module = Path(web.__file__).with_name('version.py')
        if module.is_file():
            contents['tabvid/web/version.py'] = module.read_bytes()
        return contents

    monkeypatch.setattr(local_zips, '_payload', files)
    return local_zips.Install(tmp_path).prepare()


@pytest.mark.parametrize('tracking', ['running', 'absent', 'finished'])
@pytest.mark.parametrize('outcome', ['updated', 'up_to_date', 'failed_unchanged',
                                   'rolled_back', 'run_update_again'])
def test_update_outcomes_keep_sheets_and_only_change_a_running_result(banner_install, tracking, outcome):
    install = banner_install
    root = install.root
    if outcome == 'run_update_again':
        # Let the updater worker load; the real launcher-style import child fails.
        _write(root / 'tabvid/__init__.py',
               "import sys\nif sys.argv == ['-c']:\n"
               "    raise RuntimeError('old code cannot start either')\n")
    started = time.time()
    if tracking == 'running':
        _result(root, state='running', **{'from': LOCAL, 'to': REMOTE, 'started': started})
    elif tracking == 'finished':
        _result(root, state='updated', **{'from': 'earlier', 'to': LOCAL, 'finished': 1, 'seen': True})
    original_result = (root / RESULT).read_bytes() if (root / RESULT).exists() else None
    sheets_before = local_zips._protected(root)
    code_before = local_zips._snapshot(root, ignored=(RESULT, '.update-failed.log'))
    if outcome == 'failed_unchanged':
        source = install.folder / 'bad.zip'
        source.write_bytes(b'not a zip')
    else:
        source = install.archive(1 if outcome == 'up_to_date' else 2,
                                 broken=outcome == 'run_update_again')
    if outcome == 'rolled_back':
        done = install.run(source, crash='swap:3')
        assert done.killed, local_zips._output(done)
        assert (root / '.update/recover.py').is_file()
        assert (root / '.update/journal.json').is_file()
        done = install.run(action='recover')
        assert done.returncode == 0, local_zips._output(done)
    else:
        done = install.run(source)
        if outcome in ('updated', 'up_to_date'):
            assert done.returncode == 0, local_zips._output(done)
        else:
            local_zips._plain_failure(done)
    assert local_zips._protected(root) == sheets_before
    if outcome != 'updated':
        assert local_zips._snapshot(root, ignored=(RESULT, '.update-failed.log')) == code_before
    if tracking == 'absent':
        assert not (root / RESULT).exists()
    elif tracking == 'finished':
        assert (root / RESULT).read_bytes() == original_result
    else:
        result = _read_result(root)
        assert result['state'] == outcome
        assert result['from'] == LOCAL
        assert isinstance(result['finished'], (int, float)) and result['finished'] >= started
        if outcome == 'updated':
            assert result['to'] == REMOTE
            assert (root / 'VERSION').read_text(encoding='utf-8').strip() == REMOTE
        if outcome in ('failed_unchanged', 'rolled_back', 'run_update_again'):
            assert isinstance(result['error'], str) and result['error'].strip()
        if outcome in ('rolled_back', 'run_update_again'):
            assert result['log']
            assert (root / '.update-failed.log').read_bytes()


def test_result_is_shown_once_across_restarts(app_factory, tmp_path):
    root = tmp_path / 'install'
    result = {'state': 'updated', 'from': LOCAL, 'to': REMOTE, 'finished': 1}
    _result(root, **result)
    server, _, _ = app_factory(root=root)
    assert _route(server, 'GET', '/api/update')[1]['result'] == result
    assert _route(server, 'POST', '/api/update/seen', {})[0] == 200
    assert _read_result(root) == {**result, 'seen': True}
    assert _route(server, 'GET', '/api/update')[1]['result'] is None
    restarted, _, _ = app_factory(root=root)
    assert _route(restarted, 'GET', '/api/update')[1]['result'] is None
    (root / RESULT).unlink()
    assert _route(restarted, 'POST', '/api/update/seen', {})[0] == 200
    assert not (root / RESULT).exists()


@pytest.mark.parametrize('journal', [False, True], ids=['no-journal', 'journal'])
def test_running_result_at_start_needs_recovery(app_factory, tmp_path, journal):
    root = tmp_path / 'install'
    running = {'state': 'running', 'from': LOCAL, 'to': REMOTE, 'started': 1}
    _result(root, **running)
    if journal:
        _write(root / '.update/journal.json', '{}\n')
    server, _, _ = app_factory(root=root)
    result = _route(server, 'GET', '/api/update')[1]['result']
    if journal:
        assert result == running and _read_result(root) == running
    else:
        assert result['state'] == 'run_update_again'
        assert isinstance(result['error'], str) and result['error'].strip()
        assert result['from'] == LOCAL and result['to'] == REMOTE
        assert _read_result(root) == result


@SOCKETS
def test_update_response_arrives_then_main_returns_75(tmp_path, monkeypatch):
    _version()
    main = importlib.import_module('tabvid.web.__main__')
    root = tmp_path / 'install'
    _write(root / 'VERSION', LOCAL + '\n')
    published = tmp_path / 'new-VERSION'
    _write(published, REMOTE + '\n')
    monkeypatch.setenv('VID2TAB_VERSION_URL', published.as_uri())
    monkeypatch.setenv('VID2TAB_LAUNCHER', '1')
    monkeypatch.setattr(main, 'ROOT', root)
    original_make = web.make_server
    ready, sent, app_closed, server_closed = (threading.Event() for _ in range(4))
    captured, exits, errors = [], [], []

    def make(sheets, port):
        server, app = original_make(sheets, port, root=root)
        original_send = server.RequestHandlerClass._send
        original_shutdown, original_close = app.shutdown, server.server_close

        def send(handler, status, *args, **kwargs):
            answer = original_send(handler, status, *args, **kwargs)
            if status == 202:
                sent.set()
            return answer

        def shutdown():
            assert sent.is_set(), 'main shut down before sending the accepted response'
            original_shutdown()
            app_closed.set()

        def close():
            original_close()
            server_closed.set()

        monkeypatch.setattr(server.RequestHandlerClass, '_send', send)
        monkeypatch.setattr(app, 'shutdown', shutdown)
        monkeypatch.setattr(server, 'server_close', close)
        captured.append((server, app))
        ready.set()
        return server, app

    monkeypatch.setattr(main, 'make_server', make)

    def run():
        try:
            exits.append(main.main(['--sheets', str(root / 'sheets'), '--port', '0', '--no-open']))
        except BaseException as error:
            errors.append(error)
            ready.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert ready.wait(5) and not errors, errors
        server, _ = captured[0]
        _until(lambda: request(server, 'GET', '/api/update')[1]['available'],
               'the file VERSION did not become available')
        status, _, response = request(server, 'POST', '/api/update', {})
        assert status == 202 and response.isclosed()
        worker.join(10)
        assert not worker.is_alive() and not errors, errors
        assert exits == [75]
        assert sent.is_set() and app_closed.is_set() and server_closed.is_set()
        assert server.socket.fileno() == -1
        result = _read_result(root)
        assert result['state'] == 'running' and result['from'] == LOCAL and result['to'] == REMOTE
    finally:
        if worker.is_alive() and captured:
            server, _ = captured[0]
            server.shutdown()
            worker.join(10)
            server.server_close()
