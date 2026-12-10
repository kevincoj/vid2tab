"""Replace a zip install, keeping a journal until the new code has been checked.

This file is also copied verbatim to .update/recover.py before moving any code.
Recovery therefore uses only the standard library, even when tabvid is missing.
"""
import argparse
import base64
import hashlib
import http.client
import json
import os
from os import open as open_directory
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.request
import zipfile


DEFAULT_URL = 'https://github.com/kevincoj/vid2tab/archive/refs/heads/main.zip'
MANIFEST = '.vid2tab-manifest.json'
RESULT = '.vid2tab-update.json'
NEVER_MANAGED = {'sheets', '.uv', '.venv', '.update', '.git', MANIFEST, RESULT}
ROLLBACK_MESSAGE = 'The update did not finish; Vid2Tab is still the old version.'


def _python_env():
    """Match intake's child environment without loading native packages."""
    return {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}


def _utf8_stdio():
    """Match intake's output encoding without loading native packages."""
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, 'encoding', None)
        if encoding and encoding.lower().replace('-', '').replace('_', '') != 'utf8':
            stream.reconfigure(encoding='utf-8', errors='replace')


def _crash(point):
    if os.environ.get('VID2TAB_UPDATE_CRASH') != point:
        return
    ready = os.environ.get('VID2TAB_UPDATE_CRASH_READY')
    if not ready:
        os._exit(9)
    Path(ready).touch()
    while True:
        time.sleep(.1)


def _sync_folder(folder):
    # Windows does not support opening a directory for fsync this way.
    if os.name != 'nt':
        descriptor = open_directory(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _atomic(path, data):
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _move(temporary, path, replace=True)
    finally:
        temporary.unlink(missing_ok=True)


def _json(path, value):
    _atomic(path, (json.dumps(value, ensure_ascii=False) + '\n').encode('utf-8'))


def write_result(root, **fields):
    """Save the in-app update's result in one replace."""
    _json(Path(root) / RESULT, fields)


def read_result(root):
    try:
        result = json.loads((Path(root) / RESULT).read_text(encoding='utf-8'))
        return result if isinstance(result, dict) else None
    except (OSError, ValueError):
        return None


def _finish_result(root, state, **fields):
    result = read_result(root)
    if result is not None and result.get('state') == 'running':
        write_result(root, **{**result, **fields, 'state': state, 'finished': time.time()})


def _move(source, destination, *, replace=False):
    """Retry Windows sharing violations, as intake does, without copying files.

    Keep this small version here so standalone recovery needs no app imports.
    """
    deadline = time.monotonic() + 2
    while True:
        try:
            if replace:
                source.replace(destination)
            else:
                source.rename(destination)
            _sync_folder(source.parent)
            if source.parent != destination.parent:
                _sync_folder(destination.parent)
            return
        except PermissionError:
            remaining = deadline - time.monotonic()
            if os.name != 'nt' or remaining <= 0:
                raise
            time.sleep(min(.1, remaining))


def _exists(path):
    return path.exists() or path.is_symlink()


def _saved(path):
    return base64.b64encode(path.read_bytes()).decode('ascii') if _exists(path) else None


def _restore(path, saved):
    if saved is None:
        path.unlink(missing_ok=True)
        if path.parent.exists():
            _sync_folder(path.parent)
    else:
        _atomic(path, base64.b64decode(saved))


def _managed(name):
    """Only single, ordinary top-level names can belong to the app."""
    return (isinstance(name, str) and bool(name) and name not in ('.', '..')
            and '/' not in name and '\\' not in name and ':' not in name
            and not name.endswith((' ', '.'))
            and name.casefold() not in NEVER_MANAGED)


def recover(root, *, report=True):
    """Finish an interrupted rollback, or discard an uncommitted download."""
    root = Path(root).resolve()
    workspace = root / '.update'
    journal_path = workspace / 'journal.json'
    if not journal_path.exists():
        if workspace.exists():
            shutil.rmtree(workspace)
        return
    journal = json.loads(journal_path.read_text(encoding='utf-8'))
    log = root / '.update-failed.log'
    _atomic(log, (ROLLBACK_MESSAGE + '\n' + journal.get('error',
            'An unfinished update was recovered.') + '\n').encode('utf-8'))
    number = 0
    while journal['moves']:
        side, name = journal['moves'][-1]
        if side not in ('old', 'new') or not _managed(name):
            raise ValueError('The update journal contains an unsafe path.')
        if side == 'old':
            source, destination = workspace / 'old' / name, root / name
        else:
            source, destination = root / name, workspace / 'new' / name
        # A write-ahead move may not have happened, or may already be undone.
        if _exists(source) and not _exists(destination):
            _move(source, destination)
            number += 1
            _crash(f'rollback:{number}')
        journal['moves'].pop()
        _json(journal_path, journal)
    _restore(root / MANIFEST, journal['manifest'])
    _restore(root / '.venv' / '.vid2tab-installed', journal['stamp'])
    journal_path.unlink()
    _sync_folder(workspace)
    shutil.rmtree(workspace)
    if report:
        _finish_result(root, 'rolled_back', error=journal.get('error') or
                       'An unfinished update was recovered.', log=str(log))
    print(f'{ROLLBACK_MESSAGE} See {log}.')


def _root_id(root):
    resolved = str(Path(root).resolve())
    if os.name == 'nt':
        resolved = resolved.lower()
    return hashlib.sha1(resolved.encode('utf-8')).hexdigest()[:12]


def _hello(port):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=.2)
    try:
        connection.request('GET', '/api/hello')
        response = connection.getresponse()
        if response.status == 200:
            data = json.loads(response.read(16384))
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    return {}


def _stop_servers(root, env):
    """Stop this folder's running app (only this one), by the pid it reports; return how many."""
    identity = _root_id(root)
    stopped = 0
    for port in range(8765, 8785):
        hello = _hello(port)
        if hello.get('app') != 'Vid2Tab' or hello.get('root_id') != identity:
            continue
        pid = hello.get('pid')
        if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
            raise RuntimeError('The running Vid2Tab server could not be stopped.')
        if os.name == 'nt':
            _run(['taskkill', '/PID', str(pid), '/T', '/F'], root, env)
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 10
        while _hello(port).get('pid') == pid:
            if time.monotonic() >= deadline:
                raise RuntimeError('The running Vid2Tab server did not stop.')
            time.sleep(.05)
        stopped += 1
    return stopped


def _extract(archive_path, destination):
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('The update zip is damaged.')
        tops, files = set(), set()
        for entry in archive.infolist():
            name = entry.filename
            parts = PurePosixPath(name).parts
            windows = PureWindowsPath(name)
            mode = entry.external_attr >> 16
            if (not parts or name.startswith('/') or windows.drive or windows.root
                    or '\\' in name or '..' in parts or ':' in name
                    or any(part.endswith((' ', '.')) for part in parts)
                    or stat.S_ISLNK(mode)
                    or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)))):
                raise ValueError('The update zip contains an unsafe path.')
            tops.add(parts[0])
            if not entry.is_dir():
                files.add(tuple(parts))
        if len(tops) != 1:
            raise ValueError('The update zip must contain one top folder.')
        top = next(iter(tops))
        if (top, 'VERSION') not in files or (top, 'tabvid', '__init__.py') not in files:
            raise ValueError('The update zip is missing VERSION or tabvid/__init__.py.')
        destination.mkdir()
        # Extract only app paths. Protected zip entries never reach the install.
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts[1:]
            if not parts or not _managed(parts[0]):
                continue
            target = destination.joinpath(*parts)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.Path(archive, at=entry.filename).open('rb') as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
                    output.flush()
                    os.fsync(output.fileno())
                permissions = (entry.external_attr >> 16) & 0o777
                if permissions:
                    target.chmod(permissions)
        for folder in sorted((path for path in destination.rglob('*') if path.is_dir()),
                             key=lambda path: len(path.parts), reverse=True):
            _sync_folder(folder)
        _sync_folder(destination)


def _run(command, root, env):
    done = subprocess.run(command, cwd=root, env=env, capture_output=True,
                          text=True, encoding='utf-8', errors='replace', timeout=600)
    if done.returncode:
        detail = (done.stderr or done.stdout).strip()
        raise RuntimeError(f'{Path(command[0]).name} failed: {detail or "no output"}')
    return done


def _python(root):
    return root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def _starts(root, env):
    """Whether the code now in the folder loads, in a new process (as the launcher would start it)."""
    try:
        _run([str(_python(root)), '-c', 'import tabvid.web.server'], root, env)
        return True
    except Exception:
        return False


def _install(root, env):
    python = _python(root)
    stamp = root / '.venv' / '.vid2tab-installed'
    previous = stamp.read_text(encoding='utf-8').strip() if stamp.exists() else ''
    requirements = ('requirements-dev.txt' if previous.startswith('requirements-dev.txt ')
                    else 'requirements.txt')
    contents = b''.join(path.read_bytes() for path in
                        (root / 'requirements.txt', root / 'requirements-dev.txt') if path.exists())
    wanted = requirements + ' ' + hashlib.sha1(contents).hexdigest()[:16]
    if previous != wanted:
        _run([str(python), '-m', 'pip', 'install', '--quiet', '--upgrade', 'pip'], root, env)
        _run([str(python), '-m', 'pip', 'install', '--quiet', '-r', requirements], root, env)
        _atomic(stamp, (wanted + '\n').encode('utf-8'))
    _run([str(python), '-m', 'pip', 'install', '--quiet', '--upgrade',
          'yt-dlp[default,deno]'], root, env)
    _run([str(python), '-c', 'import tabvid.web.server'], root, env)
    _run([str(python), '-c',
          'import subprocess; from tabvid.intake import ffmpeg_path, python_env; '
          'subprocess.run([ffmpeg_path(), "-version"], check=True, env=python_env())'], root, env)


def update(root, source=DEFAULT_URL):
    """Install a local zip or URL; return a command exit status."""
    root = Path(root).resolve()
    env = {**_python_env(), 'PYTHONPATH': str(root), 'PYTHONDONTWRITEBYTECODE': '1'}
    workspace = root / '.update'
    journal_path = workspace / 'journal.json'
    committed = False
    stopped = 0
    try:
        recover(root)
        if _exists(root / '.git'):
            print('This copy updates with git: use Update Vid2Tab.command.')
            _finish_result(root, 'failed_unchanged', error='This copy updates with git.')
            return 1
        workspace.mkdir()
        archive_path = workspace / 'main.zip'
        if isinstance(source, str) and source.startswith(('https://', 'http://')):
            with urllib.request.urlopen(source, timeout=60) as incoming, archive_path.open('wb') as output:
                shutil.copyfileobj(incoming, output)
        else:
            shutil.copyfile(Path(source), archive_path)
        _crash('downloaded')
        new = workspace / 'new'
        _extract(archive_path, new)
        _crash('extracted')
        version = (new / 'VERSION').read_text(encoding='utf-8').strip()
        if not version:
            raise ValueError('The update zip has an empty VERSION.')
        if (root / 'VERSION').exists() and (root / 'VERSION').read_text(encoding='utf-8').strip() == version:
            shutil.rmtree(workspace)
            print('Already up to date')
            _finish_result(root, 'up_to_date')
            return 0
        manifest_path = root / MANIFEST
        old_manifest = (json.loads(manifest_path.read_text(encoding='utf-8'))
                        if manifest_path.exists() else {})
        names = sorted(path.name for path in new.iterdir() if _managed(path.name))
        managed = sorted(set(names) | {name for name in old_manifest.get('paths', []) if _managed(name)})
        journal = {'moves': [], 'manifest': _saved(manifest_path),
                   'stamp': _saved(root / '.venv' / '.vid2tab-installed')}
        (workspace / 'old').mkdir()
        # Read and durably save our own source before tabvid can disappear.
        _atomic(workspace / 'recover.py', Path(__file__).read_bytes())
        stopped = _stop_servers(root, env)
        _json(journal_path, journal)
        number = 0
        for name in managed:
            for side, start, end in (
                    ('old', root / name, workspace / 'old' / name),
                    ('new', new / name, root / name)):
                if not _exists(start):
                    continue
                journal['moves'].append([side, name])
                _json(journal_path, journal)
                _move(start, end)
                number += 1
                _crash(f'swap:{number}')
        _crash('removed')
        _install(root, env)
        _crash('installed')
        _json(manifest_path, {'version': version, 'paths': names})
        _crash('manifest')
        journal_path.unlink()
        committed = True
        _sync_folder(workspace)
        _crash('committed')
        shutil.rmtree(workspace)
        print(f'Vid2Tab updated to {version}.')
        if stopped:
            print('Vid2Tab was closed for the update: start it again (double-click Vid2Tab).')
        _finish_result(root, 'updated', to=version)
        return 0
    except Exception as error:
        if committed:
            result = read_result(root)
            if result is not None and result.get('state') == 'running':
                log = root / '.update-failed.log'
                _atomic(log, (str(error) + '\n').encode('utf-8'))
                _finish_result(root, 'run_update_again', error=str(error), log=str(log))
            print('Vid2Tab updated. Temporary update files will be cleaned on the next start.')
            return 0
        if journal_path.exists():
            try:
                journal = json.loads(journal_path.read_text(encoding='utf-8'))
                journal['error'] = str(error)
                _json(journal_path, journal)
                recover(root, report=False)
                # Packages installed by the failed update are not rolled back (a known limit).
                if not _starts(root, env):
                    _finish_result(root, 'run_update_again', error=str(error),
                                   log=str(root / '.update-failed.log'))
                    print('Vid2Tab may not start now: run Update Vid2Tab again '
                          '(it reinstalls what Vid2Tab needs).')
                else:
                    _finish_result(root, 'rolled_back', error=str(error),
                                   log=str(root / '.update-failed.log'))
            except Exception as recovery_error:
                _finish_result(root, 'run_update_again', error=str(recovery_error),
                               log=str(root / '.update-failed.log'))
                print(f'The update could not be recovered yet: {recovery_error}. '
                      'Start Vid2Tab again to finish recovery.')
        else:
            if workspace.exists():
                shutil.rmtree(workspace)
            _finish_result(root, 'failed_unchanged', error=str(error))
            print(f'Vid2Tab could not be updated: {error}.')
        if stopped:
            print('Vid2Tab was closed for the update: start it again (double-click Vid2Tab).')
        return 1


def main(argv=None):
    standalone = Path(__file__).name == 'recover.py'
    if not standalone:
        _utf8_stdio()
    parser = argparse.ArgumentParser(description='Update a Vid2Tab zip install.')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--zip', type=Path)
    sources.add_argument('--url', default=DEFAULT_URL)
    arguments = parser.parse_args(argv)
    if standalone:
        try:
            recover(arguments.root)
            return 0
        except Exception as error:
            print(f'Vid2Tab recovery could not finish: {error}.')
            return 1
    return update(arguments.root, arguments.zip or arguments.url)


if __name__ == '__main__':
    sys.exit(main())
