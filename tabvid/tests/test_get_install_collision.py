"""A foreign Applications entry must not become the installer's launch target."""
import os
from pathlib import Path
import plistlib
import shlex
import subprocess
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.name == 'nt', reason='Mac installer test')


def test_foreign_app_starts_installed_command(tmp_path, monkeypatch):
    home = tmp_path / 'home with spaces'
    home.mkdir()
    install = home / 'Vid2Tab'
    apps = home / 'Applications'
    archive = tmp_path / 'source.zip'
    for key, value in {
        'HOME': home,
        'VID2TAB_GET_DIR': install,
        'VID2TAB_GET_APPS': apps,
        'VID2TAB_GET_ZIP': archive,
    }.items():
        monkeypatch.setenv(key, str(value))
    for key in ('VID2TAB_GET_NO_SETUP', 'VID2TAB_GET_NO_START'):
        monkeypatch.delenv(key, raising=False)
    with zipfile.ZipFile(archive, 'w') as zipped:
        for name in ('install.sh', 'update.sh', 'Vid2Tab.command', 'Update Vid2Tab.command'):
            zipped.writestr(f'fake-tree/{name}', '#!/bin/bash\n')

    app = apps / 'Vid2Tab.app'
    (app / 'Contents').mkdir(parents=True)
    with (app / 'Contents/Info.plist').open('wb') as stream:
        plistlib.dump({'CFBundleIdentifier': 'other.launcher'}, stream)
    before = {path.relative_to(app): path.read_bytes() for path in app.rglob('*') if path.is_file()}

    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    recorded = tmp_path / 'open-args'
    stub = bin_dir / 'open'
    stub.write_text('#!/bin/bash\nprintf "%s\\0" "$@" >> ' + shlex.quote(str(recorded)) + '\n')
    stub.chmod(0o755)
    monkeypatch.setenv('PATH', str(bin_dir) + os.pathsep + os.environ['PATH'])

    done = subprocess.run(['bash'], input=(ROOT / 'get.sh').read_text(),
                          text=True, capture_output=True, timeout=20)
    output = done.stdout + done.stderr
    assert done.returncode == 0, output
    assert recorded.read_bytes().split(b'\0') == [
        b'-a', b'Terminal', str(install.resolve() / 'Vid2Tab.command').encode(), b'']
    assert f'Next time, double-click Vid2Tab.command in {install.resolve()}.' in output
    assert 'open Vid2Tab from Applications' not in output
    assert 'Starting it now in a new Terminal window; you can close this one.' in output
    assert {path.relative_to(app): path.read_bytes() for path in app.rglob('*') if path.is_file()} == before
    assert not list(home.glob('.vid2tab-get.*'))
