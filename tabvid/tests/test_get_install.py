"""One-line installs use only local, synthetic zips here; Windows runs in install CI."""
import ast
import os
from pathlib import Path
import plistlib
import re
import shlex
import shutil
import subprocess
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.name == 'nt', reason='get.ps1 runs in the Windows CI install job')
SCRIPTS = ('install.sh', 'update.sh', 'Vid2Tab.command', 'Update Vid2Tab.command')


@pytest.fixture(autouse=True)
def local_install(tmp_path, monkeypatch):
    """Every test isolates HOME and every installer destination from the real account."""
    home = tmp_path / 'home'
    home.mkdir()
    for name in ('VID2TAB_GET_NO_SETUP',):
        monkeypatch.delenv(name, raising=False)
    settings = {
        'HOME': home,
        'VID2TAB_GET_DIR': tmp_path / 'Vid2Tab',
        'VID2TAB_GET_APPS': home / 'Applications',
        'VID2TAB_GET_ZIP': tmp_path / 'source.zip',
        'VID2TAB_GET_NO_START': '1',
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, str(value))
    return settings


def make_zip(path, top='vid2tab-main', fail_setup=False, omit=(), extra=None):
    files = {name: '#!/bin/bash\n' for name in SCRIPTS}
    files['install.sh'] = (
        '#!/bin/bash\n'
        'pwd -P > setup-cwd\n'
        'cat > setup-stdin\n'
        'printf "ran\\n" > setup-marker\n'
        f'exit {1 if fail_setup else 0}\n'
    )
    files['VERSION'] = 'test-version\n'
    files['.vid2tab-manifest.json'] = '{"version":"test-version","paths":[]}\n'
    with zipfile.ZipFile(path, 'w') as archive:
        for name, contents in files.items():
            if name not in omit:
                entry = zipfile.ZipInfo(f'{top}/{name}')
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, contents)
        if extra:
            archive.writestr(extra, 'extra\n')
    return {name: contents.encode() for name, contents in files.items() if name not in omit}


def installer_text():
    script = ROOT / 'get.sh'
    assert script.is_file(), 'get.sh must exist'
    return script.read_text(encoding='utf-8')


def run_installer(text=None):
    # Feed bash just as curl does. The setup stub must receive /dev/null, not this input.
    if text is None:
        text = installer_text() + '\n: installer-stdin-sentinel\n'
    return subprocess.run(['bash'], input=text,
                          text=True, capture_output=True, timeout=20)


def output(done):
    return done.stdout + done.stderr


def no_temp(settings):
    assert not list(settings['VID2TAB_GET_DIR'].parent.glob('.vid2tab-get.*'))


def bundle(settings):
    return settings['VID2TAB_GET_APPS'] / 'Vid2Tab.app'


def snapshot(folder):
    return {str(path.relative_to(folder)): (path.stat().st_mode, path.read_bytes() if path.is_file() else None)
            for path in folder.rglob('*')}


@pytest.mark.parametrize('top', ['vid2tab-main', 'another-folder'])
def test_fresh_install(local_install, top):
    expected = make_zip(local_install['VID2TAB_GET_ZIP'], top=top)
    done = run_installer()
    assert done.returncode == 0, output(done)
    install = local_install['VID2TAB_GET_DIR']
    for name, contents in expected.items():
        assert (install / name).read_bytes() == contents
    assert not (install / top).exists()
    for name in SCRIPTS:
        assert os.access(install / name, os.X_OK), name
    assert (install / 'setup-marker').read_text() == 'ran\n'
    assert (install / 'setup-cwd').read_text().strip() == str(install.resolve())
    assert (install / 'setup-stdin').read_bytes() == b''
    with (bundle(local_install) / 'Contents/Info.plist').open('rb') as stream:
        info = plistlib.load(stream)
    for key, value in {
        'CFBundleExecutable': 'Vid2Tab',
        'CFBundleIdentifier': 'local.vid2tab.launcher',
        'CFBundleName': 'Vid2Tab',
        'CFBundleDisplayName': 'Vid2Tab',
        'CFBundlePackageType': 'APPL',
        'LSMinimumSystemVersion': '10.15',
    }.items():
        assert info[key] == value
    launcher = bundle(local_install) / 'Contents/MacOS/Vid2Tab'
    assert os.access(launcher, os.X_OK)
    text = launcher.read_text()
    assert 'open -a Terminal' in text
    assert f'"{install.resolve()}/Vid2Tab.command"' in text
    assert f'Vid2Tab is installed in {install}.' in output(done)
    assert 'Next time, open Vid2Tab from Applications (or type Vid2Tab in Spotlight).' in output(done)
    no_temp(local_install)


@pytest.mark.parametrize('kind', ['folder', 'file', 'link'])
def test_existing_install_is_untouched(local_install, tmp_path, kind):
    install = local_install['VID2TAB_GET_DIR']
    make_zip(local_install['VID2TAB_GET_ZIP'])
    if kind == 'folder':
        install.mkdir()
        (install / 'keep').write_bytes(b'keep\x00unchanged')
        before = snapshot(install)
    elif kind == 'file':
        install.write_bytes(b'keep\x00unchanged')
        before = install.read_bytes()
    else:
        install.symlink_to(tmp_path / 'missing-target', target_is_directory=True)
        before = os.readlink(install)
    done = run_installer()
    assert done.returncode == 1, output(done)
    assert f'Vid2Tab is already installed in {install}.' in output(done)
    assert f'To start it, open Vid2Tab from Applications. To repair it, run: "{install}/install.sh"' in output(done)
    if kind == 'folder':
        assert snapshot(install) == before
    elif kind == 'file':
        assert install.read_bytes() == before
    else:
        assert install.is_symlink() and os.readlink(install) == before
    assert not bundle(local_install).exists()
    no_temp(local_install)


@pytest.mark.parametrize('bad', ['missing', 'not-zip', 'missing-command', 'missing-setup', 'two-folders', 'top-file'])
def test_bad_download_installs_nothing(local_install, bad):
    archive = local_install['VID2TAB_GET_ZIP']
    if bad == 'not-zip':
        archive.write_bytes(b'not a zip')
    elif bad != 'missing':
        omit = {'missing-command': ('Vid2Tab.command',), 'missing-setup': ('install.sh',)}.get(bad, ())
        extra = {'two-folders': 'other/file', 'top-file': 'outside.txt'}.get(bad)
        make_zip(archive, omit=omit, extra=extra)
    done = run_installer()
    assert done.returncode == 1, output(done)
    assert 'Nothing was installed.' in output(done)
    if bad != 'missing':
        assert 'The download is not a Vid2Tab zip. Nothing was installed.' in output(done)
    assert not local_install['VID2TAB_GET_DIR'].exists()
    assert not bundle(local_install).exists()
    no_temp(local_install)


def test_setup_failure_keeps_install_for_repair(local_install):
    make_zip(local_install['VID2TAB_GET_ZIP'], fail_setup=True)
    done = run_installer()
    assert done.returncode == 1, output(done)
    install = local_install['VID2TAB_GET_DIR']
    assert (install / 'setup-marker').exists()
    assert f'Setup did not finish (see above). Run it again with: "{install}/install.sh"' in output(done)
    assert not bundle(local_install).exists()
    no_temp(local_install)


def test_paths_with_spaces_launch_the_command(local_install, tmp_path, monkeypatch):
    home = tmp_path / 'home with spaces'
    home.mkdir()
    local_install['VID2TAB_GET_DIR'] = home / 'Vid2Tab with spaces'
    local_install['VID2TAB_GET_APPS'] = home / 'My Applications'
    monkeypatch.setenv('HOME', str(home))
    for key in ('VID2TAB_GET_DIR', 'VID2TAB_GET_APPS'):
        monkeypatch.setenv(key, str(local_install[key]))
    make_zip(local_install['VID2TAB_GET_ZIP'])
    done = run_installer()
    assert done.returncode == 0, output(done)
    stub_dir = tmp_path / 'bin'
    stub_dir.mkdir()
    args_file = tmp_path / 'open-args'
    stub = stub_dir / 'open'
    stub.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > ' + shlex.quote(str(args_file)) + '\n')
    stub.chmod(0o755)
    monkeypatch.setenv('PATH', str(stub_dir) + os.pathsep + os.environ['PATH'])
    launcher = bundle(local_install) / 'Contents/MacOS/Vid2Tab'
    launch = subprocess.run([str(launcher)], capture_output=True, text=True, timeout=10)
    assert launch.returncode == 0, output(launch)
    assert args_file.read_bytes().split(b'\0') == [
        b'-a', b'Terminal', str(local_install['VID2TAB_GET_DIR'].resolve() / 'Vid2Tab.command').encode(), b'']


def test_cut_off_download_runs_nothing(local_install):
    make_zip(local_install['VID2TAB_GET_ZIP'])
    lines = installer_text().splitlines(keepends=True)
    run_installer(''.join(lines[:len(lines) // 2]))
    assert not local_install['VID2TAB_GET_DIR'].exists()
    assert not bundle(local_install).exists()
    no_temp(local_install)


@pytest.mark.parametrize('ours', [False, True])
def test_existing_app_is_replaced_only_if_ours(local_install, ours):
    make_zip(local_install['VID2TAB_GET_ZIP'])
    app = bundle(local_install)
    (app / 'Contents').mkdir(parents=True)
    with (app / 'Contents/Info.plist').open('wb') as stream:
        plistlib.dump({'CFBundleIdentifier': 'local.vid2tab.launcher' if ours else 'other.launcher'}, stream)
    (app / 'keep').write_bytes(b'old app')
    before = snapshot(app)
    done = run_installer()
    assert done.returncode == 0, output(done)
    if ours:
        assert not (app / 'keep').exists()
        assert (app / 'Contents/MacOS/Vid2Tab').is_file()
    else:
        assert snapshot(app) == before
        # The spec permits a one-line note without prescribing its wording.
        assert any('Vid2Tab.app' in line for line in output(done).splitlines())
    no_temp(local_install)


def test_zip_install_updates_with_python_and_keeps_status(local_install, tmp_path):
    install = local_install['VID2TAB_GET_DIR']
    (install / '.venv/bin').mkdir(parents=True)
    shutil.copyfile(ROOT / 'update.sh', install / 'update.sh')
    args_file = tmp_path / 'python-args'
    python = install / '.venv/bin/python'
    python.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > ' + shlex.quote(str(args_file)) + '\nexit 3\n')
    python.chmod(0o755)
    done = subprocess.run(['bash', str(install / 'update.sh'), '--zip', 'X'],
                          text=True, capture_output=True, timeout=10)
    assert done.returncode == 3, output(done)
    assert args_file.read_bytes().split(b'\0') == [b'-m', b'tabvid.update', b'--zip', b'X', b'']
    assert 'Updating Vid2Tab (your sheets are not touched) ...' in output(done)
    assert 'not installed with git' not in output(done)


def test_zip_update_without_setup_explains_repair(local_install):
    install = local_install['VID2TAB_GET_DIR']
    install.mkdir()
    shutil.copyfile(ROOT / 'update.sh', install / 'update.sh')
    done = subprocess.run(['bash', str(install / 'update.sh')], text=True, capture_output=True, timeout=10)
    assert done.returncode == 1, output(done)
    assert 'Vid2Tab is not set up yet: run ./install.sh first.' in output(done)


def test_powershell_installer_is_ascii_and_does_not_exit():
    script = ROOT / 'get.ps1'
    assert script.is_file(), 'get.ps1 must exist'
    data = script.read_bytes()
    assert data.isascii()
    text = data.decode('ascii')
    assert not re.search(r'(?im)^\s*exit\b|;\s*exit\b', text)
    assert ('[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol '
            '-bor [Net.SecurityProtocolType]::Tls12') in text
    assert 'curl.exe' in text


@pytest.mark.parametrize('name', ['get.sh', 'get.ps1'])
def test_installers_use_the_updaters_download_url(name):
    tree = ast.parse((ROOT / 'tabvid/update.py').read_text(encoding='utf-8'))
    url = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == 'DEFAULT_URL' for target in node.targets))
    script = ROOT / name
    assert script.is_file(), f'{name} must exist'
    assert url in script.read_text(encoding='utf-8')
