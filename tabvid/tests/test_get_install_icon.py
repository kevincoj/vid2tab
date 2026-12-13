"""Installer icons use local synthetic zips and isolated destinations."""
import os
from pathlib import Path
import plistlib
import subprocess
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.name == 'nt', reason='get.ps1 runs in the Windows CI install job')
BASE_INFO = {
    'CFBundleExecutable': 'Vid2Tab',
    'CFBundleIdentifier': 'local.vid2tab.launcher',
    'CFBundleName': 'Vid2Tab',
    'CFBundleDisplayName': 'Vid2Tab',
    'CFBundlePackageType': 'APPL',
    'LSMinimumSystemVersion': '10.15',
}


@pytest.fixture
def local_install(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    for name in tuple(os.environ):
        if name.startswith('VID2TAB_GET_'):
            monkeypatch.delenv(name)
    settings = {
        'HOME': home,
        'VID2TAB_GET_DIR': tmp_path / 'Vid2Tab',
        'VID2TAB_GET_APPS': home / 'Applications',
        'VID2TAB_GET_SHORTCUTS': home / 'shortcuts',
        'VID2TAB_GET_ZIP': tmp_path / 'source.zip',
        'VID2TAB_GET_NO_SETUP': '1',
        'VID2TAB_GET_NO_START': '1',
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, str(value))
    return settings


def install(settings, icons):
    with zipfile.ZipFile(settings['VID2TAB_GET_ZIP'], 'w') as archive:
        for name in ('install.sh', 'update.sh', 'Vid2Tab.command', 'Update Vid2Tab.command'):
            archive.writestr('vid2tab-main/' + name, '#!/bin/bash\n')
        for name, contents in icons.items():
            archive.writestr('vid2tab-main/icons/' + name, contents)
    done = subprocess.run(['bash'], input=(ROOT / 'get.sh').read_text(encoding='utf-8'),
                          text=True, capture_output=True, timeout=20)
    assert done.returncode == 0, done.stdout + done.stderr
    contents = settings['VID2TAB_GET_APPS'] / 'Vid2Tab.app/Contents'
    with (contents / 'Info.plist').open('rb') as stream:
        info = plistlib.load(stream)
    return contents, info


def test_mac_app_copies_icons_and_sets_plist(local_install):
    icons = {'AppIcon.icns': b'fake icns\x00', 'Assets.car': b'fake assets\x00'}
    contents, info = install(local_install, icons)
    for name, data in icons.items():
        assert (contents / 'Resources' / name).read_bytes() == data
    assert info == dict(BASE_INFO, CFBundleIconFile='AppIcon', CFBundleIconName='AppIcon')


def test_mac_app_without_icons_keeps_original_bundle(local_install):
    contents, info = install(local_install, {})
    assert not (contents / 'Resources').exists()
    assert info == BASE_INFO


def test_windows_shortcuts_use_icon():
    text = (ROOT / 'get.ps1').read_text(encoding='ascii')
    assert 'IconLocation' in text
    assert 'vid2tab.ico' in text
