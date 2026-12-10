"""Review checks for native imports and updates that keep the same version."""
import json
import os
from pathlib import Path
import runpy
import sys

import pytest


def _worker(root, action, source):
    # Reuse the local pip stand-in and real child checks in the approved worker.
    worker = runpy.run_path(str(Path(__file__).with_name('test_update.py')))['_worker']
    status = worker(root, action, source)
    print('Native modules: ' + json.dumps({name: name in sys.modules
                                          for name in ('cv2', 'numpy')}))
    return status


@pytest.mark.parametrize('bad_zip', [False, True], ids=['update', 'bad-zip'])
def test_updater_does_not_load_native_packages(tmp_path, monkeypatch, bad_zip):
    from tabvid.tests import test_update

    install = test_update.Install(tmp_path).prepare()
    before = test_update._snapshot(install.root)
    if bad_zip:
        source = tmp_path / 'bad.zip'
        source.write_bytes(b'not a zip')
    else:
        source = install.archive()
    # _invoke starts this file's small worker in a fresh process.
    monkeypatch.setattr(test_update, 'THIS_FILE', Path(__file__).resolve())
    done = test_update._invoke(install.root, install.notes, source)
    if bad_zip:
        test_update._plain_failure(done)
        test_update._assert_old(install, before)
    else:
        assert done.returncode == 0, test_update._output(done)
        test_update._assert_version(install, 2, before)
    report = next(line.removeprefix('Native modules: ') for line in done.stdout.splitlines()
                  if line.startswith('Native modules: '))
    assert json.loads(report) == {'cv2': False, 'numpy': False}, test_update._output(done)


@pytest.mark.skipif(bool(os.environ.get('DELEGATE_IN_CODEX')),
                    reason='no local ports in the Codex sandbox')
def test_same_version_keeps_this_installs_server_running(tmp_path):
    from tabvid.tests import test_update

    install = test_update.Install(tmp_path).prepare()
    source = install.archive(1)
    before = test_update._snapshot(install.root)
    with test_update._server(install) as server:
        done = test_update._invoke(install.root, install.notes, source)
        assert done.returncode == 0, test_update._output(done)
        assert server.poll() is None
        assert test_update._snapshot(install.root) == before
