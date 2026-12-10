"""Portable stand-ins and Windows file locks, using only synthetic runs."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import pytest

from tabvid import edits
from tabvid.tests.stand_in import python_stand_in
from tabvid.tests.test_edits import _make_run, _save_edits


@pytest.mark.parametrize('exit_code', [0, 3])
def test_python_stand_in_preserves_arguments_and_exit_code(tmp_path, exit_code):
    folder = tmp_path / 'stand in'
    folder.mkdir()
    script = folder / 'print argv.py'
    script.write_text('import json, sys\nprint(json.dumps(sys.argv[1:]))\n'
                      f'sys.exit({exit_code})\n', encoding='utf-8', newline='\n')
    stand_in = python_stand_in(folder, script)
    args = ['-u', '-m', 'tabvid', 'a b', 'Étude ‖ 夜', '--title', 'x']
    result = subprocess.run([stand_in, *args], capture_output=True)
    assert result.returncode == exit_code, result.stderr
    assert json.loads(result.stdout) == args
    if os.name != 'nt':
        assert Path(stand_in).read_bytes().startswith(b'#!/bin/sh')


def _prepare_edit(tmp_path):
    folder = tmp_path / 'song'
    _make_run(folder)
    _save_edits(folder, [])
    revision = edits.targets(folder)['revision']
    prepared = edits.make_edit(folder, 'merge', measures=[1, 2])
    return folder, prepared, revision


@pytest.mark.skipif(os.name != 'nt', reason='Windows file locking')
def test_add_succeeds_after_another_reader_closes_edits(tmp_path):
    folder, prepared, revision = _prepare_edit(tmp_path)
    path = folder / 'edits.json'
    before = path.read_bytes()
    opened = threading.Event()

    def read_briefly():
        with path.open('rb'):
            opened.set()
            time.sleep(.5)

    reader = threading.Thread(target=read_briefly)
    reader.start()
    try:
        assert opened.wait(5), 'reader did not open edits.json'
        edits.add(folder, prepared, revision)
    finally:
        reader.join()
    assert path.read_bytes() != before
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['edits'] == [{**prepared[0], 'id': 'e1'}]
    assert saved['future_metadata'] == {'kept': True}
    assert not list(folder.glob('.edits-*.json'))


@pytest.mark.skipif(os.name != 'nt', reason='Windows file locking')
def test_add_reports_a_file_that_stays_open_without_changing_it(tmp_path):
    folder, prepared, revision = _prepare_edit(tmp_path)
    path = folder / 'edits.json'
    before = path.read_bytes()
    with path.open('rb'):
        start = time.monotonic()
        with pytest.raises(OSError) as error:
            edits.add(folder, prepared, revision)
        elapsed = time.monotonic() - start
    assert elapsed < 5
    assert str(error.value) == ("Your changes couldn't be saved because another program is using this sheet's files "
                                '(often antivirus or a sync app like OneDrive). Wait a moment and try again.')
    assert path.read_bytes() == before
    assert not list(folder.glob('.edits-*.json'))
