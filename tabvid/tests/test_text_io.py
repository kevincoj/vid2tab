"""UTF-8 files and pipes, using synthetic input and no listening server."""
import ast
import codecs
from importlib import import_module
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'tabvid'
VIDEO = Path(__file__).parent / 'data' / 'synthetic-tab.mp4'
TITLE = 'Étude ‖ 夜'
WARNING_RUNNER = (
    "import runpy, sys, warnings; "
    r"warnings.filterwarnings('error', category=EncodingWarning, module=r'tabvid(\..*)?$'); "
    "module = sys.argv.pop(1); runpy.run_module(module, run_name='__main__')"
)


def test_text_files_and_processes_name_their_encoding():
    failures = []
    for path in sorted(PACKAGE.rglob('*.py')):
        if 'tests' in path.relative_to(PACKAGE).parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            function = call.func
            name = function.id if isinstance(function, ast.Name) else (
                function.attr if isinstance(function, ast.Attribute) else '')
            keywords = {item.arg: item.value for item in call.keywords}
            missing = []
            if name in ('run', 'Popen', 'check_output') and isinstance(function, ast.Attribute) \
                    and isinstance(function.value, ast.Name) and function.value.id == 'subprocess':
                text = any(isinstance(keywords.get(key), ast.Constant) and keywords[key].value is True
                           for key in ('text', 'universal_newlines'))
                if text and 'encoding' not in keywords:
                    missing.append('encoding')
            elif name in ('open', 'read_text', 'write_text', 'NamedTemporaryFile'):
                # These APIs open images, PDFs or a browser, not Python text files.
                if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) \
                        and function.value.id in ('fitz', 'pymupdf', 'Image', 'webbrowser'):
                    continue
                if name in ('read_text', 'write_text'):
                    mode = 'w' if name == 'write_text' else 'r'
                else:
                    index = 1 if isinstance(function, ast.Name) or (
                        isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name)
                        and function.value.id in ('builtins', 'io')) else 0
                    if name == 'NamedTemporaryFile':
                        index = 0
                    given = keywords.get('mode', call.args[index] if len(call.args) > index else None)
                    mode = given.value if isinstance(given, ast.Constant) else (
                        'w+b' if name == 'NamedTemporaryFile' else 'r')
                if 'b' in mode:
                    continue
                if 'encoding' not in keywords:
                    missing.append('encoding')
                if any(letter in mode for letter in 'wax') and 'newline' not in keywords:
                    missing.append('newline')
            if missing:
                failures.append(f'{path.relative_to(ROOT)}:{call.lineno}: {name} needs {", ".join(missing)}')
    assert not failures, '\n' + '\n'.join(failures)


def _cli(module, arguments, *, guarded=True, encoding='cp1252'):
    command = ([sys.executable, '-X', 'warn_default_encoding', '-c', WARNING_RUNNER, module]
               if guarded else [sys.executable, '-m', module])
    return subprocess.run(command + list(map(str, arguments)), cwd=ROOT, capture_output=True,
                          env={**os.environ, 'PYTHONIOENCODING': encoding}, timeout=300)


def _output(done):
    return (done.stdout + done.stderr).decode('utf-8', 'replace')


def _text_bytes(path):
    data = path.read_bytes()
    data.decode('utf-8')
    assert b'\r' not in data, str(path)
    return data


@pytest.fixture(scope='module')
def synthetic_run(tmp_path_factory):
    # A normal UTF-8 build lets the edits test reach its own failure on unfixed code.
    run = tmp_path_factory.mktemp('text-io') / 'run'
    done = _cli('tabvid', [VIDEO, '-o', run, '--title', TITLE, '--accept-guess'],
                guarded=False, encoding='utf-8')
    assert done.returncode == 0, _output(done)
    return run


def test_cli_on_a_windows_like_pipe(tmp_path):
    run = tmp_path / 'run'
    done = _cli('tabvid', [VIDEO, '-o', run, '--title', TITLE, '--accept-guess'])
    assert done.returncode == 0, _output(done)
    assert (run / f'{TITLE}.pdf').is_file(), _output(done)
    assert TITLE in done.stdout.decode('utf-8')
    for path in sorted(run.rglob('*')):
        if path.suffix in ('.json', '.md'):
            _text_bytes(path)


def test_edits_on_a_windows_like_pipe(tmp_path, synthetic_run):
    from tabvid import edits

    run = tmp_path / 'run'
    shutil.copytree(synthetic_run, run)
    original = json.loads((run / 'measures.json').read_text(encoding='utf-8'))
    removal = edits.make_edit(run, 'drop_measures', measures=[original[0]['measure']])
    edits.add(run, removal, edits.targets(run)['revision'])
    done = _cli('tabvid.edits', [run])
    assert done.returncode == 0, _output(done)
    assert TITLE in done.stdout.decode('utf-8')
    assert (run / f'{TITLE}.pdf').is_file()
    saved = json.loads(_text_bytes(run / 'edits.json'))
    assert len(saved['edits']) == 1
    records = json.loads(_text_bytes(run / 'measures-edited.json'))
    assert len(records) == len(original) - 1


def test_job_captures_utf8_from_a_python_child(tmp_path, monkeypatch):
    from tabvid.web.server import Job

    monkeypatch.setenv('PYTHONIOENCODING', 'cp1252')
    script = "print('Stage 1/5: intake'); print(" + repr(TITLE) + ')'
    # Like the real command, index 3 begins the logged arguments and 4 is a local source.
    command = [sys.executable, '-u', '-c', script, str(VIDEO), '--title', TITLE]
    job = Job(tmp_path, 'sheet', command)
    try:
        job.reader.join(30)
        assert not job.reader.is_alive(), 'job reader timed out'
        assert job.outcome == 'done', job.lines
        log = _text_bytes(tmp_path / 'web.log').decode('utf-8')
        assert ' '.join(command[3:]) in log
        assert 'Stage 1/5: intake\n' in log
        assert TITLE + '\n' in log
        assert TITLE in job.lines
    finally:
        if job.proc.poll() is None:
            job.proc.kill()
        job.proc.wait(timeout=10)
        job.reader.join(10)
        job.proc.stdout.close()


def test_intake_replaces_undecodable_child_output():
    from tabvid import intake

    command = [sys.executable, '-c', "import sys; sys.stderr.buffer.write(b'\\xff\\xfe bad'); sys.exit(1)"]
    with pytest.raises(RuntimeError, match='\ufffd\ufffd bad'):
        intake._run(command, 'synthetic child', 30)


@pytest.mark.parametrize('module', ['tabvid.__main__', 'tabvid.edits', 'tabvid.web.__main__'])
@pytest.mark.parametrize('encoding', ['cp1252', 'utf-8', 'UTF8', 'utf_8'])
def test_stdio_helper_through_each_entry_point(module, encoding, monkeypatch):
    main = import_module(module).main
    with io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors='strict') as stdout, \
            io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors='strict') as stderr:
        before = [(stream.encoding, stream.errors) for stream in (stdout, stderr)]
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'stdout', stdout)
            patch.setattr(sys, 'stderr', stderr)
            # Help reaches main without running a pipeline or starting the web server.
            with pytest.raises(SystemExit) as exit_info:
                main(['--help'])
            assert exit_info.value.code == 0
            assert sys.stdout is stdout and sys.stderr is stderr
            for stream, settings in zip((stdout, stderr), before):
                if encoding == 'cp1252':
                    assert codecs.lookup(stream.encoding).name == 'utf-8'
                    assert stream.errors == 'replace'
                else:
                    assert (stream.encoding, stream.errors) == settings
                stream.write('‖')
                stream.flush()
                assert stream.buffer.getvalue().endswith('‖'.encode('utf-8'))
