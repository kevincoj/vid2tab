"""Smoke test on the committed synthetic video (tabvid/tests/data/synthetic-tab.mp4, made by make_synthetic_video.py):
the real CLI and the real web app make a sheet from it, and a job is cancelled. No YouTube, no network.
Runs everywhere; it is the test the Windows CI job is there for (non-ASCII title: UTF-8 output, file names).
python -m pytest tabvid/tests/test_smoke_video.py -q"""
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

DATA = Path(__file__).parent / 'data'
VIDEO = DATA / 'synthetic-tab.mp4'
EXPECTED = json.loads((DATA / 'synthetic-tab.expected.json').read_text(encoding='utf-8'))
TITLE = 'Étude ‖ 夜'          # accented, a symbol outside cp1252, and CJK: what a Windows code page cannot print


def _matches_expected(run):
    """Same measures as on the Mac: count, measures per row, widths within 1 px (OpenCV/NumPy may round a
    pixel differently on another CPU)."""
    records = json.loads((run / 'measures.json').read_text(encoding='utf-8'))
    assert len(records) == EXPECTED['measures']
    rows = sorted({r['row'] for r in records})
    assert [sum(1 for r in records if r['row'] == k) for k in rows] == EXPECTED['rows']
    assert all(abs(r['width'] - w) <= 1 for r, w in zip(records, EXPECTED['widths'])), \
        [r['width'] for r in records]


def test_the_cli_makes_a_sheet_from_the_synthetic_video(tmp_path):
    run = tmp_path / 'run'
    done = subprocess.run([sys.executable, '-m', 'tabvid', str(VIDEO), '-o', str(run), '--title', TITLE,
                           '--accept-guess'], capture_output=True, timeout=300)
    output = done.stdout.decode('utf-8', 'replace') + done.stderr.decode('utf-8', 'replace')
    assert done.returncode == 0, output
    assert (run / f'{TITLE}.pdf').is_file(), output
    assert ' failed' not in (run / 'report.md').read_text(encoding='utf-8'), output     # no stage failed
    assert TITLE in json.loads((run / 'config.json').read_text(encoding='utf-8'))['title']
    _matches_expected(run)


# ---- the web app, its real job subprocess (python -m tabvid) ----

@pytest.fixture
def server(tmp_path):
    if os.environ.get('DELEGATE_IN_CODEX'):
        pytest.skip('no local ports in the Codex sandbox')
    from tabvid.web.server import make_server
    srv, app = make_server(tmp_path / 'sheets', port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, app
    app.shutdown()
    srv.shutdown()
    srv.server_close()


def _request(srv, method, path, body=None, raw=None):
    port = srv.server_address[1]
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    headers = {'Host': f'127.0.0.1:{port}'}
    if body is not None:
        headers['Content-Type'] = 'application/json'
    conn.request(method, path, data, headers)
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    kind = response.getheader('Content-Type', '')
    return response.status, (json.loads(payload) if kind.startswith('application/json') else payload)


def _wait(srv, name, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        progress = _request(srv, 'GET', f'/api/sheets/{name}/progress')[1]
        if not progress['running']:
            return progress
        time.sleep(0.2)
    raise AssertionError(f'timed out: {progress}')


def _new_sheet(srv, title):
    status, data = _request(srv, 'POST', '/api/sheets', {'file': VIDEO.name, 'title': title})
    assert status == 200, data
    name = data['name']
    status, data = _request(srv, 'PUT', f'/api/sheets/{name}/video', raw=VIDEO.read_bytes())
    assert status == 200, data
    return name


def test_the_web_app_makes_a_sheet_from_the_synthetic_video(server):
    srv, app = server
    name = _new_sheet(srv, TITLE)
    progress = _wait(srv, name)
    assert progress['outcome'] == 'done', progress
    status, data = _request(srv, 'POST', f'/api/sheets/{name}/crop', {'crop': [0, 0, 960, 304], 'masks': []})
    assert status == 200, data
    progress = _wait(srv, name)
    assert progress['outcome'] == 'done', progress
    status, pdf = _request(srv, 'GET', f'/files/{name}/sheet.pdf')
    assert status == 200 and pdf.startswith(b'%PDF')
    _matches_expected(app.sheets / name)
    log = (app.sheets / name / 'web.log').read_bytes().decode('utf-8')
    assert 'Stage 5/5' in log


def test_a_running_web_job_is_cancelled_and_the_next_one_runs(server):
    srv, app = server
    name = _new_sheet(srv, 'Cancel me')
    status, data = _request(srv, 'POST', f'/api/sheets/{name}/cancel', {})
    assert status == 200, data
    progress = _wait(srv, name, timeout=30)
    assert progress['outcome'] == 'cancelled', progress
    again = _new_sheet(srv, 'After the cancel')
    assert _wait(srv, again)['outcome'] == 'done'
