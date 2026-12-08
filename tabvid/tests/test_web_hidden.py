"""Review panel commit 5: "Looks fine" hides a warning for one sheet (hidden.json), never changing the sheet,
and counts dismissals per warning rule for the commit 6 export. The summary's warning list is unchanged (a
frozen commit 4 test); GET .../hidden names the hidden ones by stage and the pipeline's message (`detail`)."""
import pytest

from tabvid.tests.test_web import request, server
from tabvid.tests.test_web_edits import _read, _request, _sheet, _wait, _write, _change, app
from tabvid.web.plain import RULES

NARROW = 'measure 2 (row 1) is 40px wide vs a row median of 200px'
EMPTY = 'measure 3 (row 1) is 50px wide vs a typical 200px and holds no notes'
SKIPPED = 'edit e1 (Removed measure 9): no longer matches the sheet (row 4 gone); skipped.'
FAILED = 'stage 5 failed (ValueError: boom); wrote a one-page PDF'


def _with_warnings(app, *messages):
    folder = _sheet(app)
    report = _read(folder, 'report.json')
    report['warnings'] = [{'stage': stage, 'message': message} for stage, message in messages]
    _write(folder, 'report.json', report)
    return folder


def _hide(app, folder, stage, detail, hidden=True):
    return _request(app, folder, 'POST', suffix='hidden', body={'stage': stage, 'detail': detail, 'hidden': hidden})


def _hidden(app, folder):
    status, answer = _request(app, folder, suffix='hidden')
    assert status == 200, answer
    return answer


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob('*')
            if p.is_file() and p.name != 'hidden.json'}


def _rule(message, stage):
    return next(f'{s}: {p.pattern}' for s, p, _, _ in RULES if s in (None, stage) and p.search(message))


def test_without_hidden_file_nothing_is_hidden_and_the_summary_is_unchanged(app):
    folder = _with_warnings(app, ('measures', NARROW), ('structure', EMPTY))
    summary = app.summary(folder)
    assert summary['counts'] == {'problem': 0, 'check': 1, 'note': 1}
    assert [w['rule'] for w in summary['warnings']] == [_rule(NARROW, 'measures'), _rule(EMPTY, 'structure')]
    assert not {'key', 'hidden'} & set().union(*summary['warnings']) and 'hidden' not in summary
    assert _hidden(app, folder) == {'hidden': [], 'dismissed': {}}
    assert not (folder / 'hidden.json').exists()


def test_looks_fine_hides_one_warning_counts_it_and_changes_nothing_else(app):
    folder = _with_warnings(app, ('measures', NARROW), ('structure', EMPTY))
    before, listed = _files(folder), app.summary(folder)['warnings']
    status, answer = _hide(app, folder, 'measures', NARROW)
    assert status == 200, answer
    assert not app.progress(folder)['running']
    summary = app.summary(folder)
    assert summary['warnings'] == listed                  # still listed; the page folds it under "Show hidden"
    assert summary['counts'] == {'problem': 0, 'check': 0, 'note': 1}
    entry, = answer['hidden']
    assert answer == _hidden(app, folder)
    assert entry['stage'] == 'measures' and entry['detail'] == NARROW and entry['text'].startswith('Measure 2 is very narrow')
    assert entry['rule'] == _rule(NARROW, 'measures') and entry['at'] and entry['key']
    assert answer['dismissed'] == {_rule(NARROW, 'measures'): 1}
    assert _files(folder) == before                       # the sheet, report and edits are untouched


def test_show_again_unhides_but_keeps_the_dismissal_count_and_a_second_hide_adds_one(app):
    folder = _with_warnings(app, ('measures', NARROW))
    _hide(app, folder, 'measures', NARROW)
    _hide(app, folder, 'measures', NARROW)                # hiding twice counts once
    status, answer = _hide(app, folder, 'measures', NARROW, hidden=False)
    assert status == 200 and answer['hidden'] == []
    assert app.summary(folder)['counts']['check'] == 1
    assert answer['dismissed'] == {_rule(NARROW, 'measures'): 1}
    _, answer = _hide(app, folder, 'measures', NARROW)
    assert answer['dismissed'] == {_rule(NARROW, 'measures'): 2}


@pytest.mark.parametrize('case', ['unknown', 'problem', 'edits', 'no-detail'])
def test_refused_hides_write_nothing(app, case):
    folder = _with_warnings(app, ('measures', NARROW), ('edits', SKIPPED), ('sheet', FAILED))
    body = {'unknown': {'stage': 'measures', 'detail': 'measure 7 (row 2) is 1px wide vs a row median of 9px'},
            'problem': {'stage': 'sheet', 'detail': FAILED}, 'edits': {'stage': 'edits', 'detail': SKIPPED},
            'no-detail': {'stage': 'measures'}}[case]
    status, answer = _request(app, folder, 'POST', suffix='hidden', body=body)
    assert status == 400 and answer['error']
    assert not (folder / 'hidden.json').exists()


def test_hidden_warning_stays_hidden_after_a_rebuild_and_hide_works_while_a_job_runs(app):
    folder = _with_warnings(app, ('measures', NARROW), ('structure', EMPTY))
    _hide(app, folder, 'measures', NARROW)
    _change(app, folder, 'drop_measures', [9])            # starts the rebuild job
    status, _ = _hide(app, folder, 'structure', EMPTY)    # not a sheet job: allowed while it runs
    assert status == 200
    _wait(app, folder)
    assert {w['message'] for w in _read(folder, 'report.json')['warnings']} >= {NARROW, EMPTY}
    assert {(h['stage'], h['detail']) for h in _hidden(app, folder)['hidden']} == {('measures', NARROW), ('structure', EMPTY)}
    assert app.summary(folder)['counts'] == {'problem': 0, 'check': 0, 'note': 0}


def test_damaged_hidden_file_hides_nothing_and_the_next_hide_starts_a_new_list(app):
    folder = _with_warnings(app, ('measures', NARROW))
    (folder / 'hidden.json').write_text('{not json')
    assert _hidden(app, folder) == {'hidden': [], 'dismissed': {}}
    assert app.summary(folder)['counts']['check'] == 1
    status, answer = _hide(app, folder, 'measures', NARROW)
    assert status == 200 and answer['dismissed'] == {_rule(NARROW, 'measures'): 1}


def test_opened_pdf_refuses_hiding(app):
    folder = _with_warnings(app, ('measures', NARROW))
    _write(folder, 'web.json', {**_read(folder, 'web.json'), 'source': 'pdf'})
    status, _ = _hide(app, folder, 'measures', NARROW)
    assert status == 400 and not (folder / 'hidden.json').exists()


def test_route_hides_and_shows_again(server):
    srv, web_app = server
    folder = _with_warnings(web_app, ('measures', NARROW))
    path = f'/api/sheets/{folder.name}/hidden'
    status, answer, _ = request(srv, 'POST', path, {'stage': 'measures', 'detail': NARROW, 'hidden': True})
    assert status == 200 and len(answer['hidden']) == 1
    status, answer, _ = request(srv, 'GET', path)
    assert status == 200 and answer['hidden'][0]['detail'] == NARROW
    status, answer, _ = request(srv, 'POST', path, {'stage': 'measures', 'detail': NARROW, 'hidden': False})
    assert status == 200 and answer['hidden'] == []
