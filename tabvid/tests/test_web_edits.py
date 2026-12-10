"""Review panel API contracts, with synthetic music and no sockets except route tests.

The in-memory requests use the real handler and App without choosing names for new
App methods. The subprocess runner accepts only local rebuilds and a stub remake.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from tabvid import edits
from tabvid.tests.test_edits import _make_run, _pipeline_files, _save_edits
from tabvid.tests.test_edits_restore import _run as _restore_run
from tabvid.tests.test_timing import scroll_run
from tabvid.tests.test_timing_edits import _add_images, _page, _replay
from tabvid.tests.test_web import request, server, stub_server, wait
from tabvid.web.plain import explain, measures_of
from tabvid.web.server import App, Handler


def _read(folder, name):
    return json.loads((folder / name).read_text())


def _write(folder, name, value):
    (folder / name).write_text(json.dumps(value, indent=2) + '\n')


def _records(folder):
    name = 'measures-edited.json' if (folder / 'measures-edited.json').exists() else 'measures.json'
    return _read(folder, name)


def _request(app, folder, method='GET', suffix='edits', body=None):
    """Dispatch the public route without opening a port or depending on App method names."""
    handler = Handler.__new__(Handler)
    handler.app = app
    handler.path = f'/api/sheets/{folder.name}/{suffix}'
    handler._local = lambda: True
    handler._body = lambda: body
    handler._json = lambda data, status=200: (int(status), data)
    handler._error = lambda status, message: (int(status), {'error': message})
    return handler.do_GET() if method == 'GET' else handler.do_POST()


def _view(app, folder):
    status, data = _request(app, folder)
    assert status == 200, data
    return data


def _post(app, folder, action, measures=None, rows=None, revision=None):
    if revision is None:
        revision = _view(app, folder)['revision']
    body = {'revision': revision, 'action': action}
    if measures is not None:
        body['measures'] = measures
    if rows is not None:
        body['rows'] = rows
    return _request(app, folder, 'POST', body=body)


def _wait(app, folder):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        progress = app.progress(folder)
        if not progress['running']:
            return progress
        time.sleep(.02)
    pytest.fail(f'rebuild did not finish: {progress}')


def _change(app, folder, action, measures=None, rows=None):
    status, answer = _post(app, folder, action, measures, rows)
    assert status == 200, answer
    assert answer['kind'] == 'edits'
    assert isinstance(answer['edits'], dict)
    progress = _wait(app, folder)
    assert progress['outcome'] == 'done', progress
    assert progress['state'] == 'done'
    assert answer['edits']['revision'] == _view(app, folder)['revision']
    _assert_layout(app, folder)
    return answer


def _undo(app, folder, edit_id):
    status, answer = _request(app, folder, 'POST', 'edits/undo',
                            {'revision': _view(app, folder)['revision'], 'id': edit_id})
    assert status == 200, answer
    assert answer['kind'] == 'edits' and isinstance(answer['edits'], dict)
    assert _wait(app, folder)['outcome'] == 'done'
    _assert_layout(app, folder)
    return answer


def _assert_layout(app, folder):
    layout = app.layout(folder)
    assert layout['measures'] is True
    boxes = [m for page in layout['pages'] for line in page['lines'] for m in line['measures']]
    assert [m['n'] for m in boxes] == [r['measure'] for r in _records(folder)]


RUNNER = r'''
import json, os, shutil, sys, time
from pathlib import Path
args = sys.argv[1:]
assert args[:2] == ['-u', '-m'], args
if args[2] == 'tabvid.edits':
    assert len(args) == 4, args
    folder = Path(args[3])
elif args[2] == 'tabvid':
    folder = Path(args[args.index('-o') + 1])
    source = folder / 'stub-played'
    assert source.is_dir(), 'only the local stub remake is allowed'
    assert '--until' not in args, 'intake is never allowed in these tests'
    if '--as-played' in args:
        for name in ('rows.json', 'measures.json', 'replays.json', 'report.json'):
            shutil.copy2(source / name, folder / name)
        shutil.copytree(source / 'measures', folder / 'measures', dirs_exist_ok=True)
        for name in ('measures-replayed.json',):
            (folder / name).unlink(missing_ok=True)
        shutil.rmtree(folder / 'measures-replayed', ignore_errors=True)
    config = json.loads((folder / 'config.json').read_text())
    config['layout'] = 'as played' if '--as-played' in args else 'as written'
    config['title'] = args[args.index('--title') + 1]
    (folder / 'config.json').write_text(json.dumps(config))
    (folder / 'stub-argv.json').write_text(json.dumps(args))
else:
    raise AssertionError(args)
(folder / 'job-ready').touch()
deadline = time.monotonic() + 20
while (folder / 'job-hold').exists():
    assert time.monotonic() < deadline, 'test did not release rebuild'
    time.sleep(.01)
if (folder / 'job-fail').exists():
    print('Synthetic rebuild failed', flush=True)
    sys.exit(1)
sys.path.insert(0, os.getcwd())
from tabvid.edits import main
sys.exit(main([str(folder)]))
'''


@pytest.fixture
def app(tmp_path):
    script = tmp_path / 'local_rebuild.py'
    script.write_text(RUNNER)
    from tabvid.tests.stand_in import python_stand_in
    runner = python_stand_in(tmp_path, script)
    instance = App(tmp_path / 'sheets', python=str(runner))
    yield instance
    instance.shutdown()


def _finish(app, folder, layout='as played'):
    config = _read(folder, 'config.json')
    config.update(layout=layout, masks=[], crop=[0, 0, 800, 160])
    _write(folder, 'config.json', config)
    _write(folder, 'web.json', {'source': 'synthetic.mp4', 'title': config['title'],
                              'artist': config.get('artist', ''), 'created': 1, 'layout': layout})
    report = _read(folder, 'report.json') if (folder / 'report.json').exists() else {'stages': {}, 'warnings': []}
    report['stages'].setdefault('measures', {}).setdefault('measures', len(_read(folder, 'measures.json')))
    _write(folder, 'report.json', report)
    assert edits.main([str(folder)]) == 0
    assert app.state(folder) == 'done'
    _assert_layout(app, folder)
    return folder


def _sheet(app, name='song', counts=(4, 4, 4), scrolling=False, stacked=False):
    folder = app.sheets / name
    specs = [([20 * i, 20 * i + 9.5], [[200 * j, 200 * (j + 1)] for j in range(n)])
             for i, n in enumerate(counts)]
    records, rows = _make_run(folder, specs)
    for record in records:
        record['row_x0'] += .125
        record['row_x1'] += .125
        record['staff_lines'] = [y + .125 for y in record['staff_lines']]
    for row in rows:
        row['seconds'] = [v + .125 for v in row['seconds']]
        if scrolling:
            row.update(scroll=True, views=[], view_width=400)
        if stacked:
            row['seconds'] = [.125, 9.625]
            row['slot'] = row['row'] - 1
    if stacked:
        for record in records:
            record['slot'] = record['row'] - 1
    _write(folder, 'measures.json', records)
    _write(folder, 'rows.json', rows)
    _write(folder, 'frames/frames.json', {'fps': 2, 'count': len(rows)})
    return _finish(app, folder)


def _replays(app, name='replay', layout='as written'):
    folder = app.sheets / name
    _restore_run(folder, layout=layout)
    (folder / 'frames').mkdir()
    rows = _read(folder, 'rows.json')
    for row in rows:
        first = (row['row'] - 1) * 20
        row['frames'] = list(range(first, first + 20))
        for frame in row['frames']:
            shutil.copyfile(folder / row['image'], folder / 'frames' / f'{frame:06d}.png')
    _write(folder, 'rows.json', rows)
    _write(folder, 'frames/frames.json', {'fps': 2, 'count': 140})
    return _finish(app, folder, layout)


def _hand(folder, action, numbers=(), row_number=None, edit_id='hand'):
    current = _records(folder)
    selected = [next(r for r in current if r['measure'] == n) for n in numbers]
    row_number = row_number if row_number is not None else selected[0]['row']
    row = next(r for r in _read(folder, 'rows.json') if r['row'] == row_number)
    anchor = {'seconds': row['seconds']}
    if 'slot' in row:
        anchor['slot'] = row['slot']
    result = {'id': edit_id, 'action': action, 'row': anchor}
    if action in ('merge', 'drop_measures'):
        result['x'] = [[r['row_x0'], r['row_x1']] for r in selected]
    return result


def _compare_hand(app, folder, operations, tmp_path):
    """Build a second sheet from explicit anchors and compare records and cut pixels."""
    other = tmp_path / 'hand'
    shutil.copytree(folder, other)
    _save_edits(other, operations)
    assert edits.main([str(other)]) == 0
    assert _records(folder) == _records(other)
    for record in _records(other):
        assert (folder / record['image']).read_bytes() == (other / record['image']).read_bytes()
    _assert_layout(app, folder)


# Frozen from the current layout before the API implementation, not generated by the tests.
LAYOUT_HASHES = {
    'page': 'cc5728b5be6d4727a5e8f40300557aa315fd18d28de103eb6fd5a004f0368695',
    'scroll': '01afeee0f43302c8694f9d232990966a3c6eb7742cfd1abe769d0836eb506f7f',
    'replay': 'efd8d06dfe2db1e0defa61d0ca9654ae5d6dfe177ab5ef826e016567bdfd5e76',
}


@pytest.mark.parametrize('kind', ['page', 'scroll', 'replay'])
def test_no_edits_preserves_summary_and_page_layout(app, tmp_path, monkeypatch, kind):
    if kind == 'page':
        folder = _page(app.sheets / kind)
    elif kind == 'scroll':
        folder = scroll_run(app.sheets / kind, cursor=True)
        _add_images(folder, _read(folder, 'measures.json'))
    else:
        folder = _replay(app.sheets / kind, monkeypatch, two_replays=True)
    _finish(app, folder, 'as written' if kind == 'replay' else 'as played')
    config, report, web = (_read(folder, n) for n in ('config.json', 'report.json', 'web.json'))
    warnings = explain(report['warnings'], (config.get('range') or {}).get('start', 0))
    for warning in warnings:
        warning['measures'] = measures_of(warning, report['warnings'])
    expected = {'name': folder.name, 'title': config['title'], 'artist': config.get('artist', ''),
                'source': 'synthetic.mp4', 'file': None, 'video_id': '', 'created': 1,
                'updated': app.pdf(folder).stat().st_mtime, 'range': config.get('range'),
                'layout': web['layout'], 'state': 'done', 'pdf': app.pdf(folder).name,
                'pages': report['stages']['sheet']['pages'], 'measures': len(_records(folder)),
                'warnings': warnings,
                'counts': {level: sum(w['level'] == level for w in warnings)
                           for level in ('problem', 'check', 'note')}}
    actual = app.summary(folder)
    assert actual.pop('edits', 0) == 0
    assert actual == expected
    digest = hashlib.sha256(json.dumps(app.layout(folder), sort_keys=True).encode()).hexdigest()
    assert digest == LAYOUT_HASHES[kind]


@pytest.mark.parametrize('kind', ['page', 'scroll', 'replay', 'as-played'])
def test_get_without_edits_lists_current_measures_and_allowed_actions(app, kind):
    replay = kind in ('replay', 'as-played')
    folder = (_replays(app, layout='as played' if kind == 'as-played' else 'as written')
              if replay else _sheet(app, counts=(4,) if kind == 'scroll' else (4, 4),
                                    scrolling=kind == 'scroll'))
    data = _view(app, folder)
    assert data['revision'] == '' and data['broken'] is False and data['edits'] == []
    assert data['layout'] == ('as written' if kind == 'replay' else 'as played')
    assert data['scrolling'] is (kind == 'scroll')
    records = _records(folder)
    expected = []
    for i, record in enumerate(records):
        next_row = records[i + 1]['row'] if i + 1 < len(records) else None
        expected.append({'n': record['measure'], 'row': record['row'], 'from': [record['measure']],
                         'can': {'drop_row': kind != 'scroll', 'drop_measures': True,
                                 'join_next': record['row'] == next_row}})
    assert [{k: v for k, v in m.items() if k != 'printed'} for m in data['measures']] == expected   # printed: test_printed_numbers.py
    assert app.summary(folder)['edits'] == 0
    if kind != 'replay':
        assert data['replays'] == []
    else:
        rows = _read(folder, 'rows.json')
        assert data['replays'] == [
            {'row': row, 'of': original, 'seconds': rows[row - 1]['seconds'],
             'measures': 4, 'restored': None} for row, original in ((5, 3), (6, 4))]


def test_targets_do_not_offer_joins_across_staff_slots_or_removed_music(app):
    folder = _sheet(app, counts=(4, 4), stacked=True)
    data = edits.targets(folder)
    assert data['measures'][3]['can']['join_next'] is False
    assert data['measures'][7]['can']['join_next'] is False
    _change(app, folder, 'drop_measures', [2])
    data = edits.targets(folder)
    assert data['measures'][0]['from'] == [1]
    assert data['measures'][1]['from'] == [3]
    assert data['measures'][0]['can']['join_next'] is False
    assert data['measures'][1]['can']['join_next'] is True


@pytest.mark.parametrize('action,numbers', [('drop_row', [6]), ('drop_measures', [6, 7]),
                                          ('merge', [6, 7])])
@pytest.mark.parametrize('stacked', [False, True], ids=['page', 'stacked'])
def test_actions_save_exact_current_anchors_and_equal_hand_written_edits(app, tmp_path, action, numbers, stacked):
    folder = _sheet(app, counts=(4, 4), stacked=stacked)
    before = _pipeline_files(folder)
    hand = _hand(folder, action, numbers)
    prepared = edits.make_edit(folder, action, measures=numbers)
    assert len(prepared) == 1
    assert prepared[0]['row'] == hand['row']
    if 'x' in hand:
        assert prepared[0]['x'] == hand['x']
        assert all(x % 1 == .125 for pair in prepared[0]['x'] for x in pair)
    _change(app, folder, action, numbers)
    saved = _read(folder, 'edits.json')['edits'][0]
    assert saved['id'] == 'e1' and saved['action'] == action
    assert saved['row'] == hand['row']
    if 'x' in hand:
        assert saved['x'] == hand['x']
    assert isinstance(saved['label'], str) and saved['label']
    if action != 'drop_row':
        assert '6' in saved['label']
    assert _pipeline_files(folder) == before
    hand['id'] = saved['id']
    _compare_hand(app, folder, [hand], tmp_path)
    if stacked:
        original = _read(folder, 'measures.json')[:4]
        assert [{k: v for k, v in r.items() if k != 'from'} for r in _records(folder)[:4]] == original


@pytest.mark.parametrize('action,count', [('drop_measures', 6), ('merge', 7)])
def test_scrolling_strip_allows_removing_measures_and_joining(app, tmp_path, action, count):
    folder = _sheet(app, counts=(8,), scrolling=True)
    hand = _hand(folder, action, [3, 4], edit_id='e1')
    _change(app, folder, action, [3, 4])
    assert len(_records(folder)) == count
    assert _view(app, folder)['scrolling'] is True
    _compare_hand(app, folder, [hand], tmp_path)


def test_restore_makes_one_edit_per_row_with_saved_slots_and_replay_sources(app, tmp_path):
    folder = _replays(app)
    rows = _read(folder, 'rows.json')
    for row in rows:
        row['slot'] = (row['row'] - 1) % 2
    _write(folder, 'rows.json', rows)
    hands = [_hand(folder, 'restore_row', row_number=n, edit_id=f'e{i}') for i, n in enumerate((5, 6), 1)]
    prepared = edits.make_edit(folder, 'restore_row', rows=[5, 6])
    assert [e['row'] for e in prepared] == [e['row'] for e in hands]
    _change(app, folder, 'restore_row', rows=[5, 6])
    assert [r['restored'] for r in _view(app, folder)['replays']] == ['e1', 'e2']
    assert [r['from'] for r in _records(folder) if r['row'] in (5, 6)] == [[n] for n in range(21, 29)]
    _compare_hand(app, folder, hands, tmp_path)


def test_second_edit_uses_edited_numbers_and_a_join_can_be_joined_again(app, tmp_path):
    folder = _sheet(app)
    first = _hand(folder, 'merge', [2, 3], edit_id='e1')
    _change(app, folder, 'merge', [2, 3])
    assert _records(folder)[4]['from'] == [6]
    second = _hand(folder, 'drop_measures', [5], edit_id='e2')
    _change(app, folder, 'drop_measures', [5])
    assert all(6 not in r['from'] for r in _records(folder))
    assert any(r['from'] == [5] for r in _records(folder))
    joined = edits.make_edit(folder, 'merge', measures=[2, 3])[0]
    assert joined['x'][0] == [200.125, 600.125]
    third = _hand(folder, 'merge', [2, 3], edit_id='e3')
    _change(app, folder, 'merge', [2, 3])
    assert _records(folder)[1]['from'] == [2, 3, 4]
    _compare_hand(app, folder, [first, second, third], tmp_path)


@pytest.mark.parametrize('action,selection', [
    ('drop_measures', [99]), ('drop_measures', [4, 5]), ('drop_measures', [1, 3]),
    ('merge', [1, 2, 3]), ('merge', [4, 5]), ('drop_row', [1, 2]),
])
@pytest.mark.parametrize('existing', [False, True], ids=['absent-file', 'existing-file'])
def test_invalid_selection_is_a_plain_400_and_does_not_write_or_start(app, action, selection, existing):
    folder = _sheet(app)
    if existing:
        _save_edits(folder, [])
    path = folder / 'edits.json'
    before = path.read_bytes() if path.exists() else None
    with pytest.raises(ValueError) as error:
        edits.make_edit(folder, action, measures=selection)
    assert str(error.value) and '\n' not in str(error.value)
    status, data = _post(app, folder, action, selection)
    assert status == 400 and data['error']
    assert (path.read_bytes() if path.exists() else None) == before
    assert app.job is None


@pytest.mark.parametrize('kind', ['scrolling-row', 'removed-gap', 'not-replayed', 'already-restored'])
def test_unavailable_actions_are_refused_without_changing_saved_edits(app, kind):
    folder = _replays(app) if kind in ('not-replayed', 'already-restored') else _sheet(app, scrolling=kind == 'scrolling-row')
    action, kwargs = 'drop_row', {'measures': [2]}
    if kind == 'removed-gap':
        _change(app, folder, 'drop_measures', [2])
        action, kwargs = 'merge', {'measures': [1, 2]}
    elif kind == 'not-replayed':
        action, kwargs = 'restore_row', {'rows': [1]}
    elif kind == 'already-restored':
        _change(app, folder, 'restore_row', rows=[5])
        action, kwargs = 'restore_row', {'rows': [5]}
    path = folder / 'edits.json'
    before = path.read_bytes() if path.exists() else None
    old_job = app.job
    with pytest.raises(ValueError):
        edits.make_edit(folder, action, **kwargs)
    status, data = _post(app, folder, action, **kwargs)
    assert status == 400 and data['error']
    assert (path.read_bytes() if path.exists() else None) == before
    assert app.job is old_job


@pytest.mark.parametrize('opened', [False, True], ids=['unfinished', 'opened-pdf'])
def test_get_needs_a_finished_video_sheet_and_post_refuses_opened_pdf(app, opened):
    folder = _sheet(app)
    if opened:
        web = _read(folder, 'web.json')
        _write(folder, 'web.json', {**web, 'source': 'pdf', 'pages': 1})
    else:
        app.pdf(folder).unlink()
    status, data = _request(app, folder)
    assert status == 409 and data['error']
    if opened:
        status, data = _request(app, folder, 'POST', body={'revision': '', 'action': 'merge', 'measures': [1, 2]})
        assert status == 400 and data['error']
    assert not (folder / 'edits.json').exists() and app.job is None


def test_stale_revision_is_a_409_and_never_changes_the_file(app):
    folder = _sheet(app)
    stale = _view(app, folder)['revision']
    _change(app, folder, 'merge', [2, 3])
    before = (folder / 'edits.json').read_bytes()
    job = app.job
    requests = [('edits', {'action': 'drop_measures', 'measures': [5]}),
                ('edits/undo', {'id': 'e1'})]
    for suffix, body in requests:
        status, data = _request(app, folder, 'POST', suffix, {'revision': stale, **body})
        assert status == 409
        assert data['error'] == 'This sheet changed in another window; reload it.'
        assert (folder / 'edits.json').read_bytes() == before
        assert app.job is job


@pytest.mark.skipif(os.name == 'nt', reason='Windows cannot replace a file while a reader holds it open')
def test_add_is_atomic_preserves_unknown_keys_and_updates_provenance(app):
    folder = _sheet(app)
    _save_edits(folder, [])
    before = (folder / 'edits.json').read_bytes()
    revision = edits.targets(folder)['revision']
    prepared = edits.make_edit(folder, 'merge', measures=[2, 3])
    earliest = datetime.now(timezone.utc)
    with (folder / 'edits.json').open('rb') as old_file:
        edits.add(folder, prepared, revision)
        assert old_file.read() == before, 'readers holding the old file must see the complete old document'
    saved = _read(folder, 'edits.json')
    assert saved['future_metadata'] == {'kept': True}
    assert saved['version'] == 1
    assert saved['edits'][0]['id'] == 'e1' and saved['edits'][0]['label']
    made = datetime.fromisoformat(saved['made'].replace('Z', '+00:00'))
    assert earliest.timestamp() - 1 <= made.timestamp() <= time.time() + 1
    code = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    assert saved['code'] == code
    assert edits.targets(folder)['revision'] != revision
    assert edits.targets(folder)['edits'][0]['state'] == 'pending'
    assert app.job is None, 'the storage function does not start jobs'
    current = (folder / 'edits.json').read_bytes()
    with pytest.raises(ValueError, match='This sheet changed in another window; reload it[.]'):
        edits.add(folder, prepared, revision)
    with pytest.raises(ValueError, match='This sheet changed in another window; reload it[.]'):
        edits.undo(folder, 'e1', revision)
    assert (folder / 'edits.json').read_bytes() == current


def test_storage_undo_keeps_the_highest_id_even_after_all_edits_are_removed(app):
    folder = _sheet(app)
    saved = _hand(folder, 'merge', [2, 3], edit_id='e20')
    saved['label'] = 'Joined measures 2 and 3'
    _save_edits(folder, [saved])
    revision = edits.targets(folder)['revision']
    edits.undo(folder, 'e20', revision)
    assert _read(folder, 'edits.json')['edits'] == []
    assert _read(folder, 'edits.json')['future_metadata'] == {'kept': True}
    revision = edits.targets(folder)['revision']
    edits.add(folder, edits.make_edit(folder, 'merge', measures=[2, 3]), revision)
    assert _read(folder, 'edits.json')['edits'][0]['id'] == 'e21'


def test_undo_middle_independent_edit_keeps_ids_and_the_remaining_music(app, tmp_path):
    folder = _sheet(app)
    first = _hand(folder, 'merge', [1, 2], edit_id='e1')
    _change(app, folder, 'merge', [1, 2])
    _change(app, folder, 'drop_measures', [5])
    third = _hand(folder, 'drop_measures', [8], edit_id='e3')
    _change(app, folder, 'drop_measures', [8])
    answer = _undo(app, folder, 'e2')
    assert answer['undone'] == ['e2'] and answer['also'] == []
    assert [e['id'] for e in _read(folder, 'edits.json')['edits']] == ['e1', 'e3']
    _compare_hand(app, folder, [first, third], tmp_path)
    _undo(app, folder, 'e3')
    _undo(app, folder, 'e1')
    assert _read(folder, 'edits.json')['edits'] == []
    assert not (folder / 'measures-edited.json').exists()
    assert _records(folder) == _read(folder, 'measures.json')
    _change(app, folder, 'merge', [2, 3])
    assert _read(folder, 'edits.json')['edits'][0]['id'] == 'e4'


@pytest.mark.parametrize('unrelated', [False, True], ids=['all-undone', 'independent-edit-stays'])
def test_undo_join_also_undoes_removal_of_its_record(app, tmp_path, unrelated):
    folder = _sheet(app, counts=(6, 4))
    _change(app, folder, 'merge', [4, 5])
    if unrelated:
        independent = _hand(folder, 'drop_measures', [8], edit_id='e2')
        _change(app, folder, 'drop_measures', [8])
    _change(app, folder, 'drop_measures', [4])
    dependent = _read(folder, 'edits.json')['edits'][-1]
    answer = _undo(app, folder, 'e1')
    assert answer['undone'] == ['e1', dependent['id']]
    assert answer['also'] == [dependent['label']]
    assert [e['id'] for e in _read(folder, 'edits.json')['edits']] == (['e2'] if unrelated else [])
    _compare_hand(app, folder, [independent] if unrelated else [], tmp_path)


def test_undo_tracks_transitive_joins_and_keeps_an_independent_later_edit(app):
    folder = _sheet(app)
    _change(app, folder, 'merge', [1, 2])
    _change(app, folder, 'merge', [1, 2])
    _change(app, folder, 'drop_measures', [1])
    _change(app, folder, 'drop_measures', [5])
    saved = _read(folder, 'edits.json')['edits']
    answer = _undo(app, folder, 'e1')
    assert answer['undone'] == ['e1', 'e2', 'e3']
    assert answer['also'] == [e['label'] for e in saved[1:3]]
    assert [e['id'] for e in _read(folder, 'edits.json')['edits']] == ['e4']
    assert [r['from'] for r in _records(folder)] == [[n] for n in range(1, 13) if n != 8]


def test_undo_restore_also_undoes_a_join_inside_the_restored_row(app):
    folder = _replays(app)
    pipeline = _read(folder, 'measures.json')
    _change(app, folder, 'restore_row', rows=[5])
    _change(app, folder, 'merge', [17, 18])
    label = _read(folder, 'edits.json')['edits'][1]['label']
    answer = _undo(app, folder, 'e1')
    assert answer['undone'] == ['e1', 'e2'] and answer['also'] == [label]
    assert not (folder / 'measures-edited.json').exists()
    assert _records(folder) == pipeline


def test_undo_unknown_id_is_a_404_without_writing_or_starting(app):
    folder = _sheet(app)
    _save_edits(folder, [])
    before = (folder / 'edits.json').read_bytes()
    status, data = _request(app, folder, 'POST', 'edits/undo',
                            {'revision': _view(app, folder)['revision'], 'id': 'e99'})
    assert status == 404 and data['error']
    assert (folder / 'edits.json').read_bytes() == before and app.job is None


@pytest.mark.parametrize('damaged', [b'\xff invalid UTF-8', b'{unfinished', b'{"edits": {}}'],
                         ids=['encoding', 'json', 'shape'])
def test_damaged_edits_are_reported_and_post_and_undo_leave_the_bytes_alone(app, damaged):
    folder = _sheet(app)
    path = folder / 'edits.json'
    path.write_bytes(damaged)
    data = _view(app, folder)
    assert data['broken'] is True and data['edits'] == [] and data['revision']
    assert app.summary(folder)['edits'] == 0
    for suffix, body in [('edits', {'action': 'merge', 'measures': [1, 2]}), ('edits/undo', {'id': 'e1'})]:
        status, error = _request(app, folder, 'POST', suffix, {'revision': data['revision'], **body})
        assert status == 409 and error['error']
        assert path.read_bytes() == damaged and app.job is None


@pytest.mark.parametrize('backups', [0, 1, 2])
def test_reset_keeps_damaged_bytes_in_the_first_free_backup_and_rebuilds(app, backups):
    folder = _sheet(app)
    kept = {}
    for i in range(1, backups + 1):
        name = 'edits.broken.json' if i == 1 else f'edits.broken-{i}.json'
        kept[name] = f'earlier backup {i}'.encode()
        (folder / name).write_bytes(kept[name])
    damaged = b'\xff { owner changes that cannot be read\n'
    (folder / 'edits.json').write_bytes(damaged)
    status, answer = _request(app, folder, 'POST', 'edits/reset',
                              {'revision': _view(app, folder)['revision']})
    assert status == 200, answer
    name = 'edits.broken.json' if backups == 0 else f'edits.broken-{backups + 1}.json'
    assert answer['kept'] == name
    assert answer['kind'] == 'edits' and answer['edits']['broken'] is False
    assert _wait(app, folder)['outcome'] == 'done'
    assert (folder / name).read_bytes() == damaged
    assert all((folder / name).read_bytes() == data for name, data in kept.items())
    assert _read(folder, 'edits.json')['edits'] == []
    assert not (folder / 'measures-edited.json').exists()


def test_reset_on_readable_edits_is_a_409_and_changes_nothing(app):
    folder = _sheet(app)
    _save_edits(folder, [])
    before = (folder / 'edits.json').read_bytes()
    status, data = _request(app, folder, 'POST', 'edits/reset',
                            {'revision': _view(app, folder)['revision']})
    assert status == 409 and data['error']
    assert (folder / 'edits.json').read_bytes() == before
    assert not list(folder.glob('edits.broken*.json')) and app.job is None


def test_reset_with_a_stale_revision_does_not_move_the_damaged_file(app):
    folder = _sheet(app)
    (folder / 'edits.json').write_bytes(b'{ first damaged file')
    stale = _view(app, folder)['revision']
    damaged = b'{ a different damaged file'
    (folder / 'edits.json').write_bytes(damaged)
    status, data = _request(app, folder, 'POST', 'edits/reset', {'revision': stale})
    assert status == 409 and data['error'] == 'This sheet changed in another window; reload it.'
    assert (folder / 'edits.json').read_bytes() == damaged
    assert not list(folder.glob('edits.broken*.json')) and app.job is None


def test_states_come_from_the_report_and_keep_saved_labels(app):
    folder = _sheet(app)
    applied = _hand(folder, 'merge', [2, 3], edit_id='e1')
    applied['label'] = 'Joined measures 2 and 3 (0:00)'
    skipped = {'id': 'e2', 'action': 'drop_measures', 'row': {'seconds': [900, 910]},
               'x': [[.125, 200.125]], 'label': 'Removed measure 8 (15:00)'}
    _save_edits(folder, [applied, skipped])
    assert [e['state'] for e in _view(app, folder)['edits']] == ['pending', 'pending']
    assert edits.main([str(folder)]) == 0
    data = _view(app, folder)['edits']
    assert [e['state'] for e in data] == ['applied', 'skipped']
    assert [e['text'] for e in data] == [applied['label'], skipped['label']]
    raw = _read(folder, 'report.json')['warnings']
    sentence = next(w['text'] for w in explain(raw) if w['stage'] == 'edits')
    assert sentence in json.dumps(data[1], ensure_ascii=False)
    pending = _hand(folder, 'drop_measures', [5], edit_id='e3')
    pending['label'] = 'Removed measure 5'
    _save_edits(folder, [applied, skipped, pending])
    assert _view(app, folder)['edits'][-1]['state'] == 'pending'


def _ready(folder):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if (folder / 'job-ready').exists():
            return
        time.sleep(.02)
    pytest.fail('local rebuild runner did not start')


def test_rebuild_job_is_sheet_only_and_invalidates_pdf_images_and_timing(app):
    folder = _sheet(app)
    before = _pipeline_files(folder)
    pdf = app.pdf(folder)
    page, thumb = app.page_image(folder, 1, 400), app.thumbnail(folder)
    old = {p.name: p.stat().st_mtime_ns for p in (pdf, page, thumb, folder / 'report.json')}
    old_timing = app.timing(folder)
    _save_edits(folder, [_hand(folder, 'merge', [2, 3], edit_id='e1')])
    (folder / 'job-hold').touch()
    try:
        assert app.start(folder, 'edits') is True
        assert app.job.command == [app.python, '-u', '-m', 'tabvid.edits', str(folder)]
        _ready(folder)
        progress = app.progress(folder)
        assert progress['kind'] == 'edits' and progress['step'] == 'sheet'
        assert progress['steps'] == [{'key': 'sheet', 'label': 'Laying out the sheet', 'state': 'active'}]
        assert progress['state'] == 'running'
        assert app.start(folder, 'sheet') is False
        assert app.start(folder, 'edits') is False
    finally:
        (folder / 'job-hold').unlink(missing_ok=True)
    done = _wait(app, folder)
    assert done['outcome'] == 'done' and done['state'] == 'done'
    assert done['steps'] == [{'key': 'sheet', 'label': 'Laying out the sheet', 'state': 'done'}]
    assert len(_records(folder)) == 11
    assert _pipeline_files(folder) == before
    assert (folder / 'report.json').stat().st_mtime_ns > old['report.json']
    assert app.pdf(folder).stat().st_mtime_ns > old[pdf.name]
    assert app.page_image(folder, 1, 400).stat().st_mtime_ns > old[page.name]
    assert app.thumbnail(folder).stat().st_mtime_ns > old[thumb.name]
    assert len(app.timing(folder)['measures']) == 11
    assert app.timing(folder)['stamp'] != old_timing['stamp']
    _assert_layout(app, folder)


@pytest.mark.parametrize('other_sheet', [False, True], ids=['this-sheet', 'another-sheet'])
@pytest.mark.parametrize('kind', ['edits', 'sheet'])
def test_any_running_job_refuses_edit_undo_and_reset_without_writing(app, other_sheet, kind):
    folder = _sheet(app)
    other = _sheet(app, name='other') if other_sheet else folder
    _save_edits(folder, [])
    before = (folder / 'edits.json').read_bytes()
    revision = _view(app, folder)['revision']
    if kind == 'sheet':
        played = _replays(app, name='pipeline-source', layout='as played')
        shutil.copytree(played, other / 'stub-played')
    (other / 'job-hold').touch()
    try:
        assert app.start(other, kind)
        assert app.job.command[3] == ('tabvid.edits' if kind == 'edits' else 'tabvid')
        _ready(other)
        job = app.job
        for suffix, body in [('edits', {'action': 'merge', 'measures': [1, 2]}),
                             ('edits/undo', {'id': 'e1'}), ('edits/reset', {})]:
            status, data = _request(app, folder, 'POST', suffix, {'revision': revision, **body})
            assert status == 409 and data['error']
            assert (folder / 'edits.json').read_bytes() == before and app.job is job
    finally:
        (other / 'job-hold').unlink(missing_ok=True)


@pytest.mark.parametrize('cancel', [False, True], ids=['failed', 'cancelled'])
def test_failed_or_cancelled_rebuild_keeps_the_saved_edits(app, cancel):
    folder = _sheet(app)
    if cancel:
        (folder / 'job-hold').touch()
    else:
        (folder / 'job-fail').touch()
    try:
        status, answer = _post(app, folder, 'merge', [2, 3])
        assert status == 200, answer
        before = (folder / 'edits.json').read_bytes()
        if cancel:
            _ready(folder)
            app.job.cancel()
        result = _wait(app, folder)
        assert result['outcome'] == ('cancelled' if cancel else 'failed')
        assert (folder / 'edits.json').read_bytes() == before
        assert _view(app, folder)['edits'][0]['state'] == 'pending'
    finally:
        (folder / 'job-hold').unlink(missing_ok=True)


def test_summary_maps_joined_and_removed_warnings_but_keeps_sheet_and_edits_numbers(app):
    folder = _sheet(app, counts=(6, 4, 4))
    report = _read(folder, 'report.json')
    report['warnings'] = [{'stage': 'numbers', 'message': 'Check measures 4 and 9.'},
                          {'stage': 'structure', 'message': 'Check measures 4 and 5.'}]
    _write(folder, 'report.json', report)
    _change(app, folder, 'merge', [4, 5])
    _change(app, folder, 'drop_measures', [8])  # Current 8 is pipeline measure 9.
    report = _read(folder, 'report.json')
    report['warnings'] += [{'stage': 'sheet', 'message': 'Check measures 4 and 9.'},
                           {'stage': 'edits', 'message': 'Check measure 8.'}]
    _write(folder, 'report.json', report)
    summary = app.summary(folder)
    assert summary['measures'] == 12 and summary['edits'] == 2
    assert [w['measures'] for w in summary['warnings']] == [[4], [4], [4, 9], [8]]


def test_summary_maps_a_restored_replay_and_shifts_following_pipeline_measures(app):
    folder = _replays(app)
    report = _read(folder, 'report.json')
    report['warnings'] += [{'stage': 'numbers', 'message': 'Check measure 17.'},
                           {'stage': 'numbers', 'message': 'Check measure 25.'}]
    _write(folder, 'report.json', report)
    _change(app, folder, 'restore_row', rows=[5])
    summary = app.summary(folder)
    assert summary['measures'] == 24
    warnings = [w for w in summary['warnings'] if w['stage'] == 'numbers']
    assert [w['measures'] for w in warnings] == [[17], [21]]
    assert _records(folder)[16]['from'] == [21]  # Stored replay numbers are not pre-drop numbers.
    assert _records(folder)[20]['from'] == [17]


def test_remake_keeps_edits_and_as_played_marks_a_restore_not_needed(app):
    folder = _replays(app)
    played = _replays(app, name='played', layout='as played')
    shutil.copytree(played, folder / 'stub-played')
    _change(app, folder, 'restore_row', rows=[5])
    before = (folder / 'edits.json').read_bytes()
    for layout, expected_state, count in [('as written', 'applied', 24), ('as played', 'not_needed', 28)]:
        status, answer = _request(app, folder, 'POST', 'remake', {'layout': layout})
        assert status == 200, answer
        assert _wait(app, folder)['outcome'] == 'done'
        assert app.state(folder) == 'done'
        assert (folder / 'edits.json').read_bytes() == before
        assert _view(app, folder)['edits'][0]['state'] == expected_state
        assert len(_records(folder)) == count
        if layout == 'as played':
            assert _view(app, folder)['replays'] == []
        _assert_layout(app, folder)


def test_routes_get_add_and_undo(server):
    srv, app = server
    folder = _sheet(app)
    status, data, _ = request(srv, 'GET', f'/api/sheets/{folder.name}/edits')
    assert status == 200 and data['revision'] == '' and data['edits'] == []
    status, answer, _ = request(srv, 'POST', f'/api/sheets/{folder.name}/edits',
                                {'revision': '', 'action': 'merge', 'measures': [2, 3]})
    assert status == 200 and answer['kind'] == 'edits'
    assert wait(srv, folder.name)['outcome'] == 'done'
    data = request(srv, 'GET', f'/api/sheets/{folder.name}/edits')[1]
    assert data['edits'][0]['state'] == 'applied'
    status, answer, _ = request(srv, 'POST', f'/api/sheets/{folder.name}/edits/undo',
                                {'revision': data['revision'], 'id': 'e1'})
    assert status == 200 and answer['undone'] == ['e1'] and answer['also'] == []
    assert wait(srv, folder.name)['outcome'] == 'done'
    assert not (folder / 'measures-edited.json').exists()


def test_routes_reject_requests_from_elsewhere_before_writing(server):
    srv, app = server
    folder = _sheet(app)
    base = f'/api/sheets/{folder.name}/edits'
    assert request(srv, 'GET', base, headers={'Host': 'evil.example:80'})[0] == 403
    for suffix in ('', '/undo', '/reset'):
        status, _, _ = request(srv, 'POST', base + suffix,
                               {'revision': '', 'action': 'merge', 'measures': [1, 2], 'id': 'e1'},
                               headers={'Origin': 'http://evil.example'})
        assert status == 403
    assert not (folder / 'edits.json').exists() and app.job is None


def test_reset_route_keeps_the_damaged_file(server):
    srv, app = server
    folder = _sheet(app)
    damaged = b'{ unreadable changes'
    (folder / 'edits.json').write_bytes(damaged)
    data = request(srv, 'GET', f'/api/sheets/{folder.name}/edits')[1]
    status, answer, _ = request(srv, 'POST', f'/api/sheets/{folder.name}/edits/reset',
                                {'revision': data['revision']})
    assert status == 200 and answer['kept'] == 'edits.broken.json'
    assert wait(srv, folder.name)['outcome'] == 'done'
    assert (folder / 'edits.broken.json').read_bytes() == damaged


def test_stub_server_remake_retains_the_edits_file(stub_server):
    srv, app = stub_server
    folder = _sheet(app)
    _save_edits(folder, [_hand(folder, 'merge', [2, 3], edit_id='e1')])
    before = (folder / 'edits.json').read_bytes()
    status, _, _ = request(srv, 'POST', f'/api/sheets/{folder.name}/remake', {'title': 'Remade song'})
    assert status == 200 and wait(srv, folder.name)['outcome'] == 'done'
    assert (folder / 'edits.json').read_bytes() == before
