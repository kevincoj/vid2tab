"""Owner edits use synthetic music only; pipeline files must stay untouched."""
from copy import deepcopy
from importlib import import_module
import json

import cv2
import fitz
import numpy as np
import pytest

from tabvid import sheet
from tabvid.report import Report


LINES = [40 + 16 * i for i in range(6)]
HEIGHT = 160


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def _image(width, number):
    image = np.full((HEIGHT, width, 3), 255, np.uint8)
    for y in LINES:
        image[y, 8:width - 6] = 120
    image[LINES[0]:LINES[-1] + 1, width - 9:width - 6] = 20
    cv2.putText(image, str(number), (60, LINES[2] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1)
    return image


def _make_run(run, row_specs=None):
    """Each row spec is (seconds, measure x ranges in the source row)."""
    if row_specs is None:
        row_specs = [([0, 10], [[0, 200], [200, 400]]),
                     ([12, 18.5], [[0, 200], [200, 400]])]
    for name in ('measures', 'rows', 'frames', 'debug'):
        (run / name).mkdir(parents=True, exist_ok=True)
    records, rows = [], []
    for row_number, (seconds, ranges) in enumerate(row_specs, 1):
        rows.append({'row': row_number, 'frames': [row_number],
                     'kept_frames': [row_number], 'seconds': list(seconds),
                     'staff_lines': LINES[:], 'spacing': 16})
        row_image = np.full((HEIGHT, max(x1 for _, x1 in ranges), 3), 255, np.uint8)
        for in_row, (x0, x1) in enumerate(ranges, 1):
            number = len(records) + 1
            image = _image(x1 - x0, number)
            name = f'measures/m{number:03d}.png'
            assert cv2.imwrite(str(run / name), image)
            row_image[:, x0:x1] = image
            records.append({'measure': number, 'row': row_number, 'in_row': in_row,
                            'image': name, 'row_x0': x0, 'row_x1': x1,
                            'staff_x0': 8, 'staff_x1': x1 - x0 - 6, 'width': x1 - x0,
                            'ending_x0': x1 - x0 - 9, 'ending_strokes': 1,
                            'ending_final': False, 'staff_lines': LINES[:], 'spacing': 16,
                            'notes': [f'source measure {number}'], 'number_boxes': [],
                            'lead_blocks': [], 'spanning_blocks': [], 'keep_with_next': False})
        assert cv2.imwrite(str(run / 'rows' / f'row-{row_number:02d}.png'), row_image)
        assert cv2.imwrite(str(run / 'frames' / f'{row_number:06d}.png'), row_image)
    _write_json(run / 'measures.json', records)
    _write_json(run / 'rows.json', rows)
    _write_json(run / 'config.json', {'title': 'Synthetic song', 'artist': 'Synthetic player'})
    report = Report(run)
    report.stage('intake', frames=len(rows), source='synthetic')
    report.stage('crop', box=[0, 0, 400, HEIGHT])
    report.stage('rows', rows=len(rows))
    report.stage('measures', measures=len(records))
    report.write()
    return records, rows


def _edit(edit_id, action, seconds, ranges=None):
    edit = {'id': edit_id, 'action': action, 'row': {'seconds': list(seconds)}}
    if ranges is not None:
        edit['x'] = deepcopy(ranges)
    return edit


def _save_edits(run, edits):
    document = {'version': 1, 'edits': edits, 'made': '2026-12-06T12:00:00Z',
                'code': 'unknown', 'future_metadata': {'kept': True}}
    _write_json(run / 'edits.json', document)


def _files(root):
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob('*') if path.is_file()}


def _pipeline_files(run):
    files = {name: (run / name).read_bytes() for name in ('rows.json', 'measures.json')}
    for name in ('frames', 'rows', 'measures'):
        files.update({f'{name}/{path}': data for path, data in _files(run / name).items()})
    return files


def _unchanged_records(records):
    return [dict(deepcopy(record), **{'from': [record['measure']]}) for record in records]


def _main(module, argv):
    """Accept either a returned exit code or argparse's SystemExit."""
    try:
        return module.main(argv)
    except SystemExit as error:
        return error.code


@pytest.mark.parametrize('empty_file', [False, True], ids=['absent', 'empty'])
@pytest.mark.parametrize('stale', [False, True], ids=['clean', 'stale'])
def test_no_edits_returns_none_and_removes_stale_files(tmp_path, empty_file, stale):
    _make_run(tmp_path)
    if empty_file:
        _save_edits(tmp_path, [])
    before = _files(tmp_path)
    if stale:
        _write_json(tmp_path / 'measures-edited.json', [{'old': True}])
        (tmp_path / 'measures-edited').mkdir()
        (tmp_path / 'measures-edited' / 'm001.png').write_bytes(b'stale image')

    edits = import_module('tabvid.edits')
    assert edits.apply_file(tmp_path, Report(tmp_path)) is None
    assert not (tmp_path / 'measures-edited.json').exists()
    assert not (tmp_path / 'measures-edited').exists()
    assert _files(tmp_path) == before


@pytest.mark.parametrize('seconds', [[12, 18.5], [8, 16], [14, 14], [8, 19]],
                         ids=['exact', 'half-overlap', 'instant', 'most-overlap'])
def test_drop_row_renumbers_remaining_records(tmp_path, seconds):
    records, rows = _make_run(tmp_path, [([0, 10], [[0, 200], [200, 400]]),
                                       ([12, 18.5], [[0, 200], [200, 400]]),
                                       ([30, 38], [[0, 200], [200, 400], [400, 600]])])
    original, original_rows = deepcopy(records), deepcopy(rows)
    report = Report(tmp_path)
    edits = import_module('tabvid.edits')
    result = edits.apply(tmp_path, records, rows, [_edit('row', 'drop_row', seconds)], report)

    assert result is not records and records == original and rows == original_rows
    assert [r['measure'] for r in result] == [1, 2, 3, 4, 5]
    assert [r['from'] for r in result] == [[1], [2], [5], [6], [7]]
    assert [r['row'] for r in result] == [1, 1, 3, 3, 3]
    assert [r['in_row'] for r in result] == [1, 2, 1, 2, 3]
    assert [r['image'] for r in result] == [original[i]['image'] for i in (0, 1, 4, 5, 6)]
    assert not report.warnings


def test_drop_three_measures_in_a_scrolling_strip(tmp_path):
    ranges = [[x, x + 200] for x in range(0, 1400, 200)]
    records, rows = _make_run(tmp_path, [([0, 95], ranges)])
    rows[0].update(scroll=True, views=[], view_width=400)
    _write_json(tmp_path / 'rows.json', rows)
    edit = _edit('middle', 'drop_measures', [0, 95], ranges[2:5])
    edit['future_option'] = 'ignored'
    _save_edits(tmp_path, [edit])
    before, edit_bytes = _pipeline_files(tmp_path), (tmp_path / 'edits.json').read_bytes()
    report = Report(tmp_path)
    edits = import_module('tabvid.edits')
    result = edits.apply_file(tmp_path, report)

    assert [r['from'] for r in result] == [[1], [2], [6], [7]]
    assert [r['measure'] for r in result] == [1, 2, 3, 4]
    assert [r['in_row'] for r in result] == [1, 2, 3, 4]
    assert [r['row_x0'] for r in result] == [0, 200, 1000, 1200]
    assert [r['image'] for r in result] == [records[i]['image'] for i in (0, 1, 5, 6)]
    assert json.loads((tmp_path / 'measures-edited.json').read_text()) == result
    assert report.stages['edits'] == {'applied': ['middle'], 'skipped': 'none'}
    assert not report.warnings
    assert _pipeline_files(tmp_path) == before
    assert (tmp_path / 'edits.json').read_bytes() == edit_bytes


def test_merge_removes_the_join_barline_and_keeps_both_measures_ink(tmp_path):
    records, rows = _make_run(tmp_path, [([40, 47.5], [[0, 200], [200, 400]])])
    a, b = records
    a.update(spanning_blocks=[[45, 65]], lead_blocks=[[1, 13, 7, 24]],
             number_box=[20, 10, 29, 24], number_boxes=[[20, 10, 29, 24]])
    b.update(spanning_blocks=[[78, 96]], keep_with_next=True,
             ending_strokes=2, ending_final=True, number_boxes=[[25, 10, 34, 24]])
    # Give B a final double barline so retaining A's ending metadata cannot pass.
    b_image = cv2.imread(str(tmp_path / b['image']))
    b_image[LINES[0]:LINES[-1] + 1, b['ending_x0'] - 4:b['ending_x0'] - 3] = 20
    b['ending_x0'] -= 4
    assert cv2.imwrite(str(tmp_path / b['image']), b_image)
    _write_json(tmp_path / 'measures.json', records)
    original, before = deepcopy(records), _pipeline_files(tmp_path)
    a_image = cv2.imread(str(tmp_path / a['image']))
    _save_edits(tmp_path, [_edit('join', 'merge', [40, 47.5], [[0, 200], [200, 400]])])
    report = Report(tmp_path)
    edits = import_module('tabvid.edits')
    result = edits.apply_file(tmp_path, report)

    assert len(result) == 1
    merged = result[0]
    assert merged['from'] == [1, 2] and merged['measure'] == merged['in_row'] == 1
    assert merged['image'] == 'measures-edited/m001.png'
    image = cv2.imread(str(tmp_path / merged['image']))
    assert image is not None and image.shape[0] == HEIGHT
    assert merged['width'] == image.shape[1]
    expected_width = a['staff_x1'] + b['width'] - b['staff_x0']
    assert abs(merged['width'] - expected_width) <= a['staff_x1'] - a['ending_x0']
    shift = merged['width'] - b['width']
    join = shift + b['staff_x0']
    np.testing.assert_array_equal(image[:, :a['ending_x0']], a_image[:, :a['ending_x0']])
    np.testing.assert_array_equal(image[:, join:], b_image[:, b['staff_x0']:])
    blank = np.full((HEIGHT, 1, 3), 255, np.uint8)
    blank[LINES] = 120
    assert join >= a['ending_x0']
    np.testing.assert_array_equal(image[:, a['ending_x0']:join],
                                  np.repeat(blank, join - a['ending_x0'], axis=1))
    core = image[LINES[0]:LINES[-1] + 1, a['ending_x0'] - 2:join + 3]
    assert not (core < 80).all(axis=(0, 2)).any(), 'no barline remains at the join'
    ending = b['ending_x0'] + shift
    assert (image[LINES[0]:LINES[-1] + 1, ending] < 80).all()
    assert merged['staff_x0'] == a['staff_x0']
    assert merged['staff_x1'] == b['staff_x1'] + shift
    assert merged['ending_x0'] == ending
    assert merged['ending_strokes'] == 2 and merged['ending_final'] is True
    assert merged['keep_with_next'] is True
    assert merged['spanning_blocks'] == a['spanning_blocks'] + [[78 + shift, 96 + shift]]
    assert merged['lead_blocks'] == a['lead_blocks']
    assert merged['number_box'] == a['number_box'] and merged['number_boxes'] == a['number_boxes']
    assert merged['notes'] == a['notes'] + b['notes']
    assert (merged['row_x0'], merged['row_x1']) == (a['row_x0'], b['row_x1'])
    assert json.loads((tmp_path / 'measures-edited.json').read_text()) == result
    assert report.stages['edits'] == {'applied': ['join'], 'skipped': 'none'}
    assert not report.warnings
    assert records == original and _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('problem', ['different-rows', 'different-heights'])
def test_merge_refuses_incompatible_measures(tmp_path, problem):
    if problem == 'different-rows':
        records, rows = _make_run(tmp_path, [([0, 10], [[0, 200]]),
                                           ([12, 18.5], [[200, 400]])])
    else:
        records, rows = _make_run(tmp_path, [([0, 10], [[0, 200], [200, 400]])])
        path = tmp_path / records[1]['image']
        image = cv2.imread(str(path))
        assert cv2.imwrite(str(path), np.pad(image, ((0, 7), (0, 0), (0, 0)), constant_values=255))
    original, before = deepcopy(records), _pipeline_files(tmp_path)
    report = Report(tmp_path)
    edits = import_module('tabvid.edits')
    result = edits.apply(tmp_path, records, rows,
                         [_edit('bad-join', 'merge', [0, 10], [[0, 200], [200, 400]])], report)

    assert result == _unchanged_records(original) and records == original
    assert len(report.warnings) == 1
    stage, message = report.warnings[0]
    assert stage == 'edits' and 'bad-join' in message and 'skip' in message.lower()
    assert _pipeline_files(tmp_path) == before
    assert not list((tmp_path / 'measures-edited').glob('*.png'))


def test_time_and_x_anchors_survive_new_rows_and_measure_numbers(tmp_path):
    pairs = [[0, 200], [200, 400]]
    strip = [[x, x + 200] for x in range(0, 1000, 200)]
    specs = [([3, 10], pairs[:1]), ([12, 18.5], pairs),
             ([40, 47.5], pairs), ([60, 95], strip)]
    first, first_rows = _make_run(tmp_path / 'before', specs)
    moved = [([0, 2], pairs[:1])] + [([a + .2, b + .2], [[x0 + 4, x1 + 4] for x0, x1 in xs])
                                    for (a, b), xs in specs]
    second, second_rows = _make_run(tmp_path / 'after', moved)
    saved = [_edit('row', 'drop_row', [12, 18.5]),
             _edit('join', 'merge', [40, 47.5], pairs),
             _edit('middle', 'drop_measures', [60, 95], strip[1:4])]
    saved_before = deepcopy(saved)
    edits = import_module('tabvid.edits')
    before_report, after_report = Report(tmp_path / 'before'), Report(tmp_path / 'after')
    before = edits.apply(tmp_path / 'before', first, first_rows, saved, before_report)
    after = edits.apply(tmp_path / 'after', second, second_rows, saved, after_report)

    assert [r['from'] for r in before] == [[1], [4, 5], [6], [10]]
    assert [r['from'] for r in after] == [[1], [2], [5, 6], [7], [11]]
    assert [r['row'] for r in after] == [1, 2, 4, 5, 5]
    assert [r['measure'] for r in after] == [1, 2, 3, 4, 5]
    assert [r['in_row'] for r in after] == [1, 1, 1, 1, 2]
    assert after[2]['row_x0'] == 4 and after[2]['row_x1'] == 404
    assert not before_report.warnings and not after_report.warnings
    assert saved == saved_before


@pytest.mark.parametrize('problem', ['missing-row-and-x', 'row-under-half', 'x-under-half',
                                     'same-measure-twice', 'not-consecutive', 'merge-one',
                                     'merge-three', 'removed-earlier', 'gap-closed-earlier'])
def test_gone_or_invalid_targets_warn_once_per_edit_and_skip(tmp_path, problem):
    ranges = [[x, x + 200] for x in range(0, 800, 200)]
    records, _ = _make_run(tmp_path, [([0, 10], ranges)])
    saved = []
    kept, applied = [1, 2, 3, 4], []
    if problem == 'missing-row-and-x':
        saved = [_edit('gone-row', 'drop_row', [100, 110]),
                 _edit('gone-x', 'drop_measures', [0, 10], [[2000, 2200]])]
    elif problem == 'row-under-half':
        saved = [_edit('bad', 'drop_row', [0, 21])]
    elif problem == 'x-under-half':
        saved = [_edit('bad', 'drop_measures', [0, 10], [[750, 950]])]
    elif problem == 'same-measure-twice':
        saved = [_edit('bad', 'drop_measures', [0, 10], [[0, 200], [10, 190]])]
    elif problem == 'not-consecutive':
        saved = [_edit('bad', 'drop_measures', [0, 10], [ranges[0], ranges[2]])]
    elif problem in ('merge-one', 'merge-three'):
        saved = [_edit('bad', 'merge', [0, 10], ranges[:1 if problem == 'merge-one' else 3])]
    elif problem == 'removed-earlier':
        saved = [_edit('first', 'drop_measures', [0, 10], ranges[:1]),
                 _edit('bad', 'merge', [0, 10], ranges[:2])]
        kept, applied = [2, 3, 4], ['first']
    elif problem == 'gap-closed-earlier':
        saved = [_edit('first', 'drop_measures', [0, 10], ranges[1:3]),
                 _edit('bad', 'merge', [0, 10], [ranges[0], ranges[3]])]
        kept, applied = [1, 4], ['first']
    _save_edits(tmp_path, saved)
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)
    edits = import_module('tabvid.edits')
    result = edits.apply_file(tmp_path, report)

    skipped = [e['id'] for e in saved if e['id'] not in applied]
    assert [r['from'] for r in result] == [[n] for n in kept]
    assert [r['image'] for r in result] == [records[n - 1]['image'] for n in kept]
    assert [r['measure'] for r in result] == list(range(1, len(kept) + 1))
    assert [r['in_row'] for r in result] == list(range(1, len(kept) + 1))
    assert len(report.warnings) == len(skipped)
    for (stage, message), edit_id in zip(report.warnings, skipped):
        assert stage == 'edits' and edit_id in message and 'skip' in message.lower()
    assert report.stages['edits'] == {'applied': applied, 'skipped': skipped}
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('mode', ['saved-title', 'override-title', 'missing-measures'])
def test_rebuild_main_preserves_pipeline_files_and_earlier_report(tmp_path, capsys, monkeypatch, mode):
    _make_run(tmp_path)
    old = json.loads((tmp_path / 'report.json').read_text())
    old['stages']['intake']['extra'] = {'saved': [1, 2, 3]}
    old['stages'].update(sheet={'old_sheet_only': True}, edits={'old_edits_only': True})
    old['warnings'] = [{'stage': 'crop', 'message': 'Keep the earlier crop warning.'},
                       {'stage': 'edits', 'message': 'Old edit warning.'},
                       {'stage': 'measures', 'message': 'Keep the earlier measure warning.'},
                       {'stage': 'sheet', 'message': 'Old sheet warning.'}]
    _write_json(tmp_path / 'report.json', old)
    _save_edits(tmp_path, [_edit('remove-row', 'drop_row', [0, 10]),
                          _edit('gone', 'drop_row', [100, 110])])
    if mode == 'missing-measures':
        (tmp_path / 'measures.json').unlink()
    else:
        before = _pipeline_files(tmp_path)
    # A sheet rebuild must not hand the saved run to the video pipeline.
    pipeline = import_module('tabvid.__main__')
    monkeypatch.setattr(pipeline, 'run', lambda *args, **kwargs: pytest.fail('rebuild ran stages 1-4'))
    edits = import_module('tabvid.edits')
    argv = [str(tmp_path)] + (['--title', 'Renamed song'] if mode == 'override-title' else [])
    code = _main(edits, argv)
    captured = capsys.readouterr()

    if mode == 'missing-measures':
        assert code == 1
        assert 'measures.json' in captured.out + captured.err
        assert not list(tmp_path.glob('*.pdf'))
        return
    assert code in (None, 0)
    title = 'Renamed song' if mode == 'override-title' else 'Synthetic song'
    pdf = tmp_path / f'{title}.pdf'
    assert pdf.exists() and f'PDF: {pdf}' in captured.out
    with fitz.open(pdf) as document:
        assert document.page_count >= 1
        text = document[0].get_text()
        assert title in text and 'Synthetic player' in text
    assert _pipeline_files(tmp_path) == before
    new = json.loads((tmp_path / 'report.json').read_text())
    for stage in ('intake', 'crop', 'rows', 'measures'):
        assert new['stages'][stage] == old['stages'][stage]
    assert new['stages']['edits'] == {'applied': ['remove-row'], 'skipped': ['gone']}
    assert 'old_sheet_only' not in new['stages']['sheet']
    assert new['stages']['sheet']['title'] == title
    assert new['stages']['sheet']['artist'] == 'Synthetic player'
    assert sum(map(int, new['stages']['sheet']['measures_per_line'].split())) == 2
    earlier = [w for w in old['warnings'] if w['stage'] not in ('edits', 'sheet')]
    assert [w for w in new['warnings'] if w['stage'] not in ('edits', 'sheet')] == earlier
    assert not any(w['message'] in ('Old edit warning.', 'Old sheet warning.') for w in new['warnings'])
    assert len([w for w in new['warnings'] if w['stage'] == 'edits']) == 1
    markdown = (tmp_path / 'report.md').read_text()
    assert 'Keep the earlier crop warning.' in markdown and 'Keep the earlier measure warning.' in markdown
    assert 'Old edit warning.' not in markdown and 'Old sheet warning.' not in markdown


def test_removing_edits_restores_the_original_sheet_and_removes_edited_files(tmp_path):
    records, _ = _make_run(tmp_path)
    baseline_report = Report(tmp_path)
    sheet.build_sheet(tmp_path, baseline_report)
    baseline_lines = _files(tmp_path / 'sheet')
    baseline_facts = deepcopy(baseline_report.stages['sheet'])
    baseline_report.write()
    before = _pipeline_files(tmp_path)
    _save_edits(tmp_path, [_edit('join', 'merge', [0, 10], [[0, 200], [200, 400]])])
    edits = import_module('tabvid.edits')
    assert _main(edits, [str(tmp_path)]) in (None, 0)
    assert (tmp_path / 'measures-edited.json').exists()
    assert list((tmp_path / 'measures-edited').glob('*.png'))
    assert len(json.loads((tmp_path / 'measures-edited.json').read_text())) == len(records) - 1
    assert _files(tmp_path / 'sheet') != baseline_lines

    (tmp_path / 'edits.json').unlink()
    assert _main(edits, [str(tmp_path)]) in (None, 0)
    assert not (tmp_path / 'measures-edited.json').exists()
    assert not (tmp_path / 'measures-edited').exists()
    assert edits.apply_file(tmp_path, Report(tmp_path)) is None
    assert json.loads((tmp_path / 'measures.json').read_text()) == records
    assert _pipeline_files(tmp_path) == before
    assert _files(tmp_path / 'sheet') == baseline_lines
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['stages']['sheet'] == baseline_facts


def test_build_sheet_optional_records_keeps_page_count_and_line_layout(tmp_path):
    records, _ = _make_run(tmp_path)
    original = deepcopy(records)
    layouts = []
    for kwargs in ({}, {'records': None}, {'records': records}):
        report = Report(tmp_path)
        pdf = sheet.build_sheet(tmp_path, report, **kwargs)
        with fitz.open(pdf) as document:
            pages = document.page_count
        layouts.append((pages, deepcopy(report.stages['sheet']), _files(tmp_path / 'sheet')))
    assert layouts[0] == layouts[1] == layouts[2]
    assert layouts[0][0] >= 1 and layouts[0][2]
    assert records == original


def test_single_undo_matches_a_fresh_build_with_the_remaining_edits(tmp_path):
    pairs = [[0, 200], [200, 400]]
    strip = [[x, x + 200] for x in range(0, 1400, 200)]
    specs = [([0, 10], pairs[:1]), ([12, 18.5], pairs), ([40, 95], strip)]
    undone, fresh = tmp_path / 'undone', tmp_path / 'fresh'
    for run in (undone, fresh):
        _, rows = _make_run(run, specs)
        rows[2].update(scroll=True, views=[], view_width=400)
        _write_json(run / 'rows.json', rows)
    before = {run: _pipeline_files(run) for run in (undone, fresh)}
    saved = [_edit('row', 'drop_row', [0, 10]),
             _edit('join', 'merge', [12, 18.5], pairs),
             _edit('middle', 'drop_measures', [40, 95], strip[1:4])]
    _save_edits(undone, saved)
    edits = import_module('tabvid.edits')
    assert _main(edits, [str(undone)]) in (None, 0)
    initial = json.loads((undone / 'measures-edited.json').read_text())
    assert [r['from'] for r in initial] == [[2, 3], [4], [8], [9], [10]]
    merged_images = {r['image'] for r in initial if len(r['from']) > 1}
    assert merged_images and all((undone / name).is_file() for name in merged_images)
    assert _files(undone / 'sheet')
    initial_report = json.loads((undone / 'report.json').read_text())
    assert initial_report['stages']['edits'] == {
        'applied': ['row', 'join', 'middle'], 'skipped': 'none'}

    document = json.loads((undone / 'edits.json').read_text())
    del document['edits'][1]
    _write_json(undone / 'edits.json', document)
    _save_edits(fresh, [saved[0], saved[2]])
    for run in (undone, fresh):
        assert _main(edits, [str(run)]) in (None, 0)
        assert _pipeline_files(run) == before[run]

    actual = json.loads((undone / 'measures-edited.json').read_text())
    expected = json.loads((fresh / 'measures-edited.json').read_text())
    assert actual == expected
    assert [r['from'] for r in actual] == [[2], [3], [4], [8], [9], [10]]
    for record in actual:
        np.testing.assert_array_equal(cv2.imread(str(undone / record['image'])),
                                      cv2.imread(str(fresh / record['image'])))
    assert _files(undone / 'sheet') == _files(fresh / 'sheet')
    actual_report = json.loads((undone / 'report.json').read_text())
    expected_report = json.loads((fresh / 'report.json').read_text())
    assert actual_report['stages']['edits'] == expected_report['stages']['edits'] == {
        'applied': ['row', 'middle'], 'skipped': 'none'}
    assert all(not (undone / name).exists() for name in merged_images)
    assert not _files(undone / 'measures-edited')
