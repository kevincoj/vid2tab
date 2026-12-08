"""Edit failures, joins in order, and annotations use synthetic sheets only."""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytest

from tabvid import sheet
from tabvid.report import Report
from tabvid.tests.test_edits import (
    HEIGHT, LINES, _edit, _files, _main, _make_run, _pipeline_files,
    _save_edits, _unchanged_records, _write_json,
)


RANGES = [[0, 200], [200, 400], [400, 600]]


def _stale_edits(run):
    _write_json(run / 'measures-edited.json', [{'old': True}])
    (run / 'measures-edited').mkdir()
    (run / 'measures-edited' / 'm999.png').write_bytes(b'stale image')


def _saved_pipeline(monkeypatch, run, facts):
    """Use saved synthetic stages 1-4 so run() cannot open or fetch a video."""
    from tabvid import crop, intake, measures, replays, rows

    monkeypatch.setattr(replays, 'choose_layout', lambda *a: 'as played')
    monkeypatch.setattr(intake, 'video_range', lambda *a: None)

    def get_video(source, run_dir, report, section, **kwargs):
        report.stage('intake', **facts['intake'])
        return run / 'unused-video.mp4'

    monkeypatch.setattr(intake, 'get_video', get_video)
    monkeypatch.setattr(intake, 'make_play_copy', lambda *a, **k: None)
    monkeypatch.setattr(intake, 'extract_frames', lambda *a: sorted((run / 'frames').glob('*.png')))
    monkeypatch.setattr(intake, 'contact_sheet', lambda *a, **k: None)

    def choose_crop(frames, run_dir, report, **kwargs):
        report.stage('crop', **facts['crop'])
        report.warn('crop', 'Keep this earlier warning.')
        return facts['crop']['box']

    monkeypatch.setattr(crop, 'choose_crop', choose_crop)
    monkeypatch.setattr(crop, 'choose_masks', lambda *a, **k: [])
    monkeypatch.setattr(crop, 'decide_polarity', lambda *a: False)
    monkeypatch.setattr(crop, 'crop_debug', lambda *a: None)
    monkeypatch.setattr(rows, 'build_rows',
                        lambda frames, box, fps, run_dir, report, *a: report.stage('rows', **facts['rows']))
    monkeypatch.setattr(measures, 'build_measures',
                        lambda run_dir, report, layout: report.stage('measures', **facts['measures']))


@pytest.mark.parametrize('entry', ['apply-file', 'rebuild', 'pipeline'])
@pytest.mark.parametrize('problem', [
    'invalid-json', 'edits-not-list', 'missing-merge-field', 'wrong-merge-field-type',
    'read-error', 'image-read-error', 'image-write-error', 'records-write-error',
])
def test_file_failure_falls_back_to_pipeline_and_clears_stale_output(
        tmp_path, monkeypatch, capsys, entry, problem):
    records, _ = _make_run(tmp_path, [([0, 10], RANGES)])
    # These fields are needed by merging but not by the original sheet builder.
    if problem == 'missing-merge-field':
        del records[1]['ending_strokes']
    elif problem == 'wrong-merge-field-type':
        records[1]['notes'] = None
    if problem in ('missing-merge-field', 'wrong-merge-field-type'):
        _write_json(tmp_path / 'measures.json', records)

    baseline = Report(tmp_path)
    sheet.build_sheet(tmp_path, baseline)
    baseline_lines = _files(tmp_path / 'sheet')

    old = json.loads((tmp_path / 'report.json').read_text())
    old['warnings'] = [{'stage': 'crop', 'message': 'Keep this earlier warning.'}]
    _write_json(tmp_path / 'report.json', old)
    # A whole-file failure must also discard any earlier successful edit.
    _save_edits(tmp_path, [_edit('remove-last', 'drop_measures', [0, 10], RANGES[2:]),
                           _edit('join', 'merge', [0, 10], RANGES[:2])])
    if problem == 'invalid-json':
        (tmp_path / 'edits.json').write_text('{"version": 1, "edits": [')
    elif problem == 'edits-not-list':
        _write_json(tmp_path / 'edits.json', {'version': 1, 'edits': {'unexpected': 'object'}})
    _stale_edits(tmp_path)
    before = _pipeline_files(tmp_path)
    edit_bytes = (tmp_path / 'edits.json').read_bytes()

    if problem == 'read-error':
        read_text = Path.read_text

        def unreadable(path, *args, **kwargs):
            if path == tmp_path / 'edits.json':
                raise OSError('synthetic edit read failure')
            return read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'read_text', unreadable)
    elif problem == 'image-read-error':
        imread = cv2.imread
        failed = False

        def unreadable_image(path, *args, **kwargs):
            nonlocal failed
            if Path(path) == tmp_path / records[0]['image'] and not failed:
                failed = True
                raise OSError('synthetic image read failure')
            return imread(path, *args, **kwargs)

        monkeypatch.setattr(cv2, 'imread', unreadable_image)
    elif problem == 'image-write-error':
        imwrite = cv2.imwrite

        def unwritable_image(path, *args, **kwargs):
            if Path(path).parent == tmp_path / 'measures-edited':
                raise OSError('synthetic edited image write failure')
            return imwrite(path, *args, **kwargs)

        monkeypatch.setattr(cv2, 'imwrite', unwritable_image)
    elif problem == 'records-write-error':
        write_text = Path.write_text

        def unwritable_records(path, *args, **kwargs):
            if path == tmp_path / 'measures-edited.json':
                raise OSError('synthetic edited records write failure')
            return write_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'write_text', unwritable_records)

    edits = import_module('tabvid.edits')
    report = Report(tmp_path)
    if entry == 'apply-file':
        assert edits.apply_file(tmp_path, report) is None
    else:
        seen = []
        build_sheet = sheet.build_sheet

        def record_sheet(run_dir, report, *args, **kwargs):
            supplied = kwargs.get('records')
            seen.append(deepcopy(records if supplied is None else supplied))
            return build_sheet(run_dir, report, *args, **kwargs)

        monkeypatch.setattr(sheet, 'build_sheet', record_sheet)
        pipeline = import_module('tabvid.__main__')
        if entry == 'pipeline':
            _saved_pipeline(monkeypatch, tmp_path, old['stages'])
            pipeline.run('unused-synthetic-video', tmp_path, 2, 'sheet')
        else:
            monkeypatch.setattr(pipeline, 'run',
                                lambda *a, **k: pytest.fail('sheet rebuild ran stages 1-4'))
            assert _main(edits, [str(tmp_path)]) in (None, 0)

        assert seen == [records], 'stage 5 must receive the complete pipeline sheet'
        saved = json.loads((tmp_path / 'report.json').read_text())
        report.stages = saved['stages']
        report.warnings = [(w['stage'], w['message']) for w in saved['warnings']]
        for stage, facts in old['stages'].items():
            assert report.stages[stage] == facts
        assert ('crop', 'Keep this earlier warning.') in report.warnings
        sheet_facts = report.stages['sheet']
        assert 'failed' not in sheet_facts
        assert sum(map(int, sheet_facts['measures_per_line'].split())) == len(records)
        assert _files(tmp_path / 'sheet') == baseline_lines
        pdf = tmp_path / sheet_facts['pdf']
        assert f'PDF: {pdf}' in capsys.readouterr().out
        with fitz.open(pdf) as document:
            assert document.page_count >= 1
            text = document[0].get_text()
            assert 'Synthetic song' in text and 'Synthetic player' in text
        assert 'Keep this earlier warning.' in (tmp_path / 'report.md').read_text()

    warnings = [message for stage, message in report.warnings if stage == 'edits']
    assert len(warnings) == 1
    assert 'without your edits' in warnings[0].lower()
    assert not (tmp_path / 'measures-edited.json').exists()
    assert not (tmp_path / 'measures-edited').exists()
    assert _pipeline_files(tmp_path) == before
    assert (tmp_path / 'edits.json').read_bytes() == edit_bytes


@pytest.mark.parametrize('bad', [
    None, {}, {'id': 'bad', 'action': 'merge', 'row': None, 'x': RANGES[:2]},
    {'id': 'bad', 'action': 'merge', 'row': {'seconds': 'wrong'}, 'x': RANGES[:2]},
    {'id': 'bad', 'action': 'merge', 'row': {'seconds': [0, 10]}, 'x': 'wrong'},
], ids=['not-an-object', 'missing-fields', 'wrong-row', 'wrong-seconds', 'wrong-x'])
def test_one_bad_edit_is_skipped_while_good_edits_still_apply(tmp_path, bad):
    ranges = RANGES + [[600, 800]]
    _make_run(tmp_path, [([0, 10], ranges)])
    _save_edits(tmp_path, [_edit('remove-last', 'drop_measures', [0, 10], ranges[3:]),
                           bad, _edit('join', 'merge', [0, 10], ranges[:2])])
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)
    result = import_module('tabvid.edits').apply_file(tmp_path, report)

    assert [r['from'] for r in result] == [[1, 2], [3]]
    assert report.stages['edits']['applied'] == ['remove-last', 'join']
    assert len(report.stages['edits']['skipped']) == 1
    assert len(report.warnings) == 1
    assert report.warnings[0][0] == 'edits' and 'skip' in report.warnings[0][1].lower()
    assert json.loads((tmp_path / 'measures-edited.json').read_text()) == result
    assert (tmp_path / result[0]['image']).is_file()
    assert _pipeline_files(tmp_path) == before


def _chain():
    return [_edit('join-first', 'merge', [0, 10], RANGES[:2]),
            _edit('join-next', 'merge', [0, 10], [[0, 400], RANGES[2]])]


def test_join_then_join_uses_the_merged_image_and_keeps_the_last_ending(tmp_path):
    records, _ = _make_run(tmp_path, [([0, 10], RANGES)])
    last = records[-1]
    last.update(ending_strokes=2, ending_final=True, keep_with_next=True)
    last_image = cv2.imread(str(tmp_path / last['image']))
    last_image[LINES[0]:LINES[-1] + 1, last['ending_x0'] - 4:last['ending_x0'] - 3] = 20
    last['ending_x0'] -= 4
    assert cv2.imwrite(str(tmp_path / last['image']), last_image)
    _write_json(tmp_path / 'measures.json', records)
    originals = [cv2.imread(str(tmp_path / r['image'])) for r in records]
    before = _pipeline_files(tmp_path)
    saved = _chain()
    _save_edits(tmp_path, saved)
    report = Report(tmp_path)
    result = import_module('tabvid.edits').apply_file(tmp_path, report)

    assert len(result) == 1
    merged = result[0]
    assert merged['from'] == [1, 2, 3]
    assert merged['measure'] == merged['in_row'] == 1
    assert (merged['row_x0'], merged['row_x1']) == (0, 600)
    image = cv2.imread(str(tmp_path / merged['image']))
    assert image is not None and image.shape[0] == HEIGHT
    shifts = [0]
    for a, b in zip(records, records[1:]):
        shifts.append(shifts[-1] + a['staff_x1'] - b['staff_x0'])
    assert merged['width'] == image.shape[1] == shifts[-1] + last['width']
    # Every measure's music remains at its cumulative offset. This also catches
    # a second join that reads m001.png instead of its in-memory joined image.
    for record, original, shift in zip(records, originals, shifts):
        x0, x1 = record['staff_x0'], record['ending_x0']
        np.testing.assert_array_equal(image[:, shift + x0:shift + x1], original[:, x0:x1])
    for record, shift in zip(records[:-1], shifts[:-1]):
        join = image[LINES[0]:LINES[-1] + 1,
                     shift + record['ending_x0']:shift + record['staff_x1']]
        assert join.shape[1] > 0
        assert not (join < 80).all(axis=(0, 2)).any(), 'a joined barline remains'
    np.testing.assert_array_equal(image[:, shifts[-1] + last['ending_x0']:],
                                  last_image[:, last['ending_x0']:])
    assert (image[LINES[0]:LINES[-1] + 1, merged['ending_x0']] < 80).all()
    assert merged['ending_x0'] == shifts[-1] + last['ending_x0']
    assert merged['staff_x1'] == shifts[-1] + last['staff_x1']
    assert merged['ending_strokes'] == 2 and merged['ending_final'] is True
    assert merged['keep_with_next'] is True
    assert merged['notes'] == [note for r in records for note in r['notes']]
    assert report.stages['edits'] == {'applied': ['join-first', 'join-next'], 'skipped': 'none'}
    assert not report.warnings
    assert json.loads((tmp_path / 'measures-edited.json').read_text()) == result
    assert _pipeline_files(tmp_path) == before


def test_remove_measures_can_include_a_previously_joined_measure(tmp_path):
    ranges = RANGES + [[600, 800]]
    records, _ = _make_run(tmp_path, [([0, 10], ranges)])
    saved = [_chain()[0], _edit('remove-joined', 'drop_measures', [0, 10], [[0, 400], RANGES[2]])]
    _save_edits(tmp_path, saved)
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)
    result = import_module('tabvid.edits').apply_file(tmp_path, report)

    assert [r['from'] for r in result] == [[4]]
    assert result[0]['measure'] == result[0]['in_row'] == 1
    assert result[0]['image'] == records[3]['image']
    assert report.stages['edits'] == {'applied': ['join-first', 'remove-joined'], 'skipped': 'none'}
    assert not report.warnings
    assert json.loads((tmp_path / 'measures-edited.json').read_text()) == result
    assert not _files(tmp_path / 'measures-edited')
    assert _pipeline_files(tmp_path) == before


def test_undoing_first_join_skips_the_dependent_join_and_removes_stale_image(tmp_path):
    records, _ = _make_run(tmp_path, [([0, 10], RANGES)])
    _save_edits(tmp_path, _chain())
    before = _pipeline_files(tmp_path)
    edits = import_module('tabvid.edits')
    initial = edits.apply_file(tmp_path, Report(tmp_path))
    assert initial is not None and _files(tmp_path / 'measures-edited')

    # Undo one change while leaving the later change in the owner's list.
    document = json.loads((tmp_path / 'edits.json').read_text())
    del document['edits'][0]
    _write_json(tmp_path / 'edits.json', document)
    report = Report(tmp_path)
    result = edits.apply_file(tmp_path, report)

    assert result == _unchanged_records(records)
    assert report.stages['edits'] == {'applied': [], 'skipped': ['join-next']}
    assert len(report.warnings) == 1
    stage, message = report.warnings[0]
    assert stage == 'edits' and 'join-next' in message and 'skip' in message.lower()
    assert not _files(tmp_path / 'measures-edited')
    assert json.loads((tmp_path / 'measures-edited.json').read_text()) == result
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('band', [(15, LINES[0] - 1), (LINES[-1] + 2, 145)],
                         ids=['above-staff', 'below-staff'])
def test_join_keeps_both_annotations_outside_the_staff_and_blends_darkest_pixel(tmp_path, band):
    records, _ = _make_run(tmp_path, [([0, 10], RANGES[:2])])
    a, b = records
    left, right = [cv2.imread(str(tmp_path / r['image'])) for r in records]
    y0, y1 = band
    # A's block crosses its ending barline; B's reaches left of its staff start.
    left[y0:y1, 188:a['staff_x1']] = 80
    right[y0:y1, :b['staff_x0']] = 140
    right[y0 + 3:y1 - 3, 3:6] = 30
    a['spanning_blocks'] = [[188, a['staff_x1']]]
    b['spanning_blocks'] = [[0, b['staff_x0']]]
    for record, image in zip(records, (left, right)):
        assert cv2.imwrite(str(tmp_path / record['image']), image)
    _write_json(tmp_path / 'measures.json', records)
    before = _pipeline_files(tmp_path)
    _save_edits(tmp_path, [_edit('join', 'merge', [0, 10], RANGES[:2])])
    report = Report(tmp_path)
    result = import_module('tabvid.edits').apply_file(tmp_path, report)

    assert len(result) == 1 and result[0]['from'] == [1, 2]
    merged = result[0]
    image = cv2.imread(str(tmp_path / merged['image']))
    shift = a['staff_x1'] - b['staff_x0']
    join = a['staff_x1']
    assert image.shape == (HEIGHT, shift + b['width'], 3)
    assert merged['width'] == image.shape[1]
    expected = np.minimum(left[y0:y1, shift:join], right[y0:y1, :b['staff_x0']])
    np.testing.assert_array_equal(image[y0:y1, shift:join], expected)
    assert {30, 80, 140}.issubset(set(image[y0:y1, shift:join].ravel()))
    np.testing.assert_array_equal(image[:, :shift], left[:, :shift])
    np.testing.assert_array_equal(image[:, join:], right[:, b['staff_x0']:])
    # Only the staff core, including its one-pixel fringe, becomes blank staff.
    core = image[LINES[0] - 1:LINES[-1] + 2, a['ending_x0']:join]
    assert not (core < 80).all(axis=(0, 2)).any()
    assert not (core[1:-1] < 80).all(axis=(0, 2)).any(), 'barline remains inside the staff'
    assert (image[LINES[0]:LINES[-1] + 1, merged['ending_x0']] < 80).all()
    assert not report.warnings
    assert _pipeline_files(tmp_path) == before


def _run_edit_entry(entry, run, monkeypatch):
    """Exercise saved synthetic music through each entry that reads edits.json."""
    edits = import_module('tabvid.edits')
    if entry == 'apply-file':
        report = Report(run)
        assert edits.apply_file(run, report) is None
        return report
    if entry == 'rebuild':
        assert _main(edits, [str(run)]) in (None, 0)
    else:
        facts = json.loads((run / 'report.json').read_text())['stages']
        _saved_pipeline(monkeypatch, run, facts)
        import_module('tabvid.__main__').run('unused-synthetic-video', run, 2, 'sheet')
    saved = json.loads((run / 'report.json').read_text())
    report = Report(run)
    report.stages = saved['stages']
    report.warnings = [(w['stage'], w['message']) for w in saved['warnings']]
    assert 'failed' not in report.stages['sheet']
    return report


@pytest.mark.parametrize('entry', ['apply-file', 'rebuild', 'pipeline'])
@pytest.mark.parametrize('problem', ['invalid-json', 'edits-not-list', 'read-error'])
@pytest.mark.parametrize('old_backup', [False, True], ids=['new-backup', 'replace-backup'])
def test_damaged_edit_file_is_preserved_and_copied_for_recovery(
        tmp_path, monkeypatch, entry, problem, old_backup):
    _make_run(tmp_path, [([0, 10], RANGES)])
    path = tmp_path / 'edits.json'
    damaged = (b'{"version": 1, "edits": [\n' if problem == 'invalid-json' else
               b'{"version": 1, "edits": {"owner note": "keep me"}}\n')
    if problem == 'read-error':
        _save_edits(tmp_path, [_edit('join', 'merge', [0, 10], RANGES[:2])])
        damaged = path.read_bytes()
        read_text = Path.read_text

        def unreadable(candidate, *args, **kwargs):
            if candidate == path:
                raise OSError('synthetic edit read failure')
            return read_text(candidate, *args, **kwargs)

        monkeypatch.setattr(Path, 'read_text', unreadable)
    else:
        path.write_bytes(damaged)
    backup = tmp_path / 'edits.broken.json'
    if old_backup:
        backup.write_bytes(b'older broken edits must be kept\n')
    _stale_edits(tmp_path)
    before = _pipeline_files(tmp_path)

    report = _run_edit_entry(entry, tmp_path, monkeypatch)

    assert path.read_bytes() == damaged
    if old_backup:   # never overwritten (owner, Review commit 4): the damaged bytes go to the next free name
        assert backup.read_bytes() == b'older broken edits must be kept\n'
        assert (tmp_path / 'edits.broken-2.json').read_bytes() == damaged
    else:
        assert backup.read_bytes() == damaged
    warnings = [message for stage, message in report.warnings if stage == 'edits']
    assert len(warnings) == 1 and 'without your edits' in warnings[0].lower()
    assert not (tmp_path / 'measures-edited.json').exists()
    assert not (tmp_path / 'measures-edited').exists()
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('entry', ['apply-file', 'rebuild', 'pipeline'])
@pytest.mark.parametrize('problem', ['image-read-error', 'image-write-error', 'missing-record-field'])
def test_other_failures_preserve_edits_without_marking_the_file_broken(
        tmp_path, monkeypatch, entry, problem):
    records, _ = _make_run(tmp_path, [([0, 10], RANGES)])
    if problem == 'missing-record-field':
        del records[1]['ending_strokes']
        _write_json(tmp_path / 'measures.json', records)
    elif problem == 'image-read-error':
        imread = cv2.imread
        failed = False

        def unreadable(path, *args, **kwargs):
            nonlocal failed
            if Path(path) == tmp_path / records[0]['image'] and not failed:
                failed = True
                raise OSError('synthetic image read failure')
            return imread(path, *args, **kwargs)

        monkeypatch.setattr(cv2, 'imread', unreadable)
    else:
        imwrite = cv2.imwrite

        def unwritable(path, *args, **kwargs):
            if Path(path).parent == tmp_path / 'measures-edited':
                raise OSError('synthetic image write failure')
            return imwrite(path, *args, **kwargs)

        monkeypatch.setattr(cv2, 'imwrite', unwritable)
    _save_edits(tmp_path, [_edit('join', 'merge', [0, 10], RANGES[:2])])
    before = _pipeline_files(tmp_path)
    edit_bytes = (tmp_path / 'edits.json').read_bytes()

    report = _run_edit_entry(entry, tmp_path, monkeypatch)

    assert (tmp_path / 'edits.json').read_bytes() == edit_bytes
    assert not (tmp_path / 'edits.broken.json').exists()
    warnings = [message for stage, message in report.warnings if stage == 'edits']
    assert len(warnings) == 1 and 'without your edits' in warnings[0].lower()
    assert _pipeline_files(tmp_path) == before


def test_good_edits_work_and_leave_an_earlier_broken_copy_alone(tmp_path):
    _make_run(tmp_path, [([0, 10], RANGES)])
    broken = b'{"version": 1, "edits": [\n'
    (tmp_path / 'edits.broken.json').write_bytes(broken)
    _save_edits(tmp_path, [_edit('remove-last', 'drop_measures', [0, 10], RANGES[2:])])
    edit_bytes = (tmp_path / 'edits.json').read_bytes()
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = import_module('tabvid.edits').apply_file(tmp_path, report)

    assert [record['from'] for record in result] == [[1], [2]]
    assert report.stages['edits'] == {'applied': ['remove-last'], 'skipped': 'none'}
    assert not report.warnings
    assert (tmp_path / 'edits.json').read_bytes() == edit_bytes
    assert (tmp_path / 'edits.broken.json').read_bytes() == broken
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('problem', ['invalid-json', 'edits-not-list', 'image-read-error'])
def test_whole_file_fallback_is_a_plain_problem_and_sorts_first(tmp_path, monkeypatch, problem):
    from tabvid.web.plain import explain

    records, _ = _make_run(tmp_path, [([0, 10], RANGES)])
    _save_edits(tmp_path, [_edit('join', 'merge', [0, 10], RANGES[:2])])
    if problem == 'invalid-json':
        (tmp_path / 'edits.json').write_bytes(b'{"edits": [')
    elif problem == 'edits-not-list':
        _write_json(tmp_path / 'edits.json', {'version': 1, 'edits': 'wrong'})
    else:
        imread = cv2.imread

        def unreadable(path, *args, **kwargs):
            if Path(path) == tmp_path / records[0]['image']:
                raise OSError('synthetic image read failure')
            return imread(path, *args, **kwargs)

        monkeypatch.setattr(cv2, 'imread', unreadable)
    report = Report(tmp_path)
    report.warn('sheet', 'No measures to lay out')
    report.warn('crop', 'No six-line staff found in sampled frames')
    assert import_module('tabvid.edits').apply_file(tmp_path, report) is None
    raw = [{'stage': stage, 'message': message} for stage, message in report.warnings]
    snapshot = deepcopy(raw)

    shown = explain(raw)

    assert raw == snapshot
    assert shown[0]['stage'] == 'edits'
    assert shown[0]['level'] == 'problem'
    assert shown[0]['text'] == "Your edits couldn't be read; this sheet is shown without them."
    assert shown[0]['detail'] == raw[-1]['message']
    assert 'without your edits' in shown[0]['detail'].lower()
    assert [warning['level'] for warning in shown] == ['problem', 'check', 'note']


@pytest.mark.parametrize('action, label', [
    ('drop_row', 'remove row'), ('drop_measures', 'remove measures'), ('merge', 'join 2 measures'),
])
def test_skipped_edit_has_a_plain_check_sentence_with_its_action_and_time(tmp_path, action, label):
    from tabvid.web.plain import explain

    records, _ = _make_run(tmp_path, [([0, 10], RANGES)])
    _save_edits(tmp_path, [_edit('gone', action, [40, 47.5], RANGES[:2])])
    report = Report(tmp_path)
    result = import_module('tabvid.edits').apply_file(tmp_path, report)
    assert result == _unchanged_records(records)
    assert len(report.warnings) == 1
    stage, message = report.warnings[0]
    assert stage == 'edits' and message.startswith('edit gone (')
    assert 'no longer matches the sheet' in message and message.endswith('; skipped.')
    raw = [{'stage': stage, 'message': message}]
    snapshot = deepcopy(raw)

    shown = explain(raw)

    assert raw == snapshot
    assert len(shown) == 1
    assert shown[0]['stage'] == 'edits' and shown[0]['level'] == 'check'
    assert shown[0]['text'] == (
        f'One of your edits ({label} at 0:40-0:47) no longer matches the sheet, so it was skipped.')
    assert shown[0]['detail'] == message
