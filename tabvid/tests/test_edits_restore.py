"""Restore replay rows from synthetic stage-4 cuts, without rebuilding the video."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import fitz
import numpy as np
import pytest

from tabvid import edits, replays, sheet
from tabvid.report import Report
from tabvid.tests.test_edits import _files, _save_edits, _unchanged_records, _write_json
from tabvid.tests.test_replays import HEIGHT, LINES, MEASURE, PER_ROW, REPEAT, SP, setup
from tabvid.web.plain import explain_one


def _run(folder, pages=REPEAT, layout=replays.AS_WRITTEN, change_rows=None, stale=False):
    """Use the real replay finder; add only the fields normally supplied by the measure cutter."""
    folder.mkdir(parents=True, exist_ok=True)
    rows, records, read = setup(folder, pages)
    for record in records:
        x0 = 10 + (record['in_row'] - 1) * MEASURE
        record.update(row_x0=x0 + .125, row_x1=x0 + MEASURE + 2.125,
                      staff_x0=0, staff_x1=MEASURE + 2, width=MEASURE + 2,
                      ending_x0=MEASURE - 1, ending_strokes=1, ending_final=False,
                      staff_lines=[float(y) + .125 for y in LINES], spacing=float(SP),
                      notes=[], lead_blocks=[], spanning_blocks=[], keep_with_next=False)
    if change_rows:
        change_rows(rows)
    if stale:
        _write_json(folder / 'measures-replayed.json', [{'old': True}])
        (folder / 'measures-replayed').mkdir()
        (folder / 'measures-replayed' / 'r99-m99.png').write_bytes(b'old copy')
    source = deepcopy(records)
    source_images = _files(folder / 'measures')
    numbered = []

    def numbers_read(current):
        facts = read(current)
        for record in current:
            record.update(number_score=.875, second_number=None)
        numbered[:] = deepcopy(current)
        return facts

    report = Report(folder)
    facts = replays.apply(rows, records, folder, report, layout, numbers_read)
    _write_json(folder / 'rows.json', rows)
    _write_json(folder / 'measures.json', records)
    _write_json(folder / 'config.json', {'title': 'Synthetic restore', 'artist': 'Synthetic player'})
    report.stage('intake', source='synthetic', frames=len(rows))
    report.stage('crop', box=[0, 0, 820, HEIGHT])
    report.stage('rows', rows=len(rows))
    report.stage('measures', measures=len(records), **facts)
    report.write()
    return rows, records, source, source_images, numbered, report


def _restore(row, edit_id='restore'):
    anchor = {'seconds': list(row['seconds'])}
    if 'slot' in row:
        anchor['slot'] = row['slot']
    return {'id': edit_id, 'action': 'restore_row', 'row': anchor}


def _apply(folder, saved):
    _save_edits(folder, saved)
    report = Report(folder)
    result = edits.apply_file(folder, report)
    assert result is not None, report.warnings
    return result, report


def _pipeline_files(folder):
    names = ('rows.json', 'measures.json', 'replays.json', 'measures-replayed.json')
    result = {name: (folder / name).read_bytes() for name in names if (folder / name).exists()}
    for name in ('rows', 'measures', 'measures-replayed'):
        result.update({f'{name}/{path}': data for path, data in _files(folder / name).items()})
    return result


def _assert_music(actual_folder, actual, expected_folder, expected):
    assert [(r['row'], r['in_row'], r['row_x0'], r['row_x1']) for r in actual] == [
        (r['row'], r['in_row'], r['row_x0'], r['row_x1']) for r in expected]
    for restored, played in zip(actual, expected):
        a = cv2.imread(str(actual_folder / restored['image']))
        b = cv2.imread(str(expected_folder / played['image']))
        assert a is not None and b is not None
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('stale', [False, True], ids=['clean', 'old-copies'])
def test_as_written_saves_exact_dropped_records_and_keeps_existing_output(tmp_path, stale):
    _, records, source, images, numbered, report = _run(tmp_path, stale=stale)
    expected = []
    for record in numbered:
        if record['row'] in (5, 6):
            continue
        record = deepcopy(record)
        for key in ('number', 'number_score', 'second_number'):
            record.pop(key)
        record.update(measure=len(expected) + 1, image=f'measures/m{len(expected) + 1:03d}.png')
        expected.append(record)
    assert records == expected == json.loads((tmp_path / 'measures.json').read_text())
    assert _files(tmp_path / 'measures') == {
        f'm{n:03d}.png': images[Path(r['image']).name]
        for n, r in enumerate((r for r in source if r['row'] not in (5, 6)), 1)}
    assert report.stages['measures'] == {
        'measures': 20, 'layout': 'as written',
        'replays': 'rows 5-6 (40.0-59.5s, m17-m24) = rows 3-4',
        'replayed_measures_dropped': 8}
    assert report.warnings == [('measures',
        'as written: replayed pages printed once: rows 5-6 (40.0-59.5s, m17-m24) = rows 3-4 '
        '(the same image, measure numbers included); 8 measures dropped.')]
    assert json.loads((tmp_path / 'replays.json').read_text()) == {
        'layout': 'as written', 'dropped': [[5, 3], [6, 4]], 'found': [[5, 3], [6, 4]]}

    saved = json.loads((tmp_path / 'measures-replayed.json').read_text())
    expected_saved = []
    for record in (r for r in numbered if r['row'] in (5, 6)):
        copied = deepcopy(record)
        for key in ('number', 'number_score', 'second_number'):
            copied.pop(key)
        copied.update(measure=len(records) + len(expected_saved) + 1,
                      image=f"measures-replayed/r{record['row']:02d}-m{record['in_row']:02d}.png",
                      replay_of={5: 3, 6: 4}[record['row']])
        expected_saved.append(copied)
        assert (tmp_path / copied['image']).read_bytes() == images[Path(record['image']).name]
    assert saved == expected_saved
    assert _files(tmp_path / 'measures-replayed') == {
        Path(r['image']).name: images[Path(original['image']).name]
        for r, original in zip(saved, [r for r in source if r['row'] in (5, 6)])}
    assert set(r['measure'] for r in records).isdisjoint(r['measure'] for r in saved)


@pytest.mark.parametrize('stale', [False, True], ids=['clean', 'old-copies'])
@pytest.mark.parametrize('mode', ['as-played', 'unnumbered', 'scrolling', 'written-out'])
def test_no_copies_when_no_rows_are_dropped_and_old_copies_are_removed(tmp_path, mode, stale):
    pages, layout, change = REPEAT, replays.AS_WRITTEN, None
    if mode == 'as-played':
        layout = replays.AS_PLAYED
    elif mode == 'unnumbered':
        pages = [(1, None), (2, None), (3, None), (1, None), (2, None)]
    elif mode == 'scrolling':
        def change(rows):
            for row in rows:
                row['scroll'] = True
    else:
        pages = [(1, None), (2, 5), (2, 9), (3, 13)]
    _, records, source, images, _, _ = _run(tmp_path, pages, layout, change, stale)
    assert len(records) == len(source)
    assert _files(tmp_path / 'measures') == images
    assert json.loads((tmp_path / 'replays.json').read_text())['dropped'] == []
    assert not list(tmp_path.glob('measures-replayed*'))


@pytest.mark.parametrize('seconds', [[40, 49.5], [35, 45], [44, 44]],
                         ids=['exact', 'half-overlap', 'instant'])
def test_restore_one_row_in_playing_order_with_original_music(tmp_path, seconds):
    written, played = tmp_path / 'written', tmp_path / 'played'
    rows, _, *_ = _run(written)
    _, all_records, *_ = _run(played, layout=replays.AS_PLAYED)
    edit = _restore(rows[4])
    edit['row']['seconds'] = seconds
    before = _pipeline_files(written)
    result, report = _apply(written, [edit])
    expected = [r for r in all_records if r['row'] != 6]
    assert [r['row'] for r in result] == [r['row'] for r in expected]
    assert [r['measure'] for r in result] == list(range(1, 25))
    assert [r['from'] for r in result] == [[n] for n in list(range(1, 17)) +
                                         list(range(21, 25)) + list(range(17, 21))]
    _assert_music(written, result, played, expected)
    restored = [r for r in result if r['row'] == 5]
    assert all(r['image'].startswith('measures-replayed/') and r['replay_of'] == 3 for r in restored)
    assert report.stages['edits']['applied'] == ['restore'] and not report.warnings
    assert _pipeline_files(written) == before


def test_restore_unnumbered_opening_row_without_restoring_the_numbered_row_after_it(tmp_path):
    written, played = tmp_path / 'written', tmp_path / 'played'
    pages = [(1, None), (2, 5), (3, 9), (1, None), (2, 5), (4, 13)]
    rows, records, *_ = _run(written, pages)
    _, all_records, *_ = _run(played, pages, layout=replays.AS_PLAYED)
    assert json.loads((written / 'replays.json').read_text())['dropped'] == [[4, 1], [5, 2]]
    result, report = _apply(written, [_restore(rows[3])])
    assert len(result) == len(records) + PER_ROW
    assert all(r['row'] != 5 for r in result)
    _assert_music(written, result, played, [r for r in all_records if r['row'] != 5])
    assert [r['from'] for r in result if r['row'] == 4] == [[n] for n in range(17, 21)]
    assert not report.warnings


@pytest.mark.parametrize('order', [(5, 6), (6, 5)], ids=['forward', 'backward'])
def test_restoring_every_dropped_row_equals_as_played(tmp_path, order):
    written, played = tmp_path / 'written', tmp_path / 'played'
    rows, _, *_ = _run(written)
    _, all_records, *_ = _run(played, layout=replays.AS_PLAYED)
    result, report = _apply(written, [_restore(rows[n - 1], f'r{n}') for n in order])
    assert [r['measure'] for r in result] == list(range(1, 29))
    _assert_music(written, result, played, all_records)
    saved = json.loads((written / 'measures-replayed.json').read_text())
    sources = {(r['row'], r['in_row']): r['measure'] for r in saved}
    sources.update({(r['row'], r['in_row']): r['measure']
                    for r in json.loads((written / 'measures.json').read_text())})
    assert [r['from'] for r in result] == [[sources[r['row'], r['in_row']]] for r in result]
    assert report.stages['edits']['applied'] == [f'r{n}' for n in order]
    assert not report.warnings


def test_restoring_only_second_row_of_two_row_replay_keeps_first_out(tmp_path):
    rows, records, *_ = _run(tmp_path)
    result, report = _apply(tmp_path, [_restore(rows[5])])
    assert [r['row'] for r in result] == [n for n in (1, 2, 3, 4, 6, 7) for _ in range(PER_ROW)]
    restored = [r for r in result if r['row'] == 6]
    assert [r['from'] for r in restored] == [[n] for n in range(25, 29)]
    assert len(result) == len(records) + PER_ROW
    assert not report.warnings


def test_seconds_anchor_survives_an_inserted_row_and_changed_numbers(tmp_path):
    first, second = tmp_path / 'before', tmp_path / 'after'
    rows, _, *_ = _run(first)
    saved = _restore(rows[4])

    def earlier_row(rows):
        rows[0]['seconds'] = [-10, -.5]
        for row in rows[1:]:
            row['seconds'] = [a + .2 - 10 for a in row['seconds']]

    _run(second, [(99, 101)] + list(REPEAT), change_rows=earlier_row)
    before, before_report = _apply(first, [saved])
    after, after_report = _apply(second, [saved])
    restored_before = [r for r in before if r['row'] == 5]
    restored_after = [r for r in after if r['row'] == 6]
    assert len(restored_before) == len(restored_after) == PER_ROW
    assert [r['from'] for r in restored_before] == [[n] for n in range(21, 25)]
    assert [r['from'] for r in restored_after] == [[n] for n in range(25, 29)]
    for a, b in zip(restored_before, restored_after):
        np.testing.assert_array_equal(cv2.imread(str(first / a['image'])),
                                      cv2.imread(str(second / b['image'])))
    assert not before_report.warnings and not after_report.warnings


def test_merge_and_drop_in_restored_row_then_undo(tmp_path):
    rows, records, *_ = _run(tmp_path)
    before = _pipeline_files(tmp_path)
    anchor = deepcopy(_restore(rows[4])['row'])
    saved = [_restore(rows[4]),
             {'id': 'join', 'action': 'merge', 'row': anchor,
              'x': [[10.125, 212.125], [210.125, 412.125]]},
             {'id': 'remove', 'action': 'drop_measures', 'row': anchor,
              'x': [[610.125, 812.125]]}]
    result, report = _apply(tmp_path, saved)
    restored = [r for r in result if r['row'] == 5]
    assert [r['from'] for r in restored] == [[21, 22], [23]]
    assert [r['in_row'] for r in restored] == [1, 2]
    assert (restored[0]['row_x0'], restored[0]['row_x1']) == (10.125, 412.125)
    assert restored[0]['image'].startswith('measures-edited/')
    merged_image = tmp_path / restored[0]['image']
    assert merged_image.is_file()
    assert restored[1]['image'].startswith('measures-replayed/')
    assert report.stages['edits']['applied'] == ['restore', 'join', 'remove']
    assert not report.warnings

    # Removing just the restore leaves both dependent edits unmatched and the original sheet intact.
    result, report = _apply(tmp_path, saved[1:])
    assert result == _unchanged_records(records)
    assert report.stages['edits']['skipped'] == ['join', 'remove']
    assert len(report.warnings) == 2
    assert not merged_image.exists() and not _files(tmp_path / 'measures-edited')
    _save_edits(tmp_path, [])
    assert edits.apply_file(tmp_path, Report(tmp_path)) is None
    assert not (tmp_path / 'measures-edited.json').exists()
    assert not (tmp_path / 'measures-edited').exists()
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('layout,row_number', [(replays.AS_PLAYED, 5), (replays.AS_WRITTEN, 3)])
def test_restore_of_a_printed_row_is_not_needed_without_warning(tmp_path, layout, row_number):
    rows, records, *_ = _run(tmp_path, layout=layout)
    before = _pipeline_files(tmp_path)
    result, report = _apply(tmp_path, [_restore(rows[row_number - 1])])
    assert result == _unchanged_records(records)
    assert not report.warnings
    assert report.stages['edits']['not_needed'] == ['restore']
    assert report.stages['edits']['applied'] == []
    assert report.stages['edits']['skipped'] == 'none'
    assert _pipeline_files(tmp_path) == before


def test_old_sheet_without_saved_replay_measures_warns_once_and_skips(tmp_path):
    def change(rows):
        for row in rows:
            row['seconds'] = [value + 46.5 for value in row['seconds']]
        rows[4]['seconds'] = [86.5, 95.0]

    rows, records, *_ = _run(tmp_path, change_rows=change)
    (tmp_path / 'measures-replayed.json').unlink(missing_ok=True)
    shutil.rmtree(tmp_path / 'measures-replayed', ignore_errors=True)
    before = _pipeline_files(tmp_path)
    result, report = _apply(tmp_path, [_restore(rows[4], 'e1')])
    assert result == _unchanged_records(records)
    assert report.warnings == [('edits',
        'edit e1 (restore row at 1:26-1:35): this sheet was made before rows could be restored; '
        'make it again to restore this row; skipped.')]
    assert report.stages['edits']['applied'] == []
    assert report.stages['edits']['skipped'] == ['e1']
    assert _pipeline_files(tmp_path) == before


def test_old_sheet_restore_warning_has_a_plain_sentence():
    message = ('edit e1 (restore row at 1:26-1:35): this sheet was made before rows could be restored; '
               'make it again to restore this row; skipped.')
    warning = explain_one('edits', message)
    assert not warning.get('unmatched', False)
    assert warning['level'] == 'check' and warning['detail'] == message
    assert warning['text'] != message[:1].upper() + message[1:]


@pytest.mark.parametrize('problem', ['gone', 'unclear', 'slot'])
def test_restore_uses_existing_time_and_staff_matching(tmp_path, problem):
    def stacked(rows):
        for first, second in ((2, 3), (4, 5)):
            seconds = [rows[first]['seconds'][0], rows[second]['seconds'][1]]
            rows[first].update(seconds=seconds, slot=0)
            rows[second].update(seconds=seconds, slot=1)

    rows, records, *_ = _run(tmp_path, change_rows=stacked)
    saved = _restore(rows[5], 'e1')
    if problem == 'gone':
        saved['row'] = {'seconds': [100, 110]}
    elif problem == 'unclear':
        saved['row'].pop('slot')
    result, report = _apply(tmp_path, [saved])
    if problem == 'slot':
        assert [r['row'] for r in result] == [n for n in (1, 2, 3, 4, 6, 7) for _ in range(PER_ROW)]
        assert [r['from'] for r in result if r['row'] == 6] == [[n] for n in range(25, 29)]
        assert not report.warnings
        return
    assert result == _unchanged_records(records)
    reason = 'no row at that video time' if problem == 'gone' else 'which staff is unclear'
    time = '1:40-1:50' if problem == 'gone' else '0:40-0:59'
    assert report.warnings == [('edits', f'edit e1 (restore row at {time}): '
                               f'no longer matches the sheet ({reason}); skipped.')]
    assert report.stages['edits']['skipped'] == ['e1']


def test_restore_cli_writes_pdf_without_changing_saved_pipeline(tmp_path):
    rows, _, _, _, _, old_report = _run(tmp_path)
    old_stages, old_warnings = deepcopy(old_report.stages), list(old_report.warnings)
    _save_edits(tmp_path, [_restore(rows[4]), _restore(rows[5], 'restore-second')])
    before = _pipeline_files(tmp_path)
    completed = subprocess.run([sys.executable, '-m', 'tabvid.edits', str(tmp_path)],
                               text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    pdf = tmp_path / 'Synthetic restore.pdf'
    assert pdf.is_file() and f'PDF: {pdf}' in completed.stdout
    with fitz.open(pdf) as document:
        assert document.page_count >= 1
        assert 'Synthetic restore' in document[0].get_text()
        assert 'Synthetic player' in document[0].get_text()
        assert sum(len(page.get_images()) for page in document) > 0
    assert _pipeline_files(tmp_path) == before
    result = json.loads((tmp_path / 'measures-edited.json').read_text())
    assert len(result) == 28
    assert [r['measure'] for r in result] == list(range(1, 29))
    report = json.loads((tmp_path / 'report.json').read_text())
    for name, facts in old_stages.items():
        assert report['stages'][name] == facts
    assert [(w['stage'], w['message']) for w in report['warnings']
            if w['stage'] not in ('sheet', 'edits')] == old_warnings
    assert report['stages']['edits']['applied'] == ['restore', 'restore-second']
    assert report['stages']['sheet']['lines'] > 0
    assert sum(map(int, report['stages']['sheet']['measures_per_line'].split())) == 28


def _with_overhang(record):
    """Make a visible collision at a join, retaining the edited row and source numbers."""
    image = np.full((80, 120), 255, np.uint8)
    for y in (40, 50, 60):
        image[y, 20:] = 120
    image[10:20, :30] = image[10:20, 90:] = 0
    return dict(record, img=image, top=40, lines=[40, 50, 60], sx0=20, sx1=120, bar0=119)


def test_restored_measures_are_neighbours_and_both_seams_check_collisions(tmp_path, monkeypatch):
    rows, _, *_ = _run(tmp_path)
    result, report = _apply(tmp_path, [_restore(rows[4])])
    restored = [i for i, r in enumerate(result) if r['row'] == 5]
    assert len(restored) == PER_ROW
    first, last = restored[0], restored[-1]
    assert result[first - 1]['from'][-1] + 1 != result[first]['from'][0]
    assert result[last]['from'][-1] + 1 != result[last + 1]['from'][0]
    original = sheet._collides
    calls = []

    def collides(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(sheet, '_collides', collides)
    for left, right in zip(restored, restored[1:]):
        assert result[left]['from'][-1] + 1 == result[right]['from'][0]
        calls.clear()
        composed = sheet.compose_line([_with_overhang(result[i]) for i in (left, right)], 12)
        assert not calls
        assert not composed['notes']['shifted'] and not composed['notes']['overlaps']
    for left, right in ((first - 1, first), (last, last + 1)):
        calls.clear()
        composed = sheet.compose_line([_with_overhang(result[i]) for i in (left, right)], 12)
        assert calls
        assert composed['notes']['shifted'] or composed['notes']['overlaps']
    assert not report.warnings


def test_restored_pdf_has_same_line_count_as_as_played(tmp_path):
    written, played = tmp_path / 'written', tmp_path / 'played'
    rows, _, *_ = _run(written)
    _run(played, layout=replays.AS_PLAYED)
    result, report = _apply(written, [_restore(rows[4]), _restore(rows[5], 'restore-second')])
    written_pdf = sheet.build_sheet(written, report, records=result)
    played_report = Report(played)
    played_pdf = sheet.build_sheet(played, played_report)
    assert report.stages['sheet']['lines'] == played_report.stages['sheet']['lines'] > 0
    assert report.stages['sheet']['measures_per_line'] == played_report.stages['sheet']['measures_per_line']
    for folder, pdf, facts in ((written, written_pdf, report.stages['sheet']),
                               (played, played_pdf, played_report.stages['sheet'])):
        assert len(list((folder / 'sheet').glob('line-*.png'))) == facts['lines']
        with fitz.open(pdf) as document:
            # The PDF can reuse one image for repeated music; count its placements on the page.
            assert sum(len(page.get_image_info()) for page in document) == facts['lines']
