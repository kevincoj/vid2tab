"""Faint join edges and row slots use synthetic sheets only."""
from copy import deepcopy

import cv2
import numpy as np
import pytest

from tabvid.edits import apply_file
from tabvid.report import Report
from tabvid.staff import blank_staff
from tabvid.tests.test_edits import (
    _edit, _make_run, _pipeline_files, _save_edits, _unchanged_records, _write_json,
)
from tabvid.tests.test_edits_join import _make_join_run


def _staff_space_rows(lines):
    """Leave a two-pixel margin around each horizontal staff line."""
    ys = np.arange(round(min(lines)), round(max(lines)) + 1)
    return ys[np.min(np.abs(ys[:, None] - np.asarray(lines)[None, :]), axis=1) > 2]


def _faint_stroke_columns(image, blank, lines, x0, x1):
    ys = _staff_space_rows(lines)
    assert len(ys), 'the fixture must have space between its staff lines'
    band = image[ys, x0:x1].astype(float).mean(axis=2)
    paper = blank[ys].astype(float).mean(axis=1)[:, None]
    return x0 + np.flatnonzero(((paper - band) >= 6).mean(axis=0) >= .9)


def _edge_run(run, notation):
    lines = [140 + 16 * i for i in range(6)] if notation else [40 + 16 * i for i in range(6)]
    upper = [30 + 12 * i for i in range(5)] if notation else None
    records, images = _make_join_run(run, lines, upper)
    for image in images:
        image[image == 255] = 245
    return records, images


def _save_images(run, records, images):
    for record, image in zip(records, images):
        assert cv2.imwrite(str(run / record['image']), image)


@pytest.mark.parametrize('notation', [False, True], ids=['tab', 'notation-and-tab'])
@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('edge_width', [1, 2])
def test_join_removes_faint_edge_columns(tmp_path, notation, side, edge_width):
    records, originals = _edge_run(tmp_path, notation)
    a, b = records
    record, original = (a, originals[0]) if side == 'left' else (b, originals[1])
    x0 = a['ending_x0'] - edge_width if side == 'left' else b['staff_x0']
    for lines in (record['staff_lines'], record.get('notation_lines')):
        if lines:
            ys = _staff_space_rows(lines)
            original[ys, x0:x0 + edge_width] = 220
            assert len(_faint_stroke_columns(original, blank_staff(original), lines,
                                             x0, x0 + edge_width)) == edge_width
    _save_images(tmp_path, records, originals)
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert result is not None and len(result) == 1, report.warnings
    merged = result[0]
    assert merged['from'] == [1, 2]
    image = cv2.imread(str(tmp_path / merged['image']))
    assert image is not None
    join = merged['width'] - b['width'] + b['staff_x0']
    # Check both ends of the erased barline as well as the image seam.
    for lines in (a['staff_lines'], a.get('notation_lines')):
        if lines:
            for center in (a['ending_x0'], join):
                remaining = _faint_stroke_columns(image, blank_staff(originals[0]), lines,
                                                  center - 4, center + 5)
                assert not len(remaining), f'faint barline remains at columns {remaining.tolist()}'
    np.testing.assert_array_equal(image[:, merged['ending_x0']:],
                                  originals[1][:, b['ending_x0']:])
    assert report.stages['edits'] == {'applied': ['join'], 'skipped': 'none'}
    assert not report.warnings
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('notation', [False, True], ids=['tab', 'notation-and-tab'])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_join_keeps_half_height_note_stem_beside_barline(tmp_path, notation, side):
    records, originals = _edge_run(tmp_path, notation)
    a, b = records
    record, original = (a, originals[0]) if side == 'left' else (b, originals[1])
    x = a['ending_x0'] - 1 if side == 'left' else b['staff_x0']
    for lines in (record['staff_lines'], record.get('notation_lines')):
        if lines:
            top, bottom = round(min(lines)), round(max(lines))
            original[top:(top + bottom) // 2, x] = 30
    _save_images(tmp_path, records, originals)
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert result is not None and len(result) == 1, report.warnings
    image = cv2.imread(str(tmp_path / result[0]['image']))
    shift = 0 if side == 'left' else result[0]['width'] - b['width']
    for lines in (record['staff_lines'], record.get('notation_lines')):
        if lines:
            top, bottom = round(min(lines)), round(max(lines))
            np.testing.assert_array_equal(image[top:bottom + 1, x + shift],
                                          original[top:bottom + 1, x])
    assert not report.warnings
    assert _pipeline_files(tmp_path) == before


def _stacked_run(run, seconds=None):
    records, rows = _make_run(run, [([2, 34], [[0, 200], [200, 400]]),
                                    (seconds or [2, 34], [[0, 200], [200, 400]])])
    for slot, row in enumerate(rows):
        row['slot'] = slot
    _write_json(run / 'rows.json', rows)
    return records, rows


@pytest.mark.parametrize('seconds', [[2, 34], [2.2, 34]], ids=['equal', 'within-one-percent'])
def test_drop_row_uses_saved_slot_when_time_overlap_ties(tmp_path, seconds):
    records, _ = _stacked_run(tmp_path, seconds)
    edit = _edit('second-staff', 'drop_row', [2, 34])
    edit['row']['slot'] = 1
    _save_edits(tmp_path, [edit])
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert result == _unchanged_records(records[:2])
    assert report.stages['edits'] == {'applied': ['second-staff'], 'skipped': 'none'}
    assert not report.warnings
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('seconds', [[2, 34], [2.2, 34]], ids=['equal', 'within-one-percent'])
def test_drop_row_without_slot_skips_ambiguous_staves(tmp_path, seconds):
    records, _ = _stacked_run(tmp_path, seconds)
    _save_edits(tmp_path, [_edit('unclear-staff', 'drop_row', [2, 34])])
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert result == _unchanged_records(records)
    assert report.stages['edits'] == {'applied': [], 'skipped': ['unclear-staff']}
    assert len(report.warnings) == 1
    stage, message = report.warnings[0]
    assert stage == 'edits' and 'which staff is unclear' in message.lower()
    assert 'unclear-staff' in message and 'skipped' in message.lower()
    assert _pipeline_files(tmp_path) == before


def test_merge_uses_saved_slot_on_stacked_page(tmp_path):
    records, _ = _stacked_run(tmp_path)
    edit = _edit('join-second-staff', 'merge', [2, 34], [[0, 200], [200, 400]])
    edit['row']['slot'] = 1
    _save_edits(tmp_path, [edit])
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert result is not None, report.warnings
    assert [r['from'] for r in result] == [[1], [2], [3, 4]]
    assert [r['row'] for r in result] == [1, 1, 2]
    assert [r['in_row'] for r in result] == [1, 2, 1]
    assert result[:2] == _unchanged_records(records[:2])
    assert (tmp_path / result[2]['image']).is_file()
    assert report.stages['edits'] == {'applied': ['join-second-staff'], 'skipped': 'none'}
    assert not report.warnings
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('problem', ['missing-slot', 'slot-outside-best-overlap'])
def test_saved_slot_must_belong_to_a_row_with_best_time_overlap(tmp_path, problem):
    records, _ = _stacked_run(tmp_path, [3, 34] if problem == 'slot-outside-best-overlap' else None)
    edit = _edit('missing-staff', 'drop_row', [2, 34])
    edit['row']['slot'] = 1 if problem == 'slot-outside-best-overlap' else 2
    _save_edits(tmp_path, [edit])
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert result == _unchanged_records(records)
    assert report.stages['edits'] == {'applied': [], 'skipped': ['missing-staff']}
    assert len(report.warnings) == 1
    assert report.warnings[0][0] == 'edits' and 'skipped' in report.warnings[0][1].lower()
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('saved_slot', [None, 0], ids=['no-saved-slot', 'saved-slot-zero'])
@pytest.mark.parametrize('row_slot', [None, 0], ids=['legacy-row', 'row-slot-zero'])
def test_normal_row_anchor_works_with_or_without_slot(tmp_path, saved_slot, row_slot):
    records, rows = _make_run(tmp_path)
    if row_slot is not None:
        rows[0]['slot'] = row_slot
        _write_json(tmp_path / 'rows.json', rows)
    edit = _edit('normal-row', 'drop_row', rows[0]['seconds'])
    if saved_slot is not None:
        edit['row']['slot'] = saved_slot
    _save_edits(tmp_path, [edit])
    original = deepcopy(records)
    before = _pipeline_files(tmp_path)
    report = Report(tmp_path)

    result = apply_file(tmp_path, report)

    assert [r['from'] for r in result] == [[3], [4]]
    assert [r['measure'] for r in result] == [1, 2]
    assert report.stages['edits'] == {'applied': ['normal-row'], 'skipped': 'none'}
    assert not report.warnings
    assert records == original and _pipeline_files(tmp_path) == before
