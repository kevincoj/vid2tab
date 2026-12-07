"""Synthetic joins keep annotations and clear barlines in both staves."""
import json

import cv2
import numpy as np
import pytest

from tabvid.edits import apply_file
from tabvid.report import Report
from tabvid.staff import blank_staff


def _make_join_run(run, lines, notation=None, system=False, left_staff_end=208):
    (run / 'measures').mkdir()
    records, images = [], []
    height = round(max(lines)) + 40
    for number, width in ((1, 220), (2, 200)):
        end = left_staff_end if number == 1 else width - 12
        image = np.full((height, width, 3), 255, np.uint8)
        for y in lines + (notation or []):
            image[round(y), 8:end] = 120
        for staff in (lines, notation):
            if staff:
                image[round(min(staff)) - 1:round(max(staff)) + 2, end - 8:end - 5] = 20
        if notation and system:
            image[round(min(notation)) - 1:round(max(lines)) + 2, end - 8:end - 5] = 20
        image[round(lines[1]) + 3:round(lines[1]) + 8, 60:70] = 30
        name = f'measures/m{number:03d}.png'
        assert cv2.imwrite(str(run / name), image)
        records.append({'measure': number, 'row': 1, 'in_row': number,
                        'image': name, 'width': width, 'row_x0': (number - 1) * 220,
                        'row_x1': (number - 1) * 220 + width,
                        'staff_lines': lines, 'spacing': 16,
                        'staff_x0': 8, 'staff_x1': end, 'ending_x0': end - 8,
                        'ending_strokes': 1, 'ending_final': False,
                        'notation_lines': notation, 'notes': [], 'spanning_blocks': [],
                        'lead_blocks': [], 'number_boxes': [], 'keep_with_next': False})
        images.append(image)
    rows = [{'row': 1, 'seconds': [40, 47.5], 'staff_lines': lines, 'spacing': 16}]
    for name, value in (('measures.json', records), ('rows.json', rows),
                        ('edits.json', {'version': 1, 'edits': [
                            {'id': 'join', 'action': 'merge', 'row': {'seconds': [40, 47.5]},
                             'x': [[r['row_x0'], r['row_x1']] for r in records]}]})):
        (run / name).write_text(json.dumps(value) + '\n')
    return records, images


def _pipeline_files(run):
    return {str(path.relative_to(run)): path.read_bytes()
            for path in [run / 'measures.json', run / 'rows.json',
                         *sorted((run / 'measures').glob('*.png'))]}


def _joined_image(run, report):
    result = apply_file(run, report)
    assert result is not None, report.warnings
    assert len(result) == 1 and result[0]['from'] == [1, 2]
    assert report.stages['edits'] == {'applied': ['join'], 'skipped': 'none'}
    assert not report.warnings
    assert result[0]['image'].startswith('measures-edited/')
    image = cv2.imread(str(run / result[0]['image']))
    assert image is not None
    return result[0], image


def test_join_rounds_float_staff_lines_before_painting(tmp_path):
    lines = [40.5 + 16 * i for i in range(6)]
    records, originals = _make_join_run(tmp_path, lines)
    before = _pipeline_files(tmp_path)
    merged, image = _joined_image(tmp_path, Report(tmp_path))
    a, b = records
    top, bottom = round(lines[0]) - 1, round(lines[-1]) + 2
    expected = np.repeat(blank_staff(originals[0])[top:bottom, None, :],
                         a['staff_x1'] - a['ending_x0'], axis=1)
    np.testing.assert_array_equal(image[top:bottom, a['ending_x0']:a['staff_x1']], expected)
    assert not (image[round(lines[0]):round(lines[-1]) + 1,
                      a['ending_x0']:a['staff_x1']] < 80).all(axis=(0, 2)).any()
    shift = a['staff_x1'] - b['staff_x0']
    np.testing.assert_array_equal(image[:, merged['ending_x0']:],
                                  originals[1][:, b['ending_x0']:])
    assert merged['width'] == image.shape[1] == shift + b['width']
    assert _pipeline_files(tmp_path) == before


@pytest.mark.parametrize('system', [False, True], ids=['separate-barlines', 'system-barline'])
def test_join_clears_both_staff_cores_and_only_barline_columns_between_them(tmp_path, system):
    lines = [140 + 16 * i for i in range(6)]
    notation = [30 + 12 * i for i in range(5)]
    records, originals = _make_join_run(tmp_path, lines, notation, system)
    a, b = records
    left = originals[0]
    # This mark lies in the gap beside the barline, inside the columns being joined.
    # Clearing the whole rectangle between staves would erase it.
    left[95:103, a['ending_x0'] + 4:a['staff_x1']] = 50
    assert cv2.imwrite(str(tmp_path / a['image']), left)
    before = _pipeline_files(tmp_path)
    merged, image = _joined_image(tmp_path, Report(tmp_path))

    for staff in (notation, lines):
        top, bottom = min(staff) - 1, max(staff) + 2
        expected = np.repeat(blank_staff(left)[top:bottom, None, :],
                             a['staff_x1'] - a['ending_x0'], axis=1)
        np.testing.assert_array_equal(image[top:bottom, a['ending_x0']:a['staff_x1']], expected)
        assert not (image[min(staff):max(staff) + 1,
                          a['ending_x0']:a['staff_x1']] < 80).all(axis=(0, 2)).any()
        assert (image[min(staff):max(staff) + 1, merged['ending_x0']] < 80).all()

    gap_top, gap_bottom = max(notation) + 2, min(lines) - 1
    expected_gap = left[gap_top:gap_bottom, a['ending_x0']:a['staff_x1']].copy()
    if system:
        expected_gap[:, :3] = blank_staff(left)[gap_top:gap_bottom, None, :]
    np.testing.assert_array_equal(image[gap_top:gap_bottom, a['ending_x0']:a['staff_x1']],
                                  expected_gap)
    np.testing.assert_array_equal(image[:, merged['ending_x0']:],
                                  originals[1][:, b['ending_x0']:])
    assert _pipeline_files(tmp_path) == before


def test_join_keeps_a_chord_name_past_its_staff_end_and_blends_darkest_pixel(tmp_path):
    records, originals = _make_join_run(tmp_path, [40 + 16 * i for i in range(6)],
                                         left_staff_end=160)
    a, b = records
    left, right = originals
    cv2.putText(left, 'Am7', (145, 28), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (80, 80, 80), 2, cv2.LINE_8)
    shift = a['staff_x1'] - b['staff_x0']
    # B overlaps the chord name with both lighter and darker ink.
    right[10:31, 8:40] = 140
    right[18:22, 10:22] = 30
    for record, original in zip(records, originals):
        assert cv2.imwrite(str(tmp_path / record['image']), original)
    before = _pipeline_files(tmp_path)
    merged, image = _joined_image(tmp_path, Report(tmp_path))

    chord_tail = left[8:32, a['staff_x1']:a['width']]
    assert (chord_tail < 100).any(), 'the chord must extend past A\'s staff end'
    expected = np.minimum(chord_tail,
                          right[8:32, a['staff_x1'] - shift:a['width'] - shift])
    np.testing.assert_array_equal(image[8:32, a['staff_x1']:a['width']], expected)
    assert (image[8:32, a['staff_x1']:a['width']][chord_tail < 100] <= 80).all()
    assert merged['width'] == image.shape[1] == shift + b['width']
    np.testing.assert_array_equal(image[:, merged['ending_x0']:], right[:, b['ending_x0']:])
    assert _pipeline_files(tmp_path) == before
