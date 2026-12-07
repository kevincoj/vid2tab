"""Edits: two cases from the fourth review (written by Claude at acceptance)."""
import numpy as np

from tabvid import edits, sheet

TAB = [200.0 + 12 * i for i in range(6)]
NOTE = [60.0 + 10 * i for i in range(5)]
PAPER, LINE, BAR, EDGE = 245, 120, 20, 215


def _measure(width, number, bar=True):
    image = np.full((300, width, 3), PAPER, np.uint8)
    for y in TAB + NOTE:
        image[round(y), :] = LINE
    if bar:
        for lines in (TAB, NOTE):
            image[round(lines[0]):round(lines[-1]) + 1, width - 3:width] = BAR
    record = {'measure': number, 'row': 1, 'in_row': number, 'row_x0': (number - 1) * width,
              'row_x1': number * width, 'staff_x0': 0, 'staff_x1': width, 'width': width,
              'ending_x0': width - 3, 'ending_strokes': 1, 'ending_final': False, 'staff_lines': TAB,
              'notation_lines': NOTE, 'spacing': 12, 'notes': [], 'spanning_blocks': [],
              'from': [number], 'image': f'measures/m{number:03d}.png'}
    return record, image


def test_a_faint_edge_in_only_one_staff_is_removed_from_that_staff():
    a, left = _measure(120, 1)
    b, right = _measure(120, 2)
    # anti-aliased edge left of the barline in the TAB staff only (the notation barline has none)
    left[round(TAB[0]):round(TAB[-1]) + 1, 116] = EDGE
    merged, image = edits._merge(None, a, b, {(1,): left, (2,): right})
    tab = image[round(TAB[0]):round(TAB[-1]) + 1, 112:124].astype(int)
    spaces = [y for y in range(tab.shape[0]) if min(abs(y + round(TAB[0]) - t) for t in TAB) > 2]
    assert not ((PAPER - tab[spaces].mean(axis=2)) >= 6).all(axis=0).any(), 'a faint edge column stays in TAB'
    assert merged['from'] == [1, 2]


def _line_measure(number, in_row, source, overhang):
    """A measure with a chord name over its end; with `overhang`, also one reaching 20 px left of its staff
    start, into the previous measure's chord name when placed right after it."""
    lead = 20 if overhang else 0
    img = np.full((80, 100 + lead), 255, np.uint8)
    for y in (40, 50, 60):
        img[y, lead:] = 120
    if overhang:
        img[10:20, :lead + 10] = 0
    img[10:20, lead + 70:] = 0
    return {'measure': number, 'row': 1, 'in_row': in_row, 'from': [source], 'img': img, 'top': 40,
            'lines': [40, 50, 60], 'sx0': lead, 'sx1': lead + 100, 'bar0': lead + 99}


def test_measures_brought_together_by_a_removal_are_checked_for_collisions():
    """in_row is recounted after a removal; only measures next to each other in the video skip the check."""
    first = _line_measure(1, 1, 1, False)
    after_removal = _line_measure(2, 2, 5, True)     # source measure 5 follows 1 once 2-4 were removed
    true_neighbour = _line_measure(2, 2, 2, True)
    moved = sheet.compose_line([first, after_removal], 12)
    kept = sheet.compose_line([first, true_neighbour], 12)
    assert kept['notes']['shifted'] == [] and kept['notes']['overlaps'] == []
    assert moved['notes']['shifted'] or moved['notes']['overlaps'], 'the collision was not looked for'
    # an unedited sheet (no `from`) behaves as before: in_row neighbours are not checked
    plain = [dict(m) for m in (first, after_removal)]
    for m in plain:
        m.pop('from')
    assert sheet.compose_line(plain, 12)['notes'] == kept['notes']
