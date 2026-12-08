"""Short bars the score leaves unnumbered (a pickup, or the end of a section that completes one): when the
printed numbers show exactly that many extra measures, it is a note, not "too many", and no narrow warning.
Real cases: Etude in Am (Carulli) m25 before Fine, Andantino (Car) m18 after Fine; see test_real_data.py."""
from tabvid import numbers
from tabvid.measures import warn_narrow
from tabvid.report import Report


def _row(widths, number=None, row=1, first=1, strokes=None):
    out, x = [], 0
    for k, w in enumerate(widths):
        out.append({'measure': first + k, 'row': row, 'staff_x0': x, 'staff_x1': x + w, 'image': f'measures/m{first + k:03d}.png',
                    'number': number if k == 0 else None, 'ending_strokes': (strokes or {}).get(k, 1)})
        x += w
    return out


def _piece(short_at_end=True, double=True, short_width=160):
    """Rows of four 400 px measures numbered 1, 5, 9; row 2 gets a fifth, short measure at its end (or start)."""
    rows = _row([400] * 4, 1, row=1, first=1)
    middle = [400] * 4 + [short_width] if short_at_end else [short_width] + [400] * 4
    strokes = {4: 2} if short_at_end and double else {}
    rows += _row(middle, 5, row=2, first=5, strokes=strokes)
    if not short_at_end:
        rows[3]['ending_strokes'] = 2 if double else 1          # the section ends before the short pickup
        rows[4]['number'], rows[5]['number'] = None, 5
    rows += _row([400] * 4, 9, row=3, first=len(rows) + 1)
    return rows


def test_a_short_bar_before_a_double_barline_explains_one_too_many():
    found = []
    _, problems, _ = numbers.sequence(_piece(), found)
    assert not problems and found == [9]


def test_a_short_pickup_after_a_double_barline_explains_one_too_many():
    found = []
    _, problems, _ = numbers.sequence(_piece(short_at_end=False), found)
    assert not problems and found == [5]


def test_without_a_double_barline_it_stays_too_many():
    found = []
    _, problems, _ = numbers.sequence(_piece(double=False), found)
    assert len(problems) == 1 and 'too many' in problems[0] and found == []


def test_a_bar_that_is_not_short_stays_too_many():
    found = []
    _, problems, _ = numbers.sequence(_piece(short_width=300), found)
    assert len(problems) == 1 and found == []


def test_two_extra_with_one_short_bar_stays_too_many():
    records = _piece()
    records.insert(5, {**records[5], 'staff_x1': records[5]['staff_x0'] + 400})   # one more full measure
    for i, r in enumerate(records):
        r['measure'] = i + 1
    found = []
    _, problems, _ = numbers.sequence(records, found)
    assert len(problems) == 1 and found == []


def test_old_callers_keep_three_values_and_records_without_widths_are_never_short():
    records = [{'measure': i + 1, 'number': n} for i, n in enumerate([1, 2, None, None, 4, 5])]
    misreads, problems, proven = numbers.sequence(records)
    assert len(problems) == 1 and 'too many' in problems[0]


def test_check_notes_the_short_bar_and_the_narrow_warning_passes_it_over(tmp_path):
    records = _piece()
    report = Report(tmp_path)
    found = []
    _, problems, proven = numbers.sequence(records, found)
    numbers.note_short_bars(records, found, report)
    assert [m for _, m in report.warnings] == [
        'measure 9 (row 2) is a short bar the score leaves unnumbered (a pickup, or the end of a section); counted as a measure.']
    passed = warn_narrow([('m009.png', 400)], records, proven, report, short=set(found))
    assert len(report.warnings) == 1 and passed == []
    warn_narrow([('m009.png', 400)], records, proven, report)          # without it: warned as before
    assert 'row median' in report.warnings[-1][1]


def test_the_note_has_a_plain_sentence():
    from tabvid.web.plain import explain_one
    out = explain_one('numbers', 'measure 25 (row 6) is a short bar the score leaves unnumbered (a pickup, or the end '
                                 'of a section); counted as a measure.')
    assert out['level'] == 'note' and not out.get('unmatched')
    assert out['text'].startswith('Measure 25 is a short bar the score leaves unnumbered')
