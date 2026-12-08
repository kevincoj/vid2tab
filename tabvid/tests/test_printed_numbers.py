"""Printed names use synthetic records; only the last route tests need a socket."""
from copy import deepcopy
import json

import pytest

from tabvid import edits, numbers
from tabvid.tests.test_web import make_pdf, request, server
from tabvid.tests.test_web_edits import _request
from tabvid.web.server import App


COUNTED_NOTE = ("This video's bar numbers couldn't be read, so measures are counted "
                'from the start of the sheet.')


def _number(value):
    return {'kind': 'number', 'number': value}


def _records(sizes, reads=None):
    """Read system numbers, including boxes whose digits could not be read."""
    reads = reads or {}
    records = []
    for row, size in enumerate(sizes, 1):
        for position in range(1, size + 1):
            measure = len(records) + 1
            box = [10, 5, 24, 19] if position == 1 or measure in reads else None
            records.append({'measure': measure, 'row': row, 'in_row': position,
                            'number': reads.get(measure), 'number_box': box,
                            'system_number': position == 1,
                            'staff_x0': 0, 'staff_x1': 463,
                            'row_x0': (position - 1) * 463, 'row_x1': position * 463,
                            'ending_strokes': 1})
    return records


def _short(records, measure, *, ends=True):
    record = records[measure - 1]
    record['staff_x1'] = 100
    record['row_x1'] = record['row_x0'] + 100
    if ends:
        record['ending_strokes'] = 2
    else:
        records[measure - 2]['ending_strokes'] = 2


def _pickup_score():
    records = _records([4, 4, 4, 4, 4, 5, 4],
                       {5: 4, 9: 8, 13: 12, 17: 16, 21: 20, 26: 24})
    records[0]['staff_x1'] = 351   # The pickup is wider than the short-bar threshold.
    _short(records, 25)
    return records


def _write(folder, filename, value):
    (folder / filename).write_text(json.dumps(value, indent=2) + '\n')


def _sheet(folder, records, *, current=None, replayed=None, warnings=(), scroll=False):
    """Only JSON and a blank PDF; no images, video, pipeline or rebuild."""
    folder.mkdir(parents=True)
    all_records = records + (replayed or [])
    rows = []
    for record in sorted(all_records, key=lambda r: (r['row'], r['in_row'])):
        if any(row['row'] == record['row'] for row in rows):
            continue
        start = 156 + 10 * (record['row'] - 1)
        rows.append({'row': record['row'], 'seconds': [start, start + 9],
                     **({'slot': record['slot']} if 'slot' in record else {}),
                     **({'scroll': True} if scroll else {})})
    _write(folder, 'rows.json', rows)
    _write(folder, 'measures.json', records)
    if current is not None:
        _write(folder, 'measures-edited.json', current)
    if replayed is not None:
        _write(folder, 'measures-replayed.json', replayed)
        dropped = sorted({(r['row'], r['replay_of']) for r in replayed})
        _write(folder, 'replays.json', {'layout': 'as written', 'found': dropped, 'dropped': dropped})
    _write(folder, 'config.json', {'title': 'Synthetic score', 'pdf': 'score.pdf',
                                  'layout': 'as written' if replayed is not None else 'as played'})
    _write(folder, 'report.json', {'stages': {'measures': {'measures': len(records)},
                                            'sheet': {'pdf': 'score.pdf', 'pages': 1}},
                                  'warnings': list(warnings)})
    make_pdf(folder / 'score.pdf', pages=1)
    return folder


def _printed(folder):
    status, answer = _request(App(folder.parent), folder, suffix='printed')
    assert status == 200, answer
    return answer


def _names(view):
    return {m['n']: m['printed'] for m in view['measures']}


def _parts(name):
    """Compare joined names without prescribing the container's new keys."""
    if isinstance(name, dict):
        if name.get('kind') in ('number', 'pickup', 'short', 'counted'):
            return [{k: v for k, v in name.items() if k != 'repeat'}]
        return [part for value in name.values() for part in _parts(value)]
    if isinstance(name, list):
        return [part for value in name for part in _parts(value)]
    return []


def test_all_read_row_starts_agree():
    records = _records([4, 4, 4], {1: 1, 5: 5, 9: 9})
    assert numbers.printed_names(records) == {m: _number(m) for m in range(1, 13)}


def test_unread_line_start_is_filled_from_neighbours():
    records = _records([4, 4, 4], {1: 1, 9: 9})
    assert records[4]['number_box'] and records[4]['number'] is None
    assert numbers.printed_names(records) == {m: _number(m) for m in range(1, 13)}


def test_wide_opening_pickup_is_found_by_counting_back():
    records = _pickup_score()[:12]
    assert 1 not in numbers.short_bars(records)
    expected = {1: {'kind': 'pickup'}, **{m: _number(m - 1) for m in range(2, 13)}}
    assert numbers.printed_names(records) == expected


def test_counting_below_zero_leaves_everything_before_anchor_counted():
    records = _records([4, 4, 4], {5: 2, 9: 6})
    expected = {m: {'kind': 'counted'} for m in range(1, 5)}
    expected.update({m: _number(m - 3) for m in range(5, 13)})
    assert numbers.printed_names(records) == expected


def test_closing_short_bars_between_anchors_and_after_last_anchor():
    records = _records([5, 5], {1: 20, 6: 24})
    _short(records, 5)
    _short(records, 10)
    expected = {**{m: _number(19 + m) for m in range(1, 5)},
                5: {'kind': 'short', 'after': 23},
                **{m: _number(18 + m) for m in range(6, 10)},
                10: {'kind': 'short', 'after': 27}}
    assert numbers.printed_names(records) == expected


def test_closing_short_bar_before_first_anchor():
    records = _records([5, 4, 4], {6: 5, 10: 9})
    _short(records, 5)
    expected = {**{m: _number(m) for m in range(1, 5)},
                5: {'kind': 'short', 'after': 4},
                **{m: _number(m - 1) for m in range(6, 14)}}
    assert numbers.printed_names(records) == expected


def test_narrow_bar_without_rule_a_is_still_numbered():
    records = _records([4, 4, 4], {1: 1, 5: 5, 9: 9})
    records[2]['staff_x1'] = 100
    assert 3 not in numbers.short_bars(records)
    assert numbers.printed_names(records) == {m: _number(m) for m in range(1, 13)}


def test_short_bar_after_a_section_is_a_pickup_before_17():
    records = _records([5, 4, 4], {1: 13, 6: 17, 10: 21})
    _short(records, 5, ends=False)
    expected = {**{m: _number(m + 12) for m in range(1, 5)},
                5: {'kind': 'pickup', 'before': 17},
                **{m: _number(m + 11) for m in range(6, 14)}}
    assert numbers.printed_names(records) == expected


@pytest.mark.parametrize('next_number', [6, 8], ids=['one-extra', 'one-missing'])
def test_disagreement_numbers_only_the_anchor_rows(tmp_path, next_number):
    # The two middle measures have no anchor in their row. Each boundary anchor
    # is inside its own row, so both directions of the row rule are exercised.
    records = _records([3, 2, 3], {1: 1, 2: 2, 7: next_number})   # 3 reads: check()'s minimum (owner 2026-12-08)
    expected = {1: _number(1), 2: _number(2), 3: _number(3),
                4: {'kind': 'counted'}, 5: {'kind': 'counted'},
                6: _number(next_number - 1), 7: _number(next_number),
                8: _number(next_number + 1)}
    assert numbers.printed_names(records) == expected
    folder = _sheet(tmp_path / 'partly', records)
    view = edits.targets(folder)
    assert _names(view) == expected
    assert view['numbering'] == 'partly' and view['counted_spans'] == [[4, 5]]
    answer = _printed(folder)
    assert answer['numbering'] == 'partly' and answer['counted_spans'] == [[4, 5]]
    assert isinstance(answer['note'], str) and 'count' in answer['note'].lower()


def test_numbers_going_back_keep_each_rows_own_numbers(tmp_path):
    records = _records([4, 4, 4, 4], {1: 1, 5: 5, 9: 1, 13: 5})
    expected = {m: _number((m - 1) % 8 + 1) for m in range(1, 17)}
    assert numbers.printed_names(records) == expected
    view = edits.targets(_sheet(tmp_path / 'played', records))
    assert _names(view) == expected
    assert view['numbering'] == 'printed' and view['counted_spans'] == []


def test_single_misread_is_ignored():
    records = _records([4, 4, 4], {1: 1, 5: 99, 9: 9})
    assert numbers.sequence(records)[0] == [(5, 99)]
    assert numbers.printed_names(records) == {m: _number(m) for m in range(1, 13)}


def test_unreliable_readings_make_the_whole_sheet_counted(tmp_path):
    reads = [1, 1, 1, 3, 3, 3, 1, 1, 1, 3, 3, 3, 1, 1]
    records = _records([len(reads)], dict(enumerate(reads, 1)))
    misreads, problems, _ = numbers.sequence(records)
    pairs = len(reads) - len(misreads) - 1
    assert len(problems) >= numbers.UNRELIABLE
    assert pairs - len(problems) < numbers.AGREE * pairs
    expected = {m: {'kind': 'counted'} for m in range(1, len(reads) + 1)}
    assert numbers.printed_names(records) == expected
    folder = _sheet(tmp_path / 'unreliable', records)
    view = edits.targets(folder)
    assert _names(view) == expected
    assert view['numbering'] == 'counted' and view['counted_spans'] == [[1, len(reads)]]
    assert _printed(folder)['note'] == COUNTED_NOTE


@pytest.mark.parametrize('scroll', [False, True], ids=['no-numbers', 'scrolling'])
def test_no_read_numbers_count_from_the_start_and_explain_once(tmp_path, scroll):
    records = _records([4, 4])
    expected = {m: {'kind': 'counted'} for m in range(1, 9)}
    assert numbers.printed_names(records) == expected
    folder = _sheet(tmp_path / 'counted', records, scroll=scroll)
    view = edits.targets(folder)
    assert _names(view) == expected
    assert view['numbering'] == 'counted' and view['counted_spans'] == [[1, 8]]
    answer = _printed(folder)
    assert answer['numbering'] == 'counted' and answer['counted_spans'] == [[1, 8]]
    assert answer['note'] == COUNTED_NOTE


def test_stacked_staves_follow_record_order_and_cannot_join_across_slots(tmp_path):
    records = _records([2, 2, 2, 2], {1: 1, 3: 3, 5: 5, 7: 7})
    for record in records:
        record['slot'] = (record['row'] - 1) % 2
    folder = _sheet(tmp_path / 'stacked', records)
    rows = json.loads((folder / 'rows.json').read_text())
    for i in (0, 2):
        rows[i + 1]['seconds'] = rows[i]['seconds'][:]
    _write(folder, 'rows.json', rows)
    assert numbers.printed_names(records) == {m: _number(m) for m in range(1, 9)}
    view = edits.targets(folder)
    assert _names(view) == {m: _number(m) for m in range(1, 9)}
    assert view['measures'][0]['can']['join_next']
    assert not view['measures'][1]['can']['join_next']
    with pytest.raises(ValueError):
        edits.make_edit(folder, 'merge', measures=[2, 3])


def test_joined_record_has_both_source_names(tmp_path):
    records = _records([4, 4, 4], {1: 21, 5: 25, 9: 29})
    current = [dict(records[0], measure=1, **{'from': [1, 2]},
                    row_x1=records[1]['row_x1'])]
    current += [dict(r, measure=i, **{'from': [r['measure']]})
                for i, r in enumerate(records[2:], 2)]
    folder = _sheet(tmp_path / 'joined', records, current=current)
    view = edits.targets(folder)
    assert view['measures'][0]['from'] == [1, 2]
    assert isinstance(view['measures'][0]['printed'], dict)
    assert _parts(view['measures'][0]['printed']) == [_number(21), _number(22)]
    assert view['measures'][1]['printed'] == _number(23)
    label = edits.make_edit(folder, 'drop_measures', measures=[1])[0]['label']
    assert '21–22' in label


def test_join_of_number_and_short_bar_keeps_both_names(tmp_path):
    records = _pickup_score()
    current = [dict(r, **{'from': [r['measure']]}) for r in records[:23]]
    current.append(dict(records[23], **{'from': [24, 25]}, row_x1=records[24]['row_x1']))
    current += [dict(r, measure=i, **{'from': [r['measure']]})
                for i, r in enumerate(records[25:], 25)]
    folder = _sheet(tmp_path / 'joined-short', records, current=current)
    view = edits.targets(folder)
    assert _parts(view['measures'][23]['printed']) == [_number(23), {'kind': 'short', 'after': 23}]
    label = edits.make_edit(folder, 'drop_measures', measures=[24])[0]['label']
    assert '23 and the short bar after it' in label


def test_removing_22_does_not_renumber_printed_23(tmp_path):
    records = _records([4, 4, 4], {1: 21, 5: 25, 9: 29})
    kept = [r for r in records if r['measure'] != 2]
    current = [dict(r, measure=i, **{'from': [r['measure']]}) for i, r in enumerate(kept, 1)]
    view = edits.targets(_sheet(tmp_path / 'removed', records, current=current))
    assert view['measures'][1]['n'] == 2 and view['measures'][1]['from'] == [3]
    assert view['measures'][1]['printed'] == _number(23)
    assert view['numbering'] == 'printed' and view['counted_spans'] == []


def _replay_sheet(folder):
    # Playing order is rows 1, 2, 3 (replay of 1), 4. Restored source ids
    # 13..16 are deliberately greater than len(measures.json).
    records = _records([4, 4, 4], {1: 1, 5: 5, 9: 9})
    for record in records[8:]:
        record['row'] = 4
    replayed = [dict(r, measure=13 + i, row=3, replay_of=1, number=None)
                for i, r in enumerate(records[:4])]
    current = [dict(r, **{'from': [r['measure']]}) for r in records[:8]]
    current += [dict(r, measure=9 + i, **{'from': [r['measure']]}) for i, r in enumerate(replayed)]
    current += [dict(r, measure=13 + i, **{'from': [r['measure']]}) for i, r in enumerate(records[8:])]
    raw = [{'stage': 'measures', 'message':
            'as written: replayed pages printed once: rows 3-3 (176.0-185.0s, m9-m12) = rows 1-1 '
            '(the same image, measure numbers included); 4 measures dropped.'}]
    return _sheet(folder, records, current=current, replayed=replayed, warnings=raw)


def test_restored_replay_uses_original_names_and_marks_repeat(tmp_path):
    folder = _replay_sheet(tmp_path / 'restored')
    view = edits.targets(folder)
    for i, item in enumerate(view['measures'][8:12], 1):
        assert item['from'] == [i + 12]
        assert item['printed'] == {**_number(i), 'repeat': True}
    assert view['measures'][12]['printed'] == _number(9)
    assert view['numbering'] == 'printed' and view['counted_spans'] == []


@pytest.mark.parametrize('action,selection,expected', [
    ('merge', [1, 2], 'Joined measures 21 and 22 (2:36)'),
    ('drop_measures', [3], 'Removed measure 23 (2:36)'),
])
def test_edit_labels_use_printed_numbers_but_keep_server_anchors(tmp_path, action, selection, expected):
    records = _records([4, 4, 4], {1: 21, 5: 25, 9: 29})
    folder = _sheet(tmp_path / 'labels', records)
    edit = edits.make_edit(folder, action, measures=selection)[0]
    assert edit['label'] == expected
    assert edit['row'] == {'seconds': [156, 165]}
    assert edit['x'] == [[records[n - 1]['row_x0'], records[n - 1]['row_x1']] for n in selection]


@pytest.mark.parametrize('kind,expected', [
    ('opening', 'Removed the pickup bar (2:36)'),
    ('closing', 'Removed the short bar after 23 (3:26)'),
    ('section', 'Removed the pickup bar before 17 (2:36)'),
])
def test_edit_labels_name_pickups_and_short_bars(tmp_path, kind, expected):
    records = _pickup_score()
    selected = 1 if kind == 'opening' else 25
    if kind == 'section':
        records = _records([5, 4, 4], {1: 13, 6: 17, 10: 21})
        _short(records, 5, ends=False)
        selected = 5
    folder = _sheet(tmp_path / 'label', records)
    assert edits.make_edit(folder, 'drop_measures', measures=[selected])[0]['label'] == expected


@pytest.mark.parametrize('action,selection,expected', [
    ('merge', [1, 2], 'Joined measures 1 and 2 (2:36)'),
    ('drop_measures', [1], 'Removed measure 1 (2:36)'),
    ('drop_measures', [1, 2], 'Removed measures 1, 2 (2:36)'),
    ('drop_row', [1], 'Removed row 1 (2:36)'),
])
def test_counted_sheet_labels_stay_exactly_the_same(tmp_path, action, selection, expected):
    folder = _sheet(tmp_path / 'counted-label', _records([4, 4]))
    assert edits.make_edit(folder, action, measures=selection)[0]['label'] == expected


@pytest.mark.parametrize('stage,detail,text', [
    ('measures', 'Measure 25 is very narrow', 'The short bar after 23 is very narrow'),
    ('sheet', 'Check between measures 14 and 23.', 'Check between measures 13 and 21.'),
    ('sheet', 'Check measures 14 and 23.', 'Check measures 13 and 21.'),
    ('sheet', 'Measure 999 is very narrow', 'Measure 999 is very narrow'),
    ('sheet', 'Measure 1 is very narrow', 'The pickup bar is very narrow'),
])
def test_warning_sentences_use_printed_names(tmp_path, stage, detail, text):
    records = _pickup_score()
    if '14 and 23' in detail:
        # This sheet has a pickup and a closing short bar before measure 23.
        records = _records([4, 4, 4, 5, 4, 4, 4],
                           {5: 4, 9: 8, 13: 12, 18: 16, 22: 20, 26: 24})
        _short(records, 17)
    folder = _sheet(tmp_path / 'warning', records, warnings=[{'stage': stage, 'message': detail}])
    warnings = _printed(folder)['warnings']
    assert len(warnings) == 1
    assert warnings[0]['stage'] == stage and warnings[0]['detail'] == detail
    assert warnings[0]['text'] == text


@pytest.mark.parametrize('stage,reference,expected', [
    ('measures', 13, 9),   # Before replay removal: the first bar in row 4.
    ('sheet', 13, 9),      # Current edited sheet: the same bar after restoration.
    ('measures', 9, 1),    # Before replay removal: the replay's first bar.
    ('sheet', 9, 1),       # Current restored row's first bar.
])
def test_warning_references_follow_replay_and_edit_shifts(tmp_path, stage, reference, expected):
    folder = _replay_sheet(tmp_path / 'replay-warning')
    report = json.loads((folder / 'report.json').read_text())
    detail = f'Measure {reference} is very narrow'
    report['warnings'].append({'stage': stage, 'message': detail})
    _write(folder, 'report.json', report)
    warning = next(w for w in _printed(folder)['warnings'] if w['detail'] == detail)
    assert warning['text'] == f'Measure {expected} is very narrow'


def test_printed_route_returns_names_state_and_no_note_when_all_named(tmp_path):
    records = _pickup_score()
    before = deepcopy(records)
    folder = _sheet(tmp_path / 'printed', records)
    answer = _printed(folder)
    assert answer['numbering'] == 'printed' and answer['counted_spans'] == []
    assert answer['note'] is None and answer['warnings'] == []
    assert {int(n): name for n, name in answer['names'].items()} == numbers.printed_names(records)
    assert records == before
    assert json.loads((folder / 'measures.json').read_text()) == before


def test_printed_route_over_http(server):
    srv, app = server
    folder = _sheet(app.sheets / 'printed-http', _records([4, 4, 4], {1: 1, 5: 5, 9: 9}))
    status, answer, _ = request(srv, 'GET', f'/api/sheets/{folder.name}/printed')
    assert status == 200
    assert answer['numbering'] == 'printed' and answer['counted_spans'] == []
    assert answer['names'] == {str(m): _number(m) for m in range(1, 13)}
    assert answer['note'] is None and answer['warnings'] == []


@pytest.mark.parametrize('opened', [False, True], ids=['unfinished', 'opened-pdf'])
def test_printed_route_rejects_unfinished_sheets_and_opened_pdfs(server, opened):
    srv, app = server
    folder = _sheet(app.sheets / 'unavailable', _records([4, 4]))
    if opened:
        _write(folder, 'web.json', {'source': 'pdf', 'pages': 1})
    else:
        (folder / 'score.pdf').unlink()
    status, answer, _ = request(srv, 'GET', f'/api/sheets/{folder.name}/printed')
    assert status == 409 and answer['error']


@pytest.mark.parametrize('reads,system_numbers', [({1: 1}, True), ({1: 1, 5: 5}, False)])
def test_review_too_few_readings_leave_every_measure_counted(reads, system_numbers):
    records = _records([4, 4, 4], reads)
    for record in records:
        record['system_number'] = system_numbers
    assert numbers.printed_names(records) == {m: {'kind': 'counted'} for m in range(1, 13)}


def test_review_short_opening_anchor_still_advances_its_row():
    records = _records([4, 4], {1: 10, 5: 20})
    _short(records, 1)
    assert 1 in numbers.short_bars(records)
    names = numbers.printed_names(records)
    assert {m: names[m] for m in range(1, 5)} == {m: _number(m + 9) for m in range(1, 5)}


@pytest.mark.parametrize('reference,expected', [
    ('Measures 1–4', 'The pickup bar, measure 1, measure 2 and measure 3'),
    ('measures 1-4', 'the pickup bar, measure 1, measure 2 and measure 3'),
    ('Measures 25–27', 'The short bar after 23, measure 24 and measure 25'),
])
def test_review_warning_ranges_keep_every_member(reference, expected):
    from tabvid.web.plain import printed_warning
    warning = {'stage': 'sheet', 'text': f'{reference} repeat the line before them'}
    assert printed_warning(warning, numbers.printed_names(_pickup_score())) == (
        f'{expected} repeat the line before them')


def test_review_joined_counted_record_uses_its_current_number_once(tmp_path):
    from tabvid.web.plain import printed_text, printed_warning
    records = _records([4, 4])
    current = [dict(records[0], measure=1, **{'from': [1, 2]}, row_x1=records[1]['row_x1'])]
    current += [dict(r, measure=i, **{'from': [r['measure']]})
                for i, r in enumerate(records[2:], 2)]
    folder = _sheet(tmp_path / 'joined-counted', records, current=current)
    names = _names(edits.targets(folder))
    assert printed_warning({'stage': 'sheet', 'text': 'Measure 1 is very narrow'}, names,
                           edited=current, original=records) == 'Measure 1 is very narrow'
    assert printed_text(names[1], 1) == '1'


@pytest.mark.parametrize('change', ['joined', 'removed'])
def test_review_pipeline_warning_names_its_source_after_join_or_removal(tmp_path, change):
    records = _records([5, 4, 4], {1: 13, 6: 17, 10: 21})
    _short(records, 5, ends=False)
    current = [dict(r, **{'from': [r['measure']]}) for r in records[:4]]
    if change == 'joined':
        current.append(dict(records[4], **{'from': [5, 6]}, row_x1=records[5]['row_x1']))
        remaining = records[6:]
    else:
        remaining = records[5:]
    current += [dict(r, measure=i, **{'from': [r['measure']]})
                for i, r in enumerate(remaining, len(current) + 1)]
    detail = 'Measure 5 is a short bar'
    folder = _sheet(tmp_path / change, records, current=current,
                    warnings=[{'stage': 'numbers', 'message': detail}])
    assert _printed(folder)['warnings'][0]['text'] == 'The pickup bar before 17 is a short bar'


def test_review_removing_a_joined_range_says_measures(tmp_path):
    # Browser check (review.js case 4): a joined 21+22 removed is "Removed measures 21–22", not "measure 21–22".
    records = _records([4, 4, 4], {1: 21, 5: 25, 9: 29})
    current = [dict(records[0], measure=1, **{'from': [1, 2]}, row_x1=records[1]['row_x1'])]
    current += [dict(r, measure=i, **{'from': [r['measure']]}) for i, r in enumerate(records[2:], 2)]
    folder = _sheet(tmp_path / 'joined-range', records, current=current)
    assert edits.make_edit(folder, 'drop_measures', measures=[1])[0]['label'] == 'Removed measures 21–22 (2:36)'
