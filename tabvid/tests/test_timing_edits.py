"""Edited play along and PDF measure boxes, using synthetic runs only."""
from copy import deepcopy
import json
import os

import cv2
import pytest

from tabvid import edits, replays, timing
from tabvid.report import Report
from tabvid.tests.test_timing import (
    BARS, FPS, LINES, page_run, row_measures, scroll_run, staff_image,
)
from tabvid.web.server import App


def _read(run, name):
    return json.loads((run / name).read_text())


def _write(run, name, value):
    (run / name).write_text(json.dumps(value) + '\n')


def _add_images(run, records):
    """Add the cut images and metadata needed by real edits and stage 5."""
    (run / 'measures').mkdir(exist_ok=True)
    (run / 'rows').mkdir(exist_ok=True)
    for record in records:
        number = record['measure']
        width = record['width']
        image = staff_image(width)
        image[LINES[0]:LINES[-1] + 1, -1] = 0
        record.update(row_x1=record['row_x0'] + width,
                      image=f'measures/m{number:03d}.png',
                      in_row=1 + sum(r['row'] == record['row'] for r in records[:number - 1]),
                      staff_lines=[float(y) for y in LINES], spacing=10.0,
                      ending_x0=width - 1, ending_strokes=1, ending_final=False,
                      number=100 + number)
        assert cv2.imwrite(str(run / record['image']), image)
    for row in _read(run, 'rows.json'):
        mine = [r for r in records if r['row'] == row['row']]
        width = max((r['row_x1'] for r in mine), default=BARS[-1] + 20)
        image = staff_image(width)
        for record in mine:
            image[:, record['row_x0']:record['row_x1']] = cv2.imread(str(run / record['image']))
        assert cv2.imwrite(str(run / 'rows' / f"row-{row['row']:02d}.png"), image)
    _write(run, 'measures.json', records)
    config = _read(run, 'config.json')
    _write(run, 'config.json', {**config, 'title': 'Synthetic timing edits'})


def _sheet_counts(run, counts):
    report = _read(run, 'report.json') if (run / 'report.json').exists() else {'stages': {}}
    report['stages']['sheet'] = {'measures_per_line': ' '.join(str(n) for n in counts)}
    _write(run, 'report.json', report)


def _page(tmp_path, cursor=True):
    run = page_run(tmp_path, cursor=cursor)
    _add_images(run, _read(run, 'measures.json'))
    _sheet_counts(run, [4, 4])
    return run


def _replay(tmp_path, monkeypatch, cursor=True, layout='as written', two_replays=False):
    """Stage 4d really saves and drops replay cuts, including their source numbers."""
    run = page_run(tmp_path, cursor=cursor, replay=True)
    rows = _read(run, 'rows.json')
    records = _read(run, 'measures.json') + row_measures(3, 9)
    pairs = [(3, 1)]
    if two_replays:
        indices = list(range(48, 64))
        for source, target in zip(rows[1]['frames'], indices):
            (run / 'frames' / f'{target:06d}.png').write_bytes(
                (run / 'frames' / f'{source:06d}.png').read_bytes())
        rows.append({**deepcopy(rows[1]), 'row': 4, 'frames': indices,
                     'seconds': [indices[0] / FPS, indices[-1] / FPS],
                     'image': 'rows/row-04.png'})
        _write(run, 'rows.json', rows)
        _write(run, 'frames/frames.json', {'fps': FPS, 'count': 64})
        records += row_measures(4, 13)
        pairs.append((4, 2))
    _add_images(run, records)
    report = Report(run)
    with monkeypatch.context() as patch:
        patch.setattr(replays, 'find', lambda *args: {
            'drop': pairs, 'partial': [], 'unnumbered': [], 'by_ink': [], 'other_numbers': [],
        })
        facts = replays.apply(rows, records, run, report, layout,
                              lambda records: {'font': 'synthetic', 'sequence': 'consistent'})
    report.stage('measures', **facts)
    report.write()
    _write(run, 'measures.json', records)
    _sheet_counts(run, [4] * (len(records) // 4))
    config = _read(run, 'config.json')
    _write(run, 'config.json', {**config, 'layout': layout})
    return run


def _edit(run, action, row=1, sources=()):
    rows = _read(run, 'rows.json')
    anchor = next(r for r in rows if r['row'] == row)
    edit = {'id': f'{action}-{row}-{sources}', 'action': action,
            'row': {'seconds': anchor['seconds']}}
    if sources:
        records = _read(run, 'measures.json')
        if (run / 'measures-replayed.json').exists():
            records += _read(run, 'measures-replayed.json')
        edit['x'] = [[r['row_x0'], r['row_x1']] for source in sources
                     for r in records if r['measure'] == source]
        assert len(edit['x']) == len(sources)
    return edit


def _save(run, operations):
    _write(run, 'edits.json', {'version': 1, 'edits': operations})


def _apply(run, operations):
    _save(run, operations)
    report = Report(run)
    records = edits.apply_file(run, report)
    assert records is not None, report.warnings
    assert records == _read(run, 'measures-edited.json')
    return records, report


def _expected(source, groups):
    """These fixtures' adjacent bars touch; separate replay passes stay separate."""
    spans = {m['n']: m['spans'] for m in source['measures']}
    result = []
    for number, group in enumerate(groups, 1):
        if len(group) == 1:
            joined = deepcopy(spans[group[0]])
        else:
            assert len(group) == 2
            a, b = (spans[n] for n in group)
            assert len(a) == len(b)
            assert all(abs(left[1] - right[0]) <= .05 for left, right in zip(a, b))
            joined = [[left[0], right[1]] for left, right in zip(a, b)]
        result.append({'n': number, 'spans': joined})
    return result


# Frozen from timing.build before commit 3, including facts and line spans.
BASELINES = {'page-True': {'version': 2,
               'offset': 30.0,
               'layout': 'as played',
               'how': 'cursor',
               'measures': [{'n': 1, 'spans': [[0.0, 1.99]]},
                            {'n': 2, 'spans': [[1.99, 3.99]]},
                            {'n': 3, 'spans': [[3.99, 5.99]]},
                            {'n': 4, 'spans': [[5.99, 7.99]]},
                            {'n': 5, 'spans': [[7.99, 9.99]]},
                            {'n': 6, 'spans': [[9.99, 11.99]]},
                            {'n': 7, 'spans': [[11.99, 13.99]]},
                            {'n': 8, 'spans': [[13.99, 16.01]]}],
               'lines': [{'measures': [1, 4], 'spans': [[0.0, 7.99]]},
                         {'measures': [5, 8], 'spans': [[7.99, 16.01]]}],
               'facts': {'cursor': 'found in 100% of frames',
                         'cursor_hue': 108,
                         'screens': 2,
                         'samples': 32,
                         'passes': 1,
                         'replays': []}},
 'page-False': {'version': 2,
                'offset': 30.0,
                'layout': 'as played',
                'how': 'rows',
                'measures': [{'n': 1, 'spans': [[0.23, 2.23]]},
                             {'n': 2, 'spans': [[2.23, 4.23]]},
                             {'n': 3, 'spans': [[4.23, 6.23]]},
                             {'n': 4, 'spans': [[6.23, 8.23]]},
                             {'n': 5, 'spans': [[8.23, 10.23]]},
                             {'n': 6, 'spans': [[10.23, 12.23]]},
                             {'n': 7, 'spans': [[12.23, 14.23]]},
                             {'n': 8, 'spans': [[14.23, 16.23]]}],
                'lines': [{'measures': [1, 4], 'spans': [[0.23, 8.23]]},
                          {'measures': [5, 8], 'spans': [[8.23, 16.23]]}],
                'facts': {'cursor': 'none found', 'screens': 2, 'samples': 10, 'passes': 1, 'replays': []}},
 'replay-True': {'version': 2,
                 'offset': 30.0,
                 'layout': 'as written',
                 'how': 'cursor',
                 'measures': [{'n': 1, 'spans': [[0.0, 1.99], [15.98, 17.99]]},
                              {'n': 2, 'spans': [[1.99, 3.99], [17.99, 19.99]]},
                              {'n': 3, 'spans': [[3.99, 5.99], [19.99, 21.99]]},
                              {'n': 4, 'spans': [[5.99, 7.99], [21.99, 24.01]]},
                              {'n': 5, 'spans': [[7.99, 9.99]]},
                              {'n': 6, 'spans': [[9.99, 11.99]]},
                              {'n': 7, 'spans': [[11.99, 13.99]]},
                              {'n': 8, 'spans': [[13.99, 16.01]]}],
                 'lines': [{'measures': [1, 4], 'spans': [[0.0, 7.99], [15.98, 24.01]]},
                           {'measures': [5, 8], 'spans': [[7.99, 16.01]]}],
                 'facts': {'cursor': 'found in 100% of frames',
                           'cursor_hue': 108,
                           'screens': 3,
                           'samples': 48,
                           'passes': 2,
                           'replays': [[3, 1]]}},
 'replay-False': {'version': 2,
                  'offset': 30.0,
                  'layout': 'as written',
                  'how': 'rows',
                  'measures': [{'n': 1, 'spans': [[0.23, 2.23], [16.23, 18.23]]},
                               {'n': 2, 'spans': [[2.23, 4.23], [18.23, 20.23]]},
                               {'n': 3, 'spans': [[4.23, 6.23], [20.23, 22.23]]},
                               {'n': 4, 'spans': [[6.23, 8.23], [22.23, 24.23]]},
                               {'n': 5, 'spans': [[8.23, 10.23]]},
                               {'n': 6, 'spans': [[10.23, 12.23]]},
                               {'n': 7, 'spans': [[12.23, 14.23]]},
                               {'n': 8, 'spans': [[14.23, 16.23]]}],
                  'lines': [{'measures': [1, 4], 'spans': [[0.23, 8.23], [16.23, 24.23]]},
                            {'measures': [5, 8], 'spans': [[8.23, 16.23]]}],
                  'facts': {'cursor': 'none found',
                            'screens': 3,
                            'samples': 15,
                            'passes': 2,
                            'replays': [[3, 1]]}},
 'scroll-True': {'version': 2,
                 'offset': 30.0,
                 'layout': 'as played',
                 'how': 'cursor',
                 'measures': [{'n': 1, 'spans': [[1.98, 3.99]]},
                              {'n': 2, 'spans': [[3.99, 5.99]]},
                              {'n': 3, 'spans': [[5.99, 7.99]]},
                              {'n': 4, 'spans': [[7.99, 9.99]]},
                              {'n': 5, 'spans': [[9.99, 11.99]]},
                              {'n': 6, 'spans': [[11.99, 13.99]]},
                              {'n': 7, 'spans': [[13.99, 15.99]]},
                              {'n': 8, 'spans': [[15.99, 17.99]]},
                              {'n': 9, 'spans': [[17.99, 19.99]]},
                              {'n': 10, 'spans': [[19.99, 21.99]]},
                              {'n': 11, 'spans': [[21.99, 23.99]]},
                              {'n': 12, 'spans': [[23.99, 25.99]]},
                              {'n': 13, 'spans': [[25.99, 27.99]]},
                              {'n': 14, 'spans': [[27.99, 29.99]]},
                              {'n': 15, 'spans': [[29.99, 31.99]]},
                              {'n': 16, 'spans': [[31.99, 34.23]]}],
                 'lines': [{'measures': [1, 4], 'spans': [[1.98, 9.99]]},
                           {'measures': [5, 8], 'spans': [[9.99, 17.99]]},
                           {'measures': [9, 12], 'spans': [[17.99, 25.99]]},
                           {'measures': [13, 16], 'spans': [[25.99, 34.23]]}],
                 'facts': {'cursor': 'found in 90% of frames',
                           'cursor_hue': 108,
                           'screens': 6,
                           'samples': 65,
                           'passes': 1,
                           'replays': []}},
 'scroll-False': {'version': 2,
                  'offset': 30.0,
                  'layout': 'as played',
                  'how': 'views',
                  'measures': [{'n': 1, 'spans': [[2.23, 4.23]]},
                               {'n': 2, 'spans': [[4.23, 6.23]]},
                               {'n': 3, 'spans': [[6.23, 8.23]]},
                               {'n': 4, 'spans': [[8.23, 10.23]]},
                               {'n': 5, 'spans': [[10.23, 12.23]]},
                               {'n': 6, 'spans': [[12.23, 14.23]]},
                               {'n': 7, 'spans': [[14.23, 16.23]]},
                               {'n': 8, 'spans': [[16.23, 18.23]]},
                               {'n': 9, 'spans': [[18.23, 20.23]]},
                               {'n': 10, 'spans': [[20.23, 22.23]]},
                               {'n': 11, 'spans': [[22.23, 24.23]]},
                               {'n': 12, 'spans': [[24.23, 26.23]]},
                               {'n': 13, 'spans': [[26.23, 28.23]]},
                               {'n': 14, 'spans': [[28.23, 30.23]]},
                               {'n': 15, 'spans': [[30.23, 32.23]]},
                               {'n': 16, 'spans': [[32.23, 34.23]]}],
                  'lines': [{'measures': [1, 4], 'spans': [[2.23, 10.23]]},
                            {'measures': [5, 8], 'spans': [[10.23, 18.23]]},
                            {'measures': [9, 12], 'spans': [[18.23, 26.23]]},
                            {'measures': [13, 16], 'spans': [[26.23, 34.23]]}],
                  'facts': {'cursor': 'none found', 'screens': 6, 'samples': 10, 'passes': 1, 'replays': []}}}
LAYOUT_BASELINE = {'pages': [{'width': 612.0,
            'height': 792.0,
            'lines': [{'box': [28.8, 51.8, 583.2, 110.2],
                       'measures': [{'n': 1, 'x0': 0.0, 'x1': 0.2482, 'printed': 101},
                                    {'n': 2,
                                     'x0': 0.2482,
                                     'x1': 0.4982,
                                     'printed': 102},
                                    {'n': 3,
                                     'x0': 0.4982,
                                     'x1': 0.7482,
                                     'printed': 103},
                                    {'n': 4,
                                     'x0': 0.7482,
                                     'x1': 0.9982,
                                     'printed': 104}]},
                      {'box': [28.8, 116.2, 583.2, 174.6],
                       'measures': [{'n': 5, 'x0': 0.0, 'x1': 0.2482, 'printed': 105},
                                    {'n': 6,
                                     'x0': 0.2482,
                                     'x1': 0.4982,
                                     'printed': 106},
                                    {'n': 7,
                                     'x0': 0.4982,
                                     'x1': 0.7482,
                                     'printed': 107},
                                    {'n': 8,
                                     'x0': 0.7482,
                                     'x1': 0.9982,
                                     'printed': 108}]}],
            'gaps': [0.1429, 0.2255]}],
 'measures': True}


@pytest.mark.parametrize('kind', ['page', 'replay', 'scroll'])
@pytest.mark.parametrize('cursor', [True, False], ids=['cursor', 'no-cursor'])
@pytest.mark.parametrize('document', ['absent', 'empty', 'unreadable'])
def test_no_edits_keeps_the_whole_timing_output(tmp_path, monkeypatch, kind, cursor, document):
    if kind == 'page':
        run = _page(tmp_path, cursor)
    elif kind == 'replay':
        run = _replay(tmp_path, monkeypatch, cursor)
    else:
        run = scroll_run(tmp_path, cursor)
        _add_images(run, _read(run, 'measures.json'))
        _sheet_counts(run, [4, 4, 4, 4])
    if document == 'empty':
        _save(run, [])
    elif document == 'unreadable':
        (run / 'edits.json').write_bytes(b'\xff unreadable JSON')
    assert edits.apply_file(run, Report(run)) is None
    assert not (run / 'measures-edited.json').exists()
    assert timing.build(run) == BASELINES[f'{kind}-{cursor}']


@pytest.mark.parametrize('kind', ['page', 'scroll'])
@pytest.mark.parametrize('cursor', [True, False], ids=['cursor', 'no-cursor'])
def test_removed_measure_has_no_span_and_other_spans_do_not_move(tmp_path, kind, cursor):
    run = _page(tmp_path, cursor) if kind == 'page' else scroll_run(tmp_path, cursor)
    if kind == 'scroll':
        _add_images(run, _read(run, 'measures.json'))
    before = timing.build(run)
    records, report = _apply(run, [_edit(run, 'drop_measures', sources=(3,))])
    assert not report.warnings
    after = timing.build(run)
    assert len(after['measures']) == len(before['measures']) - 1
    assert after['measures'] == _expected(before, [r['from'] for r in records])
    removed_starts = {span[0] for span in before['measures'][2]['spans']}
    assert all(span[0] not in removed_starts for m in after['measures'] for span in m['spans'])
    assert after['how'] == before['how']
    assert after['facts']['edits'] == {'measures': len(records), 'restored_rows': []}


def test_removed_row_uses_the_second_rows_spans_and_edited_lines(tmp_path):
    run = _page(tmp_path)
    before = timing.build(run)
    records, report = _apply(run, [_edit(run, 'drop_row')])
    assert not report.warnings
    _sheet_counts(run, [4])
    after = timing.build(run)
    assert [r['from'] for r in records] == [[5], [6], [7], [8]]
    assert after['measures'] == _expected(before, [[5], [6], [7], [8]])
    assert after['lines'] == [{'measures': [1, 4], 'spans': before['lines'][1]['spans']}]


@pytest.mark.parametrize('kind', ['page', 'replay', 'scroll'])
def test_join_unites_adjacent_bars_but_keeps_replay_passes_separate(tmp_path, monkeypatch, kind):
    if kind == 'replay':
        run = _replay(tmp_path, monkeypatch)
    elif kind == 'page':
        run = _page(tmp_path)
    else:
        run = scroll_run(tmp_path, cursor=True)
        _add_images(run, _read(run, 'measures.json'))
    before = timing.build(run)
    records, report = _apply(run, [_edit(run, 'merge', sources=(2, 3))])
    assert not report.warnings
    after = timing.build(run)
    assert after['measures'] == _expected(before, [r['from'] for r in records])
    assert len(after['measures'][1]['spans']) == (2 if kind == 'replay' else 1)
    assert after['how'] == before['how']


def test_restored_row_uses_its_own_times_and_leaves_replays_file_untouched(tmp_path, monkeypatch):
    run = _replay(tmp_path, monkeypatch)
    before = timing.build(run)
    assert [len(m['spans']) for m in before['measures'][:4]] == [2] * 4
    saved_replays = (run / 'replays.json').read_bytes()
    records, report = _apply(run, [_edit(run, 'restore_row', row=3)])
    assert not report.warnings
    assert [r['from'] for r in records[-4:]] == [[9], [10], [11], [12]]
    _sheet_counts(run, [4, 4, 4])
    after = timing.build(run)
    assert [m['n'] for m in after['measures']] == list(range(1, 13))
    assert [len(m['spans']) for m in after['measures']] == [1] * 12
    assert all(m['spans'] == [old['spans'][0]] for m, old in zip(after['measures'][:4], before['measures'][:4]))
    row = _read(run, 'rows.json')[2]
    end = (row['frames'][-1] + 1) / FPS + timing.Run(run).delay
    # cursor starts are extrapolated to the bar line: as played gives 15.98-15.99 for a row shown from 16.0
    assert all(row['seconds'][0] - .05 <= start < stop <= end
               for m in after['measures'][8:] for start, stop in m['spans'])
    assert after['facts']['replays'] == []
    assert after['facts']['edits'] == {'measures': 12, 'restored_rows': [3]}
    assert (run / 'replays.json').read_bytes() == saved_replays


@pytest.mark.parametrize('cursor', [True, False], ids=['cursor-video', 'no-cursor-video'])
@pytest.mark.parametrize('use_cursor', [True, False], ids=['detect-cursor', 'disable-cursor'])
def test_restoring_all_rows_matches_as_played_in_every_span(tmp_path, monkeypatch, cursor, use_cursor):
    written = _replay(tmp_path / 'written', monkeypatch, cursor, two_replays=True)
    played = _replay(tmp_path / 'played', monkeypatch, cursor, 'as played', two_replays=True)
    records, report = _apply(written, [_edit(written, 'restore_row', row=row) for row in (3, 4)])
    assert not report.warnings and len(records) == 16
    _sheet_counts(written, [4, 4, 4, 4])
    actual = timing.build(written, use_cursor=use_cursor)
    expected = timing.build(played, use_cursor=use_cursor)
    assert actual['how'] == expected['how'] == ('cursor' if cursor and use_cursor else 'rows')
    assert actual['measures'] == expected['measures']
    assert actual['lines'] == expected['lines']
    assert actual['facts']['edits'] == {'measures': 16, 'restored_rows': [3, 4]}


def test_join_inside_a_restored_row_unites_its_own_spans(tmp_path, monkeypatch):
    run = _replay(tmp_path / 'written', monkeypatch)
    played = _replay(tmp_path / 'played', monkeypatch, layout='as played')
    before = timing.build(played)
    records, report = _apply(run, [_edit(run, 'restore_row', row=3),
                                   _edit(run, 'merge', row=3, sources=(10, 11))])
    assert not report.warnings
    assert records[9]['from'] == [10, 11]
    after = timing.build(run)
    assert after['measures'] == _expected(before, [r['from'] for r in records])
    assert after['facts']['edits'] == {'measures': 11, 'restored_rows': [3]}


@pytest.mark.parametrize('name', ['edits.json', 'measures-edited.json', 'measures-replayed.json'])
def test_each_edit_input_invalidates_the_cache_but_unchanged_inputs_use_it(tmp_path, monkeypatch, name):
    run = _replay(tmp_path, monkeypatch, cursor=False)
    _apply(run, [_edit(run, 'drop_measures', sources=(3,))])
    first = timing.load(run)
    assert timing.load(run) == first == _read(run, 'timing.json')
    saved = {**first, 'how': 'saved cache sentinel'}
    _write(run, 'timing.json', saved)
    assert timing.load(run) == saved
    path = run / name
    path.write_text(path.read_text() + '\n')
    os.utime(path, (1, 1))
    rebuilt = timing.load(run)
    assert rebuilt['how'] == 'rows'
    assert rebuilt['stamp'] != first['stamp']
    assert rebuilt['measures'] == first['measures']
    assert rebuilt == _read(run, 'timing.json') == timing.load(run)


@pytest.mark.parametrize('document', ['absent', 'empty', 'unreadable'])
def test_page_layout_without_edits_is_unchanged(tmp_path, document):
    run = _page(tmp_path)
    if document == 'empty':
        _save(run, [])
    elif document == 'unreadable':
        (run / 'edits.json').write_bytes(b'\xff unreadable JSON')
    assert edits.main([str(run)]) == 0
    assert not (run / 'measures-edited.json').exists()
    assert App(tmp_path).layout(run) == LAYOUT_BASELINE


def test_page_layout_locates_the_edited_drop_and_join_and_keeps_printed_number(tmp_path):
    run = _page(tmp_path)
    original = _read(run, 'measures.json')
    _save(run, [_edit(run, 'drop_measures', row=2, sources=(7,)),
                _edit(run, 'merge', sources=(2, 3))])
    assert edits.main([str(run)]) == 0
    records = _read(run, 'measures-edited.json')
    assert len(records) == 6 and records[1]['from'] == [2, 3]
    layout = App(tmp_path).layout(run)
    assert layout['measures'] is True
    lines = [line for page in layout['pages'] for line in page['lines']]
    boxes = [m for line in lines for m in line['measures']]
    assert [m['n'] for m in boxes] == list(range(1, 7))
    joined_line = next(line for line in lines if any(m['n'] == 2 for m in line['measures']))
    joined = next(m for m in joined_line['measures'] if m['n'] == 2)
    neighbours = [m for m in joined_line['measures'] if m['n'] in (1, 3)]
    assert neighbours
    assert all(joined['x1'] - joined['x0'] > m['x1'] - m['x0'] for m in neighbours)
    assert joined['printed'] == original[1]['number']
    result = timing.build(run)
    assert {m['n'] for m in result['measures']} == {m['n'] for m in boxes}
    counts = [len(line['measures']) for line in lines]
    assert [line['measures'] for line in result['lines']] == [
        [line['measures'][0]['n'], line['measures'][-1]['n']] for line in lines]
    assert sum(counts) == len(records)


@pytest.mark.parametrize('skipped', ['no-row', 'removed-target'])
def test_skipped_edit_timing_uses_only_the_records_that_built_the_pdf(tmp_path, skipped):
    run = _page(tmp_path)
    before = timing.build(run)
    applied = _edit(run, 'drop_measures', sources=(3,))
    rejected = (_edit(run, 'merge', sources=(2, 3)) if skipped == 'removed-target' else
                {'id': 'missing-row', 'action': 'drop_measures',
                 'row': {'seconds': [100, 110]}, 'x': [[20, 160]]})
    records, report = _apply(run, [applied])
    assert not report.warnings
    expected = timing.build(run)
    expected_records = deepcopy(records)
    records, report = _apply(run, [applied, rejected])
    assert records == expected_records
    assert report.stages['edits'] == {'applied': [applied['id']], 'skipped': [rejected['id']]}
    assert any('skipped' in message for _, message in report.warnings)
    actual = timing.build(run)
    assert actual == expected
    assert actual['measures'] == _expected(before, [r['from'] for r in records])
    assert [m['n'] for m in actual['measures']] == [r['measure'] for r in records]
