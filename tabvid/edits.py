"""Owner fixes anchored to video time and row x, applied only when building the sheet.

    python -m tabvid.edits RUN [--title TITLE]
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

from .intake import utf8_stdio
from .report import Report
from .staff import blank_staff


class _SkippedEdit(ValueError):
    """An edit's own invalid or missing target, rather than a processing failure."""


def _overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _span(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _SkippedEdit('missing or invalid anchor')
    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in value):
        raise _SkippedEdit('missing or invalid anchor')
    if value[1] < value[0]:
        raise _SkippedEdit('anchor ends before it starts')
    return value


def _match_row(rows, edit):
    """Find the row by the saved video time and staff slot."""
    anchor = edit.get('row')
    if not isinstance(anchor, dict):
        raise _SkippedEdit('missing or invalid row anchor')
    seconds = _span(anchor.get('seconds'))
    if seconds[0] == seconds[1]:
        best_rows = [r for r in rows if r['seconds'][0] <= seconds[0] <= r['seconds'][1]]
    else:
        overlaps = [(_overlap(seconds, r['seconds']), r) for r in rows]
        best = max((overlap for overlap, _ in overlaps), default=0)
        minimum = (seconds[1] - seconds[0]) / 2
        best_rows = [r for overlap, r in overlaps
                     if overlap >= minimum and overlap >= best * .99]
    if not best_rows:
        raise _SkippedEdit('no row at that video time')
    if 'slot' in anchor:
        best_rows = [r for r in best_rows if r.get('slot', 0) == anchor['slot']]
        if not best_rows:
            raise _SkippedEdit('no staff with the saved slot at that video time')
    if len(best_rows) != 1:
        raise _SkippedEdit('which staff is unclear')
    return best_rows[0]


def _match(records, rows, edit):
    """Resolve targets against the measures left by the preceding edits."""
    if not isinstance(edit, dict):
        raise _SkippedEdit('invalid edit')
    action = edit.get('action')
    if action not in ('drop_row', 'drop_measures', 'merge', 'restore_row'):
        raise _SkippedEdit('unknown action')
    row = _match_row(rows, edit)
    candidates = [i for i, r in enumerate(records) if r['row'] == row['row']]
    if not candidates:
        raise _SkippedEdit('no measures in that row')
    if action in ('drop_row', 'restore_row'):
        return candidates
    ranges = edit.get('x')
    if not isinstance(ranges, list) or not ranges:
        raise _SkippedEdit('no measure ranges')
    if action == 'merge' and len(ranges) != 2:
        raise _SkippedEdit('joining requires exactly two neighbouring measures in one row')
    matches = []
    for saved in ranges:
        saved = _span(saved)
        i = max(candidates, key=lambda i: _overlap(saved, [records[i]['row_x0'], records[i]['row_x1']]))
        current = [records[i]['row_x0'], records[i]['row_x1']]
        overlap = _overlap(saved, current)
        if overlap <= 0 or overlap < min(saved[1] - saved[0], current[1] - current[0]) / 2:
            raise _SkippedEdit(f'no measure at x {saved[0]:g}-{saved[1]:g} in that row')
        matches.append(i)
    positions = [candidates.index(i) for i in matches]
    if positions != list(range(positions[0], positions[0] + len(positions))):
        raise _SkippedEdit('targets are not distinct consecutive measures in one row')
    sources = [n for i in matches for n in records[i]['from']]
    if sources != list(range(sources[0], sources[-1] + 1)):
        raise _SkippedEdit('target measures were removed by an earlier edit')
    return matches


def _description(edit):
    actions = {'drop_row': 'remove row', 'drop_measures': 'remove measures', 'merge': 'join 2 measures',
               'restore_row': 'restore row'}
    action = edit.get('action')
    label = actions.get(action, 'unknown action') if isinstance(action, str) else 'unknown action'
    try:
        start, end = _span(edit.get('row', {}).get('seconds'))
        def time(value):
            minutes, seconds = divmod(int(value), 60)
            return f'{minutes}:{seconds:02d}'
        return f'{label} at {time(start)}-{time(end)}'
    except (ValueError, AttributeError):
        return label


def _barline_edges(image, lines, blank, x0, x1):
    """Faint stroke columns of one staff's barline: darker than blank staff over (nearly) the whole staff,
    so a note stem or digit beside it is left alone. Each staff is checked on its own."""
    columns = np.arange(max(0, x0), min(image.shape[1], x1))
    ys = np.arange(max(0, round(min(lines))), min(image.shape[0], round(max(lines)) + 1))
    # Horizontal lines hide the stroke; compare only the paper between them.
    ys = ys[np.min(np.abs(ys[:, None] - np.asarray(lines)[None, :]), axis=1) > 2]
    if not len(ys) or not len(columns):
        return columns[:0]
    paper = blank[ys].astype(float).mean(axis=1)[:, None]
    ink = image[ys[:, None], columns].astype(float).mean(axis=2)
    return columns[((paper - ink) >= 6).mean(axis=0) >= .9]


def _merge(run_dir, a, b, images):
    """Keep A's music, replace its ending with staff, and append B from its staff start."""
    if a['row'] != b['row']:
        raise _SkippedEdit('cannot join measures across rows')
    def read(record):
        sources = tuple(record['from'])
        if sources in images:
            return images[sources]
        return cv2.imread(str(run_dir / record['image']))

    left, right = read(a), read(b)
    if left is None or right is None:
        raise OSError('a measure image could not be read')
    if left.shape[0] != right.shape[0]:
        raise _SkippedEdit('measure images have different heights')
    ending, join, start = a['ending_x0'], a['staff_x1'], b['staff_x0']
    if not (0 <= ending <= join <= left.shape[1] and 0 <= start < right.shape[1]):
        raise _SkippedEdit('measure image has invalid staff bounds')
    image = np.concatenate([left[:, :join], right[:, start:]], axis=1)
    shift = join - start
    blank = blank_staff(left)
    right_blank = blank_staff(right)
    staves = sorted((lines for lines in (a['staff_lines'], a.get('notation_lines')) if lines), key=min)
    cores, left_edges, right_edges = [], [], []
    outside = np.ones(left.shape[0], dtype=bool)
    for lines in staves:
        top, bottom = max(0, round(min(lines)) - 1), min(left.shape[0], round(max(lines)) + 2)
        cores.append((top, bottom))
        lefts = _barline_edges(left, lines, blank, ending - 2, ending)
        rights = _barline_edges(right, lines, right_blank, start, start + 2)
        left_edges.append(lefts), right_edges.append(rights)
        outside[top:bottom] = False
        image[top:bottom, ending:join] = blank[top:bottom, None, :]
        image[top:bottom, lefts] = blank[top:bottom, None, :]
        image[top:bottom, rights + shift] = right_blank[top:bottom, None, :]
    left_edges = np.unique(np.concatenate(left_edges)) if left_edges else np.arange(0)
    right_edges = np.unique(np.concatenate(right_edges)) if right_edges else np.arange(0)
    # B may carry a chord name or other mark to the left of its staff start.
    # Blend outside both staff cores, retaining ink from both images.
    x0 = max(0, shift)
    prefix = right[:, x0 - shift:start]
    image[outside, x0:join] = np.minimum(image[outside, x0:join], prefix[outside])
    # A's annotations can also extend beyond its staff end into B's image.
    tail_end = min(left.shape[1], image.shape[1])
    image[outside, join:tail_end] = np.minimum(image[outside, join:tail_end],
                                             left[outside, join:tail_end])
    # A system barline crosses the gap too. Only erase columns with continuous
    # ink across that gap, so nearby annotations survive.
    for (_, gap_top), (gap_bottom, _) in zip(cores, cores[1:]):
        if gap_top >= gap_bottom:
            continue
        for source, paper_column, columns, offset in (
                (left, blank, np.concatenate([left_edges, np.arange(ending, join)]), 0),
                (right, right_blank, right_edges, shift)):
            if not len(columns):
                continue
            gap = source[gap_top:gap_bottom, columns].astype(float).mean(axis=2)
            paper = paper_column[gap_top:gap_bottom].astype(float).mean(axis=1)[:, None]
            strokes = ((paper - gap) >= 6).mean(axis=0) >= .9
            image[gap_top:gap_bottom, columns[strokes] + offset] = paper_column[gap_top:gap_bottom, None, :]
    record = deepcopy(a)
    record.update({'from': a['from'] + b['from'], 'width': image.shape[1],
                   'row_x1': b['row_x1'], 'staff_x1': b['staff_x1'] + shift,
                   'ending_x0': b['ending_x0'] + shift,
                   'ending_strokes': b['ending_strokes'], 'ending_final': b['ending_final'],
                   'keep_with_next': b.get('keep_with_next', False),
                   'spanning_blocks': deepcopy(a.get('spanning_blocks', [])) +
                       [[x0 + shift, x1 + shift] for x0, x1 in b.get('spanning_blocks', [])],
                   'notes': deepcopy(a.get('notes', [])) + deepcopy(b.get('notes', []))})
    return record, image


def apply(run_dir, records, rows, edits, report, makers=None):
    """Return new, renumbered records; the pipeline's records and images stay untouched.
    `makers` (undo): a dict filled with, per applied edit id, the ids of the edits that made the records it matched
    (a join's record, a restored row's records, and theirs in turn); nothing is written then."""
    result = [dict(deepcopy(r), **{'from': [r['measure']]}) for r in records]
    made = [set() for _ in result]       # per record: the edits that made it
    applied, skipped, not_needed, images = [], [], [], {}
    replayed = None
    dropped_rows = set()
    if any(isinstance(edit, dict) and edit.get('action') == 'restore_row' for edit in edits):
        from .timing import replays_of    # replays.json, else (older sheets) the report's replays fact
        path = run_dir / 'measures-replayed.json'
        if path.exists():
            replayed = json.loads(path.read_text(encoding='utf-8'))
        dropped_rows = {row for row, _ in replays_of(run_dir)}
    for edit in edits:
        edit_id = edit.get('id', 'unknown') if isinstance(edit, dict) else 'unknown'
        try:
            if isinstance(edit, dict) and edit.get('action') == 'restore_row':
                row = _match_row(rows, edit)['row']
                if row not in dropped_rows or any(r['row'] == row for r in result):
                    not_needed.append(edit_id)
                    continue
                if replayed is None:
                    skipped.append(edit_id)
                    report.warn('edits', f'edit {edit_id} ({_description(edit)}): this sheet was made '
                                'before rows could be restored; make it again to restore this row; skipped.')
                    continue
                selected = _match(replayed, rows, edit)
                restored = [dict(deepcopy(replayed[i]), **{'from': [replayed[i]['measure']]})
                            for i in selected]
                position = max((i + 1 for i, r in enumerate(result) if r['row'] < row), default=0)
                result[position:position] = restored
                made[position:position] = [{edit_id} for _ in restored]
                applied.append(edit_id)
                if makers is not None:
                    makers[edit_id] = set()
                continue
            selected = _match(result, rows, edit)
            parents = set().union(*(made[i] for i in selected))
            if edit['action'] == 'merge':
                if len(selected) != 2 or selected[1] != selected[0] + 1:
                    raise _SkippedEdit('target measures were changed by an earlier edit')
                a, b = (result[i] for i in selected)
                merged, image = _merge(run_dir, a, b, images)
                result[selected[0]:selected[1] + 1] = [merged]
                made[selected[0]:selected[1] + 1] = [parents | {edit_id}]
                images[tuple(merged['from'])] = image
            else:
                chosen = set(selected)
                result = [r for i, r in enumerate(result) if i not in chosen]
                made = [m for i, m in enumerate(made) if i not in chosen]
            applied.append(edit_id)
            if makers is not None:
                makers[edit_id] = parents
        except _SkippedEdit as error:
            skipped.append(edit_id)
            description = _description(edit) if isinstance(edit, dict) else 'invalid edit'
            report.warn('edits', f'edit {edit_id} ({description}): no longer matches the sheet '
                        f'({error}); skipped.')

    if makers is not None:
        return result
    in_row = {}
    for number, record in enumerate(result, 1):
        record['measure'] = number
        row = record['row']
        in_row[row] = in_row.get(row, 0) + 1
        record['in_row'] = in_row[row]
        sources = tuple(record['from'])
        if sources in images:
            folder = run_dir / 'measures-edited'
            folder.mkdir(exist_ok=True)
            record['image'] = f'measures-edited/m{number:03d}.png'
            if not cv2.imwrite(str(run_dir / record['image']), images[sources]):
                raise OSError(f"Could not write {record['image']}")
    report.stage('edits', applied=applied, skipped=skipped or 'none',
                 **({'not_needed': not_needed} if not_needed else {}))
    return result


def keep_broken(run_dir, data):
    """Keep a damaged edits.json's bytes: edits.broken.json, else the first free edits.broken-2.json, -3, ...
    An earlier backup is never overwritten; bytes already kept in one are not copied again. Returns its name."""
    run_dir = Path(run_dir)
    number = 1
    while True:
        name = 'edits.broken.json' if number == 1 else f'edits.broken-{number}.json'
        try:
            with (run_dir / name).open('xb') as out:
                out.write(data)
            return name
        except FileExistsError:
            if (run_dir / name).read_bytes() == data:
                return name
            number += 1


def _clear_output(run_dir):
    """Only derived files are disposable; always keep the owner's edits."""
    (run_dir / 'measures-edited.json').unlink(missing_ok=True)
    folder = run_dir / 'measures-edited'
    if folder.exists():
        shutil.rmtree(folder)


def apply_file(run_dir, report):
    """Read saved fixes; any file or processing failure leaves the original sheet usable."""
    path = run_dir / 'edits.json'
    reading_edits = False
    try:
        _clear_output(run_dir)
        reading_edits = True
        try:
            document = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None
        if not isinstance(document, dict) or not isinstance(document.get('edits'), list):
            raise ValueError('edits.json must contain an edits list')
        edits = document['edits']
        reading_edits = False
        if not edits:
            return None
        records = json.loads((run_dir / 'measures.json').read_text(encoding='utf-8'))
        rows = json.loads((run_dir / 'rows.json').read_text(encoding='utf-8'))
        # Publish facts and warnings only after all derived files were written.
        edited_report = Report(run_dir)
        result = apply(run_dir, records, rows, edits, edited_report)
        (run_dir / 'measures-edited.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
        report.stages.update(edited_report.stages)
        report.warnings.extend(edited_report.warnings)
        return result
    except Exception as error:
        recovery = ''
        if reading_edits:
            try:
                # Copy bytes, even when reading text or decoding JSON failed.
                keep_broken(run_dir, path.read_bytes())
            except OSError as backup_error:
                recovery = f'; the recovery copy could not be saved ({backup_error})'
        try:
            _clear_output(run_dir)
        except OSError as cleanup_error:
            recovery += f'; old edited files could not be removed ({cleanup_error})'
        report.warn('edits', f'edits.json could not be read or applied ({error}{recovery}); '
                    'the sheet is built without your edits.')
        return None


def _read_saved(run_dir):
    """Read the document and its byte revision together, including damaged files."""
    import hashlib
    try:
        data = (Path(run_dir) / 'edits.json').read_bytes()
    except FileNotFoundError:
        return {'edits': []}, '', False
    revision = hashlib.sha1(data).hexdigest()
    try:
        document = json.loads(data)
        if not isinstance(document, dict) or not isinstance(document.get('edits'), list):
            raise ValueError('Missing edits list')
        return document, revision, False
    except (ValueError, UnicodeError):
        return {'edits': []}, revision, True


def _read_records(run_dir):
    path = Path(run_dir) / 'measures-edited.json'
    if not path.exists():
        path = Path(run_dir) / 'measures.json'
    return json.loads(path.read_text(encoding='utf-8'))


def targets(run_dir):
    """Describe the measures on the current sheet and the saved changes to it."""
    from .timing import replays_of
    from .numbers import printed_names
    from .web.plain import explain_one
    run_dir = Path(run_dir)
    document, revision, broken = _read_saved(run_dir)
    records = _read_records(run_dir)
    rows = json.loads((run_dir / 'rows.json').read_text(encoding='utf-8'))
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    report_path = run_dir / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    facts = report.get('stages', {}).get('edits', {})
    scrolling = any(r.get('scroll') for r in rows)
    original = json.loads((run_dir / 'measures.json').read_text(encoding='utf-8'))
    replay_path = run_dir / 'measures-replayed.json'
    replayed = json.loads(replay_path.read_text(encoding='utf-8')) if replay_path.exists() else []
    original_names = printed_names(original)
    by_position = {(r['row'], r['in_row']): r['measure'] for r in original}
    repeat_names = {}
    played = list(original)
    for r in replayed:
        source = by_position.get((r.get('replay_of'), r['in_row']))
        name = original_names.get(source, {'kind': 'counted'})
        repeat_names[r['measure']] = {**name, 'repeat': True}
        # Replays carry the original's print, even when its own digits were unread.
        played.append({**r, 'number': name.get('number'),
                       'system_number': True} if name['kind'] == 'number' else r)
    source_names = printed_names(sorted(played, key=lambda r: (r['row'], r['in_row'])))
    source_names.update(repeat_names)
    measures = []
    for i, record in enumerate(records):
        sources = record.get('from', [record['measure']])
        following = records[i + 1] if i + 1 < len(records) else None
        combined = sources + following.get('from', [following['measure']]) if following else []
        join = bool(following and record['row'] == following['row']
                    and record.get('slot', 0) == following.get('slot', 0)
                    and combined == list(range(combined[0], combined[-1] + 1)))
        parts = [source_names.get(n, {'kind': 'counted'}) for n in sources]
        printed = parts[0] if len(parts) == 1 else {'kind': 'joined', 'parts': parts}
        measures.append({'n': record['measure'], 'row': record['row'], 'from': sources, 'printed': printed,
                         'can': {'drop_row': not scrolling, 'drop_measures': True, 'join_next': join}})
    def counted(name):
        return name['kind'] == 'counted' or any(counted(p) for p in name.get('parts', []))

    def known(name):
        return any(known(p) for p in name['parts']) if name['kind'] == 'joined' else name['kind'] != 'counted'

    counted_spans = []
    for item in measures:
        if counted(item['printed']):
            if counted_spans and counted_spans[-1][1] == item['n'] - 1:
                counted_spans[-1][1] = item['n']
            else:
                counted_spans.append([item['n'], item['n']])
    numbering = ('counted' if not any(known(m['printed']) for m in measures) else
                 'partly' if counted_spans else 'printed')
    saved = []
    restores = {}
    for edit in document['edits']:
        if not isinstance(edit, dict):
            saved.append({'id': 'unknown', 'action': None, 'text': 'Invalid edit', 'state': 'pending'})
            continue
        edit_id = edit.get('id', 'unknown')
        state = next((state for state in ('applied', 'skipped', 'not_needed')
                      if isinstance(facts.get(state), list) and edit_id in facts[state]), 'pending')
        item = {'id': edit_id, 'action': edit.get('action'),
                'text': edit.get('label') or _description(edit), 'state': state}
        if state == 'skipped':
            warning = next((w for w in report.get('warnings', []) if w.get('stage') == 'edits'
                            and w.get('message', '').startswith(f'edit {edit_id} (')), None)
            if warning:
                item['warning'] = explain_one('edits', warning['message'])['text']
        saved.append(item)
        if edit.get('action') == 'restore_row':
            try:
                restores[_match_row(rows, edit)['row']] = edit_id
            except _SkippedEdit:
                pass
    by_row = {r['row']: r for r in rows}
    replays = []
    if config.get('layout') != 'as played':
        for row, original in replays_of(run_dir):
            count = sum(r['row'] == row for r in replayed)
            if count and row in by_row:
                replays.append({'row': row, 'of': original, 'seconds': by_row[row]['seconds'],
                                'measures': count, 'restored': restores.get(row)})
    return {'revision': revision, 'broken': broken, 'scrolling': scrolling,
            'numbering': numbering, 'counted_spans': counted_spans,
            'layout': config.get('layout', 'as played'), 'edits': saved,
            'measures': measures, 'replays': replays}


def make_edit(run_dir, action, measures=None, rows=None):
    """Build exact anchors from the page's numbers, refusing unavailable actions."""
    run_dir = Path(run_dir)
    from .web.plain import printed_text
    view = targets(run_dir)
    if view['broken']:
        raise ValueError('Your edits could not be read; start over to make changes.')
    row_records = json.loads((run_dir / 'rows.json').read_text(encoding='utf-8'))
    by_row = {r['row']: r for r in row_records}

    def selection(values, noun):
        if not isinstance(values, list) or not values or any(type(n) is not int for n in values) \
                or len(set(values)) != len(values):
            raise ValueError(f'Choose the {noun} to change.')
        return values

    def anchored(row_number, label):
        row = by_row[row_number]
        anchor = {'seconds': list(row['seconds'])}
        if 'slot' in row:
            anchor['slot'] = row['slot']
        # the time in the video, as YouTube shows it (rows.json counts from the start of the sheet's range)
        start = (json.loads((run_dir / 'config.json').read_text(encoding='utf-8')).get('range') or {}).get('start') or 0
        minutes, seconds = divmod(int(row['seconds'][0] + start), 60)
        return {'action': action, 'row': anchor, 'label': f'{label} ({minutes}:{seconds:02d})'}

    if action == 'restore_row':
        chosen = selection(rows, 'rows')
        available = {r['row']: r for r in view['replays']}
        if any(n not in available or available[n]['restored'] is not None for n in chosen):
            raise ValueError('Choose a replay row that has not already been restored.')
        return [anchored(n, f'Restored row {n}') for n in chosen]
    if action not in ('drop_row', 'drop_measures', 'merge'):
        raise ValueError('Choose a supported change to the sheet.')
    numbers = selection(measures, 'measures')
    records = _read_records(run_dir)
    positions = {r['measure']: i for i, r in enumerate(records)}
    if any(n not in positions for n in numbers):
        raise ValueError('One of those measures is no longer on the sheet.')
    selected = [records[positions[n]] for n in numbers]
    if len({r['row'] for r in selected}) != 1 or len({r.get('slot', 0) for r in selected}) != 1:
        raise ValueError('Choose measures in one row.')
    indices = [positions[n] for n in numbers]
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise ValueError('Choose consecutive measures in their sheet order.')
    if action == 'drop_row':
        if view['scrolling']:
            raise ValueError('A scrolling sheet allows removing measures, not the whole strip.')
        if len(numbers) != 1:
            raise ValueError('Choose one measure of the row to remove.')
        label = f'Removed row {selected[0]["row"]}'
    elif action == 'merge':
        if len(numbers) != 2 or not view['measures'][indices[0]]['can']['join_next']:
            raise ValueError('Choose exactly two neighbouring measures that can be joined.')
        label = f'Joined measures {numbers[0]} and {numbers[1]}'
    else:
        sources = [n for r in selected for n in r.get('from', [r['measure']])]
        if sources != list(range(sources[0], sources[-1] + 1)):
            raise ValueError('Those measures have music removed between them; remove them separately.')
        label = (f'Removed measure {numbers[0]}' if len(numbers) == 1 else
                 'Removed measures ' + ', '.join(str(n) for n in numbers))
    if action in ('merge', 'drop_measures'):
        def known(name):
            return any(known(p) for p in name['parts']) if name['kind'] == 'joined' else name['kind'] != 'counted'

        names = [view['measures'][i]['printed'] for i in indices]
        labels = [printed_text(name, n) for name, n in zip(names, numbers)]
        if any(known(name) for name in names):
            verb = 'Joined' if action == 'merge' else 'Removed'
            if all(name['kind'] == 'number' for name in names):
                noun = 'measure' if len(names) == 1 else 'measures'
                label = f'{verb} {noun} ' + ' and '.join(labels)
            elif len(names) == 1:
                noun = ('measures ' if '–' in labels[0] else 'measure ') if names[0]['kind'] == 'joined' else ''
                label = f'{verb} {noun}' + labels[0]
            else:
                label = f'{verb} ' + ' and '.join(
                    f'measure {text}' if name['kind'] in ('number', 'counted', 'joined') else text
                    for name, text in zip(names, labels))
    edit = anchored(selected[0]['row'], label)
    if action != 'drop_row':
        edit['x'] = [[r['row_x0'], r['row_x1']] for r in selected]
    return [edit]


def _check_revision(run_dir, revision, allow_broken=False):
    document, current, broken = _read_saved(run_dir)
    if revision != current:
        raise ValueError('This sheet changed in another window; reload it.')
    if broken and not allow_broken:
        raise ValueError('Your edits could not be read; start over to make changes.')
    return document, broken


def _highest_id(document):
    import re
    numbers = [int(found[1]) for e in document['edits'] if isinstance(e, dict)
               and (found := re.fullmatch(r'e(\d+)', str(e.get('id', ''))))]
    return max([document.get('last_id', 0), *numbers])


def _write_saved(run_dir, document):
    """Replace the whole document, so readers always see a complete version."""
    from datetime import datetime, timezone
    import os
    import subprocess
    import tempfile
    from . import intake
    document['made'] = datetime.now(timezone.utc).isoformat()
    try:
        document['code'] = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL, encoding='utf-8', errors='replace').strip()
    except (OSError, subprocess.CalledProcessError):
        document['code'] = 'unknown'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=run_dir, prefix='.edits-', suffix='.json',
                                         delete=False, encoding='utf-8', newline='\n') as out:
            temporary = Path(out.name)
            out.write(json.dumps(document, indent=2) + '\n')
            out.flush()
            os.fsync(out.fileno())
        intake.replace_file(temporary, Path(run_dir) / 'edits.json')
    finally:
        if temporary is not None:
            intake.remove_file(temporary)


def add(run_dir, new_edits, revision):
    """Append changes with permanent ids; preserve the rest of the saved document."""
    document, _ = _check_revision(run_dir, revision)
    number = _highest_id(document)
    for edit in new_edits:
        number += 1
        document['edits'].append({**deepcopy(edit), 'id': f'e{number}'})
    document['last_id'] = number
    _write_saved(run_dir, document)


def _dependencies(run_dir, edits):
    """Per applied edit, the edits that made the records it matched: the rebuild's own matching (`apply`),
    run without writing anything."""
    run_dir = Path(run_dir)
    records = json.loads((run_dir / 'measures.json').read_text(encoding='utf-8'))
    rows = json.loads((run_dir / 'rows.json').read_text(encoding='utf-8'))
    makers = {}
    apply(run_dir, records, rows, edits, Report(run_dir), makers)
    return makers


def undo(run_dir, edit_id, revision):
    """Remove a change and any later change that used music it created."""
    document, _ = _check_revision(run_dir, revision)
    saved = document['edits']
    if not any(isinstance(e, dict) and e.get('id') == edit_id for e in saved):
        raise KeyError('That edit is no longer on the sheet.')
    dependencies = _dependencies(run_dir, saved)
    removed = {edit_id}
    for edit in saved:
        if isinstance(edit, dict) and dependencies.get(edit.get('id'), set()) & removed:
            removed.add(edit['id'])
    undone = [e for e in saved if isinstance(e, dict) and e.get('id') in removed]
    document['last_id'] = _highest_id(document)
    document['edits'] = [e for e in saved if not isinstance(e, dict) or e.get('id') not in removed]
    _write_saved(run_dir, document)
    return {'undone': [e['id'] for e in undone],
            'also': [e.get('label') or _description(e) for e in undone if e['id'] != edit_id]}


def main(argv=None):
    utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='existing run folder')
    parser.add_argument('--title', help='title printed on the PDF (saved for later builds)')
    args = parser.parse_args(argv)
    if not (args.run / 'measures.json').is_file():
        print(f'Cannot rebuild: {args.run / "measures.json"} is missing.', file=sys.stderr)
        return 1
    report = Report(args.run)
    path = args.run / 'report.json'
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        report.stages = {name: facts for name, facts in saved.get('stages', {}).items()
                         if name not in ('edits', 'sheet')}
        report.warnings = [(w['stage'], w['message']) for w in saved.get('warnings', [])
                           if w['stage'] not in ('edits', 'sheet')]
    from .__main__ import _sheet
    try:
        records = apply_file(args.run, report)
        pdf = _sheet(args.run, report, args.title, records=records)
        print(f'PDF: {pdf}')
    finally:
        report.write()
    return 0


if __name__ == '__main__':
    sys.exit(main())
