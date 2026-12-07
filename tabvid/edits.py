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


def apply(run_dir, records, rows, edits, report):
    """Return new, renumbered records; the pipeline's records and images stay untouched."""
    result = [dict(deepcopy(r), **{'from': [r['measure']]}) for r in records]
    applied, skipped, not_needed, images = [], [], [], {}
    replayed = None
    dropped_rows = set()
    if any(isinstance(edit, dict) and edit.get('action') == 'restore_row' for edit in edits):
        from .timing import replays_of    # replays.json, else (older sheets) the report's replays fact
        path = run_dir / 'measures-replayed.json'
        if path.exists():
            replayed = json.loads(path.read_text())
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
                applied.append(edit_id)
                continue
            selected = _match(result, rows, edit)
            if edit['action'] == 'merge':
                if len(selected) != 2 or selected[1] != selected[0] + 1:
                    raise _SkippedEdit('target measures were changed by an earlier edit')
                a, b = (result[i] for i in selected)
                merged, image = _merge(run_dir, a, b, images)
                result[selected[0]:selected[1] + 1] = [merged]
                images[tuple(merged['from'])] = image
            else:
                chosen = set(selected)
                result = [r for i, r in enumerate(result) if i not in chosen]
            applied.append(edit_id)
        except _SkippedEdit as error:
            skipped.append(edit_id)
            description = _description(edit) if isinstance(edit, dict) else 'invalid edit'
            report.warn('edits', f'edit {edit_id} ({description}): no longer matches the sheet '
                        f'({error}); skipped.')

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
            document = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        if not isinstance(document, dict) or not isinstance(document.get('edits'), list):
            raise ValueError('edits.json must contain an edits list')
        edits = document['edits']
        reading_edits = False
        if not edits:
            return None
        records = json.loads((run_dir / 'measures.json').read_text())
        rows = json.loads((run_dir / 'rows.json').read_text())
        # Publish facts and warnings only after all derived files were written.
        edited_report = Report(run_dir)
        result = apply(run_dir, records, rows, edits, edited_report)
        (run_dir / 'measures-edited.json').write_text(json.dumps(result, indent=2) + '\n')
        report.stages.update(edited_report.stages)
        report.warnings.extend(edited_report.warnings)
        return result
    except Exception as error:
        recovery = ''
        if reading_edits:
            try:
                # Copy bytes, even when reading text or decoding JSON failed.
                (run_dir / 'edits.broken.json').write_bytes(path.read_bytes())
            except OSError as backup_error:
                recovery = f'; the recovery copy could not be saved ({backup_error})'
        try:
            _clear_output(run_dir)
        except OSError as cleanup_error:
            recovery += f'; old edited files could not be removed ({cleanup_error})'
        report.warn('edits', f'edits.json could not be read or applied ({error}{recovery}); '
                    'the sheet is built without your edits.')
        return None


def main(argv=None):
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
        saved = json.loads(path.read_text())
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
