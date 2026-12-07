"""A restore on a sheet made before replays.json existed: the report's replays fact says which rows were dropped."""
import json
import shutil

from tabvid.tests.test_edits_restore import _apply, _restore, _run
from tabvid.tests.test_edits import _unchanged_records


def test_sheet_without_replays_json_warns_make_it_again(tmp_path):
    rows, records, *_ = _run(tmp_path)
    (tmp_path / 'replays.json').unlink()
    (tmp_path / 'measures-replayed.json').unlink()
    shutil.rmtree(tmp_path / 'measures-replayed')
    facts = json.loads((tmp_path / 'report.json').read_text())['stages']['measures']
    assert facts['replayed_measures_dropped'] == 8
    result, report = _apply(tmp_path, [_restore(rows[4], 'e1')])
    assert result == _unchanged_records(records)
    assert report.warnings == [('edits',
        'edit e1 (restore row at 0:40-0:49): this sheet was made before rows could be restored; '
        'make it again to restore this row; skipped.')]
    assert report.stages['edits']['skipped'] == ['e1']


def test_sheet_without_replays_json_and_nothing_dropped_is_a_silent_no_op(tmp_path):
    rows, records, *_ = _run(tmp_path, layout='as played')
    (tmp_path / 'replays.json').unlink()
    result, report = _apply(tmp_path, [_restore(rows[4], 'e1')])
    assert result == _unchanged_records(records)
    assert not report.warnings and report.stages['edits']['not_needed'] == ['e1']
