"""Review panel commit 5, server details the panel needs: edit labels give the time in the video (range start
added), and a damaged edits.json is a thing to check on the cover, not "could not be made"."""
from tabvid.tests.test_web_edits import _read, _sheet, _view, _write, _change, _wait, app

DAMAGED = 'edits.json could not be read or applied (Expecting value: line 1 column 1 (char 0)); the sheet is built without your edits.'


def test_edit_labels_give_the_time_in_the_video(app):
    folder = _sheet(app)
    config = _read(folder, 'config.json')
    _write(folder, 'config.json', {**config, 'range': {'start': 100.0, 'end': 200.0}})
    _change(app, folder, 'drop_measures', [6])            # row 2 starts 20.125 s into the range
    _wait(app, folder)
    assert _view(app, folder)['edits'][0]['text'] == 'Removed measure 6 (2:00)'


def test_edit_labels_without_a_range_are_unchanged(app):
    folder = _sheet(app)
    _change(app, folder, 'drop_measures', [6])
    _wait(app, folder)
    assert _view(app, folder)['edits'][0]['text'] == 'Removed measure 6 (0:20)'


def test_damaged_edits_count_as_a_thing_to_check_not_a_failed_sheet(app):
    folder = _sheet(app)
    report = _read(folder, 'report.json')
    report['warnings'] = [{'stage': 'edits', 'message': DAMAGED}]
    _write(folder, 'report.json', report)
    summary = app.summary(folder)
    assert summary['warnings'][0]['level'] == 'problem'      # the panel shows it; the list is unchanged
    assert summary['counts'] == {'problem': 0, 'check': 1, 'note': 0}
    assert summary['state'] == 'done'
