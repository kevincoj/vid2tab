"""Review round 1 of the edits API (Claude-approved): the answer is read before the rebuild starts."""
from tabvid import edits
from tabvid.tests.test_web_edits import _post, _sheet, _wait, app  # noqa: F401 (fixture)


def test_post_answer_is_read_before_the_rebuild_starts(app, monkeypatch):
    folder = _sheet(app)
    calls = []
    real_targets, real_start = edits.targets, type(app).start
    monkeypatch.setattr(edits, 'targets', lambda run: calls.append('targets') or real_targets(run))
    monkeypatch.setattr(type(app), 'start', lambda self, *a, **k: calls.append('start') or real_start(self, *a, **k))
    calls.clear()
    status, answer = _post(app, folder, 'merge', [2, 3])
    assert status == 200, answer
    assert 'start' in calls and calls[-1] == 'start', calls
    assert answer['edits']['edits'][0]['state'] == 'pending'
    assert _wait(app, folder)['outcome'] == 'done'


def test_rebuilding_a_damaged_file_twice_keeps_one_copy_and_never_overwrites(app):
    folder = _sheet(app)
    (folder / 'edits.broken.json').write_bytes(b'an earlier backup')
    damaged = b'{ damaged edits'
    (folder / 'edits.json').write_bytes(damaged)
    for _ in range(2):
        assert edits.main([str(folder)]) == 0
    assert (folder / 'edits.broken.json').read_bytes() == b'an earlier backup'
    assert (folder / 'edits.broken-2.json').read_bytes() == damaged
    assert not (folder / 'edits.broken-3.json').exists()
    assert edits.keep_broken(folder, damaged) == 'edits.broken-2.json'


def test_undo_finds_dependencies_through_the_rebuilds_own_matching(app, monkeypatch):
    folder = _sheet(app)
    from tabvid.tests.test_web_edits import _change
    _change(app, folder, 'merge', [1, 2])
    _change(app, folder, 'drop_measures', [1])
    calls = []
    real = edits.apply
    monkeypatch.setattr(edits, 'apply', lambda *a, **k: calls.append(k.get('makers', a[5] if len(a) > 5 else None))
                        or real(*a, **k))
    before = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file() and p.name != 'edits.json'}
    answer = edits.undo(folder, 'e1', edits.targets(folder)['revision'])
    assert answer['undone'] == ['e1', 'e2']
    assert calls and calls[0] == {'e1': set(), 'e2': {'e1'}}
    after = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file() and p.name != 'edits.json'}
    assert after == before   # undo writes only edits.json (no images, no measures-edited.json)
