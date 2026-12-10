"""Windows names and folder warnings, using synthetic files and no server."""
import io
import json
import os
from pathlib import Path, PureWindowsPath

import fitz
import pytest

from tabvid import intake, sheet
from tabvid.web import server


def _non_ascii_message(part):
    return ("Vid2Tab can't work in a folder whose path has letters outside A-Z "
            f"(here: «{part}»). Move the Vid2Tab folder to C:\\Vid2Tab and start it from there.")


@pytest.mark.parametrize('stem', [
    'CON', 'con', 'Nul', 'AUX', 'com1', 'LPT9', 'COM0', 'CON ', 'con.', 'con.live',
])
def test_reserved_name(stem):
    assert intake.reserved_name(stem) is True


@pytest.mark.parametrize('stem', ['Console', 'Conquest', 'COM10', 'LPT', 'Con Alma', ''])
def test_unreserved_name(stem):
    assert intake.reserved_name(stem) is False


@pytest.mark.parametrize('title,windows_name,mac_name', [
    ('Con', 'Con_.pdf', 'Con.pdf'),
    ('con.live', 'con_.live.pdf', 'con.live.pdf'),
    ('Nul?', 'Nul_.pdf', 'Nul.pdf'),
    ('Con Alma', 'Con Alma.pdf', 'Con Alma.pdf'),
])
@pytest.mark.parametrize('windows', [True, False])
def test_pdf_path(tmp_path, title, windows_name, mac_name, windows):
    expected = windows_name if windows else mac_name
    assert sheet.pdf_path(tmp_path, title, windows=windows) == tmp_path / expected


@pytest.mark.parametrize('text,windows_name,mac_name', [
    ('Con', 'con-sheet', 'con'),
    ('AUX', 'aux-sheet', 'aux'),
    ('Con Alma', 'con-alma', 'con-alma'),
    ('Étude', 'etude', 'etude'),
])
@pytest.mark.parametrize('windows', [True, False])
def test_slug(text, windows_name, mac_name, windows):
    assert server.slug(text, windows=windows) == (windows_name if windows else mac_name)


def test_new_sheet_reserved_folder_collisions(tmp_path, monkeypatch):
    monkeypatch.setattr(intake, 'WINDOWS', True, raising=False)
    app = server.App(tmp_path)
    folders = []
    for _ in range(2):
        folder, problem = app.new_sheet({'file': 'synthetic.mp4', 'title': 'Con'})
        assert problem is None
        assert folder.is_dir()
        folders.append(folder.name)
    assert folders == ['con-sheet', 'con-sheet-2']


@pytest.mark.parametrize('name,windows_name', [
    ('nul.pdf', 'nul_.pdf'),
    ('song. .pdf', 'song.pdf'),
    ('my song.pdf', 'my song.pdf'),
    ('... .pdf', 'sheet.pdf'),
])
@pytest.mark.parametrize('windows', [True, False])
def test_receive_pdf_name(tmp_path, monkeypatch, name, windows_name, windows):
    if os.name == 'nt' and not windows and intake.reserved_name(Path(name).stem):
        pytest.skip('Windows itself refuses this name; the Mac case is checked on the Mac')
    monkeypatch.setattr(intake, 'WINDOWS', windows, raising=False)
    app = server.App(tmp_path)
    folder, problem = app.new_pdf({'name': name})
    assert problem is None
    with fitz.open() as document:
        document.new_page().insert_text((72, 72), 'Synthetic sheet')
        data = document.tobytes()
    assert app.receive_pdf(folder, io.BytesIO(data), len(data)) is None
    expected = windows_name if windows else name
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    assert config['pdf'] == expected
    assert app.pdf(folder) == folder / expected
    assert [path.name for path in folder.glob('*.pdf')] == [expected]
    with fitz.open(folder / expected) as document:
        assert document.page_count == 1


LONG_PATH = PureWindowsPath('C:\\' + 'a' * 98)
ONEDRIVE_MESSAGE = (
    'This folder is inside OneDrive, which locks files while Vid2Tab writes them. '
    'Move the Vid2Tab folder to C:\\Vid2Tab.'
)


@pytest.mark.parametrize('path,expected', [
    (PureWindowsPath(r'C:\Users\José\Vid2Tab'), _non_ascii_message('José')),
    (LONG_PATH, "This folder's path is too long for Windows (101 characters; at most 100). "
                'Move the Vid2Tab folder to C:\\Vid2Tab.'),
    (PureWindowsPath(r'C:\Users\a\OneDrive\Vid2Tab'), ONEDRIVE_MESSAGE),
    (PureWindowsPath(r'C:\Users\a\OneDrive - Contoso\Vid2Tab'), ONEDRIVE_MESSAGE),
    (PureWindowsPath(r'C:\Vid2Tab'), None),
])
@pytest.mark.parametrize('windows', [True, False])
def test_folder_problem(path, expected, windows):
    assert intake.folder_problem(path, windows=windows) == (expected if windows else None)


@pytest.mark.skipif(os.name == 'nt', reason='OpenCV on Windows cannot open a non-ASCII folder (what this warning is about)')
@pytest.mark.parametrize('windows', [True, False])
def test_cli_folder_warning_still_makes_pdf(tmp_path, monkeypatch, windows):
    from tabvid import __main__ as cli

    monkeypatch.setattr(intake, 'WINDOWS', windows, raising=False)
    source = Path(__file__).with_name('data') / 'synthetic-tab.mp4'
    run = tmp_path / 'Vid2Tab é'
    cli.run(str(source), run, 2, 'sheet', accept_guess=True, title='Synthetic sheet')
    assert (run / 'Synthetic sheet.pdf').is_file()
    report = json.loads((run / 'report.json').read_text(encoding='utf-8'))
    message = _non_ascii_message('Vid2Tab é')
    warnings = [warning for warning in report['warnings'] if warning['message'] == message]
    assert warnings == ([{'stage': 'intake', 'message': message}] if windows else [])


@pytest.mark.parametrize('windows', [True, False])
@pytest.mark.parametrize('root_part', ['Vid2Tab', 'Vid2Tab é'])
def test_web_prints_folder_warning_before_server(tmp_path, monkeypatch, capsys, windows, root_part):
    from tabvid.web import __main__ as web

    monkeypatch.setattr(intake, 'WINDOWS', windows, raising=False)
    root = PureWindowsPath('C:/') / root_part
    monkeypatch.setattr(server, 'ROOT', root)
    monkeypatch.setattr(web, 'ROOT', root, raising=False)
    sheets = tmp_path / 'sheets é'
    messages = [_non_ascii_message('sheets é')]
    if root_part == 'Vid2Tab é':
        messages.insert(0, _non_ascii_message(root_part))

    class ServerReached(Exception):
        pass

    def server_reached(*args, **kwargs):
        raise ServerReached

    monkeypatch.setattr(web, 'make_server', server_reached)
    if windows:
        # Letters outside A-Z: refused before any server starts (owner, 2026-12-09); each sentence said once.
        assert web.main(['--no-open', '--sheets', str(sheets)]) == 1
        output = capsys.readouterr().out
        for message in messages:
            assert output.count(message) == 1
    else:
        with pytest.raises(ServerReached):
            web.main(['--no-open', '--sheets', str(sheets)])
        assert capsys.readouterr().out == ''
