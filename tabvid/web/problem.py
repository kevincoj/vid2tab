"""Small, private problem reports, built from fixed names without writing files."""
import ctypes
import importlib.metadata
import io
import json
import os
import platform
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path

from PIL import Image

from tabvid import intake

MAX_BYTES = 8 * 1024 * 1024
LOG_TAIL = 256 * 1024


def _short_path(path):
    """The Windows short name, when Windows supplies one."""
    if os.name != 'nt':
        return str(path)
    try:
        get_short = ctypes.windll.kernel32.GetShortPathNameW
        get_short.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint)
        get_short.restype = ctypes.c_uint
        size = get_short(str(path), None, 0)
        if size:
            buffer = ctypes.create_unicode_buffer(size)
            if get_short(str(path), buffer, size):
                return buffer.value
    except (OSError, AttributeError):
        pass
    return str(path)


def clean(text, home, root, windows):
    """Replace folder paths, including escaped Windows paths, never bare names."""
    def normal(path):
        return re.sub(r'[\\/]+', '/', str(path)).rstrip('/').casefold() if windows else str(path).rstrip('/')

    def inside(path, parent):
        path, parent = normal(path), normal(parent)
        return path == parent or path.startswith(parent + '/')

    replacements = [(str(home), '~')]
    if not inside(root, home):
        replacements.append((str(root), '<Vid2Tab>'))
    if windows:
        replacements += [(_short_path(path), label) for path, label in replacements[:]]
        for key in ('OneDrive', 'OneDriveConsumer', 'OneDriveCommercial'):
            path = os.environ.get(key)
            if path and not inside(path, home):
                replacements.extend([(path, '<OneDrive>'), (_short_path(path), '<OneDrive>')])
    for path, label in sorted(set(replacements), key=lambda item: len(item[0]), reverse=True):
        path = path.rstrip('\\/')
        if not path:
            continue
        pattern = (r'[\\/]+'.join(re.escape(part) for part in re.split(r'[\\/]+', path))
                   if windows else re.escape(path))
        text = re.sub(pattern + r'''(?=$|[\\/\s"'<>),;:\]}])''', lambda match: label,
                      text, flags=re.I if windows else 0)
    if windows:
        text = re.sub(r'''[a-z]:[\\/]+Users[\\/]+[^\\/\r\n"'<>|:*?]+''', '~', text, flags=re.I)
    return re.sub(r'''/(?:Users|home)/[^/\s"'<>]+''', '~', text)


def _read(read, name, notes, missing_ok=True):
    """Try a read twice when a file is locked; leave the report usable on failure."""
    for attempt in range(2):
        try:
            return read()
        except OSError as error:
            if attempt == 0:
                time.sleep(0.2)
            elif missing_ok and isinstance(error, FileNotFoundError):
                return None
        except ValueError:
            break
    notes.append(f'{name}: could not be read')
    return None


def _json(text):
    try:
        return json.loads(text) if text is not None else {}
    except ValueError:
        return {}


def _log(text, notes):
    data = text.encode('utf-8')
    first = b''.join(data.splitlines(keepends=True)[:50])
    if len(data) <= len(first) + LOG_TAIL:
        return text
    start = len(data) - LOG_TAIL
    if data[start - 1:start] != b'\n':
        newline = data.find(b'\n', start)
        start = newline + 1 if newline >= 0 else len(data)
    notes.append('web.log: first 50 lines and last 256 KB kept')
    return (first + b'\n' * (not first.endswith(b'\n')) + '… cut …\n'.encode('utf-8')
            + data[start:]).decode('utf-8', errors='replace')


def _frame(path, crop):
    with Image.open(path) as source:
        image = source.convert('RGB')
    width = 640
    if isinstance(crop, list) and len(crop) == 4:
        x0, y0, x1, y1 = crop
        margin = (y1 - y0) * 0.1
        box = (max(0, round(x0 - margin)), max(0, round(y0 - margin)),
               min(image.width, round(x1 + margin)), min(image.height, round(y1 + margin)))
        if box[2] > box[0] and box[3] > box[1]:
            image = image.crop(box)
            width = 1000
    if image.width > width:
        image = image.resize((width, max(1, round(image.height * width / image.width))), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format='JPEG', quality=80)
    return out.getvalue()


def _archive(entries, notes, cleaner, left_out=()):
    """Include the listing's own size, then write the same order into the zip. `left_out`: sheet files dropped
    by the 8 MB cap, listed under their own heading."""
    entries = list(entries)
    while True:
        listing = [{'name': name, 'size': len(data), 'what': what} for name, data, what in entries]
        text = '\n'.join(f"{item['name']}: {item['size']} bytes — {item['what']}" for item in listing)
        text += '\n' + ('\n' + '\n'.join(notes) + '\n' if notes else '')
        if left_out:
            text += '\nLeft out (too big):\n' + ''.join(f'  {name}\n' for name in left_out)
        contents = cleaner(text).encode('utf-8')
        if contents == entries[2][1]:
            break
        entries[2] = ('contents.txt', contents, entries[2][2])
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data, _ in entries:
            archive.writestr(name, data)
    return out.getvalue(), listing


def build(app, folder, note):
    """Return the zip's bytes and its listing for one sheet, or for Settings."""
    notes, entries = [], []
    home, root, windows = Path.home(), app.root, intake.WINDOWS

    def cleaner(text):
        return clean(text, home, root, windows)

    def add(name, text, what):
        entries.append((name, cleaner(text).encode('utf-8'), what))

    def text_file(path, name):
        def read():
            with path.open('r', encoding='utf-8', newline='',
                           errors='replace' if path.name == 'web.log' else 'strict') as source:
                return source.read()
        return _read(read, name, notes)

    settings = _read(app.settings, 'settings.txt', notes, missing_ok=False) or {}
    version = text_file(root / 'VERSION', 'VERSION')
    version = version.split()[0] if version and version.split() else 'not a published copy'
    try:
        downloader = importlib.metadata.version('yt-dlp')
    except importlib.metadata.PackageNotFoundError:
        downloader = 'unknown'
    system = platform.system()
    os_version = (platform.mac_ver()[0] if system == 'Darwin' else
                  platform.release() + ' ' + platform.version() if system == 'Windows' else platform.platform())
    running = folder is not None and app.busy() and app.job.folder == folder
    entries.append(('note.txt', note[:20000].encode('utf-8'), 'Your note'))
    os_name = 'macOS' if system == 'Darwin' else system
    add('about.txt', f'Vid2Tab: {version}\nOS: {os_name} {os_version}\nCPU: {platform.machine()}\n'
        f'Python: {platform.python_version()}\nyt-dlp: {downloader}\n'
        f"YouTube sign-in: {settings.get('youtube_cookies') or 'off'}\n"
        f"Update check: {'on' if settings.get('update_check', True) else 'off'}\n"
        f"Job running on this sheet: {'yes' if running else 'no'}\n"
        f'Made: {datetime.now().astimezone().isoformat(timespec="seconds")}\n', 'Version and app status')
    entries.append(('contents.txt', b'', 'Files included and anything skipped'))
    if folder is None:
        add('settings.txt', json.dumps({key: settings.get(key) for key in
                                       ('youtube_cookies', 'update_check', 'update_skip')}, indent=2),
            'Sign-in and update settings')
        return _archive(entries, notes, cleaner)

    config_text = text_file(folder / 'config.json', 'sheet/config.json')
    config = _json(config_text)
    config = config if isinstance(config, dict) else {}
    web_text = text_file(folder / 'web.json', 'sheet/source.txt')
    web = _json(web_text)
    if isinstance(web, dict) and web_text is not None:
        source = str(web.get('source') or web.get('file') or '')
        if source == 'pdf':
            source = 'made from a PDF'
        elif '://' not in source:
            source = source.replace('\\', '/').rsplit('/', 1)[-1]
        fields = {'source': source, **{key: web.get(key, '') for key in
                                      ('start', 'end', 'title', 'artist', 'channel')},
                  'range': config.get('range', '')}
        add('sheet/source.txt', '\n'.join(f'{key}: {value}' for key, value in fields.items()) + '\n',
            'Source, times, title and artist')
    descriptions = {'web.log': 'The job log', 'report.md': 'The written report',
                    'report.json': 'The full report', 'hidden.json': 'Warnings marked Looks fine',
                    'edits.json': 'Your edits', 'config.json': 'Sheet settings, crop and masks'}
    hidden = {}
    for name, what in descriptions.items():
        text = config_text if name == 'config.json' else text_file(folder / name, 'sheet/' + name)
        if text is not None:
            if name == 'web.log':
                text = _log(text, notes)
            if name == 'hidden.json':
                hidden = _json(text)
            add('sheet/' + name, text, what)

    try:
        from .server import _hideable, warning_key
        summary = _read(lambda: app.summary(folder), 'sheet/warnings.txt', notes, missing_ok=False)
        hidden_list = _read(lambda: app.hidden_list(folder), 'sheet/warnings.txt', notes, missing_ok=False)
        if summary is not None and hidden_list is not None:
            keys = {item['key'] for item in hidden_list['hidden']}
            lines = []
            for warning in summary['warnings']:
                marked = (_hideable(warning) and warning_key(warning['stage'], warning['detail']) in keys)
                lines.append(f"{warning['level']} [{warning['stage']}]: {warning['text']}"
                             + (' [hidden: Looks fine]' if marked else ''))
            dismissed = hidden.get('dismissed', {}) if isinstance(hidden, dict) else {}
            if isinstance(dismissed, dict):
                lines.extend(f'Dismissed {rule}: {count}' for rule, count in dismissed.items())
            add('sheet/warnings.txt', '\n'.join(lines) + '\n', 'Warnings in plain words and dismissed counts')
    except Exception:
        notes.append('sheet/warnings.txt: summary could not be read')

    broken = _read(lambda: list(folder.glob('edits.broken*.json')), 'damaged edits copies', notes) or []
    if broken:
        notes.append(f'{len(broken)} damaged edits copies not included')
    rows = _json(text_file(folder / 'rows.json', 'rows.json'))
    numbers = sorted({number for row in rows if isinstance(row, dict)
                      for number in row.get('frames', []) if type(number) is int and number >= 0}) if isinstance(rows, list) else []
    if not numbers:
        frames = _json(text_file(folder / 'frames/frames.json', 'frames/frames.json'))
        count = frames.get('count', 0) if isinstance(frames, dict) else 0
        if type(count) is int and count > 0:
            numbers = sorted({0, count // 2, count - 1})
    if numbers:
        numbers = sorted({numbers[0], numbers[len(numbers) // 2], numbers[-1]})
    for number in numbers:
        name = f'sheet/frames/{number:06d}.jpg'
        data = _read(lambda: _frame(folder / f'frames/{number:06d}.png', config.get('crop')), name, notes)
        if data is not None:
            entries.append((name, data, 'A picture of the music area'))

    # The 8 MB cap: frames down to 1, then 0; then report.json; then the largest sheet file, then the next.
    left_out = []

    def drop(names):
        nonlocal entries
        entries = [entry for entry in entries if entry[0] not in names]
        left_out.extend(names)
        return _archive(entries, notes, cleaner, left_out)

    result = _archive(entries, notes, cleaner)
    for keep in (1, 0):
        frames = [entry[0] for entry in entries if entry[0].startswith('sheet/frames/')]
        if len(result[0]) > MAX_BYTES and len(frames) > keep:
            kept = frames[len(frames) // 2:len(frames) // 2 + keep]
            result = drop([name for name in frames if name not in kept])
    if len(result[0]) > MAX_BYTES and any(entry[0] == 'sheet/report.json' for entry in entries):
        result = drop(['sheet/report.json'])
    while len(result[0]) > MAX_BYTES:
        largest = max((entry for entry in entries if entry[0].startswith('sheet/')),
                      key=lambda entry: len(entry[1]), default=None)
        if largest is None:
            break
        result = drop([largest[0]])
    return result
