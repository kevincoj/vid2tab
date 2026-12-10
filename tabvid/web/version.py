"""Check the published version without loading the video pipeline."""
import argparse
import os
from pathlib import Path
import re
import ssl
import sys
import threading
import urllib.request


URL = 'https://raw.githubusercontent.com/kevincoj/vid2tab/main/VERSION'
VERSION_RE = r'^\d{4}\.\d\d\.\d\d-[0-9a-f]{7,12}$'


class VersionError(Exception):
    """A version could not be read or fetched."""


def local_version(root) -> str | None:
    try:
        value = (Path(root) / 'VERSION').read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError):
        return None
    return value if re.fullmatch(VERSION_RE, value) else None


def _ca_bundle():
    try:
        import certifi
    except ImportError:
        return None
    return certifi.where()


def fetch(url=None, timeout=5) -> str:
    try:
        context = ssl.create_default_context(cafile=_ca_bundle())
        with urllib.request.urlopen(url or os.environ.get('VID2TAB_VERSION_URL') or URL,
                                    timeout=timeout, context=context) as response:
            data = response.read(64)
    except Exception as error:
        raise VersionError(f'no answer from GitHub: {error}') from error
    try:
        value = data.decode('ascii').strip()
    except UnicodeError as error:
        raise VersionError('not a version: the answer is not ASCII') from error
    if not re.fullmatch(VERSION_RE, value):
        raise VersionError(f'not a version: {value!r}')
    return value


class Checker:
    def __init__(self):
        self.state = {'local': None, 'remote': None, 'checked': False}
        self.thread = None

    def start(self, root, enabled):
        """Start at most one request, leaving failed checks silent."""
        if self.thread is not None or self.state['checked']:
            return
        self.state['local'] = local_version(root)
        if not enabled or self.state['local'] is None:
            self.state['checked'] = True
            return

        def check():
            try:
                self.state['remote'] = fetch()
            except Exception:
                self.state['remote'] = None
            finally:
                self.state['checked'] = True

        self.thread = threading.Thread(target=check, daemon=True)
        self.thread.start()


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, 'encoding', None)
        if encoding and encoding.lower().replace('-', '').replace('_', '') != 'utf8':
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', required=True)
    parser.add_argument('--url')
    arguments = parser.parse_args(argv)
    try:
        print(f'CA bundle: {_ca_bundle() or "system"}')
        print(fetch(arguments.url))
    except Exception as error:
        print(str(error))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
