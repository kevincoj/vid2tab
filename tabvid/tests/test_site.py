"""Static product page checks, using only the standard library and no network."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / 'site'
CANONICAL = 'https://kevincoj.github.io/vid2tab/'
COMMANDS = (
    'curl -fsSL https://raw.githubusercontent.com/kevincoj/vid2tab/main/get.sh | bash',
    'irm https://raw.githubusercontent.com/kevincoj/vid2tab/main/get.ps1 | iex',
)
QUESTIONS = (
    'Is Vid2Tab free?',
    'Does it work out the notes by ear?',
    'Which videos work?',
    'Is anything uploaded?',
    'What do I need?',
    'Can I use a page-turner pedal?',
)


class Element:
    def __init__(self, tag, attrs):
        self.tag = tag
        self.attrs = dict(attrs)
        self.children = []

    @property
    def text(self):
        return ''.join(child.text if isinstance(child, Element) else child
                       for child in self.children)


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.elements = []
        self.stack = []
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        element = Element(tag, attrs)
        self.elements.append(element)
        if self.stack:
            self.stack[-1].children.append(element)
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
                       'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.stack.append(element)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        if self.stack:
            self.stack[-1].children.append(data)

    def find(self, tag, **attrs):
        return [element for element in self.elements if element.tag == tag
                and all(element.attrs.get(key) == value for key, value in attrs.items())]


class TestSite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SITE.is_dir():
            raise unittest.SkipTest('site/ is not included in the app distribution')

    def page(self):
        index = SITE / 'index.html'
        self.assertTrue(index.is_file(), 'site/index.html must exist')
        return Page(index.read_text(encoding='utf-8'))

    def one(self, elements):
        self.assertEqual(len(elements), 1, 'expected exactly one matching element')
        return elements[0]

    def local_file(self, reference):
        parsed = urlsplit(reference)
        self.assertFalse(parsed.scheme or parsed.netloc, f'not a local URL: {reference}')
        path = (SITE / unquote(parsed.path)).resolve()
        self.assertTrue(path.is_relative_to(SITE.resolve()), reference)
        self.assertTrue(path.is_file(), f'missing local file: {reference}')
        return path

    def styles(self, page):
        css = [element.text for element in page.find('style')]
        for element in page.find('link'):
            if 'stylesheet' in element.attrs.get('rel', '').split():
                css.append(self.local_file(element.attrs['href']).read_text(encoding='utf-8'))
        return '\n'.join(css)

    def test_heading_order(self):
        page = self.page()
        self.assertEqual(self.one(page.find('h1')).text.strip(),
                         'Turn a YouTube guitar TAB video into a printable PDF')
        self.assertEqual([' '.join(element.text.split()) for element in page.find('h2')], [
            "From the video's TAB to a clean sheet",
            'How to turn a TAB video into a PDF',
            'A practice room for every tab you make',
            'Install in one line',
            'Questions',
        ])

    def test_search_title_and_description_lengths(self):
        page = self.page()
        title = self.one(page.find('title')).text.strip()
        description = self.one(page.find('meta', name='description')).attrs.get('content', '')
        self.assertTrue(title)
        self.assertLessEqual(len(title), 60)
        self.assertTrue(description.strip())
        self.assertLessEqual(len(description), 155)

    def test_canonical_sitemap_and_robots(self):
        page = self.page()
        self.assertEqual(self.one(page.find('link', rel='canonical')).attrs.get('href'), CANONICAL)
        self.assertEqual(self.one(page.find('meta', property='og:url')).attrs.get('content'), CANONICAL)
        sitemap = ElementTree.fromstring(self.local_file('sitemap.xml').read_text(encoding='utf-8'))
        self.assertEqual([element.text for element in sitemap.iter()
                          if element.tag.rsplit('}', 1)[-1] == 'loc'], [CANONICAL])
        robots = self.local_file('robots.txt').read_text(encoding='utf-8')
        self.assertIn(f'Sitemap: {CANONICAL}sitemap.xml', robots.splitlines())

    def test_software_application_json_ld(self):
        page = self.page()
        data = json.loads(self.one(page.find('script', type='application/ld+json')).text)
        self.assertEqual(data['@type'], 'SoftwareApplication')
        self.assertEqual(data['name'], 'Vid2Tab')
        self.assertEqual(data['offers']['price'], '0')
        self.assertIn('macOS', data['operatingSystem'])
        self.assertIn('Windows', data['operatingSystem'])

    def test_install_commands_match_readme(self):
        page = self.page()
        readme = (ROOT / 'public/README.md').read_text(encoding='utf-8')
        commands = [element.text.strip() for element in page.find('code')]
        for command in COMMANDS:
            with self.subTest(command=command):
                self.assertIn(command, commands)
                self.assertIn(command, [line.strip() for line in readme.splitlines()])

    def test_local_references_exist(self):
        page = self.page()
        for element in page.elements:
            for attribute in ('src', 'href', 'poster'):
                reference = element.attrs.get(attribute)
                if not reference or reference.startswith('#'):
                    continue
                parsed = urlsplit(reference)
                if not parsed.scheme and not parsed.netloc:
                    with self.subTest(tag=element.tag, reference=reference):
                        self.local_file(reference)
        og_image = self.one(page.find('meta', property='og:image')).attrs.get('content')
        self.assertEqual(og_image, CANONICAL + 'media/og.png')
        self.local_file('media/og.png')
        for reference in re.findall(r'url\(\s*[\"\']?([^\s)\"\']+)', self.styles(page)):
            self.local_file(reference)

    def test_no_outside_requests_and_only_allowed_links(self):
        page = self.page()
        allowed = (
            ('github.com', '/kevincoj/vid2tab'),
            ('kevincoj.github.io', '/'),
            ('raw.githubusercontent.com', '/kevincoj/vid2tab'),
            ('opensource.org', '/'),
            ('youtube.com', '/'),
        )
        for element in page.elements:
            self.assertNotEqual(element.tag, 'base', 'base URLs can redirect local requests')
            for attribute in ('src', 'poster'):
                if attribute in element.attrs:
                    self.local_file(element.attrs[attribute])
            if element.tag == 'link' and 'stylesheet' in element.attrs.get('rel', '').split():
                self.local_file(element.attrs['href'])
            if element.tag == 'a':
                reference = element.attrs.get('href', '')
                parsed = urlsplit(reference)
                if parsed.scheme or parsed.netloc:
                    self.assertEqual(parsed.scheme, 'https', reference)
                    self.assertTrue(any(
                        parsed.netloc == host and (prefix == '/' or parsed.path == prefix
                                                  or parsed.path.startswith(prefix + '/'))
                        for host, prefix in allowed), reference)
        css = self.styles(page) + '\n' + '\n'.join(
            element.attrs.get('style', '') for element in page.elements)
        for reference in re.findall(r'url\(\s*[\"\']?([^\s)\"\']+)', css):
            self.local_file(reference)
        for reference in re.findall(r'@import\s+[\"\']([^\"\']+)', css):
            self.local_file(reference)

    def test_total_size_and_media_layout(self):
        page = self.page()
        total = sum(path.stat().st_size for path in SITE.rglob('*') if path.is_file())
        self.assertLess(total, 3_000_000, f'site/ totals {total} bytes')
        css = self.styles(page)
        for element in page.find('img') + page.find('video'):
            with self.subTest(tag=element.tag, src=element.attrs.get('src')):
                if element.tag == 'img':
                    self.assertTrue(element.attrs.get('alt', '').strip(), 'image needs descriptive alt')
                dimensions = all(re.fullmatch(r'[1-9]\d*', element.attrs.get(key, ''))
                                 for key in ('width', 'height'))
                if element.tag == 'video' and not dimensions:
                    rules = [element.attrs.get('style', '')]
                    for selectors, declarations in re.findall(r'([^{}]+)\{([^{}]*)\}', css):
                        if any(re.search(r'(?<![\w-])video(?![\w-])', selector)
                               or ('#' + element.attrs['id'] in selector if 'id' in element.attrs else False)
                               or any('.' + name in selector for name in element.attrs.get('class', '').split())
                               for selector in selectors.split(',')):
                            rules.append(declarations)
                    self.assertTrue(any(re.search(r'\baspect-ratio\s*:\s*[1-9]', rule)
                                        for rule in rules), 'video needs dimensions or CSS aspect-ratio')
                else:
                    self.assertTrue(dimensions, 'media needs positive width and height attributes')

    def test_faq_questions(self):
        page = self.page()
        headings = [' '.join(element.text.split()) for element in page.find('h3')]
        for question in QUESTIONS:
            self.assertIn(question, headings)
        self.assertNotIn('Can I share', ' '.join(element.text for element in page.elements))
