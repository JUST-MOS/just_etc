#!/usr/bin/env python3
"""Render doc/realtime_observing_zh.md to standalone HTML and printable A4 PDF.

Requires Python 3.9+, Pandoc, and a recent Chromium/Chrome with MathML and CSS
page-margin box support. Set CHROME_BIN and PANDOC to select executables.
"""
import argparse
import base64
import html
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[2] / 'realtime_observing_zh.md'
TITLE = 'JUST ETC 实时曝光预测与观测指南'


def inline_image(match):
    uri = html.unescape(match[1])
    src = urlsplit(uri)
    if src.scheme or src.netloc:
        raise ValueError(f'Expected a local illustration, got {uri}')
    path = SOURCE.parent / unquote(src.path)
    mime = mimetypes.guess_type(path.name)[0]
    if mime is None or not mime.startswith('image/'):
        raise ValueError(f'Cannot embed image {path}')
    data = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:{mime};base64,{data}"'


def portable_links(match):
    uri, label = html.unescape(match[1]), match[2]
    target = urlsplit(uri)
    if target.scheme or target.netloc or uri.startswith('#'):
        return match.group(0)
    if not target.path:
        return match.group(0)
    # Pack supporting text/data with the standalone HTML. For a directory,
    # retain the path relative to the repository as a navigation aid.
    path = (SOURCE.parent / unquote(target.path)).resolve()
    rel = str(path.relative_to(OUT.parents[3]))
    if path.is_dir():
        return f'<span title="{html.escape(rel)}">{label}</span>'
    content = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
    data = base64.b64encode(content).decode()
    return (f'<a class="attachment" href="data:{mime};base64,{data}"'
            f' download="{html.escape(path.name)}" title="{html.escape(rel)}">{label}</a>'
            f'<span class="attachment-print">{label}</span>')


def make_html():
    command = [os.environ.get('PANDOC', 'pandoc'), '--from=markdown+pipe_tables+tex_math_dollars',
               '--to=html5', '--no-highlight', '--wrap=none', '--mathml', str(SOURCE)]
    content = subprocess.check_output(command, encoding='utf-8', cwd=SOURCE.parent)
    content = re.sub(r'src="([^"]+)"', inline_image, content)
    content = re.sub(r'<a href="([^"]+)">(.*?)</a>', portable_links, content, flags=re.S)
    # The Markdown uses a prose legend after each diagram. Keep it with that
    # diagram in print while retaining the original image alternative text.
    content = re.sub(r'<figcaption[^>]*>[^<]*</figcaption>\s*</figure>\s*<p>(<strong>图\s*\d+</strong>(?:(?!</p>).)*)</p>',
                     r'<figcaption>\1</figcaption></figure>', content, flags=re.S)
    content = re.sub(r'<colgroup>.*?</colgroup>', '', content, flags=re.S)
    css = (OUT / 'guide.css').read_text()
    headings = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', content, flags=re.S)
    nav = ''.join(f'<li><a href="#{anchor}">{label}</a></li>' for anchor, label in headings)
    example_file = OUT / 'observing_examples.zip'
    download = ''
    if example_file.is_file():
        example_data = base64.b64encode(example_file.read_bytes()).decode()
        download = (f'<p><a href="data:application/zip;base64,{example_data}" download="observing_examples.zip">'
                    '下载示例输入和结果（ZIP）</a></p>')
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{TITLE}</title><style>{css}</style></head><body>
<aside aria-label="本页目录"><p>本页目录</p><ul>{nav}</ul>{download}</aside>
<details class="mobile-toc"><summary>本页目录</summary><ul>{nav}</ul>{download}</details>
<main>{content}</main></body></html>'''


def print_pdf(path, dest):
    chrome = os.environ.get('CHROME_BIN') or shutil.which('chromium') or shutil.which('google-chrome')
    if not chrome:
        chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    with tempfile.TemporaryDirectory(prefix='just-guide-print-') as profile:
        args = [chrome, '--headless', '--disable-gpu', '--disable-extensions',
                '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
                '--no-pdf-header-footer', '--user-data-dir=' + profile,
                '--print-to-pdf=' + str(dest), path.as_uri()]
        subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    if not dest.is_file() or dest.read_bytes()[:5] != b'%PDF-':
        raise RuntimeError('Chrome did not produce a PDF')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html-only', action='store_true')
    args = parser.parse_args()
    path = OUT / 'realtime_observing_zh.html'
    path.write_text(make_html(), encoding='utf-8')
    if not args.html_only:
        print_pdf(path, path.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
