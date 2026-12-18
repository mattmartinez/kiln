"""Generate the GitHub Pages entry point from the local console."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / 'docs'
PRIVATE = re.compile(
    r'/(?:home|Users)/[^/\s\\"<>]+|\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b'
    r'|\b(?:[\w-]+\.)+(?:lan|local|internal|home|corp)\b|\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}\b'
    r'|\b(?:gh[pousr]_|github_pat_|hf_|sk-ant-|sk-or-|sk-|AIza|rpa_)[\w-]{8,}|BEGIN (?:[A-Z]+ )*PRIVATE KEY', re.I)
SSH_HOST_IP = re.compile(r'ssh\s+\w+@(\d{1,3}(?:\.\d{1,3}){3})\b')
POD_ID_REF = re.compile(r'\bpod_id=(?!demo)[a-z0-9]{10,20}\b')
DOC_IPS = ('127.0.0.1', '0.0.0.0', '192.0.2.', '198.51.100.', '203.0.113.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    source = (ROOT / 'index.html').read_text()
    tag = '<!-- replay scripts -->'
    if source.count(tag) != 1:
        raise SystemExit('Expected one replay script insertion point')
    page = source.replace(tag, '<script src="demo-data.js"></script>\n<script src="demo-shim.js"></script>')
    version = (ROOT / 'VERSION').read_text().strip()
    if f'id="version">v{version}<' not in page:
        raise SystemExit('Keep the console version in sync with VERSION')
    output = DOCS / 'index.html'
    if args.check:
        if output.read_text() != page:
            raise SystemExit('Demo out of sync: run python3 demo.py')
    else:
        output.write_text(page)
    for path in DOCS.rglob('*'):
        if not path.is_file() or path.suffix.lower() in {'.png', '.jpg', '.ico'}:
            continue
        text = path.read_text()
        if path.name == 'demo-data.js':
            data = json.loads(text.split('=', 1)[1].strip().removesuffix(';'))
            text = json.dumps(data, ensure_ascii=False)
            for lesson in data['state']['curate']['items']:
                trace = data['traces'].get(lesson['id'])
                if not trace or trace['id'] != lesson['id'] or not trace['messages']:
                    raise SystemExit('Missing or mismatched demo trace')
        match = PRIVATE.search(text)
        if match:
            raise SystemExit(f'Possible private data in {path.name} at offset {match.start()}')
        for ip_match in SSH_HOST_IP.finditer(text):
            if not ip_match.group(1).startswith(DOC_IPS):
                raise SystemExit(f'Non-documentation SSH IP in {path.name}: {ip_match.group(1)}')
        pod_match = POD_ID_REF.search(text)
        if pod_match:
            raise SystemExit(f'Possible live pod ID in {path.name}: {pod_match.group(0)}')
    print('Demo synchronized; public text scan passed.')


if __name__ == '__main__':
    main()
