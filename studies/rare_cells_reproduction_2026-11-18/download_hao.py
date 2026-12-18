"""Download public GEO RNA files with validated ranges, without system changes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import urllib.request

ROOT = Path(__file__).resolve().parent / 'data/hao_raw'
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5008nnn/GSM5008737/suppl/'
CHUNK = 8 * 1024**2

def download(name, expected=None):
    url = BASE + 'GSM5008737_RNA_3P-' + name
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
        size = int(r.headers['Content-Length'])
    if expected is not None:
        assert size == expected, (size, expected)
    parts = ROOT / (name + '.parts')
    parts.mkdir(parents=True, exist_ok=True)
    def fetch(start):
        end = min(start + CHUNK, size) - 1
        path = parts / f'{start:012d}'
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(req, timeout=90) as r:
                    assert r.status == 206
                    assert r.headers['Content-Range'] == f'bytes {start}-{end}/{size}'
                    data = r.read(end - start + 2)
                assert len(data) == end - start + 1
                path.write_bytes(data)
                print(name, end + 1, '/', size, flush=True)
                return path
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(fetch, range(0, size, CHUNK)))
    h = hashlib.sha256()
    with (ROOT / name).open('wb') as out:
        for path in paths:
            data = path.read_bytes()
            h.update(data)
            out.write(data)
    assert (ROOT / name).stat().st_size == size
    return {'url': url, 'bytes': size, 'sha256': h.hexdigest()}

if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    result = {name: download(name, size) for name, size in [
        ('features.tsv.gz', None), ('matrix.mtx.gz', 1125353463)]}
    (ROOT / 'DOWNLOAD.json').write_text(json.dumps(result, indent=2) + '\n')
    print('COMPLETE', flush=True)
