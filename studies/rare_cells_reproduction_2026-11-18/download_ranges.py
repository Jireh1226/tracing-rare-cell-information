"""Bounded range download of one public matrix; validate every byte range."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
import time

ROOT = Path(__file__).resolve().parent
URL = 'https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/735/E-MTAB-8735/Files/HCA.UMIcounts.PBMC.txt'
SIZE = 242990936
CHUNK = 8*1024**2
PARTS = ROOT/'data/ranges'
PARTS.mkdir(exist_ok=True)

def fetch(start):
    end = min(start+CHUNK, SIZE)-1
    path = PARTS/f'{start:012d}.bin'
    if path.exists() and path.stat().st_size == end-start+1:
        return str(path)
    request = urllib.request.Request(URL, headers={'Range':f'bytes={start}-{end}'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                assert response.status == 206
                assert response.headers['Content-Range'] == f'bytes {start}-{end}/{SIZE}'
                data = response.read(end-start+2)
                assert len(data) == end-start+1
            path.write_bytes(data)
            print(f'completed {start}:{end}', flush=True)
            return str(path)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1)

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch, range(0, SIZE, CHUNK)))
    # A separate name avoids overwriting the earlier serial downloader's file.
    destination = ROOT/'data/HCA.UMIcounts.PBMC.complete.txt'
    h = hashlib.sha256()
    with destination.open('wb') as output:
        for path in paths:
            content = Path(path).read_bytes()
            h.update(content)
            output.write(content)
    assert destination.stat().st_size == SIZE
    (ROOT/'data/DOWNLOAD.json').write_text(json.dumps({
        'url': URL, 'bytes': SIZE, 'sha256':h.hexdigest(),
        'range_validation':'Every response 206 with exact Content-Range and byte count',
        'file':destination.name}, indent=2)+'\n')
    print('complete', h.hexdigest(), flush=True)
