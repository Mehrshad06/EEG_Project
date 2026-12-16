"""Download one paired EESM23 night, with resumable streaming and integrity hashes."""
from pathlib import Path
import requests,hashlib,json,os,concurrent.futures
ROOT=Path(__file__).resolve().parents[2]/'data/eesm'
def download(acq):
    path=f'sub-001/ses-001/eeg/sub-001_ses-001_task-sleep_acq-{acq}_eeg.set'
    url=f'https://s3.amazonaws.com/openneuro.org/ds005178/{path}';dest=ROOT/'ds005178'/path;dest.parent.mkdir(parents=True,exist_ok=True)
    head=requests.head(url,timeout=40);head.raise_for_status();size=int(head.headers['Content-Length']);etag=head.headers.get('ETag','').strip('"');part=dest.with_suffix('.set.part')
    if not (dest.exists() and dest.stat().st_size==size):
        offset=part.stat().st_size if part.exists() else 0
        r=requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,120));r.raise_for_status()
        if offset and r.status_code!=206:offset=0
        with part.open('ab' if offset else 'wb') as f:
            for block in r.iter_content(1024*1024):
                if block:f.write(block)
        assert part.stat().st_size==size;os.replace(part,dest)
    h=hashlib.sha256();md=hashlib.md5()
    with dest.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block);md.update(block)
    if '-' not in etag:assert md.hexdigest()==etag
    result=dict(path=str(dest),url=url,bytes=size,sha256=h.hexdigest(),etag=etag);print(acq,'download verified',size,flush=True);return result
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(download,['earEEG','PSG']))
    (ROOT/'pilot_download_manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
