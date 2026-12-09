"""Download the four release weights and verify against the committed manifest."""
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
URL='https://github.com/Joker-wind/DMS/releases/download/v0.1.0/FourModelTest-parallel.zip'


def install_archive(archive):
    entries=[r for r in json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
             if Path(r['path']).suffix in {'.pt','.pth'}]
    with zipfile.ZipFile(archive) as z:
        for entry in entries:
            destination=ROOT/entry['path']
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest()!=entry['sha256']:
                    raise RuntimeError(f'Existing weight differs: {destination}')
                print('Verified existing:',entry['path']);continue
            data=z.read('FourModelTest/'+entry['path'])
            if len(data)!=entry['bytes'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:
                raise RuntimeError(f'Weight verification failed: {entry["path"]}')
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(data)
            print('Installed:',entry['path'])


def main():
    print('Downloading release archive (about 163 MB)...')
    with tempfile.TemporaryDirectory(prefix='dms-weights-') as folder:
        target=Path(folder)/'weights.zip'
        request=urllib.request.Request(URL,headers={'User-Agent':'DMS-weight-downloader'})
        with urllib.request.urlopen(request,timeout=120) as source,target.open('wb') as output:
            shutil.copyfileobj(source,output)
        install_archive(target)
    print('All four weights verified.')


if __name__=='__main__':main()
