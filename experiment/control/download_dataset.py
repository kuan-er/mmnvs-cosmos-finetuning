"""Pin, inspect and download the new public dataset, with resumable verified ranges."""
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request

WORK = Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
RUN = WORK/'experiments/data_261103_20261105'
DATA = WORK/'data/data_261103'
REV = 'd9f01b80d45edc3b47b74eb336892ba471c2d74a'
URL = f'https://huggingface.co/datasets/SJTU-Ean/data_261103/resolve/{REV}/dataset.7z'
SIZE = 46745156048
HASH = '4ea39b5889327169bdaf75c002cc5b8e12f636eb9611b26398a7ce1a3a7738cf'


def fetch(start, end):
    req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=60) as response:
        assert response.status==206
        assert response.headers['Content-Range']==f'bytes {start}-{end}/{SIZE}'
        data=response.read()
    assert len(data)==end-start+1
    return data


def main():
    RUN.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    item={'filename':'dataset.7z','destination':str(DATA/'dataset.7z'),
          'url':URL,'size':SIZE,'hash':HASH,'revision':REV,'repo':'SJTU-Ean/data_261103'}
    (RUN/'dataset-source.json').write_text(json.dumps(item,indent=2)+'\n')
    # 7z stores its directory near the end: a sparse file permits early inventory.
    # This sparse metadata file is never treated as a complete archive.
    sparse=DATA/'directory-preview.7z'
    header=fetch(0,31)
    assert header[:6]==b'7z\xbc\xaf\x27\x1c'
    offset,length,crc=struct.unpack('<QQI',header[12:32])
    tail_start=max(32,SIZE-16*1024*1024)
    tail=fetch(tail_start,SIZE-1)
    with sparse.open('wb') as f:
        f.write(header);f.seek(tail_start);f.write(tail)
    result=subprocess.run([str(WORK/'bin/7z'),'l','-slt',str(sparse)],capture_output=True,text=True)
    (RUN/'archive-listing.txt').write_text(result.stdout)
    (RUN/'archive-preview-status.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'returncode':result.returncode,'stderr':result.stderr,'next_header_offset':offset,'next_header_size':length,'sparse_preview':str(sparse)},indent=2)+'\n')
    print(json.dumps({'inventory_returncode':result.returncode,'listing_bytes':len(result.stdout)}),flush=True)
    sys.path.insert(0,str(WORK/'control'))
    from download_parallel import ranged
    status=ranged(item,24)
    (RUN/'download-complete.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':main()
