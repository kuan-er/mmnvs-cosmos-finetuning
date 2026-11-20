"""Inspect the first sequence early, accepting extracted files only after CRC checks."""
from pathlib import Path
import json
import shutil
import subprocess
import time
import zlib

ROOT=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
RUN=ROOT/'experiments/data_261103_20261105'
DATA=ROOT/'data/data_261103'
CHUNK=64*1024*1024

def main():
    records={}
    for block in (RUN/'archive-listing.txt').read_text().split('\n\n'):
        d=dict(s.split(' = ',1) for s in block.splitlines() if ' = ' in s)
        if d.get('Path','').startswith('dataset/'):records[d['Path']]=d
    seq='dataset/sequence_0000'
    names=[seq+'/calib/000000.txt',seq+'/intrinsics/000000.json',seq+'/metadata.json',seq+'/timestamps.txt']
    names+=sorted(k for k in records if k.startswith(seq+'/images/'))[:1]
    names+=sorted(k for k in records if k.startswith(seq+'/poses/'))[:1]
    names+=sorted(k for k in records if k.startswith(seq+'/points/'))[:1]
    dest=RUN/'early-preview'
    for attempt in range(30):
        copied=0
        with (DATA/'directory-preview.7z').open('r+b') as output:
            for i in range(80):
                p=DATA/'dataset.7z.parts'/f'{i:05d}.part'
                if not p.exists() or p.stat().st_size!=CHUNK:break
                output.seek(32 if False else i*CHUNK)
                with p.open('rb') as source:shutil.copyfileobj(source,output,8*1024*1024)
                copied+=CHUNK
        if copied:
            proc=subprocess.run([str(ROOT/'bin/7z'),'x',str(DATA/'directory-preview.7z'),'-o'+str(dest),'-y',*names],capture_output=True,text=True)
            checked={}
            for name in names:
                p=dest/name
                if p.is_file():
                    data=p.read_bytes();crc=f'{zlib.crc32(data)&0xffffffff:08X}'
                    checked[name]={'bytes':len(data),'crc32':crc,'passed':crc==records[name].get('CRC') and len(data)==int(records[name]['Size'])}
            report={'prefix_bytes':copied,'returncode':proc.returncode,'files':checked,'time':time.time()}
            (RUN/'early-preview-status.json').write_text(json.dumps(report,indent=2)+'\n')
            if len(checked)==len(names) and all(x['passed'] for x in checked.values()):
                print(json.dumps(report),flush=True);return
        time.sleep(30)
    raise RuntimeError('Metadata prefix is not yet available; use full archive when download completes')

if __name__=='__main__':main()
