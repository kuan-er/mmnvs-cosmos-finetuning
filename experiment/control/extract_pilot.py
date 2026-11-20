"""Extract sequence_0000 from a downloaded prefix, accepting only verified CRCs."""
from pathlib import Path
import json
import shutil
import subprocess
import time
import zlib

W=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
R=W/'experiments/data_261103_20261105';D=W/'data/data_261103';CHUNK=64*1024**2
records={}
for block in (R/'archive-listing.txt').read_text().split('\n\n'):
    d=dict(s.split(' = ',1) for s in block.splitlines() if ' = ' in s)
    p=d.get('Path','')
    if p.startswith('dataset/sequence_0000/') and int(d.get('Size','0') or 0)>0 and ('/preview/' not in p and '/velocities/' not in p):
        records[p]=d
include=R/'pilot-files.txt';include.write_text('\n'.join(records)+'\n')
copied=0
with (D/'directory-preview.7z').open('r+b') as output:
    for i in range(80):
        part=D/'dataset.7z.parts'/f'{i:05d}.part'
        if not part.exists() or part.stat().st_size!=CHUNK:break
        output.seek(i*CHUNK)
        with part.open('rb') as source:shutil.copyfileobj(source,output,8*1024**2)
        copied+=CHUNK
dest=R/'pilot-raw'
with (R/'pilot-extract.log').open('w') as log:
    result=subprocess.run([str(W/'bin/7z'),'x',str(D/'directory-preview.7z'),'-o'+str(dest),'-y','-aoa','-i@'+str(include)],stdout=log,stderr=subprocess.STDOUT)
invalid=[]
for name,d in records.items():
    p=dest/name
    if not p.is_file() or p.stat().st_size!=int(d['Size']):invalid.append(name);continue
    if f'{zlib.crc32(p.read_bytes())&0xffffffff:08X}'!=d['CRC']:invalid.append(name)
report={'prefix_bytes':copied,'expected_files':len(records),'invalid_count':len(invalid),
        'invalid_examples':invalid[:5],'passed':not invalid,'sevenzip_returncode':result.returncode,'time':time.time()}
(R/'pilot-extract-status.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
