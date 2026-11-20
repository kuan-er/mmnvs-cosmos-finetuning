"""One persistent GPU worker for all assigned aligned LiDAR frames."""
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np
from predict_dense_depth import main as predict_depth

R=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105')
parser=argparse.ArgumentParser();parser.add_argument('--rank',type=int,default=0)
parser.add_argument('--world',type=int,default=8);parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
root=R/('pilot-prepared' if args.pilot else 'prepared')
paths=sorted(root.glob('sequence_*/images/*.jpg'))
if not args.pilot:
    manifest=json.loads((R/'dataset_manifest.json').read_text())
    assert manifest.get('projection_preflight_passed'), 'Require pose quality and projection audit before depth processing'
    needed={(clip['sequence'],fid) for clip in manifest['clips'] for fid in clip['ids']}
    paths=[p for p in paths if (p.parent.parent.name,p.stem) in needed]
assigned=paths[args.rank::args.world]
started=time.time()
for i,image in enumerate(assigned):
    seq=image.parent.parent;out=seq/'depth'/f'{image.stem}_pred_depth.npy'
    if out.exists():
        a=np.load(out)
        if a.shape==(352,640) and ((np.isfinite(a))&(a>0)).any():continue
        raise RuntimeError(f'Invalid existing depth: {out}')
    tmp=out.with_name(out.stem+'.partial.npy')
    predict_depth(['--points-bin',str(seq/'velodyne'/f'{image.stem}.bin'),
                   '--calib-txt',str(seq/'calib'/f'{image.stem}.txt'),
                   '--image-size','352','640','--points-format','vod7','--prediction-model','kernel',
                   '--backend','torch','--device','cuda:0','--intrinsics-source','calib',
                   '--intrinsics-source-image-size','1080','1920','--num-workers','0','--no-progress','--output',str(tmp)])
    a=np.load(tmp);assert a.shape==(352,640) and ((np.isfinite(a))&(a>0)).any(),str(tmp)
    tmp.replace(out)
    for suffix in ['_variance.npy','_valid.npy']:
        sidecar=tmp.with_name(tmp.stem+suffix)
        if sidecar.exists():sidecar.replace(out.with_name(out.stem+suffix))
    if (i+1)%20==0 or (args.pilot and i<4):
        print(json.dumps({'rank':args.rank,'done':i+1,'total':len(assigned),'seconds':time.time()-started}),flush=True)
print(json.dumps({'rank':args.rank,'state':'completed','assigned':len(assigned),'seconds':time.time()-started}),flush=True)
