"""Audit raw FAST-LIO motion before repairing a failed preprocessing run."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
from multimodal_nvs.data.prepare_bench2drive_sequence import parse_time_id,standard_pose_matrix

R=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105')


def one(seq):
    metadata=json.loads((seq/'prepare_metadata.json').read_text())
    raw=Path(metadata['raw_sequence']);paths=sorted((raw/'poses').glob('*.npz'))
    times=np.array([parse_time_id(p.stem) for p in paths]);poses=np.stack([standard_pose_matrix(p) for p in paths])
    dt=np.diff(times);assert np.all(dt>0)
    positions=poses[:,:3,3];distances=np.linalg.norm(np.diff(positions,axis=0),axis=1);speed=distances/dt
    angles=[]
    for a,b in zip(poses[:-1,:3,:3],poses[1:,:3,:3]):
        angles.append(np.degrees(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1))))
    angular=np.array(angles)/dt
    # Generous guard for an indoor model-road robot, judged before any model loss.
    reasons=[]
    if np.quantile(speed,.95)>5:reasons.append('raw_pose_p95_speed_gt_5_mps')
    if speed.max()>10:reasons.append('raw_pose_max_speed_gt_10_mps')
    return {'sequence':seq.name,'raw_pose_count':len(paths),'raw_first_pose_path':str(paths[0]),
            'raw_first_pose_xyz_m':positions[0].tolist(),'raw_last_pose_xyz_m':positions[-1].tolist(),
            'span_seconds':float(times[-1]-times[0]),'path_length_m':float(distances.sum()),
            'speed_mps':dict(zip(['min','median','p95','p99','max'],np.quantile(speed,[0,.5,.95,.99,1]).tolist())),
            'angular_speed_degps':dict(zip(['median','p95','max'],np.quantile(angular,[.5,.95,1]).tolist())),
            'exclude':bool(reasons),'reasons':reasons}


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,sorted((R/'prepared').glob('sequence_*'))))
    result={'checked_at':time.time(),'source':'Original archive pose NPZ matrices, transposed into standard SE(3) convention; no model output used.',
            'thresholds':{'p95_speed_mps':5,'max_speed_mps':10},'sequences':rows,
            'excluded_sequences':[r['sequence'] for r in rows if r['exclude']],
            'accepted_sequences':[r['sequence'] for r in rows if not r['exclude']]}
    p=R/'raw-pose-quality-audit.json';p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
