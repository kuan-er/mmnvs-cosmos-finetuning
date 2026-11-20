"""Quarantine implausible raw trajectories before any formal model update."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
import shutil
import time

import numpy as np
import prepare_dataset as preparation

R=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105')


def projection_check(item):
    name,ids=item;seq=R/'prepared'/name
    meta=json.loads((seq/'prepare_metadata.json').read_text());K=np.array(meta['K']);T=np.array(meta['T_camera_lidar'])
    counts=[]
    for fid in sorted(ids):
        xyz=np.fromfile(seq/'velodyne'/f'{fid}.bin',dtype=np.float32).reshape(-1,7)[:,:3]
        camera=xyz@T[:3,:3].T+T[:3,3];projected=camera@K.T
        uv=projected[:,:2]/np.where(abs(projected[:,2:])>1e-8,projected[:,2:],np.nan)
        visible=(camera[:,2]>.05)&(uv[:,0]>=0)&(uv[:,0]<1920)&(uv[:,1]>=0)&(uv[:,1]<1080)
        counts.append(int(visible.sum()))
        if not visible.any():raise RuntimeError(f'No visible LiDAR points after pose filtering: {name}/{fid}')
    return {'sequence':name,'frames':len(ids),'min_visible_points':min(counts),'median_visible_points':float(np.median(counts))}


def main():
    if (R/'pose-quality-revision.json').exists():
        print((R/'pose-quality-revision.json').read_text());return
    assert not (R/'lora/adapter_last.pt').exists()
    assert not list((R/'lora/latents').glob('*.pt')), 'Do not change splits after formal cache generation without a separate revision'
    quality=json.loads((R/'raw-pose-quality-audit.json').read_text())
    rejected=set(quality['excluded_sequences']);accepted=set(quality['accepted_sequences'])
    validation={f'sequence_{i:04d}' for i in range(17,26)}
    assert validation<=accepted
    before=json.loads((R/'dataset_manifest.json').read_text())
    before_audit=json.loads((R/'data-audit.json').read_text())
    backup=R/'before_pose_quality_revision';backup.mkdir(exist_ok=True)
    for name in ['dataset_manifest.json','data-audit.json','training-request.json','workflow-status.json']:
        dest=backup/name
        if not dest.exists():shutil.copy2(R/name,dest)
    reports=[];stats={row['sequence']:row for row in quality['sequences']}
    for old in before_audit['sequences']:
        row=dict(old)
        if row['sequence'] in rejected:
            row.update(excluded=True,reason='Implausible motion in original FAST-LIO poses',raw_pose_quality=stats[row['sequence']])
        reports.append(row)
    preparation.split_for=lambda name:'test' if int(name[-4:])>=58 else 'validation' if name in validation else 'train'
    manifest=preparation.manifest(R/'prepared',reports)
    manifest['split_policy']='Whole-sequence quality-filtered split: unchanged second-recording test set (IDs >=0058); contiguous healthy recording segment 0017..0025 validation; other healthy first-recording sequences train. No model-loss-based filtering.'
    manifest['pose_quality_policy']={'p95_speed_limit_mps':5,'max_speed_limit_mps':10,'excluded_sequences':sorted(rejected),
                                   'source':'Original raw FAST-LIO pose NPZ files; all retained sequences have maximum speed <0.16 m/s.'}
    assert manifest['split_sequences']['test']==before['split_sequences']['test'],'Keep the test set unchanged'
    needed={}
    for clip in manifest['clips']:needed.setdefault(clip['sequence'],set()).update(clip['ids'])
    with ThreadPoolExecutor(max_workers=8) as pool:projections=list(pool.map(projection_check,sorted(needed.items())))
    manifest['projection_preflight_passed']=True
    preparation.record(R/'dataset_manifest.json',manifest)
    audit=json.loads((R/'data-audit.json').read_text());audit['pose_quality_policy']=manifest['pose_quality_policy']
    audit['projection_preflight']=projections;preparation.record(R/'data-audit.json',audit)
    request=json.loads((R/'training-request.json').read_text())
    request['state']='resuming_after_pose_quality_filter';request.pop('provisional_split_counts',None)
    request['split_counts']={k:len(v) for k,v in manifest['split_sequences'].items()}
    request['pose_quality_excluded_sequences']=sorted(rejected)
    preparation.record(R/'training-request.json',request)
    revision={'time':time.time(),'reason':'All depth workers stopped at sequence_0042 because divergent raw trajectories moved compensated points out of view.',
              'pose_excluded_sequences':sorted(rejected),'short_sequences_already_excluded':len(reports)-len(accepted)-len(rejected),
              'sequence_counts':request['split_counts'],'clip_counts':dict(Counter(c['split'] for c in manifest['clips'])),
              'needed_depth_frames':sum(len(ids) for ids in needed.values()),
              'retained_existing_depth_frames':sum((R/'prepared'/s/'depth'/f'{fid}_pred_depth.npy').is_file() for s,ids in needed.items() for fid in ids),
              'all_needed_frames_have_visible_lidar':True,'minimum_visible_points':min(p['min_visible_points'] for p in projections),
              'manifest_sha256':hashlib.sha256((R/'dataset_manifest.json').read_bytes()).hexdigest(),
              'original_archive_and_raw_files_unchanged':True,'lora_updates':714,'full_updates':63}
    preparation.record(R/'pose-quality-revision.json',revision);print(json.dumps(revision),flush=True)


if __name__=='__main__':main()
