"""Prepare observed 5 Hz RGB targets with timestamp-aligned causal LiDAR.

The archive's camera_frequency field is stale (1). Actual RGB observations are
irregular at roughly 6.5 Hz. A monotone, unique matching to a nominal 5 Hz grid
retains real observations only; timestamp jitter is explicitly recorded.
"""
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time

import cv2
import numpy as np

from multimodal_nvs.data.prepare_bench2drive_sequence import (
    load_rgb_npz, parse_time_id, pose_at_time, standard_pose_matrix,
    validate_se3, write_calib,
)

WORK = Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
RUN = WORK/'experiments/data_261103_20261105'
DATA = WORK/'data/data_261103'
FRAMES, FPS, HEIGHT, WIDTH = 65, 5, 352, 640
EXPECTED_RAW = np.array([[.8660254,0,.5,-40.804],[0,-1,0,-9.954],
                         [.5,0,-.8660254,-49.486],[0,0,0,1]])
# Preserve the previously checked camera-body -> OpenCV optical convention.
BODY_TO_OPTICAL = np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]])


def record(path, value, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=None if compact else 2)+'\n');tmp.replace(path)


def status(stage, **extra):
    record(RUN/'prepare-status.json', {'stage':stage, 'pid':os.getpid(), 'time':time.time(), **extra})


def monotone_match(times, grid, tolerance=.106):
    """Minimum squared-error assignment, with strictly increasing source IDs."""
    error = np.abs(grid[:,None]-times[None,:])
    cost = np.where(error <= tolerance, error**2, np.inf)
    previous = cost[0].copy()
    back = np.full(cost.shape, -1, dtype=int)
    for i in range(1, len(grid)):
        best, index = np.inf, -1
        current = np.full(len(times), np.inf)
        for j in range(len(times)):
            if j and previous[j-1] < best:
                best, index = previous[j-1], j-1
            current[j] = cost[i,j]+best
            back[i,j] = index
        previous = current
    last = int(np.argmin(previous))
    if not np.isfinite(previous[last]):
        raise ValueError('No unique observation assignment within 106 ms')
    selected = [last]
    for i in range(len(grid)-1, 0, -1):selected.append(int(back[i,selected[-1]]))
    selected = np.array(selected[::-1])
    assert np.all(np.diff(selected)>0)
    return selected, error[np.arange(len(grid)),selected]


def calibration(raw):
    values = (raw/'calib/000000.txt').read_text().split(':',1)[1].strip().strip('[]')
    body = np.fromstring(values, sep=' ').reshape(4,4)
    # A different raw convention needs a fresh calibration audit, never guessing.
    if not np.allclose(body,EXPECTED_RAW,atol=1e-6):
        raise ValueError(f'Unreviewed extrinsic calibration: {raw.name}')
    body = body.copy();body[:3,3] /= 1000.
    transform = validate_se3(BODY_TO_OPTICAL @ body, 'T_camera_lidar')
    intr = json.loads((raw/'intrinsics/000000.json').read_text())
    K = np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]],dtype=float)
    assert np.allclose(K, [[1920,0,960],[0,1080,540],[0,0,1]])
    return K, transform


def prepare_one(raw, prepared_root):
    out = prepared_root/raw.name
    if (out/'prepare_metadata.json').exists():
        return json.loads((out/'prepare_metadata.json').read_text())
    image_paths = sorted((raw/'images').glob('*.npz'))
    point_paths = sorted((raw/'points').glob('*.bin'))
    pose_paths = sorted((raw/'poses').glob('*.npz'))
    pose_times = np.array([parse_time_id(p.stem) for p in pose_paths])
    poses = [standard_pose_matrix(p) for p in pose_paths]
    assert np.all(np.diff(pose_times)>0)
    # Causal LiDAR only, without pose extrapolation at either end.
    point_paths = [p for p in point_paths if pose_times[0] <= parse_time_id(p.stem) <= pose_times[-1]]
    point_times = np.array([parse_time_id(p.stem) for p in point_paths])
    image_paths = [p for p in image_paths if point_times[0] <= parse_time_id(p.stem) <= min(point_times[-1]+.1,pose_times[-1])]
    times = np.array([parse_time_id(p.stem) for p in image_paths])
    if len(times)<FRAMES or times[-1]-times[0] < (FRAMES-1)/FPS:
        return {'sequence':raw.name,'excluded':True,'reason':'less than 12.8 seconds of observed RGB overlap','observed_frames':len(times)}
    grid = times[0] + np.arange(int((times[-1]-times[0])*FPS)+1)/FPS
    selected, errors = monotone_match(times,grid)
    K, T_camera_lidar = calibration(raw)
    T_lidar_camera = np.linalg.inv(T_camera_lidar)
    for directory in ['images','poses','velodyne','calib','depth']:(out/directory).mkdir(parents=True,exist_ok=True)
    rows = []
    for i, rgb_index in enumerate(selected):
        image_path = image_paths[rgb_index];rgb_time = times[rgb_index];fid=f'{i:06d}'
        point_index = int(np.searchsorted(point_times,rgb_time,side='right')-1)
        point_time = point_times[point_index];lag=rgb_time-point_time
        assert 0 <= lag <= .12, (raw.name,fid,lag)
        pose_rgb = pose_at_time(rgb_time,pose_times,poses)[0]
        pose_point = pose_at_time(point_time,pose_times,poses)[0]
        cloud = np.fromfile(point_paths[point_index],dtype=np.float32).reshape(-1,7)
        assert len(cloud)>0 and np.isfinite(cloud[:,:3]).all()
        relative = np.linalg.inv(pose_rgb) @ pose_point
        cloud[:,:3] = cloud[:,:3] @ relative[:3,:3].T + relative[:3,3]
        cloud.tofile(out/'velodyne'/f'{fid}.bin')
        camera_pose = pose_rgb @ T_lidar_camera
        # The existing reader expects each line to contain a complete JSON object.
        record(out/'poses'/f'{fid}.json', {'mapToCamera':camera_pose.reshape(-1).tolist()}, compact=True)
        write_calib(out/'calib'/f'{fid}.txt',K,T_camera_lidar)
        image = load_rgb_npz(image_path)
        assert image.shape==(1080,1920,3)
        pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
        assert cv2.imwrite(str(out/'images'/f'{fid}.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
        rows.append({'id':fid,'rgb_source':str(image_path),'rgb_time':float(rgb_time),'grid_time':float(grid[i]),
                     'grid_error_ms':float((rgb_time-grid[i])*1000), 'rgb_pixel_sha256':pixel_hash,
                     'point_source':str(point_paths[point_index]),'point_time':float(point_time),
                     'causal_lidar_lag_ms':float(lag*1000)})
    record(out/'alignment.json',rows)
    with (out/'alignment.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    result={'sequence':raw.name,'frames':len(selected),'observed_frames':len(times),'raw_sequence':str(raw),
            'nominal_fps':FPS,'image_size':[1080,1920], 'max_grid_error_ms':float(errors.max()*1000),
            'max_causal_lidar_lag_ms':max(r['causal_lidar_lag_ms'] for r in rows),
            'pose_output':'OpenCV camera-to-world at the actual RGB timestamp',
            'point_alignment':'most recent LiDAR scan, rigid ego-motion compensation to RGB timestamp; no future RGB/LiDAR',
            'target_policy':'unique observed real RGB only; no synthetic or repeated RGB frames',
            'K':K.tolist(),'T_camera_lidar':T_camera_lidar.tolist(),
            'calibration_note':'Raw mm translation converted to meters and camera-body axes to optical; same checked convention as prior dataset. Distortion unavailable.',
            'raw_metadata':json.loads((raw/'metadata.json').read_text())}
    record(out/'prepare_metadata.json',result)
    print(json.dumps({'prepared':raw.name,'frames':len(selected),'max_jitter_ms':result['max_grid_error_ms']}),flush=True)
    return result


def split_for(sequence):
    number=int(sequence[-4:])
    return 'test' if number>=58 else 'validation' if number>=48 else 'train'


def manifest(prepared, reports):
    eligible=[r for r in reports if not r.get('excluded')]
    split_sequences={s:[r['sequence'] for r in eligible if split_for(r['sequence'])==s] for s in ['train','validation','test']}
    clips=[];hashes={};pixel_splits={};duplicates=[]
    for r in eligible:
        seq=r['sequence'];s=split_for(seq);root=prepared/seq
        rows=json.loads((root/'alignment.json').read_text());ids=[row['id'] for row in rows]
        hashes[seq]=hashlib.sha256((root/'prepare_metadata.json').read_bytes()).hexdigest()
        for row in rows:
            key=row['rgb_pixel_sha256']
            if key in pixel_splits and pixel_splits[key]['split']!=s:
                duplicates.append([pixel_splits[key],{'split':s,'sequence':seq,'id':row['id']}])
            pixel_splits[key]={'split':s,'sequence':seq,'id':row['id']}
        starts=list(range(0,len(ids)-FRAMES+1,4)) if s=='train' else [(len(ids)-FRAMES)//2]
        for start in starts:
            chosen=ids[start:start+FRAMES]
            clips.append({'split':s,'sequence':seq,'ids':chosen,'name':f'{s}_{seq}_{chosen[0]}_{chosen[-1]}'})
    assert not duplicates, f'Exact RGB pixels cross split boundaries: {duplicates[:2]}'
    assert all(split_sequences.values())
    assert not any(set(split_sequences[a])&set(split_sequences[b]) for a,b in [('train','validation'),('train','test'),('validation','test')])
    result={'clips':clips,'height':HEIGHT,'width':WIDTH,'frames':FRAMES,'fps':FPS,'model_frames':FRAMES,
            'rgb_hz':1.,'lidar_depth_max':10.,'online_trajectory':False,'single_sequence_all_clips':None,
            'conditioning_contract':'rgb_anchor_plus_per_frame_lidar_v1','prepared_sha256':hashes,
            'split_sequences':split_sequences,'excluded_sequences':[r for r in reports if r.get('excluded')],
            'target_policy':'unique observed real RGB; nearest nominal 5 Hz grid with <=106 ms recorded jitter',
            'geometry_policy':'causal 1 Hz observed RGB anchors; per-target rigidly aligned most recent real LiDAR scan',
            'split_policy':'Whole sequences: IDs 0000..0047 train; 0048..0056 validation; 0058..0098 test. Timestamp reset before 0058 suggests a separate recording; session identity is inferred, not independently confirmed.',
            'limitation':'Held-out sequences from the same model-road domain; this does not establish unseen-scene generalization. RGB sampling jitter up to 106 ms and unknown lens distortion remain.',
            'duplicate_pixel_cross_split_count':len(duplicates),'source_revision':'d9f01b80d45edc3b47b74eb336892ba471c2d74a'}
    record(RUN/'dataset_manifest.json',result)
    record(RUN/'data-audit.json',{'sequences':reports,'splits':split_sequences,
                                'clip_counts':{s:sum(c['split']==s for c in clips) for s in split_sequences},
                                'rgb_pixel_cross_split_duplicates':duplicates,'passed':True})
    return result


def extract():
    complete=RUN/'extraction-complete.json';raw=DATA/'extracted'
    if complete.exists():return raw/'dataset'
    download=json.loads((RUN/'download-complete.json').read_text())
    assert download['state']=='completed' and download['hash']=='4ea39b5889327169bdaf75c002cc5b8e12f636eb9611b26398a7ce1a3a7738cf'
    names=[]
    for block in (RUN/'archive-listing.txt').read_text().split('\n\n'):
        d=dict(line.split(' = ',1) for line in block.splitlines() if ' = ' in line)
        name=d.get('Path','')
        if not name.startswith('dataset/') or d.get('Folder')=='+':continue
        parts=PurePosixPath(name).parts
        assert '..' not in parts and not PurePosixPath(name).is_absolute()
        if any('/'+x+'/' in name for x in ['images','points','poses','calib','intrinsics']) or name.endswith('/metadata.json'):
            names.append(name)
    include=RUN/'extract-files.txt';include.write_text('\n'.join(names)+'\n')
    status('extracting',files=len(names))
    raw.mkdir(parents=True,exist_ok=True)
    with (RUN/'extract.log').open('a') as log:
        subprocess.run([str(WORK/'bin/7z'),'x',str(DATA/'dataset.7z'),'-o'+str(raw),'-aoa','-y','-i@'+str(include)],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert all((raw/name).is_file() for name in names)
    record(complete,{'files':len(names),'returncode':0,'archive_sha256':download['hash'],'time':time.time()})
    return raw/'dataset'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot-raw',type=Path);args=parser.parse_args()
    cv2.setNumThreads(1)
    if args.pilot_raw:
        print(json.dumps(prepare_one(args.pilot_raw,RUN/'pilot-prepared'),indent=2));return
    raw=extract();status('preparing_observed_rgb')
    sequences=sorted(raw.glob('sequence_*'));assert len(sequences)==89,len(sequences)
    with ThreadPoolExecutor(max_workers=8) as executor:
        reports=list(executor.map(lambda seq:prepare_one(seq,RUN/'prepared'),sequences))
    result=manifest(RUN/'prepared',reports)
    status('prepared',sequences=len(reports),clips=len(result['clips']),split_counts={s:len(v) for s,v in result['split_sequences'].items()})


if __name__=='__main__':
    try:main()
    except Exception as error:
        status('failed',error=repr(error));raise
