"""Score the predeclared test videos after training has been stopped."""
from pathlib import Path
import json
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from evaluate_metrics import measure

R=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105')
E=R/'evaluation'
VARIANTS=['continued_best175','continued_last1805']


def record(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    cv2.setNumThreads(2)
    old=json.loads((E/'metrics.json').read_text())
    plan=json.loads((E/'base/evaluation-plan.json').read_text())
    result={k:old[k] for k in ['scope','metric_input','headline_frames','seeds','sampling_steps']}
    result['variants']={name:{'mean':value['mean'],
        'per_clip_seed':[{'clip':row['clip'],'seed':row['seed'],'summary':row['summary']}
                         for row in value['per_clip_seed']],
        **({'test_denoising_mean':value['test_denoising']['mean_loss']} if name!='vae' else {})}
        for name,value in old['variants'].items()}
    for variant in VARIANTS:
        complete=json.loads((E/variant/'complete.json').read_text())
        assert complete['state']=='completed' and complete['generated_videos']==12
        assert json.loads((E/variant/'evaluation-plan.json').read_text())==plan
        rows=[]
        for clip in plan['generation_clips']:
            gt=np.load(E/'ground_truth'/clip/'frames.npy',mmap_mode='r')
            for seed in plan['seeds']:
                measured=measure(np.load(E/variant/clip/f'seed{seed}'/'frames.npy',mmap_mode='r'),gt)
                rows.append({'clip':clip,'seed':seed,'summary':measured['summary']})
        result['variants'][variant]={'per_clip_seed':rows,
            'mean':{key:float(np.mean([row['summary'][key] for row in rows])) for key in ['psnr_db','ssim','mae_255']},
            'test_denoising_mean':json.loads((E/variant/'test-denoising.json').read_text())['mean_loss'],
            'validation_reload':json.loads((E/variant/'reload-verification.json').read_text()),
            'checkpoint':json.loads((E/variant/'checkpoint-source.json').read_text())}
        print(json.dumps({'variant':variant,'mean':result['variants'][variant]['mean']}),flush=True)
    comparison=E/'continuation_comparisons';comparison.mkdir(exist_ok=True)
    labels=['Observed RGB','Full DiT step 63','Full DiT step 175 (validation best)','Full DiT step 1805 (last)']
    for clip in plan['generation_clips']:
        arrays=[np.load(E/'ground_truth'/clip/'frames.npy',mmap_mode='r')]+[
            np.load(E/v/clip/'seed42/frames.npy',mmap_mode='r') for v in ['full',*VARIANTS]]
        def canvas(index):
            cells=[]
            for label,frames in zip(labels,arrays):
                cell=np.zeros((384,640,3),dtype=np.uint8);cell[32:]=frames[index]
                cv2.putText(cell,label,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
                cells.append(cell)
            return np.concatenate([np.concatenate(cells[:2],axis=1),np.concatenate(cells[2:],axis=1)],axis=0)
        with imageio.get_writer(comparison/(clip+'.mp4'),fps=5,codec='libx264',quality=8,macro_block_size=1,
                                ffmpeg_params=['-pix_fmt','yuv420p','-movflags','+faststart']) as writer:
            for i in range(65):writer.append_data(canvas(i))
        contact=np.concatenate([cv2.resize(canvas(i),(640,384)) for i in [7,22,37,52]],axis=0)
        assert cv2.imwrite(str(comparison/(clip+'.jpg')),cv2.cvtColor(contact,cv2.COLOR_RGB2BGR))
    result['completed_at']=time.time()
    record(E/'continuation-metrics.json',result)
    print(json.dumps({'state':'completed','means':{k:v['mean'] for k,v in result['variants'].items()}}),flush=True)


if __name__=='__main__':main()
