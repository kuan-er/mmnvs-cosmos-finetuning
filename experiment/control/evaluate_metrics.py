"""Compare lossless held-out generations and VAE reconstruction against real RGB."""
from pathlib import Path
import json
import time

import cv2
import numpy as np
import imageio.v2 as imageio

R=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105')
E=R/'evaluation'


def ssim(a,b):
    a,b=a.astype(np.float64),b.astype(np.float64)
    blur=lambda x:cv2.GaussianBlur(x,(11,11),1.5)[5:-5,5:-5]
    ma,mb=blur(a),blur(b);va,vb=blur(a*a)-ma*ma,blur(b*b)-mb*mb;cov=blur(a*b)-ma*mb
    c1,c2=(.01*255)**2,(.03*255)**2
    return float((((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))).mean())


def measure(frames,gt):
    indexes=[i for i in range(len(gt)) if i%5!=0]
    rows=[]
    for i in indexes:
        diff=frames[i].astype(np.float32)-gt[i].astype(np.float32)
        rows.append({'frame':i,'psnr_db':float(10*np.log10(255**2/max(float(np.mean(diff*diff)),1e-12))),
                     'ssim':ssim(frames[i],gt[i]),'mae_255':float(np.abs(diff).mean())})
    return {'summary':{k:float(np.mean([r[k] for r in rows])) for k in ['psnr_db','ssim','mae_255']},'per_frame':rows}


def main():
    cv2.setNumThreads(2)
    plans={v:json.loads((E/v/'evaluation-plan.json').read_text()) for v in ['base','lora','full']}
    assert plans['base']==plans['lora']==plans['full']
    result={'scope':'Held-out same-domain conditional RGB/LiDAR generation; not unconstrained text-to-video or proven novel-scene generalization.',
            'metric_input':'Lossless uint8 model outputs before MP4 encoding, no real-frame substitution.',
            'headline_frames':'Non-anchor frames only: exclude first frame and every 5th frame (1 Hz observed RGB anchors).',
            'seeds':[42,123],'sampling_steps':35,'variants':{},'time':time.time()}
    for variant in ['base','lora','full','vae']:
        rows=[]
        for clip in plans['base']['generation_clips']:
            gt=np.load(E/'ground_truth'/clip/'frames.npy',mmap_mode='r')
            for seed in ([42,123] if variant!='vae' else [None]):
                directory=E/variant/clip
                if seed is not None:directory=directory/f'seed{seed}'
                measured=measure(np.load(directory/'frames.npy',mmap_mode='r'),gt)
                rows.append({'clip':clip,'seed':seed,**measured})
        result['variants'][variant]={'per_clip_seed':rows,'mean':{k:float(np.mean([r['summary'][k] for r in rows])) for k in ['psnr_db','ssim','mae_255']}}
        if variant!='vae':result['variants'][variant]['test_denoising']=json.loads((E/variant/'test-denoising.json').read_text())
    (E/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    comparison=E/'comparisons';comparison.mkdir(exist_ok=True)
    for clip in plans['base']['generation_clips']:
        variants=[np.load(E/'ground_truth'/clip/'frames.npy',mmap_mode='r')]+[
            np.load(E/v/clip/'seed42/frames.npy',mmap_mode='r') for v in ['base','lora','full']]
        labels=['Observed RGB','Pretrained','LoRA step 714','Full DiT step 63']
        def canvas(i):
            cells=[]
            for label,frames in zip(labels,variants):
                cell=np.zeros((384,640,3),dtype=np.uint8);cell[32:]=frames[i]
                cv2.putText(cell,label,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA);cells.append(cell)
            return np.concatenate([np.concatenate(cells[:2],axis=1),np.concatenate(cells[2:],axis=1)],axis=0)
        with imageio.get_writer(comparison/(clip+'.mp4'),fps=5,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-movflags','+faststart']) as writer:
            for i in range(65):writer.append_data(canvas(i))
        contact=np.concatenate([cv2.resize(canvas(i),(640,384)) for i in [7,22,37,52]],axis=0)
        cv2.imwrite(str(comparison/(clip+'.jpg')),cv2.cvtColor(contact,cv2.COLOR_RGB2BGR))
    print(json.dumps({v:r['mean'] for v,r in result['variants'].items()}),flush=True)


if __name__=='__main__':main()
