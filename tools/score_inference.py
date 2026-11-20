"""Measure and render outputs from infer_checkpoint.py; CPU-only operation."""
from pathlib import Path
import argparse
import json
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiment/control'))
from evaluate_metrics import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    args = parser.parse_args()
    root = args.evaluation
    complete = json.loads((root/'complete.json').read_text())
    assert complete['state'] == 'completed'
    plan = json.loads((root/'evaluation-plan.json').read_text())
    assert not (root/'metrics.json').exists(), 'Scoring already exists; preserve the existing result'
    cv2.setNumThreads(2)
    rows = []
    comparisons = root/'comparisons'
    comparisons.mkdir(exist_ok=True)
    for clip in plan['generation_clips']:
        gt = np.load(root/'ground_truth'/clip/'frames.npy', mmap_mode='r')
        for seed in plan['seeds']:
            frames = np.load(root/clip/f'seed{seed}'/'frames.npy', mmap_mode='r')
            assert gt.shape == frames.shape == (65,352,640,3)
            rows.append({'clip': clip, 'seed': seed, **measure(frames, gt)})
        frames = np.load(root/clip/'seed42/frames.npy', mmap_mode='r')
        def canvas(i):
            result = np.zeros((384,1280,3), dtype=np.uint8)
            result[32:,:640] = gt[i]
            result[32:,640:] = frames[i]
            cv2.putText(result, 'Observed RGB', (12,23), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(result, f"Full DiT step {complete['checkpoint']['step']} | seed 42", (652,23),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 1, cv2.LINE_AA)
            return result
        with imageio.get_writer(comparisons/(clip+'.mp4'), fps=5, codec='libx264', quality=8,
                                macro_block_size=1, ffmpeg_params=['-movflags','+faststart']) as writer:
            for i in range(65):
                writer.append_data(canvas(i))
        contact = np.concatenate([cv2.resize(canvas(i),(640,192)) for i in [7,22,37,52]], axis=0)
        assert cv2.imwrite(str(comparisons/(clip+'.jpg')), cv2.cvtColor(contact,cv2.COLOR_RGB2BGR))
    result = {'scope': complete['scope'], 'split': plan['split'], 'checkpoint': complete['checkpoint'],
              'headline_frames': 'Non-anchor frames only, excluding indices divisible by 5.',
              'per_clip_seed': rows,
              'mean': {key: float(np.mean([r['summary'][key] for r in rows])) for key in ['psnr_db','ssim','mae_255']}}
    temporary = root/'metrics.tmp'
    temporary.write_text(json.dumps(result,indent=2)+'\n')
    temporary.replace(root/'metrics.json')
    print(json.dumps(result['mean'],indent=2))


if __name__ == '__main__':
    main()
