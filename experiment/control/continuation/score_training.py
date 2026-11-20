"""Score training-set generations and render matched three-column videos."""
from pathlib import Path
import json
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from evaluate_metrics import measure
from train_lora_core import load_rgb
from evaluate_checkpoint import record, save_video

R = Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105')
E = R / 'train_evaluation'


def main():
    cv2.setNumThreads(2)
    plan = json.loads((E / 'evaluation-plan.json').read_text())
    manifest = json.loads((R / 'dataset_manifest.json').read_text())
    clips = {c['name']: c for c in manifest['clips']}
    result = {'scope': 'Clips actually included in training, not held-out generalization.',
              'plan': plan, 'metric_input': 'Lossless uint8 model output before MP4 encoding; no ground-truth replacement.',
              'headline_frames': 'Non-anchor frames only, excluding indices divisible by 5.', 'variants': {}}
    gt = {}
    for name in plan['generation_clips']:
        clip = clips[name]
        frames = np.stack([load_rgb(R / 'prepared' / clip['sequence'] / 'images' / f'{fid}.jpg', 352, 640)
                           for fid in clip['ids']])
        gt[name] = (frames * 255).round().astype(np.uint8)
        save_video(E / 'ground_truth' / name, gt[name], 5)
    for step in plan['checkpoint_steps']:
        rows, losses, sources, reloads = [], [], [], []
        for seed in plan['seeds']:
            directory = E / f'full{step}' / f'seed{seed}'
            complete = json.loads((directory / 'complete.json').read_text())
            assert complete['state'] == 'completed' and complete['generated_videos'] == 6 and complete['parameter_updates'] == 0
            sources.append(complete['checkpoint'])
            reloads.append(json.loads((directory / 'reload-verification.json').read_text()))
            losses.extend(json.loads((directory / 'train-denoising-part.json').read_text())['per_sequence'])
            for name in plan['generation_clips']:
                measured = measure(np.load(directory / name / 'frames.npy', mmap_mode='r'), gt[name])
                rows.append({'clip': name, 'seed': seed, **measured})
        assert len(losses) == len(plan['denoising_clips']) and {r['clip'] for r in losses} == set(plan['denoising_clips'])
        result['variants'][f'full{step}'] = {'per_clip_seed': rows,
            'mean': {key: float(np.mean([row['summary'][key] for row in rows])) for key in ['psnr_db', 'ssim', 'mae_255']},
            'train_denoising': {'per_sequence': losses, 'mean_loss': float(np.mean([r['mean_loss'] for r in losses]))},
            'validation_reload': reloads, 'checkpoint_sources': sources}
        print(json.dumps({'step': step, 'mean': result['variants'][f'full{step}']['mean']}), flush=True)
    old = json.loads((R / 'evaluation/continuation-metrics.json').read_text())
    result['held_out_test_reference'] = {f'full{step}': {
        'mean': old['variants'][name]['mean'], 'test_denoising_mean': old['variants'][name]['test_denoising_mean']}
        for step, name in [(175, 'continued_best175'), (1805, 'continued_last1805')]}
    comparison = E / 'comparisons'
    comparison.mkdir(exist_ok=True)
    for name in plan['generation_clips']:
        arrays = [gt[name]] + [np.load(E / f'full{step}' / 'seed42' / name / 'frames.npy', mmap_mode='r') for step in plan['checkpoint_steps']]
        labels = ['Training clip: observed RGB', 'Full DiT step 175', 'Full DiT step 1805']
        def canvas(index):
            cells = []
            for label, frames in zip(labels, arrays):
                cell = np.zeros((384, 640, 3), dtype=np.uint8)
                cell[32:] = frames[index]
                cv2.putText(cell, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
                cells.append(cell)
            return np.concatenate(cells, axis=1)
        with imageio.get_writer(comparison / (name + '.mp4'), fps=5, codec='libx264', quality=8, macro_block_size=1,
                                ffmpeg_params=['-pix_fmt', 'yuv420p', '-movflags', '+faststart']) as writer:
            for i in range(65):
                writer.append_data(canvas(i))
        contact = np.concatenate([cv2.resize(canvas(i), (960, 192)) for i in [7, 22, 37, 52]], axis=0)
        assert cv2.imwrite(str(comparison / (name + '.jpg')), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))
    result['completed_at'] = time.time()
    record(E / 'metrics.json', result)
    record(E / 'complete.json', {'state': 'completed', 'time': time.time(), 'generated_videos': 24, 'comparison_videos': 6,
                               'parameter_updates': 0, 'means': {k: v['mean'] for k, v in result['variants'].items()}})
    print((E / 'complete.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
