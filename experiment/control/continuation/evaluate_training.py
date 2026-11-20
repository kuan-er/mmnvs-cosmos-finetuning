"""Inference-only evaluation of fixed clips that participated in training."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import fcntl
import gc
import hashlib
import json
import socket
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from evaluate_checkpoint import record, save_video
from train_lora_core import DiffusionGen3CModel, load_model_by_config, load_network_model, validate, loss_on_clip
from cosmos_predict1.diffusion.inference.inference_utils import prepare_data_batch

W = Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
R = W / 'experiments/data_261103_20261105'
E = R / 'train_evaluation'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, choices=[175, 1805], required=True)
    parser.add_argument('--seed', type=int, choices=[42, 123], required=True)
    args = parser.parse_args()
    assert socket.gethostname() == 'yzj-bench2dex-yk-gr00t-7--505a816d1735-uut5vzrwz5'
    out = E / f'full{args.step}' / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((E / 'evaluation-plan.json').read_text())
    manifest_path = R / 'dataset_manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == plan['manifest_sha256']
    manifest = json.loads(manifest_path.read_text())
    clips_by_name = {c['name']: c for c in manifest['clips']}
    selected = [clips_by_name[name] for name in plan['generation_clips']]
    denoising = [clips_by_name[name] for name in plan['denoising_clips']]
    assert all(c['split'] == 'train' and c['sequence'] in manifest['split_sequences']['train'] for c in selected + denoising)
    checkpoint = R / 'full_continued_20261106_until_reclaimed/checkpoints' / f'step_{args.step:06d}'
    metadata = json.loads((checkpoint / 'complete.json').read_text())
    assert metadata['step'] == args.step and metadata['manifest_sha256'] == plan['manifest_sha256']
    source = {'path': str(checkpoint), 'step': args.step, 'seed': args.seed,
              'manifest_sha256': plan['manifest_sha256'],
              'plan_sha256': hashlib.sha256((E / 'evaluation-plan.json').read_bytes()).hexdigest(),
              'complete_marker_sha256': hashlib.sha256((checkpoint / 'complete.json').read_bytes()).hexdigest()}
    if (out / 'checkpoint-source.json').exists():
        assert json.loads((out / 'checkpoint-source.json').read_text()) == source
    else:
        record(out / 'checkpoint-source.json', source)
    if (out / 'complete.json').exists():
        print((out / 'complete.json').read_text(), flush=True)
        return
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    dist.init_process_group('nccl')
    record(out / 'status.json', {'state': 'loading', 'time': time.time(), **source})
    model = load_model_by_config('GEN3C_Cosmos_7B', 'cosmos_predict1/diffusion/config/config.py', DiffusionGen3CModel)
    load_network_model(model, str(W / 'models/Gen3C-Cosmos-7B/model.pt'))
    state = {k: torch.empty(v.shape, dtype=torch.float32 if v.is_floating_point() else v.dtype, device='cpu')
             for k, v in model.net.state_dict().items()}
    dcp.load({'training': {'model': state}}, checkpoint_id=checkpoint)
    model.net.load_state_dict(state, strict=True)
    del state
    model.requires_grad_(False)
    model.net.eval()
    objective = SimpleNamespace(height=manifest['height'], width=manifest['width'], model_fps=manifest['fps'])
    validation = [torch.load(R / 'lora/latents' / (c['name'] + '.pt'), weights_only=True)
                  for c in manifest['clips'] if c['split'] == 'validation']
    actual = validate(model, validation, objective)
    del validation
    expected = metadata['metrics']['validation_loss']
    assert np.isclose(actual, expected, rtol=.002, atol=.00005), (actual, expected)
    record(out / 'reload-verification.json', {'passed': True, 'expected': expected, 'actual': actual})
    model.net.eval()
    losses = []
    partition = plan['seeds'].index(args.seed)
    for i, clip in enumerate(denoising):
        if i % len(plan['seeds']) != partition:
            continue
        cached = torch.load(R / 'lora/latents' / (clip['name'] + '.pt'), weights_only=True)
        values = [loss_on_clip(model, model.net, cached, objective, sigma, 29000 + i * 10 + j).item()
                  for j, sigma in enumerate([.1, .5, 2.])]
        losses.append({'clip': clip['name'], 'sequence': clip['sequence'],
                       'sigma_losses': values, 'mean_loss': float(np.mean(values))})
        del cached
    record(out / 'train-denoising-part.json', {'per_sequence': losses, 'partition': partition,
           'sigma_values': [.1, .5, 2.], 'noise_seed_rule': '29000 + clip_index*10 + sigma_index'})
    for clip in selected:
        cached = torch.load(R / 'lora/latents' / (clip['name'] + '.pt'), weights_only=True)
        target = cached['target'].cuda().to(torch.bfloat16)
        geometry = cached['geometry'].cuda().to(torch.bfloat16)
        seed_latent = torch.zeros_like(target)
        seed_latent[:, :, :1] = target[:, :, :1]
        directory = out / clip['name']
        directory.mkdir(exist_ok=True)
        batch = prepare_data_batch(height=352, width=640, num_frames=65, fps=5,
            prompt_embedding=torch.zeros(1, 512, 1024, device='cuda', dtype=torch.bfloat16))
        batch['precomputed_condition_pose_latent'] = geometry
        record(out / 'status.json', {'state': 'generating', 'clip': clip['name'], 'seed': args.seed, 'time': time.time()})
        begin = time.perf_counter()
        latent = model.generate_samples_from_batch(batch, guidance=0., seed=args.seed,
            state_shape=tuple(target.shape[1:]), n_sample=1, num_steps=35,
            condition_latent=seed_latent, num_condition_t=1, condition_augment_sigma=.0001)
        torch.cuda.synchronize()
        assert torch.isfinite(latent).all()
        torch.save(latent.cpu(), directory / 'generated_latent.pt')
        record(directory / 'sampling.json', {'seconds': time.perf_counter() - begin,
            'seed': args.seed, 'steps': 35, 'clip': clip,
            'conditioning_stats': cached['conditioning_stats'], 'ground_truth_replacement': False})
        del latent, batch, target, geometry, seed_latent, cached
    model.model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    model.set_up_tokenizer(str(W / 'models/Cosmos-Tokenize1-CV8x8x8-720p'))
    model.tokenizer.video_vae._pixel_chunk_duration = 65
    model.tokenizer.video_vae.register_mean_std(str(W / 'models/Cosmos-Tokenize1-CV8x8x8-720p'))
    model.tokenizer.cuda()
    for clip in selected:
        directory = out / clip['name']
        record(out / 'status.json', {'state': 'decoding', 'clip': clip['name'], 'time': time.time()})
        latent = torch.load(directory / 'generated_latent.pt', weights_only=True).cuda().to(torch.bfloat16)
        video = model.decode(latent).clamp(-1, 1)
        frames = ((video[0].permute(1, 2, 3, 0).float().cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
        assert frames.shape == (65, 352, 640, 3)
        save_video(directory, frames, 5)
        del latent, video, frames
    complete = {'state': 'completed', 'time': time.time(), 'step': args.step, 'seed': args.seed,
                'generated_videos': len(selected), 'denoising_sequences': len(losses),
                'scope': 'Training-set reconstruction and conditional generation; not generalization evidence.',
                'checkpoint': source, 'parameter_updates': 0}
    record(out / 'complete.json', complete)
    record(out / 'status.json', complete)
    print(json.dumps(complete), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
