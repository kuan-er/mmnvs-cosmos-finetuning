"""Fine-tune every DiT parameter from a merged LoRA adapter using FSDP.

Uses the existing per-frame-LiDAR latent cache and EDM objective. Tokenizer,
conditioner and text embedding behavior are unchanged. Checkpoints contain
sharded model/AdamW states plus per-rank RNG state and a completion marker.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl,
)
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, StateDictOptions
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from train_lora_core import (
    DiffusionGen3CModel, load_model_by_config, load_network_model,
    load_adapter, loss_on_clip, validate,
)
from cosmos_predict1.diffusion.module.attention import Attention
from continuation_policy import prune_checkpoints, trim_metrics_for_resume

STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


@torch.no_grad()
def merge_adapter(net):
    """Merge scale * up @ down in FP32 and verify each linear map numerically."""
    net.float()
    merged = []
    generator = torch.Generator(device='cuda').manual_seed(190026)
    for name, module in list(net.named_modules()):
        if not isinstance(module, Attention) or not getattr(module, 'peft_lora_enabled', False):
            continue
        for key in ('q', 'k', 'v', 'out'):
            if not getattr(module, f'{key}_lora_enabled', False):
                continue
            adapter = getattr(module, f'to_{key}_lora')
            projection = getattr(module, f'to_{key}')
            if isinstance(projection, torch.nn.Sequential):
                projection = projection[0]
            down, up = adapter.net[0].weight, adapter.net[1].weight
            assert down.ndim == up.ndim == 2
            scale = getattr(module, f'{key}_lora_scale')
            x = torch.randn(4, down.shape[1], generator=generator, device='cuda')
            before = F.linear(x, projection.weight, projection.bias) + scale * F.linear(F.linear(x, down), up)
            projection.weight.add_(up @ down, alpha=scale)
            after = F.linear(x, projection.weight, projection.bias)
            relative = (before - after).abs().max().item() / max(before.abs().max().item(), 1e-8)
            if relative > 2e-5:
                raise RuntimeError(f'LoRA merge mismatch {name}.{key}: {relative}')
            merged.append({'layer': f'{name}.to_{key}', 'max_relative_error': relative})
            delattr(module, f'to_{key}_lora')
            setattr(module, f'{key}_lora_enabled', False)
        module.peft_lora_enabled = False
        module.cal_qkv = Attention.cal_qkv.__get__(module, module.__class__)
        module.cal_attn = Attention.cal_attn.__get__(module, module.__class__)
    assert merged, 'No LoRA projections were merged'
    assert not any('lora' in name for name, _ in net.named_parameters())
    net.requires_grad_(True)
    return merged


class TrainingState:
    def __init__(self, net, optimizer):
        self.net, self.optimizer = net, optimizer

    def state_dict(self):
        model, optimizer = get_state_dict(self.net, self.optimizer, options=StateDictOptions(cpu_offload=True))
        return {'model': model, 'optimizer': optimizer}

    def load_state_dict(self, state):
        result = set_state_dict(self.net, self.optimizer, model_state_dict=state['model'],
                                optim_state_dict=state['optimizer'])
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f'Checkpoint key mismatch: {result}')


def save_checkpoint(out, state, step, args, metrics, manifest_hash):
    directory = out / 'checkpoints' / f'step_{step:06d}'
    if dist.get_rank() == 0 and directory.exists() and not (directory / 'complete.json').exists():
        # Only discard an incomplete write owned by this continuation.
        owner = json.loads((out / 'continuation-owner.json').read_text())
        assert owner['output_dir'] == str(out.resolve())
        assert directory.resolve().parent == (out / 'checkpoints').resolve()
        assert not directory.is_symlink()
        shutil.rmtree(directory)
    dist.barrier()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'complete.json').exists():
        raise RuntimeError(f'Refusing to overwrite completed checkpoint {directory}')
    dcp.save({'training': state}, checkpoint_id=directory)
    rng = {'python': random.getstate(), 'torch': torch.get_rng_state(),
           'cuda': torch.cuda.get_rng_state()}
    torch.save(rng, directory / f'rng_rank_{dist.get_rank()}.pt')
    dist.barrier()
    if dist.get_rank() == 0:
        record = {'step': step, 'args': vars(args), 'metrics': metrics, 'world_size': dist.get_world_size(),
                  'manifest_sha256': manifest_hash, 'completed_at': time.time()}
        atomic_json(directory / 'complete.json', record)
        atomic_json(out / 'latest_checkpoint.json', {'path': str(directory), **record})
        best_path = out / 'best_checkpoint.json'
        best = json.loads(best_path.read_text())
        if metrics['validation_loss'] < best['validation_loss']:
            atomic_json(best_path, {'path': str(directory), 'step': step,
                                   'validation_loss': metrics['validation_loss']})
        removed = prune_checkpoints(out, args.keep_last_checkpoints)
        print(json.dumps({'event': 'checkpoint_committed', 'step': step,
                          'path': str(directory), 'pruned_steps': removed}), flush=True)
    dist.barrier()
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lora-run-dir', required=True)
    parser.add_argument('--init-adapter', required=True)
    parser.add_argument('--checkpoint-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--samples-per-gpu', type=int)
    parser.add_argument('--warmup-samples-per-gpu', type=int)
    parser.add_argument('--until-reclaimed', action='store_true', required=True)
    parser.add_argument('--keep-last-checkpoints', type=int, default=2)
    parser.add_argument('--save-after-first-update', action='store_true')
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--warmup-steps', type=int, default=50)
    parser.add_argument('--validate-every', type=int, default=50)
    parser.add_argument('--checkpoint-every', type=int, default=500)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--resume-checkpoint')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--resource-probe', action='store_true')
    args = parser.parse_args()
    args.steps = None
    assert args.until_reclaimed and args.resume_checkpoint and not args.resource_probe
    assert args.samples_per_gpu is None and args.warmup_samples_per_gpu is None
    assert args.keep_last_checkpoints >= 2
    if args.batch_size < 1 or (args.samples_per_gpu is not None and args.samples_per_gpu < 1) or (args.warmup_samples_per_gpu is not None and args.warmup_samples_per_gpu < 1):
        parser.error('batch size and optional sample budgets must be positive')
    if min(args.validate_every, args.checkpoint_every) < 1 or args.lr <= 0:
        parser.error('steps, intervals and lr must be positive')
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    if dist.get_world_size() < 2:
        raise RuntimeError('Full DiT training requires at least two GPUs for FSDP')
    torch.manual_seed(args.seed)
    random.seed(args.seed + dist.get_rank())
    out, lora_dir = Path(args.output_dir), Path(args.lora_run_dir)
    out.mkdir(parents=True, exist_ok=True)
    assert out.resolve() != (lora_dir.parent / 'full').resolve(), 'Preserve the original 63-step run'
    assert (out / 'continuation-owner.json').exists()
    manifest_bytes = (lora_dir / 'dataset_manifest.json').read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    assert manifest['conditioning_contract'] == 'rgb_anchor_plus_per_frame_lidar_v1'
    groups = manifest['split_sequences']
    assert all(groups.get(s) for s in ('train', 'validation', 'test'))
    assert not (set(groups['train']) & (set(groups['validation']) | set(groups['test'])))
    assert not set(groups['validation']) & set(groups['test'])
    assert manifest['duplicate_pixel_cross_split_count'] == 0
    if (out / 'dataset_manifest.json').exists():
        assert (out / 'dataset_manifest.json').read_bytes() == manifest_bytes
    elif dist.get_rank() == 0:
        (out / 'dataset_manifest.json').write_bytes(manifest_bytes)
    objective = SimpleNamespace(height=manifest['height'], width=manifest['width'], model_fps=manifest['fps'])
    samples = {split: [torch.load(lora_dir / 'latents' / (clip['name'] + '.pt'), weights_only=True)
                      for clip in manifest['clips'] if clip['split'] == split] for split in ('train', 'validation')}
    model = load_model_by_config('GEN3C_Cosmos_7B', 'cosmos_predict1/diffusion/config/config.py', DiffusionGen3CModel)
    load_network_model(model, str(Path(args.checkpoint_dir) / 'Gen3C-Cosmos-7B/model.pt'))
    payload = load_adapter(model, args.init_adapter)
    assert payload['args']['conditioning_contract'] == manifest['conditioning_contract']
    merged = merge_adapter(model.net)
    del payload
    count = sum(p.numel() for p in model.net.parameters())
    assert all(p.requires_grad for p in model.net.parameters()) and count > 6_000_000_000
    block_type = type(next(iter(model.net.blocks.values())))
    net = FSDP(model.net, auto_wrap_policy=ModuleWrapPolicy({block_type}),
               sharding_strategy=ShardingStrategy.FULL_SHARD,
               mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
               device_id=rank, use_orig_params=True, sync_module_states=True, limit_all_gathers=True)
    apply_activation_checkpointing(net,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda module: isinstance(module, block_type))
    model.model['net'] = net
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    state = TrainingState(net, optimizer)
    start_step = 0
    resumed = None
    if args.resume_checkpoint:
        directory = Path(args.resume_checkpoint)
        resumed = json.loads((directory / 'complete.json').read_text())
        assert resumed['manifest_sha256'] == manifest_hash
        assert resumed['world_size'] == dist.get_world_size(), 'RNG-exact resume currently requires the same world size'
        for key in ('lr', 'warmup_steps', 'seed', 'batch_size'):
            assert resumed['args'][key] == getattr(args, key), f'Resume hyperparameter mismatch: {key}'
        dcp.load({'training': state}, checkpoint_id=directory)
        rng = torch.load(directory / f'rng_rank_{dist.get_rank()}.pt', weights_only=False)
        random.setstate(rng['python'])
        torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state(rng['cuda'])
        start_step = resumed['step']
        assert resumed['args'].get('warmup_samples_per_gpu') == args.warmup_samples_per_gpu
        adam_steps = [int(value['step'].item()) for value in optimizer.state.values() if 'step' in value]
        assert adam_steps and min(adam_steps) == max(adam_steps) == start_step, 'Optimizer state was not restored'
        optimizer_evidence = {'rank': dist.get_rank(), 'state_entries': len(adam_steps),
                              'minimum_step': min(adam_steps), 'maximum_step': max(adam_steps)}
        all_optimizer_evidence = [None] * dist.get_world_size()
        dist.all_gather_object(all_optimizer_evidence, optimizer_evidence)
        if dist.get_rank() == 0:
            trim_metrics_for_resume(out / 'metrics.jsonl', start_step)
    samples_seen = int(resumed['metrics'].get('samples_seen_per_gpu',
        start_step * int(resumed['args'].get('batch_size', 1)))) if resumed else 0
    if args.samples_per_gpu is not None:
        if samples_seen > args.samples_per_gpu:
            raise ValueError('Checkpoint already exceeds the requested sample budget')
        args.steps = start_step + math.ceil((args.samples_per_gpu - samples_seen) / args.batch_size)
    if dist.get_rank() == 0:
        atomic_json(out / 'run_config.json', {'args': vars(args), 'trainable_dit_parameters': count,
                    'merged_projections': merged, 'world_size': dist.get_world_size(),
                    'parameter_storage': 'FP32 master parameters with BF16 FSDP forward/backward',
                    'manifest_sha256': manifest_hash})
    baseline = validate(model, samples['validation'], objective)
    if not math.isfinite(baseline):
        raise RuntimeError('Nonfinite full DiT validation loss')
    expected_baseline = resumed['metrics']['validation_loss']
    assert abs(baseline - expected_baseline) <= 1e-5, (baseline, expected_baseline)
    if dist.get_rank() == 0:
        atomic_json(out / 'resume-verification.json', {
            'passed': True, 'checkpoint': args.resume_checkpoint, 'step': start_step,
            'expected_validation_loss': expected_baseline, 'actual_validation_loss': baseline,
            'optimizer_state_by_rank': all_optimizer_evidence, 'rng_restored': True,
            'time': time.time()})
        if not (out / 'best_checkpoint.json').exists():
            atomic_json(out / 'best_checkpoint.json', {'path': args.resume_checkpoint,
                        'step': start_step, 'validation_loss': baseline})
    if args.evaluate_only:
        if resumed is None:
            raise RuntimeError('--evaluate-only requires --resume-checkpoint')
        expected = resumed['metrics']['validation_loss']
        assert abs(baseline - expected) <= 1e-5, (baseline, expected)
        if dist.get_rank() == 0:
            atomic_json(out / 'checkpoint_reload_verification.json', {'passed': True, 'checkpoint': args.resume_checkpoint,
                        'expected_validation_loss': expected, 'reloaded_validation_loss': baseline})
        dist.destroy_process_group()
        return
    net.train()
    probe_parameter = next(p for p in net.parameters() if p.numel() >= 1024)
    probe = probe_parameter.detach().flatten()[:1024].clone()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    last = {'step': start_step, 'validation_loss': baseline}
    if dist.get_rank() == 0:
        print(json.dumps({'event': 'full_dit_ready', 'trainable_parameters': count, 'baseline_validation_loss': baseline}), flush=True)
    for step in itertools.count(start_step + 1):
        optimizer.zero_grad(set_to_none=True)
        effective_batch = args.batch_size if args.samples_per_gpu is None else min(args.batch_size, args.samples_per_gpu - samples_seen)
        warmup_progress = (samples_seen + effective_batch) / args.warmup_samples_per_gpu if args.warmup_samples_per_gpu else step / max(1, args.warmup_steps)
        learning_rate = args.lr * min(1.0, warmup_progress)
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        selected = [random.choice(samples['train']) for _ in range(effective_batch)]
        sample = selected[0] if effective_batch == 1 else {
            key: torch.cat([clip[key] for clip in selected], dim=0) for key in ('target', 'geometry')}
        loss = loss_on_clip(model, net, sample, objective)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step}')
        loss.backward()
        grad_norm = net.clip_grad_norm_(1.0)
        if not torch.isfinite(grad_norm) or grad_norm.item() == 0:
            raise RuntimeError(f'Invalid full DiT gradient at step {step}: {grad_norm}')
        optimizer.step()
        samples_seen += effective_batch
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss)
        mean_loss /= dist.get_world_size()
        last = {'step': step, 'train_loss': mean_loss.item(), 'grad_norm': grad_norm.item(),
                'lr': learning_rate, 'batch_size_per_gpu': effective_batch,
                'samples_seen_per_gpu': samples_seen, 'samples_seen_global': samples_seen * dist.get_world_size(),
                'elapsed_seconds': time.perf_counter()-started,
                'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated()}
        stop = torch.tensor(int(STOP_REQUESTED), device='cuda', dtype=torch.int32)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        stopping = bool(stop.item())
        checkpoint_due = (step % args.checkpoint_every == 0 or stopping
                          or (args.save_after_first_update and step == start_step + 1))
        if step % args.validate_every == 0 or checkpoint_due:
            last['validation_loss'] = validate(model, samples['validation'], objective)
        if checkpoint_due:
            optimizer.zero_grad(set_to_none=True)
            if not args.resource_probe:
                save_checkpoint(out, state, step, args, last, manifest_hash)
        if dist.get_rank() == 0:
            with (out / 'metrics.jsonl').open('a') as log:
                log.write(json.dumps(last) + '\n')
            atomic_json(out / 'status.json', {'state': 'training', 'pid': os.getpid(),
                        'updated_at': time.time(), 'resume_step': start_step,
                        'stop_policy': 'continue until node reclamation or termination signal', **last})
            print(json.dumps(last), flush=True)
        if step == start_step + 1:
            assert not torch.equal(probe, probe_parameter.detach().flatten()[:1024]), 'Parameters did not update'
        if stopping:
            if dist.get_rank() == 0:
                atomic_json(out / 'status.json', {'state': 'stopped_after_signal',
                            'updated_at': time.time(), 'last_durable_step': step, **last})
            dist.barrier()
            dist.destroy_process_group()
            return


if __name__ == '__main__':
    main()
