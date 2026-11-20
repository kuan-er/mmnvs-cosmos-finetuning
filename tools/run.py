"""Prepare a command by default; --execute runs on an explicitly named GPU host."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
import time

KIT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['resume', 'infer'])
    parser.add_argument('--config', type=Path, default=KIT/'config/runtime.example.json')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='A NEW directory, never an existing run')
    parser.add_argument('--split', choices=['train', 'test'], default='test')
    parser.add_argument('--gpu', type=int, default=0, help='Inference GPU index')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-hostname', help='Required with --execute; obtain it from the new GPU terminal')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    def path(key):
        value = Path(cfg[key]).expanduser()
        return value.resolve() if value.is_absolute() else (args.config.resolve().parent/value).resolve()
    project, control = path('project'), path('control')
    workspace, experiment, python = path('workspace'), path('experiment'), path('python')
    checkpoint = (args.checkpoint or path('checkpoint')).resolve()
    output = args.output.expanduser().resolve()
    assert output != checkpoint and checkpoint not in output.parents and output not in checkpoint.parents
    env = os.environ.copy()
    env.update(PYTHONPATH=':'.join(map(str, [control/'continuation', control, project, project/'GEN3C'])),
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DIFFUSERS_OFFLINE='1',
               HF_HOME=str(workspace/'cache/huggingface'), XDG_CACHE_HOME=str(workspace/'cache'),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    if args.mode == 'resume':
        gpus = cfg['gpus']
        assert len(gpus) == 4 and len(set(gpus)) == 4, 'This recipe requires the original four-rank layout'
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpus))
        command = [str(python), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4', '--max-restarts=0',
                   str(control/'continuation/train_full_continuous.py'),
                   '--lora-run-dir', str(experiment/'lora'), '--init-adapter', str(experiment/'lora/adapter_last.pt'),
                   '--checkpoint-dir', str(workspace/'models'), '--output-dir', str(output),
                   '--resume-checkpoint', str(checkpoint), '--until-reclaimed', '--save-after-first-update',
                   '--batch-size', str(cfg['batch_per_gpu']), '--lr', str(cfg['learning_rate']),
                   '--warmup-steps', str(cfg['warmup_steps']), '--seed', str(cfg['seed']),
                   '--validate-every', str(cfg['validate_every']), '--checkpoint-every', str(cfg['checkpoint_every']),
                   '--keep-last-checkpoints', str(cfg['keep_last_checkpoints'])]
    else:
        env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        command = [str(python), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1',
                   str(KIT/'tools/infer_checkpoint.py'), '--workspace', str(workspace),
                   '--experiment', str(experiment), '--checkpoint', str(checkpoint),
                   '--output-dir', str(output), '--split', args.split]
    plan = {'mode': args.mode, 'execute': args.execute, 'cwd': str(project), 'command': command,
            'CUDA_VISIBLE_DEVICES': env['CUDA_VISIBLE_DEVICES'], 'PYTHONPATH': env['PYTHONPATH'],
            'checkpoint': str(checkpoint), 'output': str(output)}
    print(json.dumps(plan, indent=2), flush=True)
    print('COMMAND:', shlex.join(command), flush=True)
    if not args.execute:
        return
    assert args.expected_hostname and socket.gethostname() == args.expected_hostname, 'GPU hostname mismatch'
    assert sys.platform == 'linux', 'GPU execution requires Linux/CUDA'
    assert not output.exists(), 'Use a new output directory; previous experiments are preserved'
    for p in [project, control, python, checkpoint/'complete.json', experiment/'dataset_manifest.json',
              experiment/'lora/dataset_manifest.json', experiment/'lora/latents',
              workspace/'models/Gen3C-Cosmos-7B/model.pt', workspace/'models/Cosmos-Tokenize1-CV8x8x8-720p']:
        assert p.exists(), f'Missing required asset: {p}'
    metadata = json.loads((checkpoint/'complete.json').read_text())
    manifest_hash = hashlib.sha256((experiment/'dataset_manifest.json').read_bytes()).hexdigest()
    assert manifest_hash == metadata['manifest_sha256']
    assert (experiment/'lora/dataset_manifest.json').read_bytes() == (experiment/'dataset_manifest.json').read_bytes()
    selected = env['CUDA_VISIBLE_DEVICES']
    gpu = subprocess.check_output(['nvidia-smi', '-i', selected, '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], text=True)
    assert all(int(row.rsplit(',', 1)[1]) >= 75000 for row in gpu.strip().splitlines()), 'This recipe was verified on 80 GB H100 GPUs'
    occupied = subprocess.check_output(['nvidia-smi', '-i', selected, '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert not occupied, f'Selected GPUs are occupied: {occupied}'
    lock = None
    if args.mode == 'resume':
        import fcntl
        lock = (experiment/'workflow.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert metadata['world_size'] == 4
        assert len(list(checkpoint.glob('__*.distcp'))) >= 4
        for rank in range(4):
            assert (checkpoint/f'rng_rank_{rank}.pt').is_file()
        for original, current in [('batch_size','batch_per_gpu'),('lr','learning_rate'),('warmup_steps','warmup_steps'),('seed','seed')]:
            assert metadata['args'][original] == cfg[current], f'Exact-resume setting mismatch: {original}'
        assert (experiment/'lora/adapter_last.pt').is_file()
        assert cfg['keep_last_checkpoints'] >= 2
        output.mkdir(parents=True)
        owner = {'output_dir': str(output), 'manifest_sha256': manifest_hash, 'original_checkpoint': str(checkpoint),
                 'retention': 'latest two plus validation best; old checkpoints outside this run remain unchanged'}
        (output/'continuation-owner.json').write_text(json.dumps(owner, indent=2)+'\n')
        best = path('best_checkpoint')
        best_metadata = json.loads((best/'complete.json').read_text())
        assert best_metadata['manifest_sha256'] == manifest_hash
        (output/'best_checkpoint.json').write_text(json.dumps({'path': str(best), 'step': best_metadata['step'],
            'validation_loss': best_metadata['metrics']['validation_loss']}, indent=2)+'\n')
        (output/'launch-request.json').write_text(json.dumps({**plan, 'host': socket.gethostname(),
            'started_at': time.time(), 'resume_step': metadata['step'], 'max_steps': None}, indent=2)+'\n')
    # Foreground execution lets nohup/Slurm own the process. No implicit background launch.
    process = subprocess.Popen(command, cwd=project, env=env)
    if args.mode == 'resume':
        status = {'state': 'running', 'supervisor_pid': os.getpid(), 'child_pid': process.pid,
                  'hostname': socket.gethostname(), 'time': time.time(), 'resume_step': metadata['step']}
        (output/'supervisor-status.json').write_text(json.dumps(status, indent=2)+'\n')
    result = process.wait()
    if args.mode == 'resume':
        status.update(state='stopped' if result == 0 else 'failed', returncode=result, time=time.time())
        (output/'supervisor-status.json').write_text(json.dumps(status, indent=2)+'\n')
    raise SystemExit(result)


if __name__ == '__main__':
    main()
