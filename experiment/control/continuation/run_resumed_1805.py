"""Resume the user-authorized full DiT from step 1805, preserving evaluated checkpoints."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import time

from continuation_policy import atomic_json, completed_checkpoints

W = Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
R = W / 'experiments/data_261103_20261105'
C = R / 'control'
S = C / 'continuation'
OUT = R / 'full_resumed_20261106_from1805'
P = Path('/inspire/hdd/project/roboticsystem2/ky26063/mmnvs')
PY = str(W / 'envs/cosmos_dit/bin/python')
HOST = 'yzj-bench2dex-yk-gr00t-7--505a816d1735-uut5vzrwz5'
INITIAL = R / 'full_continued_20261106_until_reclaimed/checkpoints/step_001805'


def record_state(state, **extra):
    payload = {'state': state, 'pid': os.getpid(), 'hostname': socket.gethostname(),
               'time': time.time(), 'output_dir': str(OUT), **extra}
    atomic_json(OUT / 'supervisor-status.json', payload)
    print(json.dumps(payload), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    lock = (R / 'workflow.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert socket.gethostname() == HOST
    implementation = json.loads((S / 'resume1805-implementation-manifest.json').read_text())
    for name, digest in implementation['files'].items():
        assert hashlib.sha256((S / name).read_bytes()).hexdigest() == digest, name
    assert hashlib.sha256((C / 'train_lora_core.py').read_bytes()).hexdigest() == implementation['train_lora_core_sha256']
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True)
    assert len(gpu.strip().splitlines()) == 4 and all('H100' in line for line in gpu.strip().splitlines())
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert not active, f'GPU processes already exist; inspect before launching: {active}'
    initial = json.loads((INITIAL / 'complete.json').read_text())
    assert initial['step'] == 1805 and initial['world_size'] == 4
    owner = {'output_dir': str(OUT.resolve()), 'manifest_sha256': initial['manifest_sha256'],
             'original_checkpoint': str(INITIAL),
             'authorization': 'User explicitly requested resuming training if the existing H100 node is available. Continue until a user stop or node reclamation; no fixed update cap or early stopping.',
             'retention': 'Latest two complete checkpoints plus validation best in this resumed run; prior 63, 175 and 1805 checkpoints are preserved outside its cleanup scope.'}
    marker = OUT / 'continuation-owner.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        assert previous['output_dir'] == owner['output_dir'] and previous['manifest_sha256'] == owner['manifest_sha256']
    else:
        atomic_json(marker, owner)
    if not (OUT / 'best_checkpoint.json').exists():
        previous_best = json.loads((R / 'full_continued_20261106_until_reclaimed/best_checkpoint.json').read_text())
        best_marker = json.loads((Path(previous_best['path']) / 'complete.json').read_text())
        assert best_marker['manifest_sha256'] == initial['manifest_sha256']
        assert best_marker['step'] == previous_best['step']
        atomic_json(OUT / 'best_checkpoint.json', previous_best)
    completed = completed_checkpoints(OUT)
    resume = completed[-1][1] if completed else INITIAL
    resumed = json.loads((resume / 'complete.json').read_text())
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES='0,1,2,3', OMP_NUM_THREADS='8', TORCHINDUCTOR_COMPILE_THREADS='4',
        PYTHONPATH=':'.join(map(str, [S, C, P, P/'GEN3C'])), PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DIFFUSERS_OFFLINE='1',
        HF_HOME=str(W/'cache/huggingface'), XDG_CACHE_HOME=str(W/'cache'),
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    command = [PY, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4', '--max-restarts=0',
        str(S/'train_full_continuous.py'), '--lora-run-dir', str(R/'lora'),
        '--init-adapter', str(R/'lora/adapter_last.pt'), '--checkpoint-dir', str(W/'models'),
        '--output-dir', str(OUT), '--resume-checkpoint', str(resume), '--until-reclaimed',
        '--batch-size', '12', '--lr', '1e-6', '--warmup-steps', '4', '--seed', '43',
        '--validate-every', '25', '--checkpoint-every', '25', '--keep-last-checkpoints', '2',
        '--save-after-first-update']
    atomic_json(OUT/'launch-request.json', {'time': time.time(), 'command': command,
        'resume_step': resumed['step'], 'max_steps': None, 'auto_early_stop': False,
        'checkpoint_every': 25, 'validation_only_for_selection': True, 'test_set_used': False,
        'host': HOST, 'server_id': 14, 'implementation': implementation})
    with (OUT/'training.log').open('a', buffering=1) as log:
        log.write('\nCOMMAND ' + json.dumps(command) + '\n'); log.flush()
        process = subprocess.Popen(command, cwd=P, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        record_state('running', child_pid=process.pid, resume_step=resumed['step'])
        atomic_json(R/'active-continuation.json', {'output_dir': str(OUT), 'control_dir': str(S),
                    'supervisor_pid': os.getpid(), 'child_pid': process.pid, 'hostname': HOST,
                    'server_id': 14, 'started_at': time.time(), 'resume_step': resumed['step']})
        result = process.wait()
    # A missing node cannot report its own eviction. Do not label every error as reclamation.
    record_state('stopped' if result == 0 else 'failed', returncode=result)
    if result:
        raise SystemExit(result)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if OUT.exists():
            record_state('failed', error=repr(error))
        raise
