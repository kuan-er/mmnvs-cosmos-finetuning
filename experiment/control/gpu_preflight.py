"""Measure real training memory on the new H100 host using isolated old-shape probes."""
from pathlib import Path
import fcntl
import json
import os
import socket
import subprocess
import time

ROOT=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
RUN=ROOT/'experiments/data_261103_20261105'
PROJ=Path('/inspire/hdd/project/roboticsystem2/ky26063/mmnvs')
BASE=ROOT/'runs/seq4_lora_r128_20261026'
PY=str(ROOT/'envs/cosmos_dit/bin/python')
ENV={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1,2,3','PYTHONPATH':str(PROJ)+':'+str(PROJ/'GEN3C'),
     'OMP_NUM_THREADS':'8','TORCHINDUCTOR_COMPILE_THREADS':'4','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1',
     'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','DIFFUSERS_OFFLINE':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}

def state(stage,**kw):
    p=RUN/'gpu-preflight-status.json';q=p.with_suffix('.tmp')
    q.write_text(json.dumps({'stage':stage,'time':time.time(),'hostname':socket.gethostname(),**kw},indent=2)+'\n');q.replace(p)

def main():
    assert socket.gethostname()=='yzj-bench2dex-yk-gr00t-7--505a816d1735-uut5vzrwz5'
    lock=(RUN/'gpu-preflight.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=RUN/'probes/full_b6';out.mkdir(parents=True,exist_ok=False)
    wrapper=RUN/'control/full_memory_probe.py'
    wrapper.write_text("import json\nimport torch.distributed as dist\nfrom multimodal_nvs.training import train_gen3c_full as m\ndef skip_checkpoint(*args,**kwargs):\n if dist.get_rank()==0: print(json.dumps({'probe_only':True,'checkpoint_written':False}),flush=True)\nm.save_checkpoint=skip_checkpoint\nm.main()\n")
    args=[PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',str(wrapper),
          '--lora-run-dir',str(BASE),'--init-adapter',str(BASE/'adapter_best.pt'),'--checkpoint-dir',str(ROOT/'models'),
          '--output-dir',str(out),'--steps','2','--batch-size','6','--lr','1e-6','--warmup-samples-per-gpu','50',
          '--validate-every','2','--checkpoint-every','2']
    state('full_b6_running')
    with (RUN/'full-b6-probe.log').open('ab',buffering=0) as f:
        proc=subprocess.run(args,cwd=PROJ,env=ENV,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode:raise RuntimeError('Full b6 probe failed; inspect full-b6-probe.log')
    report=json.loads((out/'training_summary.json').read_text())
    assert report['completed_steps']==2 and report['parameter_probe_changed']
    out2=RUN/'probes/lora_b8';out2.mkdir(parents=True,exist_ok=False);(out2/'latents').symlink_to(BASE/'latents',target_is_directory=True)
    args=[PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=1','--module','multimodal_nvs.training.train_gen3c_lora',
          '--sequence-dir',str(ROOT/'data/prepared/sequence_0004'),'--checkpoint-dir',str(ROOT/'models'),'--output-dir',str(out2),
          '--frames','121','--height','352','--width','640','--clip-stride','4','--model-fps','10','--rgb-hz','1',
          '--lidar-depth-max','10','--steps','2','--batch-size','8','--rank','128','--lr','3e-5','--validate-every','2',
          '--checkpoint-every','2','--max-validation-clips','2','--single-sequence-all-clips','--init-adapter',str(BASE/'adapter_best.pt')]
    state('lora_b8_running',full=report)
    with (RUN/'lora-b8-probe.log').open('ab',buffering=0) as f:
        proc=subprocess.run(args,cwd=PROJ,env={**ENV,'CUDA_VISIBLE_DEVICES':'0'},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode:raise RuntimeError('LoRA b8 probe failed; inspect lora-b8-probe.log')
    lora=json.loads((out2/'training_summary.json').read_text())
    state('passed',full=report,lora=lora,scope='Isolated shape/memory tests on old sequence; no formal new-data training yet.')

if __name__=='__main__':
    try:main()
    except Exception as e:state('failed',error=repr(e));raise
