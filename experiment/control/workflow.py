"""Detached, restartable data_261103 -> LoRA714 -> full63 -> held-out evaluation."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import time

W=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
R=W/'experiments/data_261103_20261105';C=R/'control'
P=Path('/inspire/hdd/project/roboticsystem2/ky26063/mmnvs')
PY=str(W/'envs/cosmos_dit/bin/python')
HOST='yzj-bench2dex-yk-gr00t-7--505a816d1735-uut5vzrwz5'
ENV=os.environ.copy()
ENV.update(CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='8',TORCHINDUCTOR_COMPILE_THREADS='4',
           PYTHONPATH=str(C)+':'+str(P)+':'+str(P/'GEN3C'),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
           HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',DIFFUSERS_OFFLINE='1',
           HF_HOME=str(W/'cache/huggingface'),XDG_CACHE_HOME=str(W/'cache'),
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')


def record(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def status(stage,**extra):
    value={'stage':stage,'pid':os.getpid(),'hostname':socket.gethostname(),'time':time.time(),
           'lora_target_updates':714,'full_target_updates':63,**extra}
    record(R/'workflow-status.json',value);print(json.dumps(value),flush=True)


def run(command,name,env=None,allow_failure=False):
    path=R/(name+'.log')
    with path.open('a',buffering=1) as log:
        log.write('\nCOMMAND '+json.dumps(command)+'\n');log.flush()
        process=subprocess.Popen(command,cwd=P,env=env or ENV,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        status(name,child_pid=process.pid,log=str(path))
        result=process.wait()
    if result and not allow_failure:raise RuntimeError(f'{name} failed with exit {result}; see {path}')
    return result


def distributed(script,args):
    return [PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',str(C/script),*map(str,args)]


def lora_args(output,batch,steps=714,manifest=None):
    return ['--data-manifest',str(manifest or R/'dataset_manifest.json'),
            '--sequence-dir',str(R/'prepared'),'--checkpoint-dir',str(W/'models'),'--output-dir',str(output),
            '--frames','65','--model-fps','5','--rgb-hz','1','--lidar-depth-max','10','--height','352','--width','640',
            '--steps',str(steps),'--batch-size',str(batch),'--rank','128','--lr','3e-5','--seed','42',
            '--validate-every','50','--checkpoint-every','100']


def full_args(output,batch,steps=63,lora_dir=None):
    return ['--lora-run-dir',str(lora_dir or R/'lora'),'--init-adapter',str(R/'lora/adapter_last.pt'),
            '--checkpoint-dir',str(W/'models'),'--output-dir',str(output),'--batch-size',str(batch),
            '--steps',str(steps),'--lr','1e-6','--warmup-steps','4','--seed','43',
            '--validate-every','16','--checkpoint-every','32']


def probe_manifest():
    path=R/'probes/new_data_manifest.json';path.parent.mkdir(exist_ok=True)
    manifest=json.loads((R/'dataset_manifest.json').read_text())
    clips=manifest['clips']
    manifest['clips']=[c for c in clips if c['split']=='train'][:2]+[c for c in clips if c['split']=='validation'][:1]
    manifest['probe_scope']='New-data shape and optimizer memory probe; discarded updates outside formal training'
    record(path,manifest)
    directory=R/'probes/full_input';directory.mkdir(exist_ok=True)
    record(directory/'dataset_manifest.json',manifest)
    if not (directory/'latents').exists():(directory/'latents').symlink_to(R/'lora/latents',target_is_directory=True)
    return path,directory


def select_batch(phase):
    selection=R/(phase+'-batch-selection.json')
    if selection.exists():return json.loads(selection.read_text())['batch']
    manifest,full_input=probe_manifest();results=[];selected=None
    # Start with 16; increase only when there is substantial measured headroom.
    candidates=[16,20,24,12,8,6,4];unsafe_from=None
    for batch in candidates:
        if unsafe_from is not None and batch>=unsafe_from:continue
        if selected and batch<selected['batch']:break
        directory=R/'probes'/f'{phase}_b{batch}_new_data';directory.mkdir(exist_ok=True)
        summary=directory/'training_summary.json'
        if phase=='lora':
            if not (directory/'latents').exists():(directory/'latents').symlink_to(R/'lora/latents',target_is_directory=True)
            command=distributed('train_lora.py',lora_args(directory,batch,3,manifest)+['--resource-probe'])
        else:command=distributed('train_full.py',full_args(directory,batch,3,full_input)+['--resource-probe'])
        result=0 if summary.exists() else run(command,f'probe_{phase}_b{batch}',allow_failure=True)
        if result:
            log=(R/f'probe_{phase}_b{batch}.log').read_text()
            if not any(term in log.lower() for term in ['out of memory','cuda error: out of memory']):
                raise RuntimeError(f'Non-OOM failure in {phase} probe; not treating it as a batch-size limit')
            results.append({'batch':batch,'out_of_memory':True})
            unsafe_from=batch
            if selected:break
            continue
        report=json.loads(summary.read_text())
        peak=report.get('max_gpu_memory_bytes',report.get('final_metrics',{}).get('peak_gpu_memory_bytes'))
        if phase=='lora':rows=json.loads((directory/'training_metrics.json').read_text())[1:]
        else:rows=[json.loads(x) for x in (directory/'metrics.jsonl').read_text().splitlines()]
        seconds=(rows[-1]['elapsed_seconds']-rows[0]['elapsed_seconds'])/(rows[-1]['step']-rows[0]['step'])
        row={'batch':batch,'peak_gib':peak/1024**3,'seconds_per_update':seconds,'global_clips_per_second':batch*4/seconds}
        results.append(row)
        if row['peak_gib']<=75:
            if selected is None or row['global_clips_per_second']>=selected['global_clips_per_second']*1.02:
                selected=row
            if row['peak_gib']>=67:break
        else:
            unsafe_from=batch
            if selected:break
    if selected is None:raise RuntimeError(f'No measured safe batch for {phase}')
    record(selection,{**selected,'trials':results,'policy':'maximize measured clip throughput with at least ~4 GiB VRAM headroom; fixed formal update count'})
    return selected['batch']


def main():
    lock=(R/'workflow.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    implementation=json.loads((R/'implementation-manifest.json').read_text())
    for name,expected in implementation['files'].items():
        assert hashlib.sha256((C/name).read_bytes()).hexdigest()==expected, f'Unrecorded code change: {name}'
    assert socket.gethostname()==HOST,'Refusing a CPU relay or a different GPU host'
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True)
    assert len(gpu.strip().splitlines())==4 and all('H100' in line for line in gpu.strip().splitlines()),gpu
    while not (R/'download-complete.json').exists():
        p=W/'data/data_261103/dataset.7z.status.json'
        current=json.loads(p.read_text()) if p.exists() else {}
        if current.get('state')=='failed':raise RuntimeError('Dataset download failed; inspect downloader before resuming')
        status('waiting_for_verified_download',download_bytes=current.get('bytes_downloaded',0),download_total=current.get('size'))
        time.sleep(30)
    if not (R/'data-audit.json').exists():run([PY,str(C/'prepare_dataset.py')],'prepare_dataset')
    audit=json.loads((R/'data-audit.json').read_text());assert audit['passed']
    if not (R/'pose-quality-revision.json').exists():
        if not (R/'raw-pose-quality-audit.json').exists():
            run([PY,str(C/'audit_pose_quality.py')],'audit_raw_pose_quality')
        run([PY,str(C/'apply_pose_quality_revision.py')],'apply_pose_quality_revision')
    if not (R/'depth-complete.json').exists():
        workers=[]
        for rank in range(8):
            env=ENV.copy();env['CUDA_VISIBLE_DEVICES']=str(rank%4);env['OMP_NUM_THREADS']='2'
            log=(R/f'depth_rank{rank}.log').open('a')
            process=subprocess.Popen([PY,str(C/'prepare_depth.py'),'--rank',str(rank),'--world','8'],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT)
            workers.append((process,log))
        status('preparing_depth',worker_pids=[p.pid for p,_ in workers])
        returns=[]
        for process,log in workers:returns.append(process.wait());log.close()
        assert returns==[0]*8,returns
        record(R/'depth-complete.json',{'time':time.time(),'workers':8,'returncodes':returns})
    if not (R/'cache-complete.json').exists():
        run(distributed('train_lora.py',lora_args(R/'lora',1)+['--cache-only']),'cache_latents')
        manifest=json.loads((R/'dataset_manifest.json').read_text())
        assert all((R/'lora/latents'/(c['name']+'.pt')).is_file() for c in manifest['clips'])
        record(R/'cache-complete.json',{'time':time.time(),'clips':len(manifest['clips'])})
    batch=select_batch('lora')
    if not (R/'lora/training_summary.json').exists():
        args=lora_args(R/'lora',batch)
        if (R/'lora/adapter_last.pt').exists():args+=['--resume-checkpoint',str(R/'lora/adapter_last.pt')]
        run(distributed('train_lora.py',args),'train_lora714')
    lora=json.loads((R/'lora/training_summary.json').read_text());assert lora['completed_steps']==714
    if not (R/'lora/adapter_reload_verification.json').exists():
        run(distributed('train_lora.py',lora_args(R/'lora',batch)+['--evaluate-adapter',str(R/'lora/adapter_last.pt')]),'verify_lora_reload')
    batch=select_batch('full')
    if not (R/'full/training_summary.json').exists():
        args=full_args(R/'full',batch)
        complete=sorted((R/'full/checkpoints').glob('step_*/complete.json'))
        if complete:args+=['--resume-checkpoint',str(complete[-1].parent)]
        run(distributed('train_full.py',args),'train_full63')
    full=json.loads((R/'full/training_summary.json').read_text());assert full['completed_steps']==63
    if not (R/'full/checkpoint_reload_verification.json').exists():
        run(distributed('train_full.py',full_args(R/'full',batch)+['--evaluate-only','--resume-checkpoint',str(R/'full/checkpoints/step_000063')]),'verify_full_reload')
    workers=[]
    for gpu_id,variant in enumerate(['base','lora','full']):
        if (R/'evaluation'/variant/'complete.json').exists():continue
        env=ENV.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu_id)
        log=(R/f'evaluate_{variant}.log').open('a')
        process=subprocess.Popen([PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=1',str(C/'evaluate.py'),'--variant',variant],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT)
        workers.append((process,log))
    status('evaluating_held_out_sequences',worker_pids=[p.pid for p,_ in workers])
    returns=[]
    for process,log in workers:returns.append(process.wait());log.close()
    assert not any(returns),returns
    run([PY,str(C/'evaluate_metrics.py')],'evaluate_metrics')
    status('completed',lora_steps=714,full_steps=63,evaluation=str(R/'evaluation/metrics.json'))


if __name__=='__main__':
    try:main()
    except Exception as error:
        status('failed',error=repr(error));raise
