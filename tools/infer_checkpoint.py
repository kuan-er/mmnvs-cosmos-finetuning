"""Configurable inference derived from the verified checkpoint evaluator; no training."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import hashlib
import json
import os
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from train_lora_core import (DiffusionGen3CModel,load_model_by_config,load_network_model,
                             load_adapter,validate,loss_on_clip,load_rgb)
from cosmos_predict1.diffusion.inference.inference_utils import prepare_data_batch




def record(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def save_video(directory,frames,fps):
    directory.mkdir(parents=True,exist_ok=True)
    np.save(directory/'frames.npy',frames)
    imageio.mimwrite(directory/'generated.mp4',frames,fps=fps,codec='libx264',quality=8,macro_block_size=1,
                    ffmpeg_params=['-pix_fmt','yuv420p','-movflags','+faststart'])
    for index in [0,7,22,37,52,64]:
        assert cv2.imwrite(str(directory/f'frame_{index:03d}.png'),cv2.cvtColor(frames[index],cv2.COLOR_RGB2BGR))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--experiment',required=True)
    parser.add_argument('--split',choices=['train','test'],default='test')
    args=parser.parse_args()
    W=Path(args.workspace);R=Path(args.experiment)
    checkpoint=Path(args.checkpoint)
    args.variant='full_' + checkpoint.name + '_' + args.split
    metadata=json.loads((checkpoint/'complete.json').read_text())
    assert checkpoint.is_dir() and (checkpoint/'complete.json').is_file()
    torch.cuda.set_device(0);dist.init_process_group('nccl')
    out=Path(args.output_dir)
    assert not out.exists(), 'Use a new output directory to preserve existing evaluations'
    out.mkdir(parents=True)
    source={'path':str(checkpoint),'step':metadata['step'],
            'manifest_sha256':metadata['manifest_sha256'],
            'complete_marker_sha256':hashlib.sha256((checkpoint/'complete.json').read_bytes()).hexdigest()}
    record(out/'checkpoint-source.json',source)
    record(out/'status.json',{'state':'loading','time':time.time(),'variant':args.variant})
    manifest=json.loads((R/'dataset_manifest.json').read_text())
    assert hashlib.sha256((R/'dataset_manifest.json').read_bytes()).hexdigest()==metadata['manifest_sha256']
    objective=SimpleNamespace(height=manifest['height'],width=manifest['width'],model_fps=manifest['fps'])
    clips=[c for c in manifest['clips'] if c['split']==args.split]
    if args.split=='train':
        groups={seq:[c for c in clips if c['sequence']==seq] for seq in sorted(manifest['split_sequences']['train'])}
        clips=[group[len(group)//2] for group in groups.values()]
    else:
        assert all(c['sequence'] not in manifest['split_sequences']['train']+manifest['split_sequences']['validation'] for c in clips)
    # Predeclared, evenly spaced sequence IDs, never selected by visual quality.
    selected=[clips[i] for i in np.linspace(0,len(clips)-1,min(6,len(clips)),dtype=int)]
    record(out/'evaluation-plan.json',{'split':args.split,'denoising_clips':[c['name'] for c in clips],
           'generation_clips':[c['name'] for c in selected],'seeds':[42,123],'sampling_steps':35,'guidance':0.,
           'first_latent_seed':True,'rgb_anchor_hz':1,'checkpoint_selection_uses_test':False})
    model=load_model_by_config('GEN3C_Cosmos_7B','cosmos_predict1/diffusion/config/config.py',DiffusionGen3CModel)
    load_network_model(model,str(W/'models/Gen3C-Cosmos-7B/model.pt'))
    state={k:torch.empty(v.shape,dtype=torch.float32 if v.is_floating_point() else v.dtype,device='cpu') for k,v in model.net.state_dict().items()}
    dcp.load({'training':{'model':state}},checkpoint_id=checkpoint)
    model.net.load_state_dict(state,strict=True);del state
    model.requires_grad_(False);model.net.eval()
    validation=[torch.load(R/'lora/latents'/(c['name']+'.pt'),weights_only=True) for c in manifest['clips'] if c['split']=='validation']
    actual=validate(model,validation,objective);del validation
    expected=metadata['metrics']['validation_loss']
    assert np.isclose(actual,expected,rtol=.002,atol=.00005),(args.variant,actual,expected)
    record(out/'reload-verification.json',{'passed':True,'expected':expected,'actual':actual})
    model.net.eval();losses=[]
    for i,clip in enumerate(clips):
        cached=torch.load(R/'lora/latents'/(clip['name']+'.pt'),weights_only=True)
        values=[loss_on_clip(model,model.net,cached,objective,sigma,29000+i*10+j).item() for j,sigma in enumerate([.1,.5,2.])]
        losses.append({'clip':clip['name'],'sequence':clip['sequence'],'sigma_losses':values,'mean_loss':float(np.mean(values))})
    record(out/'denoising.json',{'per_sequence':losses,'mean_loss':float(np.mean([x['mean_loss'] for x in losses])),
           'sigma_values':[.1,.5,2.],'noise_seed_rule':'29000 + clip_index*10 + sigma_index','evaluated_sequences':len(clips)})
    generated=[]
    for clip in selected:
        cached=torch.load(R/'lora/latents'/(clip['name']+'.pt'),weights_only=True)
        target=cached['target'].cuda().to(torch.bfloat16);geometry=cached['geometry'].cuda().to(torch.bfloat16)
        seed_latent=torch.zeros_like(target);seed_latent[:,:,:1]=target[:,:,:1]
        for seed in [42,123]:
            directory=out/clip['name']/f'seed{seed}';directory.mkdir(parents=True,exist_ok=True)
            batch=prepare_data_batch(height=352,width=640,num_frames=65,fps=5,
                prompt_embedding=torch.zeros(1,512,1024,device='cuda',dtype=torch.bfloat16))
            batch['precomputed_condition_pose_latent']=geometry
            record(out/'status.json',{'state':'generating','clip':clip['name'],'seed':seed,'time':time.time()})
            begin=time.perf_counter()
            latent=model.generate_samples_from_batch(batch,guidance=0.,seed=seed,state_shape=tuple(target.shape[1:]),n_sample=1,
                num_steps=35,condition_latent=seed_latent,num_condition_t=1,condition_augment_sigma=.0001)
            torch.cuda.synchronize();assert torch.isfinite(latent).all()
            torch.save(latent.cpu(),directory/'generated_latent.pt')
            record(directory/'sampling.json',{'seconds':time.perf_counter()-begin,'seed':seed,'steps':35,'clip':clip,
                 'conditioning_stats':cached['conditioning_stats'],'ground_truth_replacement':False})
            generated.append((clip,directory))
            del latent,batch
        del target,geometry,seed_latent,cached
    model.model.cpu();gc.collect();torch.cuda.empty_cache()
    model.set_up_tokenizer(str(W/'models/Cosmos-Tokenize1-CV8x8x8-720p'))
    vae=model.tokenizer.video_vae;vae._pixel_chunk_duration=65
    vae.register_mean_std(str(W/'models/Cosmos-Tokenize1-CV8x8x8-720p'));model.tokenizer.cuda()
    def decode(latent):
        video=model.decode(latent.cuda().to(torch.bfloat16)).clamp(-1,1)
        frames=((video[0].permute(1,2,3,0).float().cpu().numpy()+1)*127.5).round().astype(np.uint8)
        assert frames.shape==(65,352,640,3);return frames
    for clip,directory in generated:
        save_video(directory,decode(torch.load(directory/'generated_latent.pt',weights_only=True)),5)
    for clip in selected:
        cached=torch.load(R/'lora/latents'/(clip['name']+'.pt'),weights_only=True)
        save_video(out/'vae'/clip['name'],decode(cached['target']),5)
        gt=np.stack([load_rgb(R/'prepared'/clip['sequence']/'images'/f'{fid}.jpg',352,640) for fid in clip['ids']])
        save_video(out/'ground_truth'/clip['name'],(gt*255).round().astype(np.uint8),5)
        del cached,gt
    complete={'state':'completed','time':time.time(),'variant':args.variant,'generated_videos':len(generated),
         'evaluated_sequences':len(clips),'scope':('Training clips, not held-out generalization.' if args.split=='train' else manifest['limitation']),'checkpoint':source}
    record(out/'complete.json',complete)
    record(out/'status.json',complete)
    dist.destroy_process_group()


if __name__=='__main__':main()
