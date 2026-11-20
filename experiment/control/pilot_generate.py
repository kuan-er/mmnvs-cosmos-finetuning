"""Two-step sampler and VAE compatibility check, not a quality evaluation."""
from pathlib import Path
import gc
import json
import time
import torch
import torch.distributed as dist
from train_lora_core import DiffusionGen3CModel,load_model_by_config,load_network_model
from cosmos_predict1.diffusion.inference.inference_utils import prepare_data_batch

W=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
R=W/'experiments/data_261103_20261105'


@torch.inference_mode()
def main():
    torch.cuda.set_device(0);dist.init_process_group('nccl')
    path=next((R/'pilot-cache/latents').glob('train_*.pt'))
    cached=torch.load(path,weights_only=True)
    model=load_model_by_config('GEN3C_Cosmos_7B','cosmos_predict1/diffusion/config/config.py',DiffusionGen3CModel)
    load_network_model(model,str(W/'models/Gen3C-Cosmos-7B/model.pt'))
    model.requires_grad_(False);model.net.eval()
    target=cached['target'].cuda().to(torch.bfloat16)
    seed=torch.zeros_like(target);seed[:,:,:1]=target[:,:,:1]
    batch=prepare_data_batch(height=352,width=640,num_frames=65,fps=5,prompt_embedding=torch.zeros(1,512,1024,device='cuda',dtype=torch.bfloat16))
    batch['precomputed_condition_pose_latent']=cached['geometry'].cuda().to(torch.bfloat16)
    begin=time.time()
    latent=model.generate_samples_from_batch(batch,guidance=0.,seed=42,state_shape=tuple(target.shape[1:]),n_sample=1,num_steps=2,
                                            condition_latent=seed,num_condition_t=1,condition_augment_sigma=.0001)
    assert torch.isfinite(latent).all()
    model.model.cpu();del batch,seed,target;gc.collect();torch.cuda.empty_cache()
    model.set_up_tokenizer(str(W/'models/Cosmos-Tokenize1-CV8x8x8-720p'))
    vae=model.tokenizer.video_vae;vae._pixel_chunk_duration=65;vae.register_mean_std(str(W/'models/Cosmos-Tokenize1-CV8x8x8-720p'))
    model.tokenizer.cuda();video=model.decode(latent.to(torch.bfloat16))
    assert tuple(video.shape)==(1,3,65,352,640) and torch.isfinite(video).all()
    result={'passed':True,'shape':list(video.shape),'sampling_steps':2,'seconds':time.time()-begin,
            'scope':'65-frame new-data sampler/decode compatibility only; no quality claim and no trained model saved'}
    (R/'pilot-generation-status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
