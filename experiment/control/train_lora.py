"""Use the audited, immutable three-way manifest with the proven LoRA trainer."""
from pathlib import Path
import argparse
import json
import os
import sys

import train_lora_core as trainer

extra=argparse.ArgumentParser(add_help=False)
extra.add_argument('--data-manifest',required=True)
extra.add_argument('--resource-probe',action='store_true')
options,remaining=extra.parse_known_args()
sys.argv=[sys.argv[0],*remaining]


def audited_manifest(args):
    result=json.loads(Path(options.data_manifest).read_text())
    for key,value in [('frames',args.frames),('height',args.height),('width',args.width),
                      ('fps',args.model_fps),('rgb_hz',args.rgb_hz),('lidar_depth_max',args.lidar_depth_max)]:
        if result[key]!=value:raise ValueError(f'Manifest/CLI mismatch: {key}')
    groups=result['split_sequences']
    assert not set(groups['train']) & (set(groups['validation']) | set(groups['test']))
    assert not set(groups['validation']) & set(groups['test'])
    assert result['duplicate_pixel_cross_split_count']==0
    if args.samples_per_gpu is not None:raise ValueError('This run preserves optimizer updates; do not set a sample-count budget')
    if not options.resource_probe and not args.cache_only and not args.evaluate_adapter:
        assert args.steps==714,'Formal LoRA must perform exactly 714 optimizer updates'
    return result


trainer.make_manifest=audited_manifest
if options.resource_probe:
    # These updates are discarded; formal training always starts separately.
    trainer.save_adapter=lambda *args,**kwargs:None
trainer.main()
