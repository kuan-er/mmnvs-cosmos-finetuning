#!/usr/bin/env bash
set -Eeuo pipefail
RUNTIME=/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace
CONDA=/inspire/hdd/project/roboticsystem2/ky26063/bench2dex_stuff/miniconda3/bin/conda
BASE_ENV=/inspire/hdd/project/roboticsystem2/ky26063/bench2dex_stuff/miniconda3/envs/cosmos_policy
MMNVS_ENV="$RUNTIME/envs/cosmos_dit"
mkdir -p "$RUNTIME/envs" "$RUNTIME/logs"
exec 9>"$RUNTIME/envs/environment.lock"
flock -n 9
if [[ ! -f "$MMNVS_ENV/.clone-complete" ]]; then
  "$CONDA" create --prefix "$MMNVS_ENV" --clone "$BASE_ENV" --copy --offline --yes
  touch "$MMNVS_ENV/.clone-complete"
fi
"$BASE_ENV/bin/python" - <<'PY' > "$RUNTIME/envs/cuda-stack-constraints.txt"
import importlib.metadata as metadata
for package in metadata.distributions():
    name = package.metadata['Name']
    if name in {'torch', 'torchvision', 'torchaudio', 'triton'} or name.startswith(('nvidia-', 'transformer-engine')):
        print(f'{name}=={package.version}')
PY
"$MMNVS_ENV/bin/python" -m pip install --disable-pip-version-check \
  --constraint "$RUNTIME/envs/cuda-stack-constraints.txt" \
  'nvidia-modelopt==0.23.2' 'peft==0.14.0' \
  'numpy==1.26.4' 'diffusers==0.32.2' 'transformers==4.49.0' \
  'megatron-core==0.10.0' 'warp-lang==1.7.2' 'tensorboard' \
  'attrs==25.1.0' 'better-profanity==0.7.0' 'iopath==0.1.10' \
  'hydra-core==1.3.2' 'omegaconf==2.3.0' 'imageio[pyav,ffmpeg]==2.37.0' \
  'opencv-python==4.10.0.84' 'mediapy==1.2.2' 'termcolor==2.5.0' \
  'sentencepiece==0.2.0' 'boto3==1.35.99' 'nltk==3.9.1' \
  'einops==0.8.1' 'pandas==2.2.3' 'scipy' 'safetensors==0.5.3' \
  'pillow' 'tqdm' 'loguru' 'pyyaml' 'packaging' 'py7zr'
"$MMNVS_ENV/bin/python" -m pip freeze > "$RUNTIME/envs/pip-freeze.txt"
"$MMNVS_ENV/bin/python" - <<'PY'
import json,sys,time
from pathlib import Path
import importlib.metadata as m
root=Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
names=['torch','torchvision','transformer-engine','megatron-core','diffusers','numpy','warp-lang','tensorboard']
record={'prepared_at':time.time(),'python':sys.version,'packages':{n:m.version(n) for n in names},'state':'packages_installed_imports_not_yet_verified'}
(root/'envs/environment.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
PY
