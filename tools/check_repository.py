"""CPU-only checks; does not load models, access a GPU or start training."""
from pathlib import Path
import ast
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env['PYTHONDONTWRITEBYTECODE'] = '1'
def run(argv):
    result = subprocess.run([sys.executable, '-B', *map(str,argv)], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout

names = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
python_files = [ROOT/n for n in names if n.endswith('.py')]
for path in python_files:
    ast.parse(path.read_text(), filename=str(path))
run([ROOT/'tools/verify_files.py'])
run([ROOT/'experiment/control/continuation/test_continuation_policy.py'])
with tempfile.TemporaryDirectory() as directory:
    for mode in ['resume','infer']:
        out = Path(directory)/mode
        report = run([ROOT/'tools/run.py',mode,'--output',out])
        plan = json.loads(report.split('\nCOMMAND:',1)[0])
        assert plan['execute'] is False and not out.exists()
        assert plan['cwd'] == str(ROOT/'project')
        assert '/inspire/' not in json.dumps(plan), 'Default recipe still depends on the old platform'
    out = Path(directory)/'must-not-exist'
    rejected = subprocess.run([sys.executable,'-B',str(ROOT/'tools/run.py'),'resume','--output',str(out),
        '--execute','--expected-hostname','not-a-real-training-host'],cwd=ROOT,env=env,capture_output=True,text=True)
    assert rejected.returncode != 0 and not out.exists()
manifest = json.loads((ROOT/'FILES.sha256.json').read_text())
assert {r['path'] for r in manifest['files']} == {n for n in names if n and n != 'FILES.sha256.json'}
for name in names:
    if not name:
        continue
    path = ROOT/name
    assert path.stat().st_size < 50*1024*1024, name
    assert path.suffix.lower() not in {'.pt','.pth','.distcp','.safetensors','.ckpt','.npz','.npy','.mp4','.7z'}, name
print(json.dumps({'passed':True,'python_files':len(python_files),'manifest_files':len(manifest['files']),
    'checkpoint_retention_tests':4,'dry_run_modes':['resume','infer'],'gpu_jobs_started':0},indent=2))
