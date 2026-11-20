"""Record tracked source file hashes without including local config or generated files."""
from pathlib import Path
import hashlib
import json
import subprocess

root = Path(__file__).resolve().parents[1]
names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
rows = []
for name in sorted(names):
    if not name or name == 'FILES.sha256.json':
        continue
    path = root/name
    if not path.is_file():
        raise SystemExit(f'Tracked source file missing: {name}')
    rows.append({'path': name, 'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
(root/'FILES.sha256.json').write_text(json.dumps({'scope':'All tracked repository files except this manifest',
    'file_count':len(rows),'total_bytes':sum(r['bytes'] for r in rows),'files':rows},indent=2)+'\n')
print(f'Recorded {len(rows)} source files.')
