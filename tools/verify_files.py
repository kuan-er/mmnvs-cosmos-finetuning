"""Verify every file recorded in the final code-package manifest."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root/'FILES.sha256.json').read_text())
failures = []
for item in manifest['files']:
    path = root/item['path']
    if not path.is_file() or path.stat().st_size != item['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        failures.append(item['path'])
print(json.dumps({'checked_files': len(manifest['files']), 'passed': not failures, 'failures': failures}, indent=2))
raise SystemExit(1 if failures else 0)
