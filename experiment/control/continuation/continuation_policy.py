"""Checkpoint retention confined to this continuation's own output directory."""
from pathlib import Path
import json
import re
import shutil
import time


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def completed_checkpoints(out):
    root = Path(out) / 'checkpoints'
    records = []
    for directory in root.glob('step_*'):
        if directory.is_symlink() or not re.fullmatch(r'step_\d+', directory.name):
            continue
        marker = directory / 'complete.json'
        if marker.is_file():
            data = json.loads(marker.read_text())
            assert int(directory.name[5:]) == data['step'], str(directory)
            records.append((data['step'], directory, data))
    return sorted(records)


def prune_checkpoints(out, keep_last=2):
    """Keep recent complete snapshots plus the validation-best snapshot.

    Original checkpoints outside this new run are never deletion candidates.
    Incomplete writes are not considered restorable or eligible for retention.
    """
    out = Path(out)
    assert keep_last >= 2
    owner = json.loads((out / 'continuation-owner.json').read_text())
    assert owner['output_dir'] == str(out.resolve())
    records = completed_checkpoints(out)
    keep = {path.resolve() for _, path, _ in records[-keep_last:]}
    best = out / 'best_checkpoint.json'
    if best.exists():
        keep.add(Path(json.loads(best.read_text())['path']).resolve())
    removed = []
    root = (out / 'checkpoints').resolve()
    for step, path, record in records:
        if path.resolve() in keep:
            continue
        assert path.resolve().parent == root and not path.is_symlink()
        assert record['manifest_sha256'] == owner['manifest_sha256']
        shutil.rmtree(path)
        removed.append(step)
    if removed:
        with (out / 'retention-events.jsonl').open('a') as stream:
            stream.write(json.dumps({'time': time.time(), 'removed_steps': removed,
                                     'policy': 'latest two plus validation best; continuation only'}) + '\n')
    return removed


def trim_metrics_for_resume(path, step):
    path = Path(path)
    if not path.exists():
        return
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break  # A killed writer may leave one incomplete trailing line.
        if row['step'] <= step:
            rows.append(row)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    temporary.replace(path)
