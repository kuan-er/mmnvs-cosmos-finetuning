from pathlib import Path
import json
import tempfile
import unittest

from continuation_policy import atomic_json, completed_checkpoints, prune_checkpoints, trim_metrics_for_resume


class CheckpointPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.out = self.root/'continuation'
        (self.out/'checkpoints').mkdir(parents=True)
        atomic_json(self.out/'continuation-owner.json', {'output_dir': str(self.out.resolve()), 'manifest_sha256': 'same-data'})

    def tearDown(self):
        self.temporary.cleanup()

    def checkpoint(self, step):
        path = self.out/'checkpoints'/f'step_{step:06d}'
        path.mkdir()
        (path/'weights').write_bytes(b'checkpoint data')
        atomic_json(path/'complete.json', {'step': step, 'manifest_sha256': 'same-data'})
        return path

    def test_keep_recent_two_and_older_best(self):
        for step in [64, 75, 100, 125, 150, 175]:
            self.checkpoint(step)
        atomic_json(self.out/'best_checkpoint.json', {'path': str(self.out/'checkpoints/step_000100')})
        self.assertEqual(prune_checkpoints(self.out), [64, 75, 125])
        self.assertEqual([row[0] for row in completed_checkpoints(self.out)], [100, 150, 175])

    def test_original_and_symlinks_are_never_deleted(self):
        original = self.root/'original_step_63'
        original.mkdir(); (original/'weights').write_bytes(b'original')
        atomic_json(original/'complete.json', {'step': 999, 'manifest_sha256': 'same-data'})
        (self.out/'checkpoints/step_000999').symlink_to(original, target_is_directory=True)
        atomic_json(self.out/'best_checkpoint.json', {'path': str(original)})
        for step in [64, 75, 100]:
            self.checkpoint(step)
        prune_checkpoints(self.out)
        self.assertEqual((original/'weights').read_bytes(), b'original')
        self.assertTrue((self.out/'checkpoints/step_000999').is_symlink())
        self.assertEqual([row[0] for row in completed_checkpoints(self.out)], [75, 100])

    def test_incomplete_checkpoint_is_not_restorable(self):
        self.checkpoint(75)
        (self.out/'checkpoints/step_000100').mkdir()
        self.assertEqual([row[0] for row in completed_checkpoints(self.out)], [75])

    def test_resume_removes_uncommitted_metric_tail(self):
        path = self.out/'metrics.jsonl'
        path.write_text('{"step":64}\n{"step":65}\n{"step":66}\n{"step":')
        trim_metrics_for_resume(path, 65)
        self.assertEqual([json.loads(line)['step'] for line in path.read_text().splitlines()], [64, 65])


if __name__ == '__main__':
    unittest.main()
