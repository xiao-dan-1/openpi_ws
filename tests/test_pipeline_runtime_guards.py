"""Exercise entrypoint safeguards without loading GPU or model dependencies."""
import contextlib
import dataclasses
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pipeline.common import config as common_config
from pipeline.train import run as train


@dataclasses.dataclass
class Schedule:
    peak_lr: float = 5e-5


class RuntimeFixture(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.run_dir = self.root / "runs/pi05_libero/demo"
        self.run_dir.mkdir(parents=True)
        self.manifest = self.run_dir / "config.json"
        self.config = SimpleNamespace(
            name="pi05_libero", checkpoint_dir=self.root / "checkpoints/pi05_libero/demo",
            assets_dirs=self.root / "assets/pi05_libero", batch_size=16, num_workers=0,
            num_train_steps=30000, ema_decay=None, lr_schedule=Schedule(), resume=False,
            model=SimpleNamespace(pi05=True, paligemma_variant="gemma_2b_lora",
                                  action_expert_variant="gemma_300m_lora", action_horizon=10,
                                  action_dim=32, max_token_len=200, discrete_state_input=False),
        )
        self.stack.enter_context(patch.object(common_config, "WORKSPACE", self.root))
        self.stack.enter_context(patch.object(common_config, "verify_upstream_revision",
                                             return_value=common_config.UPSTREAM_COMMIT))
        self.jax = SimpleNamespace(default_backend=lambda: "gpu", device_count=lambda: 1)

    def patch(self, target, name, **kwargs):
        return self.stack.enter_context(patch.object(target, name, **kwargs))


class TrainingResumeTest(RuntimeFixture):
    def setUp(self):
        super().setUp()
        self.config.resume = True
        self.config.checkpoint_dir.mkdir(parents=True)
        self.manager = Mock()
        self.manager.__enter__ = Mock(return_value=self.manager)
        self.manager.__exit__ = Mock(return_value=False)
        self.orbax = SimpleNamespace(CheckpointManager=Mock(return_value=self.manager),
                                    CheckpointManagerOptions=Mock())
        self.stack.enter_context(patch.dict(sys.modules, {
            "jax": self.jax, "orbax": SimpleNamespace(checkpoint=self.orbax),
            "orbax.checkpoint": self.orbax,
        }))
        self.patch(sys, "argv", new=["train", "--gpu", "0", "--exp-name", "demo", "--batch-size", "16", "--resume"])
        self.patch(train, "WORKSPACE", new=self.root)
        dataset_info = self.root / "datasets/libero/meta/info.json"
        dataset_info.parent.mkdir(parents=True)
        dataset_info.touch()
        self.stack.enter_context(patch.dict(os.environ, {"XLA_CLIENT_MEM_FRACTION": "0.8"}))
        self.patch(train, "require_assets")
        self.patch(train, "build_config", return_value=self.config)
        self.official = self.patch(train, "load_official_script")
        self.write_manifest = self.patch(train, "write_manifest", wraps=common_config.write_manifest)
        self.manifest.write_text(json.dumps(common_config.describe(self.config, "smoke")))

    def test_empty_or_zero_only_checkpoint_refuses_resume(self):
        for steps in [(), (0,)]:
            with self.subTest(steps=steps):
                for step in steps:
                    (self.config.checkpoint_dir / str(step)).mkdir()
                self.manager.latest_step.return_value = max(steps) if steps else None
                with self.assertRaisesRegex(ValueError, "No completed nonzero checkpoint"):
                    train.main()
                self.official.assert_not_called()
                self.write_manifest.assert_not_called()
                self.manager.__exit__.assert_called()

    def test_uncommitted_numbered_directory_cannot_enable_resume(self):
        (self.config.checkpoint_dir / "999").mkdir()
        self.manager.latest_step.return_value = None
        with self.assertRaisesRegex(ValueError, "No completed nonzero checkpoint"):
            train.main()
        self.official.assert_not_called()
        self.write_manifest.assert_not_called()

    def test_committed_nonzero_checkpoint_launches_trainer_read_only(self):
        self.manager.latest_step.return_value = 50
        train.main()
        self.orbax.CheckpointManagerOptions.assert_called_once_with(read_only=True, create=False)
        self.orbax.CheckpointManager.assert_called_once_with(
            self.config.checkpoint_dir, options=self.orbax.CheckpointManagerOptions.return_value)
        self.manager.__exit__.assert_called_once()
        self.official.return_value.main.assert_called_once_with(self.config)
        record = json.loads((self.run_dir / "resume_config.json").read_text())
        self.assertEqual(record["allocator_settings"]["memory_fraction"], 0.75)

    def test_explicit_fraction_is_applied_and_recorded(self):
        self.manager.latest_step.return_value = 50
        sys.argv.extend(["--memory-fraction", "0.98"])
        train.main()
        self.assertNotIn("XLA_CLIENT_MEM_FRACTION", os.environ)
        self.assertEqual(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"], "0.98")
        record = json.loads((self.run_dir / "resume_config.json").read_text())
        self.assertEqual(record["allocator_settings"]["memory_fraction"], 0.98)

    def test_changed_batch_is_rejected_before_launching_trainer(self):
        self.manager.latest_step.return_value = 50
        self.config.batch_size = 1
        with self.assertRaisesRegex(ValueError, "Resume configuration changed: batch_size"):
            train.main()
        self.official.assert_not_called()
        self.write_manifest.assert_not_called()


if __name__ == "__main__":
    unittest.main()
