"""The full-gallery model cache is verified and downloads are retryable."""

import hashlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_docs_models.py"
SPEC = importlib.util.spec_from_file_location("prepare_docs_models", SCRIPT)
models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(models)

PAYLOAD = b"model weights"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class TestDocsModels(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.destination = Path(directory.name) / "model.pt"
        self.temporary = self.destination.with_suffix(".pt.part")

    def test_valid_cached_file_never_requests_network(self):
        self.destination.write_bytes(PAYLOAD)
        with patch.object(models, "urlopen") as download:
            models._prepare_model(self.destination, DIGEST)
        download.assert_not_called()

    def test_retries_and_replaces_invalid_cache(self):
        self.destination.write_bytes(b"corrupt cache")
        responses = [OSError("network unavailable"), io.BytesIO(PAYLOAD)]
        with (
            patch.object(models, "urlopen", side_effect=responses) as download,
            patch.object(models, "sleep"),
        ):
            models._prepare_model(self.destination, DIGEST)
        self.assertEqual(download.call_count, 2)
        self.assertEqual(self.destination.read_bytes(), PAYLOAD)
        self.assertFalse(self.temporary.exists())

    def test_invalid_download_never_becomes_a_model(self):
        with (
            patch.object(
                models, "urlopen", side_effect=lambda *a, **k: io.BytesIO(b"bad")
            ) as download,
            patch.object(models, "sleep"),
            self.assertRaises(RuntimeError),
        ):
            models._prepare_model(self.destination, DIGEST)
        self.assertEqual(download.call_count, 4)
        self.assertFalse(self.destination.exists())
        self.assertFalse(self.temporary.exists())
