"""The full-gallery model cache is verified and downloads are retryable."""

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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
        with patch.object(models, "_download_model") as download:
            models._prepare_model(self.destination, DIGEST)
        download.assert_not_called()

    def test_retries_and_replaces_invalid_cache(self):
        self.destination.write_bytes(b"corrupt cache")

        def download_file(name, temporary):
            if download.call_count == 1:
                temporary.write_bytes(PAYLOAD[:4])
                raise OSError("network interrupted")
            temporary.write_bytes(PAYLOAD)

        with (
            patch.object(
                models, "_download_model", side_effect=download_file
            ) as download,
            patch.object(models, "sleep"),
        ):
            models._prepare_model(self.destination, DIGEST)
        self.assertEqual(download.call_count, 2)
        self.assertEqual(self.destination.read_bytes(), PAYLOAD)
        self.assertFalse(self.temporary.exists())

    def test_invalid_download_never_becomes_a_model(self):
        with (
            patch.object(
                models,
                "_download_model",
                side_effect=lambda name, temporary: temporary.write_bytes(b"bad"),
            ) as download,
            patch.object(models, "sleep"),
            self.assertRaises(RuntimeError),
        ):
            models._prepare_model(self.destination, DIGEST)
        self.assertEqual(download.call_count, 4)
        self.assertFalse(self.destination.exists())
        self.assertFalse(self.temporary.exists())

    def test_https_download_rejects_redirects(self):
        requests = MagicMock()
        response = requests.get.return_value.__enter__.return_value
        response.status_code = 302

        with (
            patch.dict(sys.modules, {"requests": requests}),
            self.assertRaisesRegex(OSError, "HTTP 302"),
        ):
            models._download_model(self.destination.name, self.temporary)
        requests.get.assert_called_once_with(
            f"{models.BASE_URL}/{self.destination.name}",
            stream=True,
            timeout=60,
            allow_redirects=False,
        )
        self.assertTrue(
            models.BASE_URL.startswith("https://raw.githubusercontent.com/")
        )
        self.assertFalse(self.temporary.exists())
