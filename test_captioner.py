import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import captioner

SAMPLE = Path(__file__).parent / "demo.ppm"


class CaptionTests(unittest.TestCase):
    def test_missing_image(self):
        with self.assertRaisesRegex(captioner.CaptionError, "not found"):
            captioner.caption_image(SAMPLE.with_name("absent.png"))

    def test_invalid_limit(self):
        with self.assertRaisesRegex(captioner.CaptionError, "between"):
            captioner.caption_image(SAMPLE, max_new_tokens=0)

    def test_missing_model_directory(self):
        with self.assertRaisesRegex(captioner.CaptionError, "model directory"):
            captioner.caption_image(SAMPLE, SAMPLE.with_name("absent-model"))

    def test_missing_dependency_import(self):
        with patch("builtins.__import__", side_effect=ImportError("test missing")):
            with self.assertRaisesRegex(captioner.CaptionError, "dependencies unavailable"):
                captioner.load_dependencies()

    def test_cli_dependency_failure_no_caption(self):
        with patch.object(captioner, "load_dependencies",
                          side_effect=captioner.CaptionError("dependencies unavailable")):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(captioner.main([str(SAMPLE)]), 2)
            self.assertEqual(out.getvalue(), "")
            self.assertIn("dependencies unavailable", err.getvalue())

    def mocked_backend(self):
        image, torch, processor, model = (MagicMock() for _ in range(4))
        image.DecompressionBombError = OSError
        return image, torch, processor, model

    def test_missing_weights_no_caption(self):
        backend = self.mocked_backend()
        backend[2].from_pretrained.side_effect = OSError("weights missing")
        with patch.object(captioner, "load_dependencies", return_value=backend):
            with self.assertRaisesRegex(captioner.CaptionError, "weights missing"):
                captioner.caption_image(SAMPLE)

    def test_bad_image_rejected(self):
        backend = self.mocked_backend()
        backend[0].open.side_effect = OSError("bad image")
        with patch.object(captioner, "load_dependencies", return_value=backend):
            with self.assertRaisesRegex(captioner.CaptionError, "Cannot decode"):
                captioner.caption_image(SAMPLE)

    def test_backend_contract_mock_only(self):
        backend = self.mocked_backend()
        image, torch, processor, model = backend
        proc = processor.from_pretrained.return_value
        proc.return_value = {"pixel_values": "mock input"}
        proc.decode.return_value = " mock adapter output "
        with patch.object(captioner, "load_dependencies", return_value=backend):
            result = captioner.caption_image(SAMPLE, max_new_tokens=12)
        processor.from_pretrained.assert_called_once_with(
            captioner.DEFAULT_MODEL, local_files_only=True)
        model.from_pretrained.assert_called_once_with(
            captioner.DEFAULT_MODEL, local_files_only=True, use_safetensors=True)
        model.from_pretrained.return_value.generate.assert_called_once_with(
            pixel_values="mock input", max_new_tokens=12)
        torch.inference_mode.assert_called_once()
        self.assertEqual(result["caption"], "mock adapter output")

    def test_empty_model_output_rejected(self):
        backend = self.mocked_backend()
        backend[2].from_pretrained.return_value.decode.return_value = "  "
        with patch.object(captioner, "load_dependencies", return_value=backend):
            with self.assertRaisesRegex(captioner.CaptionError, "empty caption"):
                captioner.caption_image(SAMPLE)


if __name__ == "__main__":
    unittest.main()
