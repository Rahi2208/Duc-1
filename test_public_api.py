from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from huggingface_hub.errors import LocalEntryNotFoundError

from duc_model import clean_text, transcribe
from duc_model.speech import load_model


class PublicAPITests(unittest.TestCase):
    def test_audio_bytes_use_local_pipeline(self):
        audio = Path(__file__).with_name("sample.wav").read_bytes()
        with patch("duc_model.speech.recognize", return_value=[{"text": " Buka Gmail."}]) as stt:
            with patch("duc_model.pipeline.post") as cloud:
                result = transcribe(audio, language="id", download=False)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["raw_transcript"], " Buka Gmail.")
        self.assertEqual(result["clean_text"], "Buka Gmail.")
        self.assertEqual(stt.call_args.args[1:], ("tiny", "cpu"))
        self.assertEqual(stt.call_args.kwargs, {"offline": True, "language": "id", "allow_download": False})
        cloud.assert_not_called()

    def test_cleanup_only(self):
        self.assertEqual(clean_text("Eee, buka Excel, eh Gmail"), {
            "clean_text": "buka Gmail.",
            "review_items": [],
        })

    def test_invalid_audio_keeps_typed_response(self):
        with patch("duc_model.speech.recognize") as stt:
            result = transcribe(b"invalid audio")
        self.assertEqual(result["status"], "invalid_audio")
        self.assertIsNone(result["clean_text"])
        stt.assert_not_called()

    def test_missing_weights_only_download_when_enabled(self):
        self.addCleanup(load_model.cache_clear)
        with TemporaryDirectory() as directory:
            Path(directory, "tokenizer.json").touch()
            missing = LocalEntryNotFoundError("weights not cached")
            with patch("faster_whisper.utils.download_model", side_effect=[missing, missing, directory]) as fetch:
                with patch("faster_whisper.WhisperModel") as model:
                    with self.assertRaises(LocalEntryNotFoundError):
                        load_model("tiny", "cpu", offline=True)
                    load_model("tiny", "cpu", offline=True, allow_download=True)
            self.assertEqual(fetch.call_args_list, [
                call("tiny", local_files_only=True),
                call("tiny", local_files_only=True),
                call("tiny"),
            ])
            model.assert_called_once_with(directory, local_files_only=True, device="cpu", cpu_threads=3, compute_type="int8")
