from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from huggingface_hub.errors import LocalEntryNotFoundError

from duc_model import clean_text, transcribe
from duc_model.speech import load_model, recognize


class PublicAPITests(unittest.TestCase):
    def test_audio_bytes_use_local_pipeline(self):
        audio = Path(__file__).with_name("sample.wav").read_bytes()
        with patch("duc_model.speech.recognize", return_value=[{"text": " Buka Gmail."}]) as stt:
            with patch("duc_model.pipeline.post") as cloud:
                result = transcribe(audio, language="id", download=False)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["raw_transcript"], " Buka Gmail.")
        self.assertEqual(result["clean_text"], "Buka Gmail.")
        self.assertEqual(stt.call_args.args[1:], ("medium", "cpu"))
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

    def recognize_times(self, *times):
        """Run recognize on the 2262 ms sample with fixed segment times in seconds."""
        audio = Path(__file__).with_name("sample.wav").read_bytes()
        segments = [SimpleNamespace(text=" Halo.", start=start, end=end,
                                    words=[SimpleNamespace(word=" Halo.", start=start, end=end)])
                    for start, end in times]
        with patch("duc_model.speech.load_model") as model:
            model.return_value.transcribe.return_value = segments, None
            return recognize(audio, "tiny", "cpu", offline=True, words=True)

    def test_times_past_the_end_are_clamped(self):
        parts = self.recognize_times((0, 2.0), (2.0, 3.0), (2.5, 3.0))
        self.assertEqual([(p["audio_start_ms"], p["audio_end_ms"]) for p in parts],
                         [(0, 2000), (2000, 2262), (2261, 2262)])
        self.assertEqual(parts[1]["words"][0]["audio_end_ms"], 2262)

    def test_invalid_segment_times_are_rejected(self):
        for times in ([(1.0, 1.0)], [(1.0, 2.0), (0.5, 2.0)], [(0, float("nan"))]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                self.recognize_times(*times)
