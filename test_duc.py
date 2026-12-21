import tempfile
import unittest
import wave
from pathlib import Path
from duc_model.pipeline import run, RATE, MAX, LIMIT

RAW = " Kirim ke [kurang terdengar]. "


def fake(audio):
    return RAW


def good(*args):
    return dict(clean_text="Kirim ke [kurang terdengar].", review_items=[
        dict(kind="unclear_audio", quote="[kurang terdengar]",
             question="Kirim ke siapa?", options=[])])


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"audio.wav"
        self.write(RATE)

    def write(self, count, sample=b'\x00\x01'):
        with wave.open(str(self.path), "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", ""))
            w.writeframes(sample*count)

    def check(self, status, stt=fake, clean=good):
        out = run(self.path, stt=stt, clean=clean)
        self.assertEqual(out["status"], status)
        self.assertEqual(out["raw_transcript"], RAW if status in ("ok","cleanup_failed") else None)
        self.assertEqual(out["clean_text"] is None, status != "ok")
        return out

    def test_review(self):
        self.assertEqual(self.check("ok")["review_items"][0]["kind"], "unclear_audio")

    def test_normal(self):
        self.path = Path(__file__).with_name("sample.wav")
        self.assertEqual(self.check("ok", clean=lambda *_: dict(clean_text="Open Excel.",review_items=[]))["review_items"], [])

    def test_duration(self):
        self.write(MAX)
        self.check("ok")
        self.write(MAX+1)
        self.check("invalid_audio")

    def test_size(self):
        with self.path.open("ab") as f:
            f.truncate(LIMIT)
        self.check("ok")
        with self.path.open("ab") as f:
            f.write(b"x")
        self.check("invalid_audio")

    def test_silence(self):
        self.check("no_speech", lambda _: "")
        self.write(RATE, bytes(2))
        self.check("no_speech")

    def test_errors(self):
        self.path.write_bytes(b"broken")
        self.check("invalid_audio")
        self.write(RATE)
        self.check("transcription_failed", lambda _: None)
        self.check("cleanup_failed", clean=lambda *_: {})
        bad = good()
        bad["review_items"][0]["quote"] = "invented"
        self.check("cleanup_failed", clean=lambda *_: bad)

    def test_clipping(self):
        self.write(RATE,b'\xff\x7f')
        self.assertIn("clipping", self.check("ok")["audio_warnings"])

    def test_auto_correction(self):
        import json
        case = json.loads(Path(__file__).with_name("regression.v1.json").read_text())[0]
        out = run(self.path, stt=lambda _: case["raw_transcript"])
        self.assertEqual(out["status"], "ok")
        for key, value in case.items():
            self.assertEqual(out[key], value)

    def test_classai(self):
        import json
        from unittest.mock import patch
        parts = [dict(text=RAW, audio_start_ms=20, audio_end_ms=800)]
        with patch.dict("os.environ", CLASSAI_API_KEY="dummy"), patch("duc_model.pipeline.requests.post") as post:
            message = dict(content=json.dumps(good()))
            post.return_value.json.return_value = dict(choices=[dict(finish_reason="stop", message=message)])
            out = run(self.path, stt=lambda _: parts)
            self.assertEqual(post.call_args.args[0], "https://router.classai.id/v1/chat/completions")
            self.assertEqual(out["review_items"][0]["audio_start_ms"], 20)
            self.assertEqual(out["review_items"][0]["audio_end_ms"], 800)
            message["content"] = "broken"
            out = run(self.path, stt=lambda _: parts)
            self.assertEqual(out["status"], "cleanup_failed")
            self.assertEqual(out["raw_transcript"], RAW)

    def test_modal(self):
        from unittest.mock import patch
        from duc_model import pipeline as duc
        with patch.object(duc, "DEVICE", "modal"), patch("modal.Function.from_name") as lookup:
            lookup.return_value.remote.return_value = []
            self.assertEqual(run(self.path)["status"], "no_speech")
            lookup.assert_called_once_with("duc-v1", "recognize_large")
