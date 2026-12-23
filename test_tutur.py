from datetime import datetime
from io import BytesIO
import json
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from duc_model import Session
from duc_model.metrics import compare_noise, measure
from duc_model.tutur import utterances


def now():
    return datetime(2026, 12, 31, 23, 10, tzinfo=ZoneInfo("Asia/Jakarta"))


class TuturTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(now=now)
        self.run_text = self.session.process

    def test_type(self):
        raw = "Type bang kayaknya gua hari ini agak telat deh sekitar 15 menit, eh 20 menit, soalnya masih di jalan."
        result = self.run_text(raw)
        self.assertEqual(result["output"], "Bang, kayaknya gua hari ini agak telat sekitar 20 menit, soalnya masih di jalan.")
        self.assertEqual(result["raw_transcript"], raw)
        self.assertEqual(self.run_text("Type selamat pagi pak, mohon maaf saya kemungkinan akan datang terlambat sekitar 20 menit dikarenakan masih dalam perjalanan.")["output"],
                         "Selamat pagi, Pak. Mohon maaf, saya kemungkinan akan datang terlambat sekitar 20 menit karena masih dalam perjalanan.")
        self.assertEqual(self.run_text('Type jangan kirim 007 paragraf baru mungkin "koma" nanti')["output"],
                         'Jangan kirim 007.\n\nMungkin "koma" nanti.')

    def test_prompt(self):
        result = self.run_text("Gua mau bikin backend buat Hustl pake Golang, coba suruh Claude bikin authentication dulu pake GitHub OAuth, database SQLite, terus jangan kerjain fitur agents dulu. Kasih dokumentasi sama test-nya juga.")
        for phrase in ["## Objective", "## Tasks", "## Context", "## Requirements", "## Constraints",
                       "## Expected Output", "Jangan kerjain fitur agents", "GitHub OAuth", "SQLite", "Hustl"]:
            self.assertIn(phrase, result["output"])
        self.assertEqual(self.run_text("Apa itu JWT?", focus="ai")["output"], "Apa itu JWT?")
        self.assertEqual(self.run_text("Type apa itu JWT?", focus="ai")["intent"], "type")

    def test_notes(self):
        first = self.run_text("Create note, kayaknya Go.")
        self.assertIsNone(first["output"])
        self.assertEqual(self.run_text("save")["status"], "clarify")
        self.run_text("Bikin playground. Model apa?")
        result = self.run_text("And done")
        for field in ["## Summary", "## Ideas", "## Action Items", "## Open Questions"]:
            self.assertIn(field, result["output"])
        self.assertNotIn("## Decisions", result["output"])
        self.assertEqual(self.run_text("Open Gmail")["status"], "clarify")
        updated = self.run_text("Ganti Go jadi Kotlin and done")
        self.assertEqual(updated["draft_id"], first["draft_id"])
        self.assertIn("Kotlin", updated["output"])
        self.assertEqual(self.run_text("save")["output"], updated["output"])
        self.assertEqual(self.run_text("save")["status"], "clarify")

    def test_journal(self):
        item = self.run_text("I want to journal. Gua seneng. Tapi gua juga overwhelmed. And done.")
        self.assertIn("2026-12-31", item["output"])
        self.assertIn("Gua seneng.\n\nTapi gua juga overwhelmed.", item["output"])
        self.assertNotIn("## Summary", item["output"])
        self.assertEqual(self.run_text("cancel")["delivery"], "cancel")

    def test_rewrite(self):
        raw = "Ubah jadi lebih professional: kayaknya project ini bakalan selesai minggu depan kalau gaada masalah lagi."
        self.assertEqual(self.run_text(raw)["output"], "Sepertinya proyek ini akan selesai minggu depan apabila tidak ada masalah lagi.")
        self.assertEqual(self.run_text("hapus bagian Go", source="Go dan Go")["status"], "clarify")
        self.run_text("Type saya pilih Go", target="A")
        self.assertEqual(self.run_text("Ganti Go jadi Rust", target="B")["status"], "clarify")
        self.assertEqual(self.run_text("Ganti Go jadi Rust", target="A", revision=1)["status"], "stale")
        self.assertEqual(self.run_text("Ganti Go jadi Rust", target="A")["output"], "Saya pilih Rust.")
        self.assertEqual(self.run_text("Undo", target="A")["output"], "Saya pilih Go.")

    def test_agenda(self):
        text = "Create agenda, besok meeting sama tim Hustl jam 10 pagi selama satu jam, bahas authentication dan agent pipeline. And done."
        item = self.run_text(text)["output"][0]
        self.assertEqual(item, dict(title="meeting", date="2027-01-01", start_time="10:00",
                                    end_time="11:00", duration_minutes=60, timezone="Asia/Jakarta",
                                    participants="tim Hustl", description="bahas authentication dan agent pipeline"))
        self.run_text("cancel")
        items = self.run_text("Agenda besok rapat jam 13:15 dan lusa workshop seharian and done")["output"]
        self.assertEqual(len(items), 2)
        self.assertNotIn("end_time", items[0])
        self.assertTrue(items[1]["all_day"])

    def test_reminder(self):
        text = "Remind me besok jam 8 pagi buat testing noise filtering Tutur. Repeat tiap hari selama seminggu. And done."
        item = self.run_text(text)["output"][0]
        self.assertEqual(item["time"], "08:00")
        self.assertEqual(item["recurrence"], dict(frequency="daily", count=7))
        self.run_text("cancel")
        item = self.run_text("Remind me in two hours to call Maya and done")["output"][0]
        self.assertEqual((item["date"], item["time"]), ("2027-01-01", "01:10"))
        self.run_text("cancel")
        self.assertEqual(self.run_text("Remind me tomorrow morning to call Maya and done")["status"], "clarify")
        self.assertEqual(self.run_text("at 9 am")["output"][0]["time"], "09:00")

    def test_command(self):
        result = self.run_text("Open Claude new chat and type explain how JWT authentication works in Go.")
        self.assertEqual(result["output"]["actions"], [
            dict(id="1", type="open_app", target="Claude"),
            dict(id="2", type="open_new_chat", depends_on=["1"]),
            dict(id="3", type="insert_text", text="Explain how JWT authentication works in Go.", depends_on=["2"])])
        json.dumps(result)
        for text in ["Open source project", "Jangan buka Gmail", "Open Claude or Gmail", "Open it", "Open Gmail and send a message", "Buka [kurang terdengar]"]:
            self.assertEqual(self.run_text(text)["status"], "clarify")

    def test_paused_and_unclear(self):
        self.session.pause()
        self.assertEqual(self.session.audio(b"")["status"], "paused")
        self.session.resume()
        with patch("duc_model.transcribe", return_value=dict(status="ok", raw_transcript="Open Gmail",
                  review_items=[dict(kind="unclear_audio")], audio_warnings=[])):
            result = self.session.audio(b"audio")
            self.assertEqual(result["delivery"], "repeat")
            self.assertNotIn("output", result)

    def test_specialized_formatter(self):
        session = Session(classai=True)
        with patch("duc_model.pipeline.post") as post:
            post.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": '{"text":"Kirim 7."}'}}]}
            self.assertEqual(session.process("Type jangan kirim 007")["status"], "clarify")
            self.assertEqual(session.revision, 0)
            self.assertIn("Plain dictation", post.call_args.kwargs["json"]["messages"][0]["content"])

    def test_chunks(self):
        silence = bytes(640)
        sound = b"\x00\x10"*320
        stream = BytesIO(silence*50 + sound*10 + silence*50 + sound)
        self.assertEqual(list(utterances(stream)), [silence*15 + sound*10 + silence*35, silence*15 + sound])

    def test_metrics(self):
        rows = [dict(heard="kode 007", entities=["007"], command=False, condition="noisy", audio="1.wav")]
        out = dict(status="ok", raw_transcript="kode 07", review_items=[], audio_warnings=[], clean_text="Kode 07.")
        results = [dict(output=out, seconds=1)]
        scores = measure(rows, results)
        self.assertEqual(scores["wer"], 0.5)
        self.assertEqual(scores["cer"], 1/8)
        self.assertEqual(scores["entity_accuracy"], 0)
        self.assertIsNone(scores["semantic_fidelity"])
        self.assertIsNone(compare_noise(rows, dict(results=results), dict(results=results))["target_met"])

    def test_bilingual_and_glossary(self):
        from pathlib import Path
        from types import SimpleNamespace

        segment = SimpleNamespace(text=" Buka Gmail", avg_logprob=-1.5, no_speech_prob=0.2, start=0, end=1)
        with patch("duc_model.speech.load_model") as model:
            model.return_value.transcribe.return_value = [segment], SimpleNamespace(language="id")
            result = self.session.audio(Path(__file__).with_name("sample.wav"), language="mixed", glossary=["Gmail"])
            options = model.return_value.transcribe.call_args.kwargs
        self.assertTrue(options["multilingual"])
        self.assertIsNone(options["language"])
        self.assertEqual(options["hotwords"], "Gmail")
        self.assertEqual(result["language"], "id")
        self.assertEqual(result["raw_transcript"], " Buka Gmail")
        self.assertEqual(result["review_items"][0]["audio_end_ms"], 1000)
        self.assertEqual(result["delivery"], "repeat")
        self.assertNotIn("output", result)

    def test_calendar_fields(self):
        item = self.run_text("Agenda 3 Januari 2027 meeting dengan Mira di kantor jam delapan pagi WIB ingatkan 15 menit sebelumnya and done")["output"][0]
        self.assertEqual(item["location"], "kantor")
        self.assertEqual(item["participants"], "Mira")
        self.assertEqual(item["date"], "2027-01-03")
        self.assertEqual(item["reminder_minutes_before"], 15)
        self.assertEqual(item["start_time"], "08:00")
        self.run_text("cancel")
        for text in ["Agenda besok jam 9 diskusi", "Agenda 2027-02-30 rapat", "Agenda makan besok atau lusa",
                     "Remind me tomorrow at 25:00 to call", "Remind me tomorrow morning to call", "Reminder"]:
            with self.subTest(text=text):
                self.assertEqual(Session(now=now).process(text + " and done")["status"], "clarify")

    def test_followup_app(self):
        self.run_text("Open Claude")
        self.assertEqual(self.run_text("Type Explain JWT.")["expected_app"], "Claude")
        self.assertEqual(self.run_text("Ganti JWT jadi OAuth.")["output"], "Explain OAuth.")
        self.run_text("Buka Gmail dan ketik hai Ana.")
        result = self.run_text("Ganti Ana jadi Rina")
        self.assertEqual(result["expected_app"], "Gmail")
        self.assertEqual(result["output"], "Hai Rina.")

    def test_invalid_plan(self):
        from duc_model.formatters import Clarify, validate_plan
        for actions in [[dict(type="send_message", id="1")],
                        [dict(type="open_app", id="1", target="Claude"),
                         dict(type="insert_text", id="2", text="Hi", depends_on=["2"])]]:
            with self.assertRaises(Clarify):
                validate_plan(dict(intent="command", actions=actions))

    def test_uncertain_content_and_literal(self):
        for text in ["Gua belum yakin.", "Mungkin bukan 007.", "Never send it.", "Jangan kirim foo_bar."]:
            self.assertEqual(self.run_text("Type " + text)["output"], text)
        self.assertEqual(self.run_text("Type gua gua mau 15 menit, eh 20 menit.")["output"], "Gua mau 20 menit.")
        self.assertEqual(self.run_text("Type jangan hapus ini.")["intent"], "type")
        self.assertEqual(self.run_text("Terjemahkan ke Inggris", source="hai")["status"], "clarify")
        self.assertEqual(self.run_text("Bikin lebih professional", source='gua pakai "gua"')["output"], 'Saya pakai "gua"')

    def test_noise_gate(self):
        rows = [dict(audio=f"{i}.wav", heard="halo", condition="clean" if i < 30 else "noisy") for i in range(90)]

        def run(misses):
            return dict(results=[dict(seconds=0.1, output=dict(status="ok", clean_text="Halo.",
                                     raw_transcript="x" if i >= 90-misses else "halo")) for i in range(90)])
        self.assertTrue(compare_noise(rows, run(10), run(8))["target_met"])
        self.assertFalse(compare_noise(rows, run(10), run(9))["target_met"])
        self.assertIsNone(compare_noise(rows, run(0), run(0))["target_met"])
        bad = run(8)
        bad["results"][0]["output"]["status"] = "no_speech"
        self.assertIsNone(compare_noise(rows, run(10), bad)["target_met"])

    def test_supported_apps(self):
        session = Session(apps=["Kalkulator"])
        self.assertEqual(session.process("Open Gmail")["status"], "clarify")
        self.assertEqual(session.process("Buka kalkulator")["output"]["actions"][0]["target"], "Kalkulator")
        self.assertEqual(session.process("Buka kalkulator", mode="type")["output"], "Buka kalkulator.")

    def test_mic_pause_closes_capture_and_resume_reopens(self):
        from threading import Event
        from duc_model.tutur import listen

        paused = Event()
        resumed = Event()
        processes = []

        class Recorder:
            def __init__(self, *args, **kwargs):
                self.stdout = BytesIO()
                self.closed = Event()
                processes.append(self)

            def terminate(self):
                self.closed.set()

            def poll(self):
                return 0 if self.closed.is_set() else None

            def wait(self, timeout=None):
                self.closed.wait(3)
                return 0

        def controls():
            yield "pause"
            self.assertTrue(paused.wait(3))
            yield "resume"
            self.assertTrue(resumed.wait(3))
            yield "quit"

        def capture(result):
            if result["status"] == "paused":
                self.assertTrue(processes[0].closed.is_set())
                paused.set()
            elif result["status"] == "recording":
                resumed.set()

        with patch("duc_model.tutur.subprocess.Popen", Recorder), patch("builtins.input", side_effect=controls()), \
                patch("duc_model.tutur.emit", side_effect=capture):
            listen(self.session, {})
        self.assertTrue(resumed.is_set())
        self.assertEqual(len(processes), 2)
        self.assertTrue(all(p.closed.is_set() for p in processes))

    def test_suspect_stt(self):
        from duc_model.speech import suspicious_repeat
        self.assertTrue(suspicious_repeat("Mereka-mereka-mereka."))
        self.assertTrue(suspicious_repeat("Jangan Kevin Kevin, Kevin, Kevin."))
        self.assertFalse(suspicious_repeat("Anak-anak belum pulang."))
        with patch("duc_model.transcribe", return_value=dict(status="ok", language="ru", raw_transcript="Open Gmail",
                  audio_warnings=[], review_items=[])):
            result = self.session.audio(b"test")
        self.assertEqual(result["delivery"], "repeat")
        self.assertNotIn("output", result)

    def test_app_dataset(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from evaluate import read_dataset, evaluate

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.webm").touch()
            clip = dict(audio="a.webm", language="id", heard="jangan kirim", clean_text="Jangan kirim.",
                        model_raw="kirim")
            (root / "a.json").write_text(json.dumps(clip))
            (root / "b.json").write_text(json.dumps(dict(clip, raw_checked=False)))
            (root / "c.json").write_text(json.dumps(dict(clip, source="web")))
            rows, skipped = read_dataset(root)
            self.assertEqual(skipped, 2)
            with patch("evaluate.transcribe", return_value=dict(status="ok", raw_transcript="jangan kirim",
                       clean_text="Jangan kirim.", review_items=[])) as stt:
                report = evaluate(rows, offline=True, language="labels", beam_search=True)
            self.assertEqual(stt.call_args.kwargs["language"], "id")
            self.assertTrue(stt.call_args.kwargs["beam_search"])
            self.assertFalse(stt.call_args.kwargs["download"])
            self.assertEqual(report["metrics"]["paired"], dict(count=1, previous_wer=0.5, current_wer=0))
            (root / "a.json").write_text(json.dumps(dict(clip, audio="../other.wav")))
            with self.assertRaises(ValueError):
                read_dataset(root)
