"""One session per caller. Results describe requests, never execute actions."""
from copy import deepcopy
from datetime import datetime
import re
from uuid import uuid4

import requests

from . import formatters as fmt
from .schedule import schedule
from .speech import DEFAULT_MODEL

CONTROLS = {"save", "simpan", "cancel", "batal", "undo", "and done", "selesai", "lanjutkan"}
ORGANIZER = {"agenda", "reminder", "notes", "journal"}
PREFIX = {
    "type": r"type|ketik(?:kan)?",
    "prompt": r"(?:buat |create )?prompt",
    "notes": r"create (?:a )?notes?|notes?|buat catatan|catat",
    "journal": r"i want to journal|journal|buat jurnal|jurnal",
    "agenda": r"create (?:an )?agenda|buat agenda|agenda|jadwalkan",
    "reminder": r"remind me|create reminder|ingatkan(?: aku| saya| gua)?|buat pengingat",
}
EDIT = r"tambah(?:in|kan)?|append|add|hapus|remove|delete|replace|ganti|lanjutkan"
TRANSFORM = (r"rewrite|ubah|paraphrase|parafrase|persingkat|shorten|expand|perpanjang|translate|"
             r"terjemahkan|restructure|grammar|bikin lebih|make (?:this|it) more")
DONE = re.compile(r"(?:^|[\s,.!]+)(?:and done|selesai)[.!]?$", re.I)


def route(text, mode="auto", focus=None):
    if mode != "auto" and mode not in fmt.SPECS:
        raise ValueError("Mode tidak dikenal")
    for key, pattern in PREFIX.items():
        match = re.match(rf"^(?:{pattern})\b[\s,:.!-]*", text, re.I)
        if match and mode in ("auto", key):
            return key, text[match.end():]
    if mode != "auto":
        return mode, text
    if re.match(r"^(open|buka)\b", text, re.I):
        return "command", text
    if re.match(rf"^(?:{EDIT}|{TRANSFORM})\b", text, re.I):
        return "rewrite", text
    if re.search(r"\bsuruh (claude|chatgpt)\b", text, re.I) or focus == "ai":
        return "prompt", text
    if focus == "chat":
        return "type", text
    return None, text


class Session:
    def __init__(self, *, now=None, classai=False, apps=fmt.APPS):
        if isinstance(apps, str):
            raise TypeError("apps must be a collection of app names")
        self.apps = tuple(apps)
        if not all(isinstance(app, str) and app.strip() for app in self.apps):
            raise ValueError("apps must contain nonempty app names")
        self.id = uuid4().hex
        self.seq = self.revision = 0
        self.active = None
        self.previous = []
        self.pending = None
        self.app = None
        self.paused = False
        self.epoch = 0
        self.now = now or (lambda: datetime.now().astimezone())
        self.classai = classai

    def pause(self):
        self.epoch += 1
        self.paused = True

    def resume(self):
        self.paused = False

    def audio(self, audio, *, language=None, model=DEFAULT_MODEL, download=True, denoise=False,
              glossary=None, beam_search=False, **context):
        from . import transcribe
        if self.paused:
            return {"status": "paused"}
        epoch = self.epoch
        result = transcribe(audio, language=language, model=model, download=download,
                            denoise=denoise, glossary=glossary, beam_search=beam_search)
        if self.paused or epoch != self.epoch:
            return {"status": "paused"}
        if language in (None, "mixed") and result.get("language") not in (None, "id", "en"):
            result["review_items"].append(dict(kind="uncertain_term",
                                                question="Bahasa kurang jelas. Ulangi dalam bahasa Indonesia atau Inggris."))
        if result["status"] != "ok" or result["review_items"] or "clipping" in result["audio_warnings"]:
            self.seq += 1
            return dict(result, question="Bisa ulangi lebih jelas?", delivery="repeat",
                        session_id=self.id, seq=self.seq, revision=self.revision,
                        status="clarify" if result["status"] == "ok" else result["status"])
        return dict(result, **self.process(result["raw_transcript"], **context))

    def process(self, raw, *, mode="auto", focus=None, source=None, revision=None, target=None):
        if not isinstance(raw, str):
            raise TypeError("raw must be text")
        self.seq += 1
        response = dict(session_id=self.id, seq=self.seq, raw_transcript=raw)
        if self.paused:
            return dict(response, status="paused")
        if revision is not None and revision != self.revision:
            return dict(response, status="stale", revision=self.revision)
        try:
            if re.search(r"\[(?:kurang terdengar|inaudible|unclear)\]", raw, re.I):
                raise fmt.Clarify("Bisa ulangi bagian yang kurang terdengar?")
            text = fmt.clean(raw)
            if self.pending and mode == "auto" and self.pending["target"] == target:
                if text.lower().rstrip(".!") in ("cancel", "batal"):
                    self.pending = None
                    return dict(response, status="ok", delivery="cancel", revision=self.revision)
                if route(text)[0] is None and text.lower().rstrip(".!") not in ("save", "simpan", "undo"):
                    mode = self.pending["intent"]
                    text = self.pending["body"] + " " + text + " and done"
            result = self._process(text, mode, focus, source, target)
            self.pending = None
        except (fmt.Clarify, ValueError, OverflowError) as exc:
            question = str(exc) if isinstance(exc, fmt.Clarify) else "Periksa tanggal dan format permintaan."
            result = dict(status="clarify", question=question)
        except (requests.RequestException, RuntimeError):
            result = dict(status="formatter_failed")
        result.pop("clock", None)
        result.pop("content", None)
        return dict(response, revision=self.revision, **deepcopy(result))

    def _process(self, text, mode, focus, source, target):
        old = self.active
        key = text.lower().rstrip(".!")
        if (mode == "auto" or mode in ORGANIZER) and key in CONTROLS:
            response = self._control(key, target)
            if response is not None:
                return response
            text = "and done"

        intent, body = route(text, mode, focus)
        collecting = old and old["intent"] in ORGANIZER and old["delivery"] == "collecting"
        implicit = intent is None or (body == text and intent in ("type", "prompt"))
        continuing = collecting and ((mode == "auto" and implicit) or mode == old["intent"])
        editing = intent == "rewrite"
        literal = editing and re.match(rf"^(?:{EDIT})\b", body, re.I)
        inline = editing and not literal and ":" in body
        if inline:
            body, source = body.split(":", 1)
            source = source.strip()
        reuse = continuing or (editing and source is None and old is not None)
        if reuse and old["target"] != target:
            raise fmt.Clarify("Fokus berubah. Pilih kembali target sebelumnya.")
        if old and old["intent"] in ORGANIZER and not reuse:
            raise fmt.Clarify("Simpan atau batalkan draft aktif sebelum memulai yang baru.")
        if continuing or (reuse and old["intent"] in ORGANIZER):
            intent = old["intent"]
        if not intent:
            raise fmt.Clarify("Mau diketik, dijadikan prompt, atau disimpan sebagai catatan?")
        done = intent in ORGANIZER and DONE.search(body)
        if done:
            body = body[:done.start()].strip()
        if not body and not continuing and (intent not in ORGANIZER or done):
            raise fmt.Clarify("Apa isi permintaannya?")
        now = old["clock"] if reuse else self.now()
        if self.pending and self.pending["intent"] == intent and self.pending["target"] == target:
            now = self.pending["clock"]
        if continuing:
            previous = old["content"]
            if previous and body and intent in ("notes", "journal") and previous[-1].isalnum():
                previous += "."
            body = (previous + " " + body).strip()
        if done and not body:
            raise fmt.Clarify("Apa isi draftnya?")
        if editing:
            original = old["content"] if reuse else source
            if not original:
                raise fmt.Clarify("Pilih teks yang mau diubah.")
            if literal or not self.classai:
                body = fmt.edit(original, body)
            else:
                body = fmt.generate("rewrite", body, original)
            if not body:
                raise fmt.Clarify("Mau menghapus seluruh draft?")
        if intent == "command":
            return self._plan(body, target, now)
        if intent in ORGANIZER and not done:
            output, delivery = None, "collecting"
        else:
            delivery = "preview" if intent in ORGANIZER else "replace" if editing else "insert"
            if intent in ("agenda", "reminder"):
                try:
                    output = schedule(body, intent, now)
                except fmt.Clarify:
                    if not old or old["intent"] not in ORGANIZER:
                        self.pending = dict(body=body, intent=intent, target=target, clock=now)
                    raise
            elif intent == "rewrite":
                output = body
            elif self.classai:
                output = fmt.generate(intent, body)
            elif intent == "journal":
                output = fmt.narrative(body, now.date().isoformat())
            else:
                output = {"type": fmt.typed, "notes": fmt.notes, "prompt": fmt.prompt}[intent](body)
            fmt.validate_output(intent, output)
        if reuse:
            self.previous = self.previous[-9:] + [old]
        else:
            self.previous.clear()
        self.revision += 1
        self.active = dict(intent=intent, delivery=delivery, output=output, content=body if intent in ORGANIZER else output,
                           target=target, clock=now, draft_id=old["draft_id"] if reuse else uuid4().hex,
                           version=fmt.SPECS[intent]["version"])
        if reuse and "expected_app" in old:
            self.active["expected_app"] = old["expected_app"]
        if self.app and delivery == "insert":
            self.active["expected_app"] = self.app
        self.app = None
        return dict(self.active, status="ok")

    def _control(self, key, target):
        old = self.active
        if not old:
            raise fmt.Clarify("Draft mana yang dimaksud?")
        if old["target"] != target:
            raise fmt.Clarify("Fokus berubah. Pilih kembali target sebelumnya.")
        if key == "undo":
            if not self.previous:
                raise fmt.Clarify("Belum ada revisi sebelumnya.")
            self.active = self.previous.pop()
            self.revision += 1
            return dict(self.active, status="ok", delivery="undo")
        if key == "lanjutkan":
            if old["intent"] in ORGANIZER:
                self.active = dict(old, delivery="collecting", output=None)
                self.revision += 1
            return dict(self.active, status="ok", delivery="continue")
        if old["intent"] not in ORGANIZER:
            raise fmt.Clarify("Pilih draft organizer dulu.")
        if key in ("save", "simpan", "cancel", "batal"):
            save = key in ("save", "simpan")
            if save and old["delivery"] != "preview":
                raise fmt.Clarify("Ucapkan and done untuk melihat preview dulu.")
            self.active = None
            self.previous.clear()
            self.revision += 1
            return dict(status="ok", intent=old["intent"], delivery="save" if save else "cancel",
                        output=old["output"] if save else None, draft_id=old["draft_id"])
        if old["delivery"] == "preview":
            return dict(old, status="ok")
        return None

    def _plan(self, body, target, now):
        output = fmt.command(body, self.apps)
        fmt.validate_output("command", output)
        self.active = None
        self.previous.clear()
        self.revision += 1
        actions = output["actions"]
        self.app = next(action["target"] for action in reversed(actions) if action["type"] == "open_app")
        if actions[-1]["type"] == "insert_text":
            draft = actions[-1]["text"]
            self.active = dict(intent="type", content=draft, output=draft, target=target, clock=now,
                               delivery="insert", expected_app=self.app, draft_id=uuid4().hex,
                               version=fmt.SPECS["type"]["version"])
            self.app = None
        return dict(status="ok", intent="command", output=output, delivery="plan",
                    version=fmt.SPECS["command"]["version"])
