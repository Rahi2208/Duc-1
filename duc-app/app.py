"""DUC: aplikasi dikte lokal. Mic di browser, transkripsi oleh paket duc-model."""

import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from duc_model import pipeline, speech

PORT = int(os.getenv("DUC_APP_PORT", "8765"))  # tetap, supaya izin mic diingat browser
URL = f"http://localhost:{PORT}"
PAGE = Path(__file__).with_name("index.html")
DEFAULT_MODEL = "medium"
MODELS = ("tiny", "base", "small", DEFAULT_MODEL)
LANGUAGES = ("id", "en")
LIMIT = 25_000_000
IDLE_SECONDS = 20

model_lock = threading.Lock()  # satu transkripsi sekali jalan, CPU laptop terbatas
state_lock = threading.Lock()
windows = 0
last_seen = time.monotonic()


def transcribe(audio, model, language):
    """Alur DUC v1 dengan setelan yang sama, tapi STT mengembalikan teks saja.

    duc_model.transcribe menolak seluruh hasil kalau Whisper membulatkan waktu
    akhir segmen melewati panjang audio. Itu sering terjadi pada rekaman yang
    dipause selagi bicara, dan aplikasi ini tidak memakai waktu segmen.
    """
    def recognize(prepared):
        from faster_whisper.audio import decode_audio
        samples = decode_audio(io.BytesIO(prepared[1]), sampling_rate=16000)
        segments, _ = speech.load_model(model, "cpu", True, allow_download=True).transcribe(
            samples, language=language, beam_size=1, condition_on_previous_text=False,
            vad_filter=True, vad_parameters={"min_speech_duration_ms": 80,
                                             "min_silence_duration_ms": 500})
        return "".join(segment.text for segment in segments)

    return pipeline.run(audio, stt=recognize, offline=True)


def window_changed(delta):
    global windows, last_seen
    with state_lock:
        windows += delta
        last_seen = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def trusted(self):
        # Tolak situs lain yang mencoba memakai server lokal ini.
        return (self.headers.get("Host") == f"localhost:{PORT}"
                and self.headers.get("Origin", URL) == URL)

    def do_GET(self):
        if not self.trusted():
            return self.reply(403, {"error": "forbidden"})
        path = urlsplit(self.path).path
        if path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html")
        if path == "/ping":
            return self.reply(200, {"app": "duc"})
        if path == "/alive":
            return self.alive()
        self.reply(404, {"error": "not found"})

    def alive(self):
        """Terbuka selama jendela terbuka, jadi server tahu kapan boleh berhenti."""
        window_changed(1)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            while True:
                self.wfile.write(b": ok\n\n")
                self.wfile.flush()
                time.sleep(5)
        except OSError:
            pass
        finally:
            window_changed(-1)

    def do_POST(self):
        url = urlsplit(self.path)
        if not self.trusted() or "Origin" not in self.headers:
            return self.reply(403, {"error": "forbidden"})
        if url.path != "/transcribe":
            return self.reply(404, {"error": "not found"})
        query = parse_qs(url.query)
        model = query.get("model", [DEFAULT_MODEL])[0]
        language = query.get("language", [""])[0] or None
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if model not in MODELS or language not in (None, *LANGUAGES) or not 0 < size <= LIMIT:
            return self.reply(400, {"error": "bad request"})
        audio = self.rfile.read(size)
        with model_lock:
            result = transcribe(audio, model, language)
        self.reply(200, result)


def is_running():
    try:
        with urlopen(URL + "/ping", timeout=2) as response:
            return json.load(response).get("app") == "duc"
    except (OSError, ValueError):
        return False


def open_window():
    for name in ("vivaldi-stable", "chromium", "google-chrome-stable", "brave"):
        if shutil.which(name):
            command = [name, f"--app={URL}"]
            break
    else:
        command = ["xdg-open", URL]
    subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def stop_when_closed(server):
    while True:
        time.sleep(2)
        with state_lock:
            idle = windows == 0 and time.monotonic() - last_seen > IDLE_SECONDS
        if idle and not model_lock.locked():
            server.shutdown()
            return


def main():
    show = "--no-window" not in sys.argv
    if is_running():
        if show:
            open_window()
        return
    ThreadingHTTPServer.daemon_threads = True
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as exc:
        sys.exit(f"Port {PORT} tidak bisa dipakai: {exc}")
    threading.Thread(target=stop_when_closed, args=(server,), daemon=True).start()
    if show:
        open_window()
    server.serve_forever()


if __name__ == "__main__":
    main()
