"""Tutur CLI and local continuous recording with pause/resume."""
import argparse
from collections import deque
from datetime import datetime
import io
from itertools import count
import json
import queue
import subprocess
import threading
import wave
from zoneinfo import ZoneInfo

import numpy as np

from .formatters import SPECS
from .session import Session
from .speech import DEFAULT_MODEL


def utterances(stream):
    # 20 ms mono frames, 300 ms pre-roll and 700 ms trailing silence.
    pending = deque(maxlen=15)
    frames = []
    silence = 0
    while block := stream.read(640):
        loud = np.mean(np.frombuffer(block, dtype="<i2").astype(float)**2) > 100**2
        if not frames and not loud:
            pending.append(block)
            continue
        if not frames:
            frames.extend(pending)
            pending.clear()
        frames.append(block)
        silence = 0 if loud else silence + 1
        if silence >= 35 or len(frames) >= 15000:
            yield b"".join(frames)
            frames.clear()
    if frames:
        yield b"".join(frames)


def wav_bytes(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(pcm)
    return buf.getvalue()


def emit(result):
    print(json.dumps(result, ensure_ascii=False), flush=True)


def listen(session, options):
    """Capture independently of inference. Discard stale audio after pause."""
    events = queue.PriorityQueue()
    sequence = count()

    def enqueue(key, generation=None, data=None):
        events.put((int(generation is not None), next(sequence), key, generation, data))

    recorder = None
    epoch = 0

    def record(process, generation):
        try:
            with process.stdout:
                for block in utterances(process.stdout):
                    if events.qsize() >= 10:
                        process.terminate()
                        enqueue("overrun", generation)
                        return
                    enqueue("audio", generation, block)
        finally:
            enqueue("stop", generation, process.wait())

    def controls():
        try:
            while True:
                key = input().strip().lower()
                current = recorder
                if key in ("pause", "quit") and current and current.poll() is None:
                    session.pause()
                    enqueue(key)
                    current.terminate()
                elif key in ("pause", "resume", "quit"):
                    enqueue(key)
                if key == "quit":
                    return
        except EOFError:
            enqueue("quit")

    def start():
        process = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-f", "pulse", "-i", "default",
                                    "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"], stdout=subprocess.PIPE)
        threading.Thread(target=record, args=(process, epoch), daemon=True).start()
        return process

    def stop():
        if recorder and recorder.poll() is None:
            recorder.terminate()
            try:
                recorder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                recorder.kill()
                recorder.wait()

    recorder = start()
    threading.Thread(target=controls, daemon=True).start()
    try:
        while True:
            _, _, action, generation, data = events.get()
            if generation is not None and generation != epoch:
                continue
            if action == "quit":
                break
            if action == "pause":
                epoch += 1
                stop()
                if not session.paused:
                    session.pause()
                emit(dict(status="paused"))
            elif action == "resume" and session.paused:
                session.resume()
                recorder = start()
                emit(dict(status="recording"))
            elif action == "audio" and generation is not None:
                emit(session.audio(wav_bytes(data), **options))
            elif action in ("stop", "overrun") and generation is not None:
                raise SystemExit("Capture berhenti. Periksa mikrofon atau kecepatan STT.")
    finally:
        stop()


def main():
    parser = argparse.ArgumentParser(description="DUC V1 • Tutur")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", action="append", help="Repeat to continue the same session.")
    inputs.add_argument("--audio", action="append")
    inputs.add_argument("--mic", action="store_true", help="PulseAudio. Type pause, resume, quit and press Enter.")
    parser.add_argument("--mode", choices=["auto", *SPECS], default="auto")
    parser.add_argument("--focus", choices=["chat", "ai"])
    parser.add_argument("--source", help="Selected text for a rewrite")
    parser.add_argument("--timezone", type=ZoneInfo)
    parser.add_argument("--language", choices=["id", "en", "mixed"])
    parser.add_argument("--beam-search", action="store_true", help="Try three decoding candidates at temperature zero.")
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--term", action="append", help="Repeatable name or technical term hint.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--classai", action="store_true", help="Send text to the configured ClassAI formatter")
    args = parser.parse_args()
    session = Session(now=(lambda: datetime.now(args.timezone)) if args.timezone else None, classai=args.classai)
    context = dict(mode=args.mode, focus=args.focus, source=args.source)
    options = dict(model=args.model, download=not args.no_download, denoise=args.denoise, beam_search=args.beam_search,
                   language=args.language, glossary=args.term, **context)
    if args.mic:
        listen(session, options)
    elif args.audio:
        for audio in args.audio:
            emit(session.audio(audio, **options))
    elif args.text:
        for text in args.text:
            emit(session.process(text, **context))
    else:
        import sys
        for text in sys.stdin:
            emit(session.process(text.rstrip(), **context))


if __name__ == "__main__":
    main()
