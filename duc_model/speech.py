"""Shared CPU and Modal transcription with Silero VAD and original audio times."""
from functools import lru_cache
import io
import math
import re
from pathlib import Path

DEFAULT_MODEL = "medium"


@lru_cache(maxsize=1)
def load_model(name, device, offline=False, *, allow_download=False):
    from faster_whisper import WhisperModel
    if offline:
        from faster_whisper.utils import download_model
        if not Path(name).is_dir():
            from huggingface_hub.errors import LocalEntryNotFoundError
            try:
                name = download_model(name, local_files_only=True)
            except LocalEntryNotFoundError:
                if not allow_download:
                    raise
                name = download_model(name)
        if not (Path(name) / "tokenizer.json").is_file():
            raise FileNotFoundError("tokenizer.json")
    return WhisperModel(name, local_files_only=offline, device=device, cpu_threads=3,
                        compute_type="float16" if device == "cuda" else "int8")


def suspicious_repeat(text):
    """Flag short decoder loops without deleting intentional repetitions."""
    if re.search(r"\b(\w+)(?:-\1){2,}\b", text, re.I):
        return True
    tokens = re.findall(r"\w+", text.casefold())
    for size in (1, 2, 3):
        for start in range(len(tokens) - size * 4 + 1):
            phrase = tokens[start:start + size]
            if tokens[start:start + size * 4] == phrase * 4:
                return True
    return False


def recognize(data, name, device, offline=False, words=False, task="transcribe", language=None, *,
              allow_download=False, hotwords=None, beam_search=False):
    from faster_whisper.audio import decode_audio
    samples = decode_audio(io.BytesIO(data), sampling_rate=16000)
    decoding = {"beam_size": 1 if offline else 5}
    if beam_search:
        decoding = {"beam_size": 3, "temperature": 0.0}
    segments, info = load_model(name, device, offline, allow_download=allow_download).transcribe(
        samples, task=task, language=None if language == "mixed" else language,
        multilingual=language == "mixed", hotwords=hotwords, word_timestamps=words,
        condition_on_previous_text=False, **decoding,
        vad_filter=True, vad_parameters={"min_speech_duration_ms": 80,
                                         "min_silence_duration_ms": 500})
    parts = []
    previous = 0
    # Whisper can round times past the end of clips cut off mid-speech.
    limit = math.ceil(len(samples)/16)
    for s in segments:
        if not (math.isfinite(s.start) and math.isfinite(s.end)):
            raise ValueError("segment")
        start, end = min(round(s.start * 1000), limit - 1), min(round(s.end * 1000), limit)
        if not previous <= start < end:
            raise ValueError("segment time")
        parts.append(dict(text=s.text, audio_start_ms=start, audio_end_ms=end))
        parts[-1]["language"] = getattr(info, "language", language)
        if (getattr(s, "avg_logprob", 0) < -1 or getattr(s, "no_speech_prob", 0) > 0.6
                or suspicious_repeat(s.text)):
            parts[-1]["unclear"] = True
        if words and s.words:
            parts[-1]["words"] = [dict(text=w.word, audio_start_ms=min(round(w.start*1000), limit),
                                      audio_end_ms=min(round(w.end*1000), limit)) for w in s.words]
        previous = start
    return parts
