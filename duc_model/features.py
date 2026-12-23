"""Local, conservative cleanup. Profile values are data, never regex replacements."""
import json
from pathlib import Path
import re

DEFAULT = dict(dictionary={}, style="natural", punctuation=True, remove_fillers=True,
               smart_correction=True)
LITERAL = re.compile(r'(`[^`]*`|"[^"]*"|“[^”]*”|https?://\S+|\S*[@/\\_]\S*)')


def profile(path=None):
    cfg = DEFAULT.copy()
    if path:
        cfg.update(json.loads(Path(path).read_text()))
    if cfg.keys() != DEFAULT.keys() or cfg["style"] not in ("natural", "lowercase", "sentence"):
        raise ValueError("Profil atau style tidak valid")
    if any(type(cfg[k]) is not bool for k in ("punctuation", "remove_fillers", "smart_correction")):
        raise ValueError("Opsi profil harus boolean")
    words = cfg["dictionary"]
    if not isinstance(words, dict) or not all(isinstance(v, str) and k.strip() and v.strip()
                                              for k, v in words.items()):
        raise ValueError("Kamus tidak valid")
    return cfg


def render(text, cfg, local=False):
    words = {k.casefold(): v for k, v in cfg["dictionary"].items()}
    pattern = "|".join(map(re.escape, sorted(words, key=len, reverse=True)))
    token = r"[A-Za-zÀ-ÿ]+"
    correction = rf"\b({token}),?\s+(?:eh|maksud (?:gua|gue|saya|aku)|i mean),?\s+({token})\b"
    pieces = LITERAL.split(text.strip())
    for i in range(0, len(pieces), 2):
        s = pieces[i]
        if local and cfg["remove_fillers"]:
            s = re.sub(r"(?<!\w)(?:eee+|umm+|uhh+|anu,)[, ]+", "", s, flags=re.I)
            s = re.sub(r"\b(gua|gue|saya|aku|saya mau|i want to|we need to)(?:,? +\1)+\b",
                       r"\1", s, flags=re.I)
        if local and i == 0 and cfg["remove_fillers"]:
            s = re.sub(r"^(?:(?:e{2,}|umm+|uh+|hmm+)[, ]+)+", "", s, flags=re.I)
        if local and cfg["smart_correction"]:
            s = re.sub(r"(?<![\w.,])\d+(?:[.,]\d+)?(?: +(menit|jam|hari|kg|km|minutes?|hours?))?,? +"
                       r"(?:eh|maksud (?:gua|gue|saya)|i mean),? +(\d+(?:[.,]\d+)?)"
                       r"(?!\d|[.,]\d)(?(1)(?= +\1\b))", r"\2", s, flags=re.I)

            def replace(m):
                a, b = m.groups()
                if a.lower() in ("mungkin", "kayaknya", "belum", "maybe", "jangan", "bukan", "tidak", "not", "never", "dan", "atau"):
                    return m.group()
                if b.lower() in ("dan", "juga", "and", "atau", "tambah", "jangan", "bukan", "tidak"):
                    return m.group()
                # Avoid guessing which part of a phrase to replace.
                if not re.match(r"^(?:\s*(?:$|[,!.?])|\s+(?:dan|and|lalu|sebelum|setelah)\b)", s[m.end():], re.I):
                    return m.group()
                return b
            s = re.sub(correction, replace, s, flags=re.I)
        if cfg["style"] == "lowercase":
            s = s.lower()
        if pattern:
            s = re.sub(r"(?<!\w)(?:"+pattern+r")(?!\w)", lambda m: words[m.group().casefold()], s, flags=re.I)
        if not i and cfg["style"] == "sentence":
            s = s[:1].upper() + s[1:]
        pieces[i] = s
    text = "".join(pieces).strip()
    if local and cfg["punctuation"] and text and text[-1].isalnum() and not re.search(r"\S*[@/\\_]\S*$", text):
        question = re.match(r"(apakah|kapan|kenapa|siapa|bagaimana|gimana|what|where|when|why|how)\b", text, re.I)
        text += "?" if question else "."
    return text


def diarize(data, parts):
    import io
    import sherpa_onnx as so
    from faster_whisper.audio import decode_audio
    from .local_models import MODELS_DIR

    root = MODELS_DIR
    seg, emb = (root / f"{name}.onnx" for name in ("segmentation", "embedding"))
    if not (seg.is_file() and emb.is_file()):
        raise FileNotFoundError("models/*.onnx")
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg))),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(emb)),
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.5))
    if not cfg.validate():
        raise ValueError("speaker config")
    sd = so.OfflineSpeakerDiarization(cfg)
    samples = decode_audio(io.BytesIO(data), sampling_rate=sd.sample_rate)
    turns = sd.process(samples).sort_by_start_time()
    labels = {}
    for t in turns:
        labels.setdefault(t.speaker, f"Pembicara {len(labels)+1}")
    output = []
    for part in parts:
        for word in part.get("words") or [part]:
            a, b = word["audio_start_ms"], word["audio_end_ms"]
            scores = [(min(b, t.end*1000)-max(a, t.start*1000), labels[t.speaker]) for t in turns]
            score, label = max(scores, default=(0, ""))
            if score <= 0:
                label = "?"
            if output and output[-1]["speaker"] == label:
                output[-1]["text"] += word["text"]
                output[-1]["audio_end_ms"] = b
            else:
                output.append(dict(word, speaker=label))
    return output
