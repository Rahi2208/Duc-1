"""Command line entry point for local transcription."""

import argparse
import json

from . import transcribe
from .speech import DEFAULT_MODEL


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe and clean one audio file on CPU.")
    parser.add_argument("audio")
    parser.add_argument("--language", help="Language hint, for example id, en or mixed. Omit for auto-detection.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Faster-Whisper model name or local directory.")
    parser.add_argument("--no-download", action="store_true", help="Use only locally cached model weights.")
    parser.add_argument("--beam-search", action="store_true", help="Try three decoding candidates at temperature zero.")
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--term", action="append", help="Hint a name or technical term. Repeatable.")
    args = parser.parse_args()
    result = transcribe(
        args.audio, language=args.language, model=args.model, download=not args.no_download,
        denoise=args.denoise, beam_search=args.beam_search, glossary=args.term,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result["status"] != "ok")
