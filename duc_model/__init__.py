"""Local transcription and text cleanup for duc.v1."""

from os import PathLike

from . import features, pipeline, speech

from .session import Session

__all__ = ["Session", "transcribe", "clean_text"]


def transcribe(
    audio: str | PathLike[str] | bytes,
    *,
    language: str | None = None,
    model: str = speech.DEFAULT_MODEL,
    download: bool = True,
    denoise: bool = False,
    beam_search: bool = False,
    glossary: list[str] | None = None,
) -> dict:
    """Transcribe one audio file or byte buffer locally on CPU.

    Missing weights can be downloaded when download is True. Audio and
    transcripts are processed locally. Inspect the returned status before
    reading raw_transcript or clean_text.
    """
    if not isinstance(audio, (str, PathLike, bytes)):
        raise TypeError("audio must be a path or bytes")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must name a Faster-Whisper model or a local model directory")

    hints = {}
    if beam_search:
        hints["beam_search"] = True
    if glossary:
        if not isinstance(glossary, list) or not all(isinstance(term, str) and term.strip() for term in glossary):
            raise ValueError("glossary must be a list of non-empty terms")
        hints["hotwords"] = ", ".join(glossary)

    def recognize(prepared: tuple[str, bytes]):
        return speech.recognize(
            prepared[1], model, "cpu", offline=True, language=language,
            allow_download=download, **hints,
        )

    return pipeline.run(audio, stt=recognize, offline=True, denoise=denoise)


def clean_text(text: str, *, profile: str | PathLike[str] | None = None) -> dict:
    """Clean a transcript locally and return clean_text and review_items."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")
    result = pipeline.cleanup(text, [], [], cfg=features.profile(profile), offline=True)
    return pipeline.validate(result, text)
