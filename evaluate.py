"""Compare cleanup candidates on frozen STT output or run a recording manifest."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from duc_model import local_models, pipeline as duc, transcribe
from duc_model.speech import DEFAULT_MODEL
from duc_model.metrics import measure, distance, compare_noise, validate_manifest


def read_dataset(path):
    """Use only reviewed DUC App clips for local scoring."""
    if not path.is_dir():
        return json.loads(path.read_text(encoding="utf-8")), 0
    root = path.resolve()
    rows = []
    skipped = 0
    for label in sorted(root.glob("*.json")):
        if label.is_symlink():
            raise ValueError(f"Label symlink: {label.name}")
        case = json.loads(label.read_text(encoding="utf-8"))
        if not isinstance(case, dict):
            raise ValueError(f"Label tidak valid: {label.name}")
        checked = case.get("raw_checked", case.get("source") not in ("web", "netlify"))
        if checked is not True:
            skipped += 1
            continue
        if not all(isinstance(case.get(key), str) and case[key].strip()
                   for key in ("audio", "heard", "clean_text")):
            raise ValueError(f"Label tidak lengkap: {label.name}")
        audio = root / case["audio"]
        if audio.resolve().parent != root or audio.is_symlink() or not audio.is_file():
            raise ValueError(f"Audio tidak tersedia di folder dataset: {label.name}")
        case["audio"] = str(audio)
        case["language"] = case.get("language") or "unknown"
        case.setdefault("review_items", [])
        rows.append(case)
    if not rows:
        raise ValueError(f"Belum ada rekaman yang sudah diperiksa ({skipped} dilewati)")
    return rows, skipped


def errors(ref, text):
    return distance(ref.casefold().split(), text.casefold().split())


def evaluate(rows, original=False, offline=False, *, local_cleanup=False, denoise=False, local_model=None,
             language=None, beam_search=False):
    if (language or beam_search) and (not offline or local_model or original):
        raise ValueError("Gunakan --offline tanpa --model atau --original untuk pengaturan Faster-Whisper")
    use_local_cleanup = offline or local_cleanup or local_model is not None
    rows = list(rows)
    totals = defaultdict(lambda: [0, 0])
    results = []
    for case in rows:
        start = time.monotonic()
        if "audio" in case:
            if language or beam_search:
                hint = language
                if language == "labels":
                    hint = case["language"] if case["language"] in ("id", "en", "mixed") else None
                out = transcribe(case["audio"], language=hint, model=duc.os.getenv("DUC_STT", DEFAULT_MODEL),
                                 denoise=denoise, download=False, beam_search=beam_search)
            else:
                out = duc.run(case["audio"], original=original, offline=offline,
                              local_cleanup=local_cleanup, denoise=denoise, local_model=local_model)
            word_errors = errors(case["heard"], out["raw_transcript"] or "")
            if out["raw_transcript"]:
                counts = totals[case["language"]]
                counts[0] += word_errors
                counts[1] += len(case["heard"].split())
        else:
            raw = case["raw_transcript"]
            out = duc.validate(duc.cleanup(raw, case.get("audio_warnings", []), [],
                                           offline=use_local_cleanup), raw)
            out.update(raw_transcript=raw, status="ok")
        match = all(out[key] == case[key] for key in ("clean_text", "review_items"))
        row = dict(audio=case.get("audio"), expected=case["clean_text"], output=out, exact=match,
                   seconds=round(time.monotonic()-start, 3))
        if "audio" in case:
            row["word_errors"] = word_errors
            row["reference_words"] = len(case["heard"].split())
            if isinstance(case.get("model_raw"), str) and case["model_raw"].strip():
                row["prior_word_errors"] = errors(case["heard"], case["model_raw"])
        results.append(row)
    device = "cpu" if offline else duc.DEVICE
    if local_model is not None:
        device, model = "whisper.cpp", local_models.MODELS[local_model]["name"]
    elif offline:
        model = duc.os.getenv("DUC_STT", DEFAULT_MODEL)
    elif device == "modal":
        model = "large-v3"
    else:
        model = duc.STT
    metrics = measure(rows, results)
    paired = [row for row in results if "prior_word_errors" in row]
    words = sum(row["reference_words"] for row in paired)
    if words:
        metrics["paired"] = dict(count=len(paired),
                                 previous_wer=sum(row["prior_word_errors"] for row in paired) / words,
                                 current_wer=sum(row["word_errors"] for row in paired) / words)
    return dict(stt=model, device=device, language_hint=language, beam_search=beam_search,
                cleanup="local" if use_local_cleanup else duc.CLEAN,
                original=original, denoise=denoise, results=results, metrics=metrics,
                wer={k:e/n for k,(e,n) in totals.items() if n})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="regression.v1.json")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--original", action="store_true")
    audio.add_argument("--denoise", action="store_true")
    audio.add_argument("--compare-noise", action="store_true")
    parser.add_argument("--language", choices=["id", "en", "mixed", "labels"])
    parser.add_argument("--beam-search", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model", choices=local_models.MODELS)
    parser.add_argument("--local-cleanup", action="store_true", help="Pakai cleanup lokal dengan mode STT yang dipilih")
    args = parser.parse_args()
    if not (args.model or args.offline or args.local_cleanup or duc.os.getenv("CLASSAI_API_KEY")):
        parser.error("CLASSAI_API_KEY belum disetel")
    try:
        dataset = Path(args.dataset)
        if dataset.is_dir() and not args.offline:
            parser.error("Gunakan --offline untuk folder DUC App")
        rows, skipped = read_dataset(dataset)
        if (args.beam_search or args.language) and not any("audio" in case for case in rows):
            parser.error("Evaluasi STT memerlukan audio")
        if args.compare_noise:
            validate_manifest(rows)
        report = evaluate(rows, args.original, args.offline,
                          local_cleanup=args.local_cleanup, denoise=args.denoise, local_model=args.model,
                          language=args.language, beam_search=args.beam_search)
        if args.compare_noise:
            enhanced = evaluate(rows, offline=args.offline, local_cleanup=args.local_cleanup,
                                denoise=True, local_model=args.model,
                                language=args.language, beam_search=args.beam_search)
            report = dict(comparison=compare_noise(rows, report, enhanced), raw=report, enhanced=enhanced)
        if dataset.is_dir():
            report["skipped_unreviewed"] = skipped
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
