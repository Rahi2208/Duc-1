"""Compare cleanup candidates on frozen STT output or run a recording manifest."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from duc_model import local_models, pipeline as duc
from duc_model.metrics import measure, distance, compare_noise, validate_manifest


def errors(ref, text):
    return distance(ref.casefold().split(), text.casefold().split())


def evaluate(rows, original=False, offline=False, *, local_cleanup=False, denoise=False, local_model=None):
    use_local_cleanup = offline or local_cleanup or local_model is not None
    rows = list(rows)
    totals = defaultdict(lambda: [0, 0])
    results = []
    for case in rows:
        start = time.monotonic()
        if "audio" in case:
            out = duc.run(case["audio"], original=original, offline=offline,
                          local_cleanup=local_cleanup, denoise=denoise, local_model=local_model)
            if out["raw_transcript"]:
                counts = totals[case["language"]]
                counts[0] += errors(case["heard"], out["raw_transcript"])
                counts[1] += len(case["heard"].split())
        else:
            raw = case["raw_transcript"]
            out = duc.validate(duc.cleanup(raw, case.get("audio_warnings", []), [],
                                           offline=use_local_cleanup), raw)
            out.update(raw_transcript=raw, status="ok")
        match = all(out[key] == case[key] for key in ("clean_text", "review_items"))
        results.append(dict(audio=case.get("audio"), expected=case["clean_text"], output=out, exact=match, seconds=round(time.monotonic()-start, 3)))
    device = "cpu" if offline else duc.DEVICE
    if local_model is not None:
        device, model = "whisper.cpp", local_models.MODELS[local_model]["name"]
    elif offline:
        model = duc.os.getenv("DUC_STT", "tiny")
    elif device == "modal":
        model = "large-v3"
    else:
        model = duc.STT
    return dict(stt=model, device=device, cleanup="local" if use_local_cleanup else duc.CLEAN,
                original=original, denoise=denoise, results=results, metrics=measure(rows, results),
                wer={k:e/n for k,(e,n) in totals.items() if n})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="regression.v1.json")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--original", action="store_true")
    audio.add_argument("--denoise", action="store_true")
    audio.add_argument("--compare-noise", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model", choices=local_models.MODELS)
    parser.add_argument("--local-cleanup", action="store_true", help="Pakai cleanup lokal dengan mode STT yang dipilih")
    args = parser.parse_args()
    if not (args.model or args.offline or args.local_cleanup or duc.os.getenv("CLASSAI_API_KEY")):
        parser.error("CLASSAI_API_KEY belum disetel")
    try:
        rows = json.loads(Path(args.dataset).read_text())
        if args.compare_noise:
            validate_manifest(rows)
        report = evaluate(rows, args.original, args.offline,
                          local_cleanup=args.local_cleanup, denoise=args.denoise, local_model=args.model)
        if args.compare_noise:
            enhanced = evaluate(rows, offline=args.offline, local_cleanup=args.local_cleanup,
                                denoise=True, local_model=args.model)
            report = dict(comparison=compare_noise(rows, report, enhanced), raw=report, enhanced=enhanced)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
