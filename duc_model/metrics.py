"""Corpus metrics for annotated, held-out audio. Missing transcripts count as deletions."""
from collections import Counter
import re
from statistics import mean
from pathlib import Path

from .session import Session


def distance(ref, hyp):
    if ref == hyp:
        return 0
    row = list(range(len(hyp)+1))
    for i, token in enumerate(ref, 1):
        prev, row = row, [i]
        for j, word in enumerate(hyp, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(token != word)))
    return row[-1]


def rate(errors, total):
    return errors / total if total else None


def measure(rows, results):
    words = chars = word_errors = char_errors = entities = matches = 0
    negatives = false_commands = 0
    statuses = Counter()
    seconds = []
    fidelity = []
    for case, result in zip(rows, results, strict=True):
        out = result["output"]
        statuses[out["status"]] += 1
        seconds.append(result["seconds"])
        raw = (out["raw_transcript"] or "").casefold()
        if "heard" in case:
            ref = case["heard"].casefold()
            word_errors += distance(ref.split(), raw.split())
            char_errors += distance(ref, raw)
            words += len(ref.split())
            chars += len(ref)
        for entity in case.get("entities", []):
            entities += 1
            matches += bool(re.search(r"(?<!\w)" + re.escape(entity.casefold()) + r"(?!\w)", raw))
        if case.get("command") is False:
            negatives += 1
            if (out["status"] == "ok" and not out["review_items"] and "clipping" not in out["audio_warnings"]
                    and out.get("language") in (None, "id", "en")):
                false_commands += Session().process(raw).get("delivery") == "plan"
        # Human judgements are valid only for the exact output reviewed.
        if case.get("reviewed_output") == out["clean_text"] and out["clean_text"] and type(case.get("faithful")) is bool:
            fidelity.append(case["faithful"])
    return dict(wer=rate(word_errors, words), cer=rate(char_errors, chars),
                entity_accuracy=rate(matches, entities), entity_count=entities,
                false_command_rate=rate(false_commands, negatives), negatives=negatives,
                semantic_fidelity=mean(fidelity) if fidelity else None, reviewed=len(fidelity),
                mean_seconds=mean(seconds) if seconds else None, statuses=dict(statuses))


def validate_manifest(rows):
    seen = set()
    for case in rows:
        if case.get("condition") not in ("clean", "noisy") or not case.get("audio"):
            raise ValueError("Setiap rekaman memerlukan audio dan condition clean/noisy")
        path = Path(case["audio"]).resolve()
        if path in seen:
            raise ValueError("Rekaman duplikat")
        seen.add(path)


def compare_noise(rows, baseline, filtered):
    validate_manifest(rows)
    groups = {}
    for condition in ("clean", "noisy"):
        indices = [i for i, row in enumerate(rows) if row["condition"] == condition]
        subset = [rows[i] for i in indices]
        scores = [measure(subset, [run["results"][i] for i in indices]) for run in (baseline, filtered)]
        before, after = scores
        improvement = (before["wer"]-after["wer"]) / before["wer"] if before["wer"] else None
        groups[condition] = dict(count=len(indices), raw=before, enhanced=after, relative_wer_drop=improvement)
    complete = (groups["clean"]["count"] >= 30 and groups["noisy"]["count"] >= 60
                and all(case["heard"].strip() for case in rows)
                and all(r["output"]["status"] == "ok" for run in (baseline, filtered) for r in run["results"]))
    gain = groups["noisy"]["relative_wer_drop"]
    groups["target_met"] = gain >= 0.2 - 1e-12 if complete and gain is not None else None
    return groups
