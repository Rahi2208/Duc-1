"""Run cleanup directly on a raw transcript."""
import argparse
import json
from duc_model import pipeline as duc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--profile")
    args = parser.parse_args()
    if not args.raw.strip():
        parser.error("Teks kosong")
    try:
        result = duc.validate(duc.cleanup(args.raw, [], [], offline=args.offline, cfg=duc.features.profile(args.profile)), args.raw)
    except Exception as error:
        parser.error(f"cleanup_failed ({type(error).__name__})")
    print(json.dumps(result, ensure_ascii=False, indent=2))
