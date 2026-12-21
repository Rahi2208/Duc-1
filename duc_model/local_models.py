"""Download and run the optional on-device Whisper models."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import requests


_legacy_dir = Path(__file__).resolve().parents[1] / "models"
_cache_dir = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "duc-model"
MODELS_DIR = Path(os.getenv("DUC_MODELS_DIR") or (_legacy_dir if _legacy_dir.is_dir() else _cache_dir)).expanduser()
CATALOG = json.loads(Path(__file__).with_name("model-catalog.json").read_text(encoding="utf-8"))
MODELS = CATALOG["models"]
VAD = CATALOG["vad"]


def download(artifact):
    target = MODELS_DIR / artifact["filename"]
    expected_sha256 = artifact["sha256"]
    if target.is_file():
        with target.open("rb") as installed:
            if hashlib.file_digest(installed, "sha256").hexdigest() == expected_sha256:
                return
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False) as output:
        temporary = Path(output.name)
    try:
        with temporary.open("wb") as output:
            for attempt in range(3):
                offset = output.tell()
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                try:
                    with requests.get(artifact["url"], headers=headers, stream=True, timeout=(15, 60)) as response:
                        response.raise_for_status()
                        if offset and response.status_code == 200:
                            output.seek(0)
                            output.truncate()
                            digest = hashlib.sha256()
                        elif offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Server mengirim offset unduhan yang tidak cocok")
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            output.write(block)
                            digest.update(block)
                    break
                except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                    if attempt == 2:
                        raise
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"Checksum tidak cocok untuk {target.name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def install(model):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download(VAD)
    download(MODELS[model])


def runtime(model):
    path = MODELS_DIR / MODELS[model]["filename"]
    vad_path = MODELS_DIR / VAD["filename"]
    if not (path.is_file() and vad_path.is_file()):
        raise FileNotFoundError(f"Unduh model dulu dengan duc-models download {model}")
    custom_binary = os.getenv("DUC_WHISPER_CLI")
    binary = shutil.which(custom_binary or "whisper-cli")
    if binary is None and not custom_binary:
        binary = shutil.which(str(MODELS_DIR / "whisper-cli"))
    if binary is None:
        raise FileNotFoundError("Pasang whisper-cli atau atur DUC_WHISPER_CLI")
    return binary, path, vad_path


def recognize(data, runtime_paths, language=None):
    binary, model_path, vad_path = runtime_paths
    with TemporaryDirectory(prefix="duc-whisper-") as directory:
        audio = Path(directory) / "audio.wav"
        output = Path(directory) / "transcript"
        audio.write_bytes(data)
        command = [binary, "--model", str(model_path), "--file", str(audio),
                   "--language", language or "auto", "--threads", "2", "--no-prints",
                   "--beam-size", "1", "--best-of", "1", "--no-fallback",
                   "--output-json", "--output-file", str(output), "--vad", "--vad-model", str(vad_path),
                   "--vad-min-speech-duration-ms", "80", "--vad-min-silence-duration-ms", "500"]
        subprocess.run(command, check=True, capture_output=True, timeout=900)
        with output.with_suffix(".json").open(encoding="utf-8") as result:
            segments = json.load(result)["transcription"]
    return [dict(text=segment["text"], audio_start_ms=segment["offsets"]["from"],
                 audio_end_ms=segment["offsets"]["to"]) for segment in segments]


def main():
    parser = argparse.ArgumentParser(description="Pilih dan unduh model Whisper lokal untuk DUC.")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="Lihat pilihan model dan status unduhan")
    downloader = actions.add_parser("download", help="Unduh satu model untuk penggunaan offline")
    downloader.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    if args.action == "list":
        for key, model in MODELS.items():
            installed = (MODELS_DIR / model["filename"]).is_file() and (MODELS_DIR / VAD["filename"]).is_file()
            print(f"{key:<6} {model['name']} ({model['size']}) · {'tersedia' if installed else 'belum diunduh'}")
        return
    model = MODELS[args.model]
    print(f"Menyiapkan {model['name']} ({model['size']})", flush=True)
    try:
        install(args.model)
    except requests.RequestException as exc:
        sys.exit(f"Unduhan gagal ({type(exc).__name__}). Jalankan ulang perintah untuk mencoba lagi.")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    print(f"Model siap di {MODELS_DIR}")


if __name__ == "__main__":
    main()
