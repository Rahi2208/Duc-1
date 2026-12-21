# duc.v1

Pipeline Python untuk transkripsi dan perapian teks dari satu rekaman. Keluaran JSON memuat `raw_transcript`, `clean_text`, `review_items`, dan `audio_warnings`. Mode lokal memakai Whisper dan aturan perapian teks.

## Jalankan model secara lokal

Perlu Python 3.12 dan FFmpeg di PATH.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8')"
python duc.py sample.wav --offline
```

Perintah `WhisperModel` mengambil bobot Tiny ke cache pada penggunaan pertama. Setelah itu, `--offline` menjalankan transkripsi dan cleanup pada mesin lokal. File `sample.wav` adalah fixture audio sintetis.

## Model Whisper Large opsional

Sediakan executable `whisper-cli` dari whisper.cpp di PATH atau set `DUC_WHISPER_CLI` ke lokasinya. Katalog memuat varian Large-v3 Turbo Q5 dan Large-v3 Q5 serta bobot VAD.

```sh
python local_models.py list
python local_models.py download turbo
python duc.py sample.wav --model turbo
```

Ganti `turbo` dengan `large` untuk memakai Large-v3 Q5. Bobot diunduh dari sumber yang tercatat di `model-catalog.json`, diperiksa dengan SHA-256, dan disimpan di `models/`.

## Cleanup dan evaluasi

```sh
python clean_text.py 'Eee, buka Excel, eh Gmail' --offline --profile profile.json
python evaluate.py --offline regression.v1.json
python -m unittest -v
```

Gunakan `--language id` atau `--language en` untuk memberi petunjuk bahasa. Untuk membandingkan pengaruh filter suara, ulangi evaluasi dengan `--denoise`. Hasil fixture dan tes otomatis belum mencakup pilot pada rekaman nyata.
