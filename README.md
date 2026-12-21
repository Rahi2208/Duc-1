# duc-model

Paket Python untuk transkripsi dan perapian teks dari satu rekaman menggunakan pipeline `duc.v1`. Mode standar memakai Faster-Whisper Tiny di CPU dan aturan perapian teks lokal.

## Instal

Perlu Python 3.11 atau lebih baru, Git, dan program FFmpeg di PATH. Model ini diuji dengan Python 3.12.

```sh
python -m pip install "duc-model @ git+https://github.com/Rahi2208/Duc-1.git"
```

## Pakai di Python

```python
from duc_model import transcribe

result = transcribe("rekaman.wav", language="id")
if result["status"] == "ok":
    print(result["clean_text"])
else:
    print(result["status"])
```

`transcribe` menerima path atau bytes audio. Hilangkan `language` untuk deteksi otomatis. Respons menyertakan `status`, `raw_transcript`, `clean_text`, `review_items`, dan `audio_warnings`. Status gagal juga bisa memuat transkrip mentah jika kegagalannya terjadi pada tahap cleanup.

Bobot model diunduh ke cache jika belum tersedia. Setelah bobot tersedia, pakai `download=False` untuk membatasi proses ke cache lokal. Audio dan transkrip diproses di komputer pengguna. Gunakan `model="small"` untuk memilih bobot Faster-Whisper lain, atau berikan path direktori model CTranslate2 yang memiliki tokenizer.

```python
from duc_model import clean_text

result = clean_text("Eee, buka Excel, eh Gmail")
print(result["clean_text"])
```

## Pakai di terminal

```sh
duc-transcribe rekaman.wav --language id
duc-transcribe rekaman.wav --language id --no-download
```

Output CLI berupa JSON. Status selain `ok` menghasilkan exit code 1.

## Model Whisper.cpp Large opsional

Sediakan executable `whisper-cli` dari whisper.cpp di PATH atau set `DUC_WHISPER_CLI` ke lokasinya. Katalog memuat varian Large-v3 Turbo Q5 dan Large-v3 Q5 serta bobot VAD.

```sh
duc-models list
duc-models download turbo
python duc.py sample.wav --model turbo
```

Jalankan baris terakhir dari checkout repo. Ganti `turbo` dengan `large` untuk memakai Large-v3 Q5. Bobot diverifikasi sesuai katalog dan disimpan di cache DUC. Set `DUC_MODELS_DIR` untuk memakai direktori bobot tertentu.

## Evaluasi repo

```sh
python -m pip install -e ".[modal]"
python evaluate.py --offline regression.v1.json
python -m unittest -v
```

`sample.wav` adalah audio sintetis. Untuk membandingkan pengaruh filter suara pada manifest rekaman, ulangi evaluasi dengan `--denoise`. Hasil fixture dan tes otomatis belum mencakup pilot pada rekaman nyata.
