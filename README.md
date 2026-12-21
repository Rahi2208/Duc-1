# duc-model

DUC mengubah **file rekaman yang sudah disimpan** menjadi teks. Alurnya **rekam suara → simpan file → jalankan DUC → baca hasilnya**. Rekam pakai aplikasi Perekam Suara di HP atau komputer. DUC membaca file tersebut dan menjalankan transkripsi serta perapian teks di komputer.

## 1. Instal sekali

Siapkan Python 3.11 atau lebih baru, Git, dan FFmpeg. Cek bahwa `python --version`, `git --version`, dan `ffmpeg -version` bisa dijalankan dari terminal. Paket ini diuji dengan Python 3.12.

```sh
python -m pip install "duc-model @ git+https://github.com/Rahi2208/Duc-1.git"
```

## 2. Rekam dan simpan file audio

1. Buka aplikasi **Perekam Suara**. Tekan **Rekam**, ucapkan beberapa kalimat, lalu tekan **Stop** dan simpan.
2. Kalau rekam di HP, kirim **file audionya** ke komputer dan simpan, misalnya sebagai `rekaman.m4a`. Untuk rekaman di komputer, ingat folder dan nama file yang disimpan.
3. Buka terminal di folder file tersebut, atau gunakan path lengkap. Untuk tes awal, pakai WAV, M4A, atau MP3 dengan durasi maksimal 5 menit dan ukuran maksimal 25 MB per file.

Kalau mau mencoba sebelum merekam sendiri, unduh [sample.wav](https://raw.githubusercontent.com/Rahi2208/Duc-1/main/sample.wav) dan jalankan `duc-transcribe "sample.wav"`. File contoh ini berisi ucapan sintetis dalam bahasa Inggris.

## 3. Jalankan dari terminal

Untuk file rekaman berbahasa Indonesia:

```sh
duc-transcribe "rekaman.m4a" --language id
```

Ganti `rekaman.m4a` dengan nama file yang lo simpan. Pakai tanda kutip kalau nama file atau folder punya spasi. Gunakan `--language en` untuk bahasa Inggris, atau hilangkan opsi bahasa untuk deteksi otomatis.

Saat pertama kali dipakai, DUC mengunduh bobot Faster-Whisper Tiny jika cache masih kosong. Setelah bobot tersedia, `--no-download` memakai cache lokal. Audio dan transkrip diproses di komputer.

Output tampil sebagai JSON. Kalau `status` bernilai `ok`, baca `clean_text` untuk hasil rapi atau `raw_transcript` untuk hasil sebelum dirapikan. `review_items` mencatat bagian yang perlu dicek dan `audio_warnings` memuat peringatan kualitas audio.

Untuk menyimpan output ke file:

```sh
duc-transcribe "rekaman.m4a" --language id > hasil.json
```

## Pakai dari skrip Python

Simpan contoh berikut sebagai `contoh.py` di folder yang sama dengan rekaman, lalu jalankan `python contoh.py` dari folder itu.

```python
from duc_model import transcribe

result = transcribe("rekaman.m4a", language="id")
if result["status"] == "ok":
    print(result["clean_text"])
else:
    print(result["status"])
```

`transcribe` menerima path atau bytes audio. Pakai `download=False` untuk memakai bobot yang sudah tersedia secara lokal. Gunakan `model="small"` untuk memilih bobot Faster-Whisper lain, atau berikan path direktori model CTranslate2 yang memiliki tokenizer.

Kalau sudah punya teks dan cuma mau merapikannya, panggil `clean_text` langsung.

```python
from duc_model import clean_text

result = clean_text("Eee, buka Excel, eh Gmail")
print(result["clean_text"])
```

## Kalau belum berhasil

- **`invalid_audio`** — cek lokasi file, batas durasi dan ukuran, serta apakah FFmpeg tersedia. Kalau file bisa dimainkan tapi gagal dibaca, coba konversi dengan `ffmpeg -i "rekaman.m4a" "rekaman.wav"`, lalu jalankan DUC pada WAV tersebut.
- **`no_speech`** — putar ulang file dan cek apakah suara lo terdengar cukup jelas.
- **`transcription_failed`** — kalau baru pertama kali pakai, pastikan komputer bisa mengunduh model dan jalankan tanpa `--no-download`.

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
