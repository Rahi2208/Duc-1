# duc-model

DUC v1 menjalankan transkripsi lokal, perapian teks, dan pemrosesan perintah Tutur. Model CPU default adalah Medium. Untuk memilih model lain, gunakan `--model tiny` di CLI atau `model="tiny"` di Python. Pakai `duc-transcribe` untuk transkrip biasa atau `duc-tutur` untuk sesi yang memahami tujuan ucapan.

## 1. Instal sekali

Siapkan Python 3.11 atau lebih baru, Git, dan FFmpeg. Cek bahwa `python --version`, `git --version`, dan `ffmpeg -version` bisa dijalankan dari terminal. Paket ini diuji dengan Python 3.12.

```sh
python -m pip install "duc-model @ git+https://github.com/Rahi2208/Duc-1.git@tutur-v1"
```

Untuk checkout lokal, jalankan `python -m pip install -e .` di root repo.

## Sesi Tutur

Setiap baris hasil berupa JSON. Coba contoh ini dengan CLI atau ganti `duc-tutur` dengan `python -m duc_model.tutur` di checkout.

```sh
duc-tutur --text "Type bang gua telat 15 menit, eh 20 menit." --text "Ganti 20 jadi 30" --text "Undo"
duc-tutur --text "Open Claude new chat and type explain JWT in Go."
duc-tutur --text "Create note, mungkin pakai Go." --text "Bikin playground. And done." --text "Save"
duc-tutur --timezone Asia/Jakarta --text "Remind me besok jam 8 pagi buat testing Tutur. Repeat tiap hari selama seminggu. And done."
duc-tutur --audio rekaman.wav --language mixed --term Hustl --term "GitHub OAuth" --focus chat --denoise
duc-tutur --mic --focus chat --no-download
```

Tanpa argumen input, CLI menerima satu transkrip per baris lewat stdin. Untuk mikrofon Linux, FFmpeg harus mendukung PulseAudio. Ketik `pause`, `resume` atau `quit` lalu Enter. Jeda melepaskan mikrofon dan membuang audio yang belum diproses. Tunggu status `paused` sebelum melanjutkan. Setiap potongan dimulai dengan hingga 300 ms audio sebelumnya dan dipisah setelah 700 ms hening. Silero VAD memeriksa suara di tahap STT. Batas lima menit dan 25 MB berlaku per input. Sesi berlanjut sampai ditutup. Suara latar atau jeda panjang di tengah kalimat bisa memengaruhi pemotongan.

```python
from datetime import datetime
from zoneinfo import ZoneInfo
from duc_model import Session

session = Session(now=lambda: datetime.now(ZoneInfo("Asia/Jakarta")))
first = session.process("Type jangan kirim kode 007", target="draft-A")
change = session.process("Ganti 007 jadi 008", revision=first["revision"], target="draft-A")
print(change["output"])
```

Kirim daftar target dari aplikasi lewat `Session(apps=["Gmail", "Claude", "Kalkulator"])`. Tanpa daftar khusus, engine mengenali sejumlah nama umum termasuk empat aplikasi pilot. Gunakan satu `Session` per pengguna dan proses input secara berurutan. `session.audio(path_atau_bytes, language="mixed", glossary=["Hustl"])` memakai jalur transkripsi yang sama. Hilangkan bahasa untuk deteksi otomatis. Mode mixed meminta Whisper mendeteksi bahasa per segmen. Glosarium adalah petunjuk ejaan. Kualitas pengenalan tetap bergantung pada bobot Whisper. `raw_transcript` menyimpan ucapan asli hasil STT dan `output` berisi hasil mode.

| Mode | Cara memilih dan hasil |
| --- | --- |
| Type | `Type`, `ketik` atau `focus="chat"`. Teks biasa dengan tanda baca lisan seperti koma dan paragraf baru. |
| Prompt | `Prompt` atau `focus="ai"`. Instruksi ringkas atau Markdown dengan tugas, konteks dan batasan. |
| Rewrite | `Ganti X jadi Y`, `hapus bagian X`, `tambahin X`, `bikin lebih professional`. Kirim `source` untuk seleksi atau gunakan hasil aktif. |
| Notes | `Create note` atau `catat`. Markdown berisi ringkasan, ide, keputusan, tindakan dan pertanyaan sesuai isi. |
| Journal | `I want to journal` atau `jurnal`. Narasi dengan tanggal dari awal draft. |
| Agenda | `Buat agenda`. Daftar acara, tanggal absolut, waktu dan durasi jika ada. Gunakan format 24 jam atau sebut pagi/sore. |
| Reminder | `Ingatkan` atau `remind me`. Pengingat relatif atau absolut dengan zona waktu, termasuk pengulangan harian, mingguan atau bulanan. |
| Command | `Open` atau `buka`. Rencana JSON berurutan untuk open_app, open_new_chat dan insert_text. |

`mode="auto"` mendahulukan perintah eksplisit. Gunakan `mode="type"` untuk mendikte kalimat seperti “Buka Gmail” secara literal. Untuk empat mode organizer, ucapkan `and done` agar draft tampil sebagai preview. Revisi dapat diikuti `and done` lagi. `save`, `cancel` dan `undo` menghasilkan permintaan untuk aplikasi. Periksa `status`, `delivery`, target, revisi dan kemampuan aplikasi sebelum menerapkan hasil. DUC perlu mengonfirmasi sendiri hasil eksekusi. Sesi menyimpan hingga sepuluh revisi sebelumnya di memori dan tidak menulis History. Teks tidak dikirim sebagai pesan.

Jika `status` bernilai `clarify`, tampilkan `question`. Audio terpotong di puncak sinyal atau segmen berkeyakinan rendah dapat memicu `delivery=repeat`. Penanda ini heuristik. Tanggal relatif memakai jam awal draft. Nama hari mengacu ke kemunculan berikutnya. Untuk waktu ambigu, gunakan tanggal ISO dan jam 24 jam.

Formatter lokal menggunakan pola bahasa dan kutipan dari sumber. Judul dan ringkasan lokal mengambil bagian awal ucapan. Perubahan gaya lokal terbatas pada padanan kata dan frasa. Untuk transformasi bebas seperti terjemahan, perluasan, dan restrukturisasi, opsi `--classai` atau `Session(classai=True)` mengirim teks dan sumber yang relevan ke ClassAI dengan `CLASSAI_API_KEY` dan model `DUC_CLEAN`. Panggilan bisa memakai kredit. Aturan dan contoh tiap mode ada di `duc_model/modes.json`. Jadwal dan rencana aksi diproses lokal. Validasi struktur dan angka tetap perlu dilengkapi audit makna oleh manusia.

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

Saat pertama kali dipakai, DUC mengunduh bobot Faster-Whisper Medium multilingual (sekitar 1,5 GB) jika cache masih kosong. Setelah bobot tersedia, `--no-download` memakai cache lokal. Audio dan transkrip diproses di komputer.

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

## Uji akurasi dari DUC App

Di checkout repo, pilih folder yang berisi pasangan audio dan label JSON hasil koreksi. Contoh berikut memakai cache lokal dan petunjuk bahasa per rekaman.

```sh
python evaluate.py --offline --language labels ../duc-app/dataset
DUC_STT=base python evaluate.py --offline --language labels ../duc-app/dataset
```

`--language labels` memakai nilai id, en atau mixed dari setiap label. Bahasa kosong atau tidak dikenal memakai deteksi otomatis. Hilangkan opsi ini untuk mengukur deteksi otomatis di semua rekaman. Bandingkan model dengan opsi bahasa yang sama. Label lokal dari formulir koreksi DUC App dianggap sudah diperiksa. Rekaman dari web atau Netlify perlu `raw_checked: true` sesudah mencocokkan `heard` dengan audio. Label yang belum diperiksa masuk hitungan `skipped_unreviewed`.

`metrics.paired` membandingkan WER transkrip lama (`model_raw`) dan transkrip sekarang hanya di klip yang punya kedua acuan teks dan transkrip lama. Kegagalan baru tetap dihitung sebagai penghapusan. Periksa `word_errors` dan `prior_word_errors` per klip. Untuk mengukur generalisasi, pakai rekaman yang tidak ikut training.

Opsi eksperimen `--beam-search` pada `evaluate.py`, `duc-transcribe` dan `duc-tutur` memakai beam size 3 dengan suhu nol. Di Python gunakan `beam_search=True`. Hasil bisa lebih buruk di klip pendek. Sesi Tutur meminta pengguna mengulang jika deteksi otomatis memilih bahasa di luar Indonesia dan Inggris atau menemukan pengulangan mencurigakan. Transkrip mentah tetap tersedia.

## Evaluasi repo

```sh
python -m pip install -e ".[modal]"
python evaluate.py --offline regression.v1.json
python -m unittest -v
```

Gunakan manifest JSON berisi array seperti contoh ini. Setiap rekaman harus punya path berbeda. Gunakan data uji terpisah dari data training.

```json
[
  {"audio":"pilot/01.wav","condition":"noisy","language":"mixed","heard":"Jangan send kode 007.","clean_text":"Jangan send kode 007.","review_items":[],"entities":["007"],"command":false}
]
```

Jalankan `python evaluate.py --offline --compare-noise pilot.json` untuk membandingkan input yang sama dengan dan tanpa filter. `metrics` menghitung WER per kata dan CER per karakter termasuk spasi dan tanda baca setelah casefold. Transkrip kosong dihitung sebagai penghapusan. Field lama `wer` per bahasa hanya menghitung transkrip yang keluar. `entity_accuracy` mengukur proporsi entitas acuan yang muncul utuh. `false_command_rate` menghitung proporsi kasus berlabel `command=false` yang memicu rencana aksi. `mean_seconds` mencakup persiapan audio, STT dan cleanup. Untuk penilaian makna manual, isi `reviewed_output` dengan salinan hasil cleanup yang dinilai dan `faithful` dengan boolean. Nilai kosong berarti belum ada penilaian yang cocok.

`target_met` memerlukan setidaknya 30 rekaman clean dan 60 noisy dengan acuan dan status sukses serta WER noisy awal di atas nol. Targetnya penurunan relatif minimal 20% di kelompok noisy. Hasil audio sintetis hanya untuk pemeriksaan teknis.
