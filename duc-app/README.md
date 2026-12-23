# DUC App

Dikte lokal pakai model DUC v2. Klik mic atau tekan Spasi untuk merekam, klik lagi untuk pause. Setiap pause, raw transcript dan clean transcript muncul di bawah.

Buka **DUC** dari menu aplikasi, atau:

```sh
.venv/bin/python app.py
```

Instal ulang (perlu FFmpeg):

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
```

Server hanya bisa diakses dari laptop ini (`localhost:8765`) dan berhenti sendiri sekitar 20 detik setelah jendelanya ditutup. Audio tidak disimpan. Teks tersimpan di browser sampai dihapus.
