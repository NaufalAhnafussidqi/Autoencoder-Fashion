# Autoencoder Fashion-MNIST

> Tugas Pembelajaran Mesin 2 — Implementasi Autoencoder pada Dataset Fashion-MNIST menggunakan PyTorch.

## Informasi Mahasiswa

| Nama | NIM |
|------|-----|
| Naufal Ahnafus Sidqi | 452024611023 |

## Deskripsi Proyek

Repositori ini berisi implementasi **Autoencoder** untuk dataset **Fashion-MNIST** menggunakan framework **PyTorch**. Proyek ini merupakan tugas mata kuliah Pembelajaran Mesin 2 yang bertujuan untuk memahami konsep kompresi data, rekonstruksi citra, dan generasi citra baru melalui ruang laten (latent space).

Model dilatih dengan berbagai ukuran **latent dimension** (2, 8, dan 32) untuk menganalisis pengaruh dimensi ruang laten terhadap kualitas rekonstruksi dan kemampuan generasi citra.

## Versi Python dan Library

- **Python**: 3.10+
- **PyTorch**: 2.0+
- **torchvision**: 0.15+
- **matplotlib**: 3.7+
- **numpy**: 1.24+

Install dependensi:
```bash
pip install torch torchvision matplotlib numpy
```

## Struktur Repositori

```
Autoencoder-Fashion/
├── README.md                              # Dokumentasi proyek
├── autoencoder-fashion-mnist.ipynb        # Notebook utama: training & visualisasi
├── autoencoder_fashion_mnist_dim2.pth     # Model hasil training (latent_dim=2)
├── autoencoder_fashion_mnist_dim8.pth     # Model hasil training (latent_dim=8)
├── autoencoder_fashion_mnist_dim32.pth    # Model hasil training (latent_dim=32)
├── decoder_fashion_mnist_dim2.pth         # Decoder hasil training (latent_dim=2)
├── decoder_fashion_mnist_dim8.pth         # Decoder hasil training (latent_dim=8)
├── decoder_fashion_mnist_dim32.pth        # Decoder hasil training (latent_dim=32)
├── reconstruct.py                         # Script rekonstruksi citra dari dataset
├── generate_from_decoder.py               # Script generasi citra dari decoder
├── original.png                           # Output: citra asli
├── reconstructed.png                      # Output: citra hasil rekonstruksi
├── comparison.png                         # Output: perbandingan asli & rekonstruksi
├── generated_image.png                    # Output: citra hasil generasi decoder
└── laporan.pdf                            # Laporan tugas
```

## Cara Menjalankan Training di Kaggle

1. Buka [Kaggle](https://www.kaggle.com/) dan buat notebook baru.
2. Aktifkan GPU pada settings notebook (Accelerator: GPU).
3. Upload file `autoencoder-fashion-mnist.ipynb` ke Kaggle.
4. Jalankan seluruh cell pada notebook untuk melatih model.
5. Setelah training selesai, download file model `.pth` yang telah disimpan.

**Catatan:**
- Training dilakukan untuk tiga ukuran latent dimension: **2, 8, dan 32**.
- Setiap model dilatih selama beberapa epoch sampai loss menurun.
- Grafik training loss ditampilkan pada notebook.
- Contoh gambar asli dan hasil rekonstruksi ditampilkan untuk setiap latent dimension.

## Cara Menjalankan Rekonstruksi dari Terminal

### Opsi A: Rekonstruksi Menggunakan Autoencoder Penuh

Gunakan script `reconstruct.py` untuk merekonstruksi citra dari dataset test Fashion-MNIST:

```bash
# Rekonstruksi citra indeks ke-10 dengan latent_dim=2
python reconstruct.py --model autoencoder_fashion_mnist_dim2.pth --latent_dim 2 --index 10

# Rekonstruksi citra indeks ke-25 dengan latent_dim=8
python reconstruct.py --model autoencoder_fashion_mnist_dim8.pth --latent_dim 8 --index 25

# Rekonstruksi citra indeks ke-50 dengan latent_dim=32
python reconstruct.py --model autoencoder_fashion_mnist_dim32.pth --latent_dim 32 --index 50
```

**Parameter:**
- `--model` : Path ke file bobot model autoencoder (.pth)
- `--index` : Indeks gambar pada test set Fashion-MNIST (0–9999)
- `--latent_dim` : Ukuran latent dimension model (2, 8, atau 32)

### Opsi B: Generasi Citra Menggunakan Decoder

Gunakan script `generate_from_decoder.py` untuk menghasilkan citra fashion baru dari latent vector:

#### Untuk Latent Dimension = 2:
```bash
python generate_from_decoder.py --decoder decoder_fashion_mnist_dim2.pth --latent_dim 2 --z1 0.5 --z2 -1.2
```

#### Untuk Latent Dimension > 2 (8 atau 32):
```bash
# Latent dim 8
python generate_from_decoder.py --decoder decoder_fashion_mnist_dim8.pth --latent_dim 8 --latent "0.5,-1.2,0.3,0.8,0.1,-0.4,0.2,0.0"

# Latent dim 32
python generate_from_decoder.py --decoder decoder_fashion_mnist_dim32.pth --latent_dim 32 --latent "0.1,0.2,...(32 angka)"
```

**Parameter:**
- `--decoder` : Path ke file bobot decoder (.pth)
- `--latent_dim` : Ukuran latent dimension saat training (2/8/32)
- `--z1`, `--z2` : Nilai latent dim ke-1 dan ke-2 (khusus latent_dim=2)
- `--latent` : Daftar nilai latent dipisah koma (untuk latent_dim > 2)
- `--outdir` : Folder untuk menyimpan hasil (default: `.`)
- `--output_name` : Nama file output (default: `generated_image.png`)

> Jika `--latent` tidak diberikan, latent vector akan di-generate secara acak.

## Daftar File Output yang Dihasilkan

| File | Deskripsi | Dihasilkan oleh |
|------|-----------|-----------------|
| `original.png` | Citra asli dari dataset Fashion-MNIST | `reconstruct.py` |
| `reconstructed.png` | Citra hasil rekonstruksi oleh autoencoder | `reconstruct.py` |
| `comparison.png` | Perbandingan citra asli dan hasil rekonstruksi | `reconstruct.py` |
| `generated_image.png` | Citra baru yang dihasilkan oleh decoder | `generate_from_decoder.py` |

## Arsitektur Model

### Encoder
- Flatten input (28×28 → 784)
- Fully Connected Layer: 784 → 128 (ReLU)
- Fully Connected Layer: 128 → `latent_dim`

### Decoder
- Fully Connected Layer: `latent_dim` → 128 (ReLU)
- Fully Connected Layer: 128 → 784 (Sigmoid)
- Reshape ke (1, 28, 28)

> **Catatan:** Arsitektur decoder pada `generate_from_decoder.py` menggunakan arsitektur Convolutional Transpose yang lebih kompleks untuk generasi citra berkualitas lebih baik.

## Hasil Eksperimen

Model dilatih dengan tiga konfigurasi latent dimension:

| Latent Dimension | Loss Akhir | Kualitas Visual | Catatan |
|------------------|------------|-----------------|---------|
| **2** | *(isi)* | Buruk | Mudah divisualisasikan, banyak detail hilang |
| **8** | *(isi)* | Sedang | Kompromi antara kompresi dan kualitas |
| **32** | *(isi)* | Baik | Rekonstruksi terbaik, ruang laten lebih kompleks |

## Author

**Naufal Ahnafus Sidqi**
- GitHub: [@NaufalAhnafussidqi](https://github.com/NaufalAhnafussidqi)

## Lisensi

Proyek ini dibuat untuk keperluan akademik (Tugas Pembelajaran Mesin 2).
