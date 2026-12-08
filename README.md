# Sistem Pengolahan Sinyal: Pipeline Dashboard E-nose

Program Rust untuk mengolah 8 dataset sensor gas (electronic nose): pembersihan data, pengolahan dataset, pengolahan sinyal, dan lab sinyal (sinyal dasar, operasi dasar, konvolusi). Hasilnya berupa `dashboard.html`.

## Cara pakai (Windows)

1. Unduh `bin/enose.exe` (atau dari halaman Releases).
2. Taruh `enose.exe` sejajar dengan folder `Datasets` yang berisi 8 folder dataset.
3. Klik dua kali `enose.exe`. `dashboard.html` dibuat di samping `.exe` dan terbuka otomatis di browser.

Opsi lain: seret folder dataset ke `enose.exe`, atau jalankan `enose.exe <folder Datasets> [output.html]`.

Jika muncul "Windows protected your PC", klik **More info** lalu **Run anyway**. File belum ditandatangani digital.

## Build dari source

Butuh Rust 1.75 atau lebih baru.

    cargo build --release

Hasilnya ada di `target/release/enose` (`enose.exe` di Windows).

## Isi dashboard

1. Pembersihan data (NaN, outlier Hampel, kanal konstan, duplikat)
2. Olah dataset (normalisasi min-max, distribusi kelas, statistik)
3. Olah sinyal (smoothing, baseline, SNR, FFT)
4. Lab sinyal dasar (sine, cosine, square, triangle, sawtooth, impulse, step, ramp, parabolik)
5. Kecocokan sinyal dengan bentuk dasar
6. Lab operasi dan konvolusi per dataset

Dataset tidak disertakan di repo ini.
