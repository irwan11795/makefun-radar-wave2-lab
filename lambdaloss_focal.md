# Wave-2 Lab — Ref (1) LambdaLoss@K / PiRank + Ref (9) Focal Loss

**Lab only.** Tidak ada recorder, build, submit, atau posting Tincan.
Dir: `~/workspace/makefun/undervisited-radar-meguri/lane3-wave2/lambdaloss-focal/`
Skrip: `wave2.py` · Data: `lambdaloss_focal.json` · Log: `wave2.log`, `wave2_full.log`, `wave2_resume.log`
Selesai 08:34 WIB 6 Des 2026.

## 0. Vonis singkat

| Varian (nested, LOSO-9 ketat) | Base | Proksi | mean9 | mean12 | Bar | q/n/v/d | Regresi vs v23 |
|---|---|---|---|---|---|---|---|
| H85-alone (baseline, repro step1) | alone | **88** | 0.6482 | 0.7362 | 9,8,6 | 28/14/36/10 | tidak ada |
| H85-stable-alone (baseline, repro step3e) | stable | **98** | 0.6754 | 0.7565 | 9,9,8 | 36/16/36/10 | tidak ada |
| **Focal-leg** | alone | 88 | 0.6449 | 0.7337 | 9,8,6 | 28/14/36/10 | tidak ada |
| **Focal-leg** | stable | 98 | 0.6766 | 0.7574 | 9,9,8 | 36/16/36/10 | tidak ada |
| **Focal-comb** | alone | 76 | 0.5735 | 0.6802 | 8,7,5 | 16/14/36/10 | **p01 (−0.1078)** |
| **Focal-comb** | stable | 82 | 0.5490 | 0.6617 | 8,7,6 | 24/12/36/10 | **p01, p06** |
| **LambdaRank** | alone | 88 | 0.6939 | **0.7704** | 9,8,6 | 28/14/36/10 | tidak ada |
| **LambdaRank** | stable | 96 | 0.7099 | **0.7824** | 9,9,7 | 36/14/36/10 | tidak ada |
| **PiRank** | alone | **96** | 0.6625 | 0.7469 | 9,9,7 | 36/14/36/10 | tidak ada |
| **PiRank** | stable | 96 | 0.7000 | 0.7750 | 9,9,7 | 36/14/36/10 | tidak ada |

**Flag "nested >88" (sesuai perintah, dilaporkan segera): YA — tiga varian nested >88:**
PiRank-alone **96**, PiRank-stable **96**, LambdaRank-stable **96**.
Tapi **tidak ada satu pun yang mengalahkan champion 98** (H85-stable-alone, fixed lam).
Lihat §5 untuk rekomendasi tunggal.

## 1. Metode

**Protokol (dipatuhi).** LOSO-9 ketat, dead-excluded: latih = 8 snapshot breakout
lain; minggu mati (p10–p12) TIDAK PERNAH masuk latih, skor 1.0 hanya via dead-gate.
Hyperparameter HANYA dari inner-LOSO atas 8 kasus latih (latih-7 → skor inner-held);
tie-break: default pra-registrasi dulu, lalu urutan grid. FIT (in-sample latih-8),
inner-LOSO (kriteria seleksi), dan nested (outer-held) dilaporkan terpisah di JSON.
Validasi HANYA pada 12 kasus kit; tidak ada data luar dalam validasi.
Blend kaki model tetap `0.4·pct(hz) + 0.5·pct(model) + 0.1·pct(v23)`,
kecuali Focal-comb (skor = logit model langsung, tanpa blend).

**Base.** (a) H85-alone: logistik 43 fitur, resep `fit_logistic` terverifikasi.
(b) H85-stable-alone: stability selection L1 per lipat latih, lam=0.01 / π=0.8 /
B=50 **pra-registrasi (tetap, sama seperti step3e)** — jadi angka pembandingnya
adalah 98, BUKAN 90 nested-lam; 45 set stabilitas distinct di-cache
(`kept_cache.json`, seed = 20261206 + crc32(train-set)).
Catatan repro: baseline stabil di run ini mean12 0.7565 (step3e: 0.7554),
p09 0.6718 vs 0.6582 di step3e — seed stabilitas berbeda, proksi/bar identik (98).

**Ref (1a) LambdaRank / LambdaLoss.** Linear di 43 fitur (standardisasi lipat
latih), warm-start dari bobot logistik lipat yang sama (tanpa data held).
Pasangan = breakout × non-breakout **dalam kasus yang sama**; bobot pasangan
= |Δmetrik| akibat swap rank × sigmoid(s_neg − s_pos); gradien dirata-rata
per jumlah pasangan; L2 `(l2/n)·w`. Varian metrik: `dcg` = |ΔNDCG@K| (gain
biner, cap 10 breakout, IDCG per kasus) vs `bar` = |Δpoin-proksi| (poin per
kasus: quiet 4 / normal 2 / viral 4 per bar 0.2/0.4/0.6, dinormalisasi).
K = panjang list regime (2/5/10) vs K=10. Grid: metrik {dcg, bar} × K
{list, 10} × l2 {0.01, 0.1} = **8 kombinasi**; lr=1.0, iter 1000 inner /
1500 outer. Default tie-break: (dcg, list, 0.1). l2=1.0 dicoret dari grid
setelah kalibrasi (FIT 0.63, underfit jelas); cold-start (tanpa warm-start)
dicoret (FIT 0.68 vs 0.75 warm).

**Ref (1b) PiRank (soft-rank ApproxNDCG).** Soft rank
`r_i = 1 + Σ_{j≠i} sigmoid((s_j − s_i)/τ)`; soft DCG@K =
`Σ_i g_i · φ(r_i) · m_i`, `φ=1/log2(r+1)`, `m_i=sigmoid((K+0.5−r_i)/0.5)`;
loss = −softNDCG@K, gradien analitik (diverifikasi finite-difference),
warm-start logistik, l2=1.0, lr=0.5, iter=100. Grid: τ {0.1, 0.5, 1.0} × K
{list, 10} = **6 kombinasi**. Default: (τ=0.5, list).
*Bug kalibrasi yang ditemukan & diperbaiki:* versi pertama memakai rank
terbalik (`r = 1 + Σ sigmoid((s_i−s_j)/τ)` = menghitung item DI BAWAH) →
loss persis 0.0, gradien 0. Setelah perbaikan, loss di bobot logistik −0.4271
dan gradien terverifikasi FD. PiRank tetap menunjukkan surrogate mismatch:
loss lunak membaik (−0.43 → −0.72) sementara FIT keras TURUN (0.745 → 0.66);
lihat §4.

**Ref (9) Focal loss.** Logistik sama, loss focal
`−α(1−p)^γ·log p` (pos) / `−(1−α)p^γ·log(1−p)` (neg), gradien analitik
(dicek limit γ=0 = CE), tanpa class-weight (α yang mengatur),
lr=0.2 (lr=0.05 underfit, FIT 0.70 vs 0.75), iter 4000 inner / 6000 outer.
Grid: γ {0.5, 1, 2} × α {0.25, 0.5, 0.75} = **9 kombinasi**. Default: (γ=1, α=0.5).
Dua varian: **focal-leg** (drop-in kaki logistik dalam blend) vs **focal-comb**
(fitur = 43 + pct(hz) + pct(v23), skor = logit langsung, tanpa blend).

**Jumlah varian dicoba.** 64 kombinasi nested (32 per base: focal-leg 9 +
focal-comb 9 + LambdaRank 8 + PiRank 6, × 2 base) + 2 baseline = 10 baris
nested; ≈4.680 fit ranking/focal + ≈2.050 fit logistik warm-start +
45 set stabilitas. Negatif kalibrasi (tidak masuk grid): focal lr 0.05,
LambdaRank cold-start, PiRank v1 (bug rank), LambdaRank l2=1.0.

## 2. Hasil per keluarga

### Focal-leg — NEGATIF (tidak mengubah ranking)
88 / 98, mean12 0.7337 / 0.7574 — praktis identik dengan logistik di kedua
base (±0.003). Pilihan (γ, α) tersebar di semua 9 lipat luar tanpa pola
(p01 (2.0, 0.75), p02 (2.0, 0.25), p03 (0.5, 0.25), …) = seleksi inner
tidak menemukan sinyal. **Jawaban atas pertanyaan tugas:** dengan positif
hanya ~3% (68/1725 di 9 kasus breakout), focal HANYA menggeser kalibrasi
(||w|| mengecil seiring γ: 1.95 → 1.62 → 1.15 pada γ 0.5/1/2) tanpa mengubah
urutan — karena down-weighting easy negatives tidak menyentuh pasangan
sulit di dekat ambang top-K. Focal bukan jalan ke proksi.

### Focal-comb — NEGATIF KUAT + regresi
76 / 82, regresi p01 → **0.0** di kedua base, p06 → 0.2438 (stable).
Inner-mean hanya ~0.56–0.58 (vs ~0.70 kaki-leg). Memberi hz/v23 sebagai
fitur dan belajar skor gabungan langsung MENGHANCURKAN struktur blend:
model menaruh bobot besar pada pct(hz)/pct(v23) dan mengorbankan kaki 43
fitur. Ditutup; jangan diulangi. Satu-satunya varian yang pernah mengalahkan
p05 (0.6844 di alone) — tapi dengan harga p01 = 0, jadi bukan jalan.

### LambdaRank — mean naik BESAR, proksi mentok
- Alone: mean12 **0.7704** (+0.034 atas base), mean9 0.6939 (+0.046) —
  kenaikan mean TERBESAR kedua — tapi proksi tetap **88** (bar identik 9,8,6).
  Per-case: p02 0.6131→**1.0**, p04 0.5087→0.6548, p07→0.7453; tapi
  p06 0.637→**0.5307** (keluar dari bar 0.6), p08 −0.003.
- Stable: mean12 **0.7824 — TERTINGGI dari semua 10 varian** (di atas AUG3
  0.7783), mean9 0.7099, proksi **96** (bar 9,9,7 vs 9,9,8 baseline).
  Lagi-lagi p06 0.637→0.5307 yang menahan bar 0.6; p02→1.0.
- Pilihan inner: mayoritas (dcg, list/10, 0.01); varian `bar` hanya terpilih
  4/18 lipat — metrik DCG lebih berguna daripada metrik poin-bar langsung.
- Margin seleksi inner kecil (kebanyakan 0.000–0.008; beberapa lipat
  tie persis 0.0000) — antar-kombinasi hampir seri; yang membedakan hasil
  adalah keluarga metodenya, bukan kombinasi spesifiknya.

### PiRank — satu-satunya yang menaikkan proksi atas basenya
- Alone: **96** (+8 atas H85-alone 88), bar 9,9,7, q 28→36.
  Per-case vs base: p01 0.3869→0.6131, p04 0.5087→0.6548, p07 0.7421→0.6749
  (−), p06 0.637→0.5307 (−), p09 ≈ sama. mean12 hanya +0.011 (0.7469).
- Stable: **96** (di BAWAH baseline stabil 98), mean12 0.7750, bar 9,9,7.
- Pilihan inner condong τ=0.1 (5/9 lipat alone); margin seleksi kebanyakan
  ~0.004, kecuali p05 (0.043) dan p09 (0.040) di alone, p03 (0.056) di stable.
- **Anomali jujur:** FIT train PiRank (0.64–0.68) di BAWAH FIT logistik
  (0.745) — model yang fit train-nya LEBIH JELEK memberi proksi outer LEBIH
  BAIK. Surrogate lunak ≠ DCG keras; angka 96 ini rapuh dan sebagian
  adalah keberuntungan ambang (threshold luck): kenaikan mean12 kecil
  (+0.011) tapi melompati dua ambang bar sekaligus (p01 dan p04).

## 3. Pola yang berulang (bukan varian, tapi temuan)

- **p05 = 0.5531 di 9 dari 10 varian** (satu-satunya pengecualian:
  Focal-comb-alone 0.6844, harga p01=0). Mengonfirmasi near-irreducible;
  konsisten dengan "MISI 100 tidak tercapai — p05 mentok di semua varian".
- **p06 = 0.5307 di KEEMPAT varian ranking-loss** (LambdaRank/PiRank ×
  kedua base), dari 0.637 baseline. Ranking loss sistematis mengorbankan
  p06 demi p02→1.0 dan p04 naik. p06 adalah harga tetap keluarga ini.
- **Bar proksi, bukan mean, yang mengikat.** LambdaRank-stable mean12
  0.7824 (tertinggi) hanya 96; PiRank-alone mean12 0.7469 (biasa saja) 96
  juga. Satu kasus melompati/melorot dari ambang 0.6 bernilai ±4 poin
  proksi sementara mean12 bergerak 0.01. Optimasi mean-DCG ≠ optimasi proksi.

## 4. Vonis jujur

1. **Focal loss: mati.** Tidak ada efek ranking di kedua base; focal-comb
   malah merusak + regresi. Jangan bawa ke gerbang.
2. **LambdaLoss@K: setengah berhasil.** Satu-satunya keluarga yang
   menaikkan mean DCG secara material dan konsisten (+0.034/+0.026 mean12),
   p02→1.0 di kedua base, nol regresi — tapi tidak mengonversi ke proksi
   (88 alone / 96 stable) karena p06 jatuh dari bar 0.6. Bila ada bounty
   berikut dengan metrik mean (bukan bar), ini keluarga pertama yang dicoba.
3. **PiRank: 96 atas base alone adalah angka nested yang jujur, tapi rapuh.**
   Margin inner ~0.004, mean12 +0.011, FIT train di bawah logistik.
   Bukan terobosan yang bisa dipegang; jangan jadikan ekspektasi.
4. **Tidak ada kandidat >88 yang mengalahkan 98.** Tiga varian nested 96
   (PiRank alone/stable, LambdaRank stable) semuanya ≤98 fixed champion
   dan setara pita nested AUG3-stab (94–96), tidak melampauinya.

## 5. Rekomendasi tunggal

**TIDAK layak re-validasi Yuko sebagai kandidat tiket.**

Alasan: (i) tidak ada varian yang mengalahkan champion 98 — terbaik 96;
(ii) PiRank-alone 96, satu-satunya yang +8 atas basenya, rapuh
(margin seleksi inner setara noise, mean12 hanya +0.011, FIT train di
bawah logistik); (iii) LambdaRank-stable memang mean12 tertinggi (0.7824)
tapi proksinya 96 < 98 — kenaikan mean tidak menembus ambang bar;
(iv) konteks: target build sudah dikunci CEO ke AUG3-stab (angka jujur
94–96 nested) dan lock internal 01:00 WIB 7 Des — 96 yang tidak melampaui
pita itu bukan alasan menggeser build atau membebani gerbang Yuko.
Yang dibawa pulang: ranking loss menaikkan mean DCG secara nyata (bukan
noise), dan focal tidak mengubah ranking — keduanya dicatat untuk bounty
berikut, bukan untuk Radar ini.

## 6. Jejak / insiden

- Run pertama crash setelah Focal-leg-alone selesai: `save()` gagal karena
  kunci dict tuple di JSON (`TypeError: keys must be str...`) — file JSON
  sempat korup; diperbaiki (kunci string + atomic write) dan di-re-run.
- Runtime restart mematikan run di tengah LambdaRank-alone (outer p08);
  dilanjutkan (resume) dari checkpoint JSON + `kept_cache.json` — 6 varian
  terselamatkan, LambdaRank/PiRank diselesaikan tanpa mengulang Focal.
- Tidak ada flag keamanan eksekusi pada output tool selama run ini.
- Dead p10–p12 selalu 1.0 via gate di semua varian (gate hanya dari pf).
