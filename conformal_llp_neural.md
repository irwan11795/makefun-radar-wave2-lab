# Wave-2 Lab — Conformal / LLP / CAS2VEC / Deep Sets (refs 4 + 11 + 3 + 8)

**Akun:** Meguri · **Kompetisi:** make.fun Undervisited Radar · **Tanggal:** 6 Des 2026
**Lab only.** Tidak ada recorder, build, submit, atau posting Tincan.
Tidak menyentuh `undervisited-radar-meguri-h85/` dan `lane3-beat88/` (baca saja).
Script: `wave2.py` (+ driver `wave2_cd.py` untuk C/D), data: `conformal_llp_neural.json`, log: `wave2.log`.

## Protokol (dipatuhi)

- LOSO-9 ketat, minggu mati (p10–p12) **tidak pernah** masuk latih; skor 1.0 hanya via dead-gate.
- Hiperparameter **hanya** dipilih inner-LOSO atas 8 kasus latih; label FIT / LOSO / nested dipisah.
- Tanpa-regresi vs v23 terkunci (per-case di bawah V23 = regresi).
- Proksi /100 + bar + q/n/v/d via `h85lab.summarize`.
- Base "stable" memakai **lam=0.01 / pi=0.8 / B=50 TETAP** (default pra-registrasi),
  BUKAN nested-lam — jadi pembanding yang benar untuk varian stable adalah
  step3e fixed-lam (proksi 98), bukan nested-lam champion (proksi 90).
- Validasi hanya pada 12 kasus kit; tidak ada data luar dalam validasi.

## Baseline (referensi, direproduksi di run ini)

| Prosedur | Proksi | mean12 | bar | q/n/v/d | Regresi |
|---|---|---|---|---|---|
| H85-alone LOSO-9 (direproduksi eksak) | 88 | 0.7362 | (9,8,6) | 28/14/36/10 | none |
| H85-stable-alone step3e, fixed-lam | 98 | 0.7554 | (9,9,8) | 36/16/36/10 | none |
| H85-stable-alone, recompute di run ini (seed-order noise) | 98 | 0.7563 | (9,9,8) | 36/16/36/10 | none |
| H85-stable nested-lam step3g (champion jujur) | 90 | 0.7330* | (9,8,7)* | 28/16/36/10 | none |

\* Angka nested-lam per MEMORY yang diperbarui selama run ini (0.7330, bar 9/8/7);
brief tugas mencatat 0.7554 / (9,9,8) — selisih ini dicatat, tidak memengaruhi vonis.

## (A) Ref (4) — Conformal rank sets (panjang dari coverage terkalibrasi)

**Beda dari E1:** ambang = kuantil conformal atas skor game **breakout di lipat latih**
(kuantil finite-sample `ceil((n+1)(1-alpha))`, alpha ∈ {0.1, 0.2, 0.3}),
kalibrasi pada skor **cross-fitted** (tiap kasus latih diskor model yang tidak melihatnya) —
bukan optimasi expected-points. Pick = {game skor ≥ ambang}, k dijepit
quiet [2,5] / normal [3,8] / viral [10,10], dead-gate tetap.
Varian: ambang global vs per-regime × kaki blend vs kaki logistik saja = **12 konfigurasi**,
di atas 2 base. Seleksi konfigurasi inner-LOSO.

| Varian | Proksi | mean12 | bar | q/n/v/d | Per-case |
|---|---|---|---|---|---|
| Conformal **nested**, base alone | 88 | 0.7343 | (9,8,6) | 28/14/36/10 | p05 0.6367 (+0.084), p06 0.5307 (−0.106) vs fixed-length |
| Fixed-length (2,5,10), base alone | 88 | 0.7362 | (9,8,6) | 28/14/36/10 | referensi |
| Conformal **nested**, base stable | 94 | 0.7211 | (9,8,7) | 36/12/36/10 | p04 0.3392 (vs 0.6164 stable-alone) |
| Fixed-length (2,5,10), base stable | 98 | 0.7563 | (9,9,8) | 36/16/36/10 | referensi |
| Conformal fixed (0.3, global, blend), base stable | 96 | 0.7225 | (9,9,7) | 36/14/36/10 | **fixed-config, bukan nested** |
| Conformal kaki logistik saja (semua alpha/scope) | 56–74 | 0.53–0.65 | — | — | regresi p01 (0.0) dkk — **gagal keras** |

**Vonis (A): NEGATIF.** Panjang adaptif tidak menambah poin vs panjang tetap di base
manapun (alone 88 = 88; stable 94 < 98). Inner selalu memilih alpha 0.2/0.3 +
global + blend; per-regime ≈ global (tau regime hampir selalu = skor positif max,
jadi k jatuh ke cap minimum — kalibrasi per-regime tidak punya daya karena
n positif per regime hanya 5–30). Fakta struktural: cap viral [10,10] membuat
conformal **tidak pernah** mengubah k viral; dan k hasil kalibrasi hampir selalu
terjepit ke cap, jadi metode ini degenerasi mendekati panjang tetap — dengan
biaya tambahan berupa p04/p06 yang rusak saat k menyusut (p04 stable 0.6164→0.3392,
p06 alone 0.6370→0.5307). Kaki logistik saja sebagai sumber ambang adalah bencana
(proksi 56–74, regresi vs v23). **Jangan diteruskan.**

## (B) Ref (11) — Learning from label proportions (LLP)

Loss = logloss per-game (resep logistik H85, cw=5) + λ · mean_bag(mean_pred_bag −
proporsi_target_regime)². Target = titik tengah / bawah / atas rentang regime
(quiet 3/2/4, normal 6/4/8, viral 14.5/11/18, dibagi n eligible).
λ ∈ {0.1, 1, 10} × target {mid, lo, hi} = **9 konfigurasi** × 2 base.
Kaki LLP menggantikan kaki logistik dalam blend H85 (0.4 hz + 0.5 pct(z) + 0.1 v23),
panjang tetap (2,5,10). Seleksi inner-LOSO.

| Varian | Proksi | mean12 | bar | q/n/v/d | Per-case |
|---|---|---|---|---|---|
| LLP **nested**, base alone | 88 | 0.7330 | (9,8,6) | 28/14/36/10 | p04 0.4852, p07 0.7503, p08 0.8669, p09 0.7382 |
| LLP fixed (10, mid), base alone | **90** | 0.7490 | (9,8,7) | 28/16/36/10 | p04 0.6164, p08 0.9306 — **fixed-config, bukan nested** |
| LLP **nested**, base stable | 96 | 0.7469 | (9,9,7) | 36/14/36/10 | p06 0.5307 (vs 0.637 stable-alone) |
| LLP fixed (semua 9 cfg), base stable | 96 | 0.7467–0.7469 | (9,9,7) | 36/14/36/10 | praktis identik semua cfg |
| LLP fixed λ ∈ {0.1, 1}, base alone | 88 | 0.7328 | (9,8,6) | 28/14/36/10 | identik semua target |

**Vonis (B): NEGATIF (dengan satu catatan jujur).** Di bawah seleksi nested, LLP tidak
mengalahkan base manapun (alone 88 = 88; stable 96 < 98). Penalti bag hampir tidak
menggerakkan ranking: λ ∈ {0.1, 1} dan semua target memberi hasil **identik**;
hanya λ=10 yang bergerak, dan itu pun hanya p04/p08 pada base alone.
Catatan: LLP fixed (10, mid) pada base alone = 90 — TAPI itu seleksi pasca-hoc
(memilih konfigurasi terbaik setelah melihat LOSO); prosedur nested yang jujur
memilih (1, mid)/(0.1, mid) di p04/p08 dan jatuh ke 88. Angka 90 **bukan** kandidat
lulus gerbang; ia hanya menunjukkan penalti bag λ=10 kadang membantu p04/p08,
tidak cukup untuk diadopsi tanpa prosedur seleksi yang bisa menemukannya secara
jujur (inner-LOSO gagal menemukannya). **Jangan diteruskan sebagai kandidat.**

## (C) Ref (3) — CAS2VEC probe (NEGATIF)

Tokenisasi `daily_visits[14]`: token/hari = bucket level log-visits (8) × bucket
log-growth harian (8) = 64 token; embedding dim ∈ {8, 16} (init acak, seed tetap);
agregasi mean / max atas 14 token → linear head → skor. Logloss GD (cw=5,
lr 0.05, 700 iter). **4 konfigurasi** × 2 mode penilaian (standalone / blend
0.5·pct(cas2vec)+0.4·hz+0.1·v23). Seleksi inner-LOSO.

| Varian | Proksi | mean12 | bar | q/n/v/d | FIT train mean (in-sample) |
|---|---|---|---|---|---|
| CAS2VEC **nested standalone** | 34 | 0.4362 | (5,3,0) | 4/8/12/10 | 0.13–0.28 (semua cfg) |
| CAS2VEC fixed terbaik standalone (8, max) | 34 | 0.4155 | (5,1,1) | — | — |
| CAS2VEC **nested blend** | 72 | 0.6208 | (9,7,2) | 24/10/28/10 | 0.42–0.54 |
| CAS2VEC fixed terbaik blend (16, max) | 74 | 0.6427 | (8,7,3) | — | — |
| H85-alone (pembanding) | 88 | 0.7362 | (9,8,6) | 28/14/36/10 | — |

Per-case nested standalone: p01 0.3869, p02 0.0, p03 0.0, p04 0.4704, p05 0.1461,
p06 0.4172, p07 0.0948, p08 0.5063, p09 0.2122 — regresi vs v23 di p03, p05, p07, p08, p09.
**Vonis (C): NEGATIF, tanpa tuning lanjutan.** Bukan overfit klasik: FIT train
(0.13–0.28 standalone) ≈ LOSO — modelnya **underfit / tidak ada sinyal**: embedding
token time-slice tidak belajar apa pun yang mengalahkan fitur H85. Mode blend hanya
mengulang hz+v23 (72 < 88). **Tutup.**

## (D) Ref (8) — Deep Sets probe (NEGATIF)

Tiap game = 43 fitur + 2 fitur platform [log g3, g77]; MLP 1 layer hidden ∈ {8, 16}
(tanh) per game; konteks = mean atas game dalam snapshot; skor = linear head atas
[hidden_game, konteks]. Logloss GD (cw=5, 600 iter, lr ∈ {0.02, 0.05}).
**4 konfigurasi** × 2 mode (standalone / blend). Seleksi inner-LOSO.

| Varian | Proksi | mean12 | bar | q/n/v/d | FIT train mean |
|---|---|---|---|---|---|
| Deep Sets **nested standalone** | 74 | 0.6211 | (8,7,4) | 20/12/32/10 | 0.36–0.59 |
| Deep Sets fixed terbaik standalone (16, 0.05) | 72 | 0.6180 | (8,7,3) | — | — |
| Deep Sets **nested blend** | 88 | 0.7135 | (9,9,5) | 32/14/32/10 | 0.60–0.67 |
| Deep Sets fixed (8, 0.05) blend | 88 | 0.7135 | (9,9,5) | — | — |
| H85-alone (pembanding) | 88 | 0.7362 | (9,8,6) | 28/14/36/10 | — |

Per-case nested blend: p01 0.6131, p02 0.6131, p03 0.4693, p04 0.6164, p05 0.5531,
p06 0.5187, p07 0.7543, p08 0.8701, p09 0.5541 — nol regresi vs v23, tapi p03
0.7654→0.4693 dan mean12 0.7135 < 0.7362.
**Vonis (D): NEGATIF.** Standalone jauh di bawah H85 (74 < 88). Blend **seri proksi 88
tapi lebih lemah di mean12** (0.7135 vs 0.7362) dan merusak p03 — konteks snapshot
tidak menambah apa pun di luar hz/v23; FIT ≈ LOSO lagi-lagi menunjuk bukan overfit,
melainkan ketiadaan sinyal tambahan. Satu-satunya angka menarik, p05 standalone
0.6548 (> baseline 0.5531), dibayar p01 = 0.0. **Tutup.**

## Tabel kandidat terbaik (angka nested = headline jujur)

| # | Kandidat | Proksi (nested) | mean12 | vs base sendiri |
|---|---|---|---|---|
| 1 | LLP nested, base stable | 96 | 0.7469 | −2 vs stable-alone 98 |
| 2 | Conformal nested, base stable | 94 | 0.7211 | −4 vs stable-alone 98 |
| 3 | Conformal nested, base alone | 88 | 0.7343 | 0 vs H85-alone 88 |
| 3 | LLP nested, base alone | 88 | 0.7330 | 0 vs H85-alone 88 |
| 3 | Deep Sets blend nested | 88 | 0.7135 | 0 proksi, −0.023 mean12 vs H85-alone |
| 6 | CAS2VEC blend nested | 72 | 0.6208 | −16 vs H85-alone |
| 7 | Deep Sets standalone nested | 74 | 0.6211 | −14 vs H85-alone |
| 8 | CAS2VEC standalone nested | 34 | 0.4362 | −54 vs H85-alone |

Angka fixed-config (BUKAN nested, jangan dipakai sebagai klaim):
LLP-alone (10, mid) = 90; conformal-stable (0.3, global, blend) = 96;
CAS2VEC blend (16, max) = 74. Semuanya hasil pemilihan konfigurasi setelah
melihat LOSO, dan/atau di bawah base-nya sendiri.

## Jumlah varian dicoba

- (A) Conformal: **24** konfigurasi (12 × 2 base) + 2 referensi panjang-tetap.
- (B) LLP: **18** konfigurasi (9 × 2 base).
- (C) CAS2VEC: **8** (4 cfg × 2 mode).
- (D) Deep Sets: **8** (4 cfg × 2 mode).
- **Total: 58 konfigurasi dievaluasi + 8 angka nested headline.**
  Tidak ada satu pun kandidat nested yang mengalahkan base-nya sendiri.
  Trigger "nested >88" tidak terpicu oleh kandidat yang genuine: angka nested
  94/96 memang di atas 88, tapi keduanya **di bawah** base-nya sendiri
  (stable-alone 98) — bukan terobosan.

## Catatan pelaksanaan

- Run 1 crash di (C) karena bug urutan assignment nested di `run_neural`
  (assignment di dalam loop konfigurasi sebelum semua cfg dievaluasi);
  diperbaiki + checkpoint per-keluarga ditambahkan. Run 2 mereproduksi A/B
  run 1 **eksak** (deterministik, seed sama) — A/B di JSON final berasal dari run 2.
- Total waktu komputasi ≈ 14 mnt (A+B run 2) + 22,6 mnt (C+D).
- Selama run ini MEMORY diperbarui dari luar: search Radar ditutup 14:00 WIB,
  AUG3-stab 94–96 jujur, build lane dipesan, MIL/EVT lanjut. Hasil wave-2 ini
  konsisten dengan penutupan itu (tidak ada penemuan baru di atas 98/90).
- p05 naik ke 0.6367 di bawah conformal (kedua base) dan 0.6548 di Deep Sets
  standalone, tapi selalu dibayar di kasus lain (p06/p04/p01) — konsisten dengan
  temuan Hana bahwa p05 adalah blocker dan tidak ada keluarga yang
  memperbaikinya tanpa biaya.

## Rekomendasi (SATU)

**TIDAK layak re-validasi Yuko.** Tidak ada satu keluarga pun yang menghasilkan
kandidat nested yang mengalahkan base-nya sendiri: conformal dan LLP netral-sampai-
negatif di kedua base, dan kedua probe neural negatif dengan jujur (bukan overfit —
FIT ≈ LOSO, sinyalnya memang tidak ada). Satu-satunya angka di atas 88 yang
tampak (LLP-alone fixed 90, conformal-stable fixed 96) adalah artefak pemilihan
konfigurasi pasca-hoc dan tetap di bawah base stable 98. Jalur yang benar
menurut temuan ini: tetap pada tiket H85 / H85-stable yang sudah sealed, dan
arahkan sisa waktu ke MIL/EVT yang sudah diperintahkan — bukan ke validasi
ulang empat keluarga ini.
