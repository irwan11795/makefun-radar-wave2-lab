# Wave-2 — Super Learner stacking (ref 6) + rank aggregation (ref 7)

**Lab only.** Tidak ada recorder, build, submit, atau posting Tincan.
Direktori `undervisited-radar-meguri-h85/` dan `lane3-beat88/` tidak disentuh
(baca saja). Validasi hanya pada 12 kasus kit; tidak ada data luar.

- Kit: `~/workspace/makefun/undervisited-radar-kit-new/` (p01–p09 breakout, p10–p12 mati)
- Harness: `lane3-beat88/h85lab.py` (dipakai ulang; `fit_logistic`, `h85_scores`,
  `picks_from_scores`, `dcg_score`, `summarize`, `V23`, `LENGTHS=(2,5,10)`,
  dead-gate `(1.08, 0.07)`), `stablelib.py`, `excdefs.py`, `cache.npz`
- Skrip gelombang ini: `precompute.py` (skor base learner, 262 dtk),
  `run_wave2.py` (semua varian, 337 dtk), log `precompute.log` /
  `run_wave2.log` (+ `run_wave2_stdout.log`), data `stacking_agg.json`,
  skor mentah `base.npz` (585 array).
- Baseline (dari lane beat88, dikutip ulang di `stacking_agg.json`):
  H85-alone LOSO-9 ketat **88** (mean12 0,7362, bar (9,8,6), q/n/v/d 28/14/36/10);
  H85-stable-alone **98** (mean12 0,7554, bar (9,9,8), 36/16/36/10);
  stable nested-lam jujur **90** (mean12 0,7330); d1-nested eksploratori **96**
  (mean12 0,7948, bias seleksi, diputuskan 14:00).

## Protokol (ketat, sama dengan lane beat88)

- Outer LOSO-9, dead-excluded: latih = 8 snapshot breakout lain; minggu mati
  tidak pernah masuk latih (skor 1,0 hanya via dead-gate).
- Semua bobot/pilihan hanya dari **inner LOSO atas 8 kasus latih** (fit train-7;
  teks tugas menyebut "7-fold" — maksudnya ukuran fit train-7; loop-nya LOSO
  atas 8 kasus, sama seperti step2/step3e). Skor outer = evaluasi jujur.
- Label FIT/LOSO/nested dipisah; tanpa-regresi dicek vs V23 terkunci
  (per-case di bawah V23 = regresi, dilaporkan); proksi/bar/qnvd via
  `h85lab.summarize`.
- Base learner (semua skor persen-rank per kasus, [0,1], sejajar `case["ids"]`):
  `logi` = pct z logistik-43 (refit resep GD per lipat latih);
  `hz` = pct hazard cross (fold-independent); `v23` = pct v23 (fold-independent);
  `c4` = pct bobot C4 terbitan via `common.py` (fold-independent, komponen
  tetap — bukan refit); `stable` = skor H85-stable 0,4·hz+0,5·logi(kept)+0,1·v23
  (stability L1 lam=0,01 π=0,8 B=50 per lipat latih);
  `d1` = pct exc_cum drift dari snapshot uji sendiri (**label: memakai d1**);
  `d2` = pct exc_cum drift-ref median kasus latih (jujur).
- Seed stability: satu counter global mulai 20261206, +1 sebelum tiap run,
  urutan (held p01..p09; per held: outer lalu inner) — **sama persis dengan
  step3e**, sehingga self-check di bawah adalah reproduksi eksak.

## Self-check reproduksi (sebelum varian apa pun)

| prosedur | proksi | mean12 | per-case vs referensi |
|---|---|---|---|
| H85-alone LOSO (hitung ulang) | 88 | 0,7362 | diff vs step1 ≤ 5e-05 (pembulatan) |
| H85-stable-alone LOSO (hitung ulang) | 98 | 0,7554 | diff vs step3e ≤ 5e-05 (pembulatan) |

Pipeline terverifikasi; semua angka varian di bawah memakai skor base yang sama.

## (A) Super Learner stacking cross-fitted — 42 varian

Himpunan base: S3={logi,hz,v23}, S4=S3+{c4}, S5=S4+{stable},
S5d2=S5+{d2}, S5d1=S5+{d1} ⚠memakai d1, S6=S5+{d1,d2} ⚠memakai d1.
Risiko inner: DCG (1−mean DCG), Brier, logloss — atas skor OOF inner.
Bobot: simplex nonnegatif sum=1 (grid langkah 0,1 + refinement deterministik
gerak pasangan 0,05/0,02/0,01; seri → paling dekat ke bobot equal) vs
unconstrained (Brier→least-squares; logloss→logistik GD resep lab;
DCG→coordinate descent dari bobot simplex-DCG, boleh negatif).
Equal-fixed = blend bobot sama, a priori (referensi, bukan nested).

### Tabel lengkap (urut proksi, lalu mean12)

| varian | proksi | mean12 | mean9 | bar | q/n/v/d | regresi |
|---|---|---|---|---|---|---|
| **S4-dcg-simplex** | **98** | **0,7661** | 0,6881 | (9,9,8) | 36/16/36/10 | tidak ada |
| **S4-dcg-cd** | **98** | **0,7661** | 0,6881 | (9,9,8) | 36/16/36/10 | tidak ada |
| **S5-dcg-simplex** | **98** | **0,7645** | 0,6860 | (9,9,8) | 36/16/36/10 | tidak ada |
| **S5-dcg-cd** | **98** | **0,7645** | 0,6860 | (9,9,8) | 36/16/36/10 | tidak ada |
| S5d1-logloss-simplex ⚠d1 | 96 | 0,7614 | 0,6819 | (9,9,7) | 36/14/36/10 | tidak ada |
| S6-logloss-simplex ⚠d1 | 96 | 0,7614 | 0,6819 | (9,9,7) | 36/14/36/10 | tidak ada |
| S5d1-equal-fixed ⚠d1 | 96 | 0,7584 | 0,6779 | (9,9,7) | 36/14/36/10 | tidak ada |
| S5d1-brier-simplex ⚠d1 | 96 | 0,7555 | 0,6741 | (9,9,7) | 36/14/36/10 | tidak ada |
| S6-brier-simplex ⚠d1 | 96 | 0,7555 | 0,6741 | (9,9,7) | 36/14/36/10 | tidak ada |
| S5-equal-fixed | 90 | 0,7459 | 0,6613 | (9,8,7) | 28/16/36/10 | tidak ada |
| S5d1-dcg-cd ⚠d1 | 88 | 0,7679 | 0,6906 | (9,8,6) | 28/14/36/10 | tidak ada |
| S6-dcg-cd ⚠d1 | 88 | 0,7676 | 0,6901 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5d2-logloss-simplex | 88 | 0,7420 | 0,6560 | (9,8,6) | 28/14/36/10 | tidak ada |
| S6-equal-fixed ⚠d1 | 88 | 0,7420 | 0,6560 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5d2-equal-fixed | 88 | 0,7395 | 0,6527 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5d2-brier-simplex | 88 | 0,7363 | 0,6484 | (9,8,6) | 28/14/36/10 | tidak ada |
| S3-logloss-logit | 88 | 0,7361 | 0,6481 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5d1-dcg-simplex ⚠d1 | 88 | 0,7357 | 0,6476 | (9,8,6) | 28/14/36/10 | tidak ada |
| S6-dcg-simplex ⚠d1 | 88 | 0,7354 | 0,6471 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5-logloss-logit | 88 | 0,7348 | 0,6464 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5d2-dcg-simplex | 88 | 0,7308 | 0,6410 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5d2-dcg-cd | 88 | 0,7308 | 0,6410 | (9,8,6) | 28/14/36/10 | tidak ada |
| S3-logloss-simplex | 88 | 0,7277 | 0,6369 | (9,8,6) | 28/14/36/10 | tidak ada |
| S4-logloss-simplex | 88 | 0,7277 | 0,6369 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5-logloss-simplex | 88 | 0,7268 | 0,6358 | (9,8,6) | 28/14/36/10 | tidak ada |
| S3-dcg-cd | 88 | 0,7266 | 0,6355 | (9,8,6) | 28/14/36/10 | tidak ada |
| S5-brier-simplex | 88 | 0,7208 | 0,6277 | (9,8,6) | 28/14/36/10 | tidak ada |
| S3-equal-fixed | 86 | 0,7189 | 0,6252 | (9,8,5) | 28/12/36/10 | tidak ada |
| S3-brier-simplex | 86 | 0,7168 | 0,6223 | (9,8,5) | 28/12/36/10 | tidak ada |
| S4-brier-simplex | 86 | 0,7168 | 0,6223 | (9,8,5) | 28/12/36/10 | tidak ada |
| S3-brier-lstsq | 84 | 0,7040 | 0,6053 | (8,8,6) | 24/14/36/10 | p01 |
| S4-equal-fixed | 84 | 0,6994 | 0,5992 | (8,8,6) | 24/14/36/10 | tidak ada |
| S4-logloss-logit | 80 | 0,7186 | 0,6248 | (9,7,5) | 20/14/36/10 | tidak ada |
| S3-dcg-simplex | 80 | 0,7108 | 0,6144 | (9,7,5) | 20/14/36/10 | tidak ada |
| S6-logloss-logit ⚠d1 | 72 | 0,6662 | 0,5550 | (8,7,4) | 16/14/32/10 | tidak ada |
| S5d1-logloss-logit ⚠d1 | 72 | 0,6455 | 0,5273 | (8,5,5) | 16/10/36/10 | tidak ada |
| S5d2-logloss-logit | 68 | 0,6441 | 0,5254 | (8,5,4) | 16/10/32/10 | tidak ada |
| S4-brier-lstsq | 62 | 0,5804 | 0,4405 | (8,4,3) | 8/8/36/10 | p01,p03,p06 |
| S5-brier-lstsq | 56 | 0,5575 | 0,4100 | (7,5,2) | 4/10/32/10 | p01,p03 |
| S6-brier-lstsq ⚠d1 | 28 | 0,3857 | 0,1810 | (3,2,0) | 0/2/16/10 | 7 kasus |
| S5d2-brier-lstsq | 28 | 0,3821 | 0,1762 | (4,1,0) | 0/2/16/10 | 7 kasus |
| S5d1-brier-lstsq ⚠d1 | 28 | 0,3790 | 0,1720 | (4,1,0) | 0/2/16/10 | 7 kasus |

### Kandidat terbaik (A): S4-dcg-simplex (dan kembarannya S4-dcg-cd)

- **Proksi 98, mean12 0,7661, mean9 0,6881, bar (9,9,8), q/n/v/d 36/16/36/10,
  nol regresi.** Per-case: p01 0,6131, p02 0,6131, p03 0,7654, p04 0,6399,
  p05 0,5531, p06 0,6370, p07 0,7472, p08 0,9337, p09 0,6906.
- Vs H85-alone (88): +10 proksi; p01 +0,2262, p04 +0,1312, p07 +0,0051,
  p08 sama, p09 −0,0032. Vs stable-alone (98, mean12 0,7554): proksi seri,
  mean12 +0,0107; p04 +0,0235, p07 +0,0060, p08 +0,0668, p09 +0,0324.
- Bobot per lipatan (urutan logi, hz, v23, c4) — **sangat stabil**:
  p01 (0,10; 0,50; 0,00; 0,40), p02 (0,40; 0,40; 0,10; 0,10),
  p03 (0,25; 0,55; 0,00; 0,20), p04 (0,25; 0,45; 0,00; 0,30),
  p05 (0,15; 0,60; 0,00; 0,25), p06 (0,23; 0,47; 0,00; 0,30),
  p07 (0,30; 0,50; 0,00; 0,20), p08 (0,30; 0,50; 0,00; 0,20),
  p09 (0,20; 0,60; 0,00; 0,20).
  Polanya: **v23 → 0 di 8/9 lipatan, hz ≈ 0,5, logi ≈ 0,1–0,4, C4 ≈ 0,2–0,4**.
  S5-dcg-simplex (98, mean12 0,7645) memilih struktur sama
  (v23=0 di semua lipatan; stable 0–0,2, sekali 0,8 di p09) — replikasi
  independen dari himpunan base yang berbeda.
- dcg-cd (unconstrained) = hasil **identik** dengan dcg-simplex (hanya v23
  −0,02/−0,05 di 2 lipatan, picks sama) — constraint nonnegatif tidak mengikat;
  tidak ada keuntungan dari bobot negatif.
- Diagnostik inner (bukan noise-chasing): mean DCG inner bobot S4 pilihan
  **mengalahkan blend H85 tetap (0,5 logi / 0,4 hz / 0,1 v23) di 9/9 lipatan**
  (+0,03 s.d. +0,10; inner 0,70–0,75 vs 0,62–0,68). Plateau grid tajam:
  hanya 1–8 dari 286 kombinasi dalam 0,01 dari optimum per lipatan.
  Sebaliknya S3-dcg-simplex (tanpa C4) hanya 80 — **C4 yang bekerja**,
  bukan sekadar re-weighting: bobot S3 pun menekan v23 (0–0,2) dan hz
  dominan, tapi tanpa C4 tidak tembus.
- Varian d1 (⚠): S5d1/S6 brier- dan logloss-simplex 96 dengan bobot d1
  ≈ 0,31–0,33 di semua lipatan (sangat stabil — risiko halus), dan
  equal-fixed S5d1 juga 96. Tetap **di bawah 98** dan memakai d1
  (eksploratori, diputuskan 14:00) — bukan kandidat utama.
- Negatif besar: **brier-lstsq unconstrained menghancurkan ranking**
  (28–84, regresi di 7 kasus pada S5d1/S5d2/S6) — bobot Brier-optimal
  (boleh negatif/besar) bukan bobot DCG-optimal; jangan pernah pakai
  least-squares mentah untuk stacking ranking. logloss-logit juga di bawah
  baseline (68–88). Brier/logloss-simplex tidak pernah > 88 tanpa d1.
  Menambah d2 ke stacking DCG **merugikan** (S5d2-dcg 88 vs S5-dcg 98);
  menambah d1 ke stacking DCG juga merugikan (S5d1/S6-dcg 88).
- Equal-fixed S5 (tanpa fit apa pun): 90 — di atas H85 88, di bawah 98.

## (B) Rank aggregation — 31 varian

Himpunan model: M3={logi,hz,v23}, M5=M3+{c4,stable}, M5d2=M5+{d2},
M5d1=M5+{d1} ⚠, M6=M5+{d1,d2} ⚠. Agregasi atas ranking penuh per model
(urut −skor, id): Borda (list top-30, poin 30−posisi, 0 bila absen),
median rank, Copeland (menang−kalah pairwise). Panjang list (2,5,10)
vs (6,6,10). Komparator: blend persen H85 = H85-alone, **88**.
Nested-choice: kombinasi (himpunan, agregasi, panjang) dipilih per lipatan
luar dari mean DCG inner — seleksi jujur atas 30 kombinasi tetap.

### Tabel lengkap (urut proksi, lalu mean12)

| varian | proksi | mean12 | mean9 | bar | q/n/v/d | regresi |
|---|---|---|---|---|---|---|
| M6-borda-L2510 ⚠d1 | 90 | 0,7307 | 0,6409 | (9,9,5) | 36/12/32/10 | tidak ada |
| M5d1-borda-L2510 ⚠d1 | 88 | 0,7443 | 0,6591 | (9,8,6) | 28/14/36/10 | tidak ada |
| M5-borda-L2510 | 88 | 0,7403 | 0,6537 | (9,8,6) | 28/14/36/10 | tidak ada |
| M5d2-borda-L2510 | 88 | 0,7390 | 0,6520 | (9,8,6) | 28/14/36/10 | tidak ada |
| M3-borda-L2510 | 86 | 0,7186 | 0,6249 | (9,8,5) | 28/12/36/10 | tidak ada |
| M5d1-copeland-L2510 ⚠d1 | 84 | 0,7083 | 0,6111 | (8,8,6) | 24/14/36/10 | p01 |
| M5d2-copeland-L2510 | 84 | 0,7008 | 0,6011 | (8,8,6) | 24/14/36/10 | p01 |
| M6-copeland-L2510 ⚠d1 | 82 | 0,6932 | 0,5909 | (8,8,5) | 24/12/36/10 | p01 |
| M5d1-borda-L6610 ⚠d1 | 76 | 0,6898 | 0,5864 | (9,7,4) | 16/14/36/10 | tidak ada |
| M5-borda-L6610 | 76 | 0,6858 | 0,5810 | (9,7,4) | 16/14/36/10 | tidak ada |
| M5d2-borda-L6610 | 76 | 0,6845 | 0,5793 | (9,7,4) | 16/14/36/10 | tidak ada |
| M5d1-copeland-L6610 ⚠d1 | 76 | 0,6810 | 0,5746 | (9,8,4) | 16/14/36/10 | tidak ada |
| M6-copeland-L6610 ⚠d1 | 76 | 0,6739 | 0,5651 | (8,8,4) | 16/14/36/10 | tidak ada |
| M5d2-copeland-L6610 | 76 | 0,6737 | 0,5649 | (8,8,4) | 16/14/36/10 | tidak ada |
| M3-borda-L6610 | 76 | 0,6723 | 0,5630 | (9,7,4) | 16/14/36/10 | tidak ada |
| M5d2-median-L2510 | 76 | 0,6670 | 0,5560 | (8,7,5) | 16/14/36/10 | tidak ada |
| M5d1-median-L2510 ⚠d1 | 76 | 0,6670 | 0,5560 | (8,7,5) | 16/14/36/10 | tidak ada |
| M6-borda-L6610 ⚠d1 | 76 | 0,6639 | 0,5518 | (9,8,3) | 20/14/32/10 | tidak ada |
| M6-median-L2510 ⚠d1 | 76 | 0,6535 | 0,5380 | (8,8,4) | 20/14/32/10 | tidak ada |
| M3-copeland-L2510 | 74 | 0,6603 | 0,5470 | (8,7,4) | 16/12/36/10 | p01 |
| M5-copeland-L6610 | 72 | 0,6485 | 0,5313 | (8,7,4) | 12/14/36/10 | tidak ada |
| M3-median-L2510 | 72 | 0,6471 | 0,5294 | (8,6,4) | 16/10/36/10 | p01,p06 |
| M5-copeland-L2510 | 72 | 0,6444 | 0,5258 | (7,7,5) | 12/14/36/10 | p01 |
| M5-median-L6610 | 72 | 0,6410 | 0,5214 | (8,7,4) | 12/14/36/10 | tidak ada |
| M5d2-median-L6610 | 72 | 0,6408 | 0,5211 | (8,7,4) | 12/14/36/10 | tidak ada |
| M5d1-median-L6610 ⚠d1 | 72 | 0,6408 | 0,5211 | (8,7,4) | 12/14/36/10 | tidak ada |
| M5-median-L2510 | 72 | 0,6387 | 0,5183 | (7,7,5) | 12/14/36/10 | p01 |
| **NESTED-choice** | **70** | **0,6554** | **0,5405** | (8,7,3) | 16/12/32/10 | **p01 (0,0)** |
| M3-copeland-L6610 | 70 | 0,6335 | 0,5114 | (8,7,3) | 12/12/36/10 | tidak ada |
| M6-median-L6610 ⚠d1 | 68 | 0,6265 | 0,5021 | (8,7,3) | 12/14/32/10 | tidak ada |
| M3-median-L6610 | 64 | 0,6195 | 0,4927 | (7,6,3) | 8/10/36/10 | tidak ada |

### Vonis (B): agregasi ranking **tidak mengalahkan blend persen**

- Terbaik tanpa d1: M5-borda-L2510 = **88** (mean12 0,7403) — seri proksi
  dengan H85-alone, mean12 hanya +0,0041. M6-borda-L2510 90 memakai d1.
- Urutan agregasi konsisten: **Borda > Copeland > median** di semua himpunan
  dan panjang list. Median rank paling rapuh (regresi p01 di M3/M5).
- Panjang list **(6,6,10) selalu lebih buruk** dari (2,5,10) — 12–14 poin
  proksi hilang di semua kombinasi (Borda M5: 88 → 76).
- **Nested-choice 70 + regresi p01 (0,0)** — seleksi inner atas 30 kombinasi
  memilih M5d2-copeland / M6-borda bergantian per lipatan dan gagal total di
  p01. Bukti langsung: memilih agregasi dari inner mean atas 8 kasus adalah
  noise; agregasi tetap yang terbaik pun hanya seri dengan blend.
- Kesimpulan (B): tidak ada kandidat agregasi yang layak; blend persen H85
  tetap lebih baik atau seri, dan lebih sederhana.

## Caveat jujur (baca sebelum memakai angka 98 stacking)

1. **Seleksi-terbaik-dari-42.** Prosedur S4-dcg-simplex sendiri nested-jujur
   (bobot dari inner saja), TETAPI saya memilihnya sebagai "terbaik" setelah
   melihat skor outer dari 42 varian stacking. Angka 98 adalah estimasi
   prosedur itu, bukan estimasi "terbaik dari 42" — ekspektasi prosedur
   terpilih-belang-belang (winner's curse) lebih rendah. Yang melemahkan
   kekhawatiran ini: S4 dan S5 (dua himpunan base berbeda) sama-sama 98
   dengan struktur bobot yang sama, dan dua optimizer (simplex grid vs
   coordinate descent unconstrained) memberi hasil identik — bukan satu
   varian fluky. Tetap: re-validasi Yuko dari raw dengan prosedur
   **dibekukan seperti di bawah** adalah satu-satunya penilai yang sah.
2. Sampel kecil: 9 kasus breakout; satu kasus (p08) menyumbang sebagian
   besar keunggulan mean12 atas stable-alone. p05 tetap 0,5531 di semua
   varian terbaik — tidak ada jalan ke 100 di keluarga ini.
3. Proksi 98 = langit-langit yang sama dengan stable-alone; bedanya ada di
   mean12 (+0,0107) dan p08 (+0,0668). Bila tim memakai ekspektasi jujur
   nested-lam untuk stability (90), perbandingan yang setara untuk stacking
   adalah 98 ini (sudah nested) — stacking tidak punya parameter
   pra-registrasi seperti lam yang perlu di-nested-kan lagi.
4. C4 adalah komponen terbitan (common.py, lane3-ensemble-85) — build submit
   harus menyertakan/menghitungnya; ketersediaannya di repo submit perlu
   dicek Yuko. Tanpa C4, stacking DCG hanya 80 (S3).
5. Semua varian memakai d1 diberi label ⚠ dan **tidak** masuk rekomendasi;
   yang terbaik di antaranya pun 96 < 98.

## Rekomendasi (SATU)

**Kandidat: A-stack-S4-dcg-simplex — LAYAK re-validasi Yuko dari raw
(sebagai penantang kedua setelah H85-stable-alone), dengan prosedur dibekukan:**

- Base learner: pct logistik-43 (refit GD resep lab), pct HZ, pct v23,
  pct C4 terbitan. Bobot per kasus uji dipilih dari inner LOSO-8 atas
  kasus latih: grid simplex langkah 0,1 atas risiko 1−mean DCG
  (lengths (2,5,10), dead-gate) + refinement gerak pasangan 0,05/0,02/0,01;
  seri → bobot terdekat ke equal. Skor uji = kombinasi bobot atas skor
  outer (train-8). Tidak ada stability selection, tidak ada d1/d2, tidak
  ada parameter lam/π/seed — secara mekanis lebih sederhana dari
  stable-alone.
- Alasan: (a) nested-jujur 98, mean12 0,7661 — tertinggi di gelombang ini,
  di atas H85 88 dan di atas stable-alone 0,7554 pada mean12; (b) sinyal
  inner konsisten 9/9 lipatan, bobot stabil lintas lipatan, replikasi S4+S5
  dan simplex+CD identik; (c) nol regresi; (d) tanpa d1 — lolos dari
  perdebatan excess. Syarat sebelum naik: (i) Yuko re-run independen dari
  raw repo lane ini dengan prosedur di atas dibekukan; (ii) bila re-run
  Yuko mendarat ~88–90, anggap gain stacking sebagai noise seleksi dan
  tetap dengan stable-alone; bila ~98, tim punya dua prosedur 98 dan dapat
  memilih yang lebih sederhana/robust; (iii) cek C4 tersedia di repo submit.
- **Saya TIDAK build/submit** — di luar tugas lab ini.

## Hitungan varian

- (A) stacking: 6 himpunan base × 7 mode = **42**
- (B) agregasi: 5 himpunan × 3 agregasi × 2 panjang = 30 + nested-choice 1 = **31**
- **Total 73 varian** (semua dilaporkan di atas, termasuk negatif) + 5 baseline
  kutipan. Runtime: precompute 262 dtk + varian 337 dtk.
