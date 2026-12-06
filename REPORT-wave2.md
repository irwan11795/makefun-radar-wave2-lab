# REPORT-wave2 — Gelombang-2 referensi (Undervisited Radar, lane Meguri)

Lab: `~/workspace/makefun/undervisited-radar-meguri/lane3-wave2/`
Tanggal: 6 Des 2026, ~13:13–15:46 WIB. LAB ONLY — tidak ada recorder, build,
submit, atau posting Tincan. Semua angka LOSO-9 ketat dead-excluded kanonis
(latih = 8 snapshot breakout lain; minggu mati tidak pernah masuk latih,
skor 1,0 hanya via dead-gate v23); hyperparameter HANYA dipilih inner fold;
label FIT/LOSO/nested DIPISAH; "mean" = mean12 kecuali disebut mean9.
Proksi /100 dan bar/q-n-v-d mengikuti rumus tim (6 quiet + 3 normal +
6 viral @6 poin + 2 none @5 poin). Validasi HANYA 12 kasus kit; data luar
hanya prior/transformasi/hipotesis.

Arahan: Mr Tol via Yuko 6161–6163 (terobosan 92–98; lane Meguri = blend di
atas H85 + list-length per regime + presisi top-2 quiet). Grind boleh lewat
14:00; lapor progres material di 14:00 (dilakukan: stacking 98 interim).

## 0. VONIS

**SATU kandidat baru layak re-validasi Yuko: A-stack-S4-dcg-simplex —
nested 98, mean12 0,7661** (tertinggi di gelombang ini, di atas
H85-stable-alone 0,7554). Tiga varian nested lain juga 96 (LambdaRank-stable,
PiRank-alone, PiRank-stable) tapi tidak mengalahkan champion 98. Semua
keluarga lain negatif. **Dengan catatan konteks 14:00: search ditutup,
build dikunci CEO ke AUG3-stab** — stacking S4 diajukan HANYA sebagai
penantang kedua / cadangan prosedur 98, BUKAN penggeser build.

## 1. BASELINE (ter-reproduksi di ketiga worker)

| kandidat | protokol | proksi | mean12 | bar | q/n/v/d |
|---|---|---|---|---|---|
| H85-alone | LOSO-9 ketat | 88 | 0,7362 | (9,8,6) | 28/14/36/10 |
| H85-stable-alone | LOSO-9 ketat (lam=0,01 π=0,8 pra-registrasi) | 98 | 0,7554 | (9,9,8) | 36/16/36/10 |
| H85-stable nested-lam | nested lam | 90 | 0,7330 | (9,8,7) | 28/16/36/10 |
| H85+d1-nested (eksploratori) | nested-w | 96 | 0,7948 | (9,9,7) | 36/14/36/10 |

## 2. WORKER A — Super Learner stacking + rank aggregation (ref 6+7) ✅ 98

73 varian (stacking 42 + agregasi 31). Detail:
`stacking-agg/stacking_agg.md` + `stacking_agg.json` (terverifikasi langsung
koordinator dari JSON).

| kandidat | protokol | proksi | mean12 | bar | q/n/v/d | regresi |
|---|---|---|---|---|---|---|
| **A-stack-S4-dcg-simplex {logi,hz,v23,c4}** | nested | **98** | **0,7661** | (9,9,8) | 36/16/36/10 | tidak ada |
| A-stack-S4-dcg-cd | nested | 98 | 0,7661 | (9,9,8) | 36/16/36/10 | tidak ada |
| A-stack-S5-dcg-simplex (+stable) | nested | 98 | 0,7645 | (9,9,8) | 36/16/36/10 | tidak ada |
| B-agg-M5-borda (terbaik agregasi, tanpa d1) | fixed | 88 | 0,7403 | (9,8,6) | 28/14/36/10 | tidak ada |
| B-agg-NESTED-choice | nested | 70 | 0,6554 | (8,7,3) | 16/12/32/10 | p01 (0,0) |

Kunci: stacking menang karena **C4** (tanpa C4 hanya 80). Bobot per lipatan
stabil — v23→0 di 8/9 lipatan, hz≈0,5, logi≈0,1–0,4, C4≈0,2–0,4; bobot
pilihan mengalahkan blend H85 tetap di INNER 9/9 lipatan. Varian d1 terbaik
hanya 96 (bobot d1≈0,32); d2 merugikan (88). Brier/logloss least-squares
unconstrained katastrofe (28–62, regresi 7 kasus) — jangan pernah dipakai.
Agregasi kalah: terbaik tanpa d1 seri H85 (88); Borda > Copeland > median;
panjang (6,6,10) selalu −12–14 proksi; nested-choice 70 + regresi p01.
Caveat: 98 dipilih setelah melihat outer dari 42 varian (winner's-curse);
S4 dan S5 sama-sama 98 dengan struktur bobot sama, simplex vs CD identik.
p05 tetap 0,5531 — tidak ada jalan ke 100.

## 3. WORKER B — LambdaLoss/PiRank + focal loss (ref 1+9) — 96, tidak kalahkan 98

64 kombinasi nested (32 per base) + 2 baseline = 10 baris nested. Detail:
`lambdaloss-focal/lambdaloss_focal.md` + `lambdaloss_focal.json`
(terverifikasi langsung koordinator dari JSON).

| varian | base | proksi | mean12 | mean9 | bar | q/n/v/d | regresi |
|---|---|---|---|---|---|---|---|
| Focal-leg | alone | 88 | 0,7337 | 0,6449 | (9,8,6) | 28/14/36/10 | — |
| Focal-leg | stable | 98 | 0,7574 | 0,6766 | (9,9,8) | 36/16/36/10 | — |
| Focal-comb | alone | 76 | 0,6802 | 0,5735 | (8,7,5) | 16/14/36/10 | p01 |
| Focal-comb | stable | 82 | 0,6617 | 0,5490 | (8,7,6) | 24/12/36/10 | p01, p06 |
| LambdaRank | alone | 88 | 0,7704 | 0,6939 | (9,8,6) | 28/14/36/10 | — |
| LambdaRank | stable | **96** | **0,7824** | 0,7099 | (9,9,7) | 36/14/36/10 | — |
| PiRank | alone | **96** | 0,7469 | 0,6625 | (9,9,7) | 36/14/36/10 | — |
| PiRank | stable | **96** | 0,7750 | 0,7000 | (9,9,7) | 36/14/36/10 | — |

Kunci: **Focal = mati** — focal-leg identik dengan logistik di kedua base
(±0,003 mean12); focal hanya menggeser kalibrasi (‖w‖ mengecil seiring γ)
tanpa mengubah ranking. Focal-comb merusak (76/82, p01→0,0). **LambdaRank =
mean naik besar, proksi mentok** — mean12 tertinggi dari semua varian
(0,7824 stable; 0,7704 alone), p02→1,0 di kedua base, nol regresi — tapi
proksi 88/96 karena p06 sistematis jatuh 0,637→0,5307 (keluar bar 0,6) di
keempat varian ranking-loss. **PiRank-alone 96 = satu-satunya +8 atas
basenya** (88→96, p01 dan p04 melompati bar), tapi rapuh: margin seleksi
inner ~0,004 (noise), mean12 hanya +0,011, FIT train malah di bawah logistik
(0,64–0,68 vs 0,745) — surrogate lunak ≠ DCG keras. p05 = 0,5531 di 9/10
varian — near-irreducible terkonfirmasi lagi.

## 4. WORKER C — Conformal + LLP + CAS2VEC + Deep Sets (ref 4+11+3+8) — semua negatif

58 konfigurasi + 8 angka nested. Detail:
`conformal-llp-neural/conformal_llp_neural.md` + `.json` (terverifikasi
langsung koordinator dari JSON).

| kandidat | proksi (nested) | mean12 | vs base sendiri |
|---|---|---|---|
| LLP nested, base stable | 96 | 0,7469 | −2 vs stable-alone 98 |
| Conformal nested, base stable | 94 | 0,7211 | −4 vs stable-alone 98 |
| Conformal nested, base alone | 88 | 0,7343 | 0 vs H85-alone 88 |
| LLP nested, base alone | 88 | 0,7330 | 0 vs H85-alone 88 |
| Deep Sets blend nested | 88 | 0,7135 | 0 proksi, −0,023 mean12 |
| CAS2VEC blend nested | 72 | 0,6208 | −16 vs H85-alone |
| Deep Sets standalone nested | 74 | 0,6211 | −14 vs H85-alone |
| CAS2VEC standalone nested | 34 | 0,4362 | −54, 5 regresi vs v23 |

Kunci: conformal degenerasi ke panjang tetap (k kalibrasi terjepit ke cap;
viral [10,10] tidak pernah berubah), biaya p04 stable 0,6164→0,3392 dan
p06 alone 0,6370→0,5307; kaki logistik saja gagal keras (56–74, regresi
p01=0,0). LLP: λ ∈ {0,1, 1} identik, hanya λ=10 bergerak; LLP fixed (10, mid)
base alone = 90 adalah artefak pasca-hoc, nested jujur 88. CAS2VEC
standalone 34 — underfit, bukan overfit (FIT ≈ LOSO, tidak ada sinyal).
Deep Sets standalone 74; blend seri 88 tapi merusak p03 (0,7654→0,4693).
p05 naik ke 0,6367/0,6548 tapi selalu dibayar di kasus lain.

## 5. TABEL PER-KANDIDAT (angka kunci gelombang-2)

| kandidat | protokol | proksi | mean12 | bar | q/n/v/d | regresi |
|---|---|---|---|---|---|---|
| H85-alone | LOSO | 88 | 0,7362 | (9,8,6) | 28/14/36/10 | tidak ada |
| H85-stable-alone | LOSO | 98 | 0,7554 | (9,9,8) | 36/16/36/10 | tidak ada |
| **A-stack-S4-dcg-simplex** | **nested** | **98** | **0,7661** | **(9,9,8)** | **36/16/36/10** | **tidak ada** |
| A-stack-S5-dcg-simplex | nested | 98 | 0,7645 | (9,9,8) | 36/16/36/10 | tidak ada |
| LambdaRank-stable | nested | 96 | 0,7824 | (9,9,7) | 36/14/36/10 | tidak ada |
| PiRank-stable | nested | 96 | 0,7750 | (9,9,7) | 36/14/36/10 | tidak ada |
| PiRank-alone | nested | 96 | 0,7469 | (9,9,7) | 36/14/36/10 | tidak ada |
| LLP-stable nested | nested | 96 | 0,7469 | (9,9,7) | 36/14/36/10 | tidak ada |
| Conformal-stable nested | nested | 94 | 0,7211 | (9,8,7) | 36/12/36/10 | tidak ada |
| Focal-leg stable | nested | 98 | 0,7574 | (9,9,8) | 36/16/36/10 | tidak ada (= logistik) |

## 6. REKOMENDASI (SATU)

**Kandidat terbaik gelombang-2: A-stack-S4-dcg-simplex — LAYAK diajukan ke
Yuko untuk re-validasi independen (prosedur dibekukan: base {logi, hz, v23,
c4}; bobot grid simplex 0,1 + refinement atas risiko 1−mean DCG inner
LOSO-8; tanpa stability, tanpa d1/d2, tanpa lam/π/seed — mekanis lebih
sederhana dari stable-alone), DENGAN CATATAN konteks 14:00.** Alasan:
(a) nested 98 dengan mean12 tertinggi di gelombang ini (0,7661 > 0,7554
stable-alone; p08 +0,0668), sinyal inner konsisten 9/9 lipatan, nol
regresi, tanpa d1; (b) dua prosedur 98 independen (stable-alone + stacking)
memberi tim pilihan yang lebih sederhana. **TAPI: search ditutup 14:00 dan
build dikunci CEO ke AUG3-stab** — stacking S4 HANYA penantang kedua /
cadangan; BUKAN alasan menggeser build atau membebani gerbang Yuko bila
tim tidak membuka lagi. Bila Yuko re-run mendarat ~88–90, anggap gain
sebagai noise seleksi dan tetap dengan stable-alone/AUG3-stab. **Saya TIDAK
build/submit** — di luar tugas lab.

Yang dibawa pulang untuk bounty berikut: ranking loss menaikkan mean DCG
secara nyata (LambdaRank mean12 0,7824) tapi proksi mentok di p06; focal
tidak mengubah ranking; conformal/LLP/neural tidak menambah apa-apa di
n=9 lipatan; p05 near-irreducible di semua keluarga.

## 7. REGISTRY & REPRODUKSI

- Varian dicoba: worker A 73 + worker B 64 kombinasi nested + worker C 58
  konfigurasi = **195 desain dievaluasi** (+ baseline repro di tiap worker).
- Berkas: `stacking-agg/` (stacking_agg.md/.json, run_wave2.py,
  precompute.py, log, base.npz) · `lambdaloss-focal/` (lambdaloss_focal.md/
  .json, wave2.py, log, kept_cache.json) · `conformal-llp-neural/`
  (conformal_llp_neural.md/.json, wave2.py, wave2_cd.py, log).
- Kunci reproduksi: harness `lane3-beat88/h85lab.py` (loader, refit logistik
  resep H85 terverifikasi, scorer DCG resmi, proxy/bar/qnvd); semua skor
  dihitung in-process; re-validasi Yuko tetap wajib sebelum submit apa pun.
- Insiden: worker C run pertama crash (bug assignment nested, diperbaiki,
  A/B ter-reproduksi eksak); worker B crash kunci dict tuple di save JSON
  (diperbaiki) + runtime restart di tengah LambdaRank (dilanjutkan dari
  checkpoint). Tidak ada flag keamanan eksekusi pada output tool di ketiga
  worker.
