# ============================================================
# 34. Ekspor model untuk dashboard Streamlit (tempel sebagai SEL TERAKHIR notebook)
# ------------------------------------------------------------
# Jalankan di sesi Kaggle yang SAMA setelah bagian 1–28 selesai
# (M4 hanya ada di memori sebagai `pl_models`, dibuat bagian 27).
# Hasil: /kaggle/working/model_dashboard.zip  -> unduh dari tab Output,
# lalu ekstrak isinya ke folder  models/  di samping app.py.
# ============================================================
import json, shutil, sklearn

EXPORT_SEED = 42                                   # seed model yang dibawa ke dashboard
EXPORT_SCEN_CNN = ["100%"]                         # M1 (.pt ~45 MB/berkas) dan M3 dari bagian 15–16
EXPORT_SCEN_LR = ["10%", "25%", "50%", "100%"]     # M2 dan M3 bagian 16 (berkas kecil)
EXPORT_SCEN_PL = ["2/kelas", "5/kelas", "10%", "25%", "50%", "100%"]  # M4 (+ M2 pembandingnya) dari bagian 27

OUT_DASH = Path("/kaggle/working/model_dashboard")
if OUT_DASH.exists():
    shutil.rmtree(OUT_DASH)
OUT_DASH.mkdir(parents=True)

def _tag(s):
    return s.replace("%", "pct").replace("/", "_")

disalin, hilang = [], []

# M1, M2, M3: sudah tersimpan di MODEL_DIR oleh bagian 15–16, cukup disalin
for scen in sorted(set(EXPORT_SCEN_CNN) | set(EXPORT_SCEN_LR), key=EXPORT_SCEN_PL.index):
    nama_berkas = [f"dino_rgb_s{EXPORT_SEED}_{_tag(scen)}.joblib", f"dino_fusion_s{EXPORT_SEED}_{_tag(scen)}.joblib"]
    if scen in EXPORT_SCEN_CNN:
        nama_berkas.append(f"resnet_s{EXPORT_SEED}_{_tag(scen)}.pt")
    for nama in nama_berkas:
        p = MODEL_DIR / nama
        if p.exists():
            shutil.copy2(p, OUT_DASH / nama)
            disalin.append(nama)
        else:
            hilang.append(nama)

# M4 (dan M2 dari pipeline pseudo-label): hanya ada di memori, jadi disimpan sekarang
if "pl_models" not in globals() or not pl_models:
    print("PERINGATAN: pl_models tidak ditemukan. Jalankan bagian 26–27 di sesi ini agar M4 ikut diekspor.")
else:
    for scen in EXPORT_SCEN_PL:
        for metode, awalan in [("M4_PL_Konsensus", "m4_konsensus"), ("M2_DINOv2_RGB", "m2pl")]:
            kunci = (EXPORT_SEED, scen, metode)
            if kunci in pl_models:
                nama = f"{awalan}_s{EXPORT_SEED}_{_tag(scen)}.joblib"
                joblib.dump({"clf": pl_models[kunci], "seed": EXPORT_SEED, "scenario": scen, "method": metode,
                             "label_classes": [str(c) for c in le.classes_]}, OUT_DASH / nama)
                disalin.append(nama)
            else:
                hilang.append(f"{metode} {scen}")

meta = {"classes": [str(c) for c in le.classes_], "dino_model": DINO_MODEL_NAME, "img_size": DINO_IMG_SIZE,
        "sklearn": sklearn.__version__, "torch": torch.__version__, "seed": EXPORT_SEED, "files": disalin}
(OUT_DASH / "meta.json").write_text(json.dumps(meta, indent=2))
arsip = shutil.make_archive("/kaggle/working/model_dashboard", "zip", OUT_DASH)

print(f"Disalin/disimpan {len(disalin)} berkas ke {OUT_DASH}:")
for n in disalin:
    print("  -", n)
if hilang:
    print("Tidak ditemukan (dilewati):", hilang)
print(f"\nscikit-learn di Kaggle: {sklearn.__version__}  ->  di laptop jalankan: pip install scikit-learn=={sklearn.__version__}")
print("Unduh:", arsip, f"({Path(arsip).stat().st_size / 1e6:.1f} MB) dari tab Output, lalu ekstrak ke folder models/")
