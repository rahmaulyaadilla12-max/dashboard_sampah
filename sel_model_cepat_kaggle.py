# ============================================================
# SEL CEPAT: latih ulang model M2 (DINOv2 RGB + regresi logistik, seed 42, 100% label)
# untuk dashboard Streamlit. Mandiri: cukup satu sel di notebook Kaggle BARU.
# Syarat: Add Input dataset "MWCD zip_ASML", Settings > Internet = On. GPU opsional.
# Hasil: /kaggle/working/dino_rgb_s42_100pct.joblib  -> unduh dari tab Output,
#        taruh di folder models/ di samping app.py.
# Langkah sama dengan notebook bagian 4, 7, 9–12, 14 (split seed 42, 222 latih/kelas).
# ============================================================
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, joblib, sklearn, torch
import torchvision.transforms as T
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

DATA_PATH = Path("/kaggle/input/datasets/rahma123nbhvcfdxcv/mwcd-zip-asml")   # sama dengan notebook
CLASSES = ["battery", "cardboard", "glass", "metal", "organic", "paper", "plastic", "textile", "trash"]
SPLIT_SEED, SEED, N_TRAIN, N_TEST = 42, 42, 222, 56
LR_C_CANDIDATES, LR_MAX_ITER, N_FOLDS = [0.01, 0.1, 1.0, 10.0, 100.0], 3000, 5
CEK_DATA_UJI = True     # False = lewati 504 foto uji (lebih cepat, tanpa cek Macro-F1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time()

# --- Bagian 4: cari folder berisi 9 folder kelas dengan total 2.502 gambar ---
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
def image_files(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXT)
if not DATA_PATH.is_dir():   # nama folder input bisa berbeda di sesi baru
    cand = [p for p in Path("/kaggle/input").rglob("*") if p.is_dir() and all((p / c).is_dir() for c in CLASSES)]
    DATA_PATH = cand[0] if cand else DATA_PATH
roots = [p for p in [DATA_PATH] + sorted(DATA_PATH.rglob('*')) if p.is_dir() and p.name != '__MACOSX'
         and all((p / c).is_dir() for c in CLASSES)]
DATA_DIR = next(r for r in roots if sum(len(image_files(r / c)) for c in CLASSES) == 2502)
files = {c: image_files(DATA_DIR / c) for c in CLASSES}
id2path = {p.relative_to(DATA_DIR).as_posix(): p for c in CLASSES for p in files[c]}
id2cls = {p.relative_to(DATA_DIR).as_posix(): c for c in CLASSES for p in files[c]}
print("Data:", DATA_DIR, "|", len(id2path), "gambar | perangkat:", DEVICE)

# --- Bagian 7: split latih-uji deterministik (seed 42) ---
rng = np.random.RandomState(SPLIT_SEED)
train_ids, test_ids = [], []
for c in CLASSES:
    ids = rng.permutation([i for i in id2cls if id2cls[i] == c]).tolist()   # urutan = notebook (sorted rglob)
    train_ids += ids[:N_TRAIN]; test_ids += ids[N_TRAIN:N_TRAIN + N_TEST]
train_ids, test_ids = sorted(train_ids), sorted(test_ids)   # skenario 100% = seluruh data latih, terurut
assert len(train_ids) == 1998 and len(test_ids) == 504

# --- Bagian 9–11: DINOv2 ViT-S/14 beku, transformasi dan normalisasi L2 yang sama ---
dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(DEVICE).eval()
dino_tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

class DS(torch.utils.data.Dataset):
    def __init__(self, ids): self.ids = ids
    def __len__(self): return len(self.ids)
    def __getitem__(self, i): return dino_tf(Image.open(id2path[self.ids[i]]).convert("RGB"))

@torch.no_grad()
def fitur(ids):
    out = []
    dl = torch.utils.data.DataLoader(DS(ids), batch_size=32, num_workers=2)
    for k, x in enumerate(dl):
        f = dino(x.to(DEVICE)); out.append((f / f.norm(dim=1, keepdim=True)).cpu().numpy())
        if k % 10 == 0: print(f"  batch {k + 1}/{len(dl)}  ({time.time() - t0:.0f} dtk)", flush=True)
    return np.concatenate(out)

le = LabelEncoder().fit(CLASSES)
print("Ekstrak fitur 1.998 foto latih ...")
X_tr, y_tr = fitur(train_ids), le.transform([id2cls[i] for i in train_ids])

# --- Bagian 12 & 14: pilih C lewat CV 5 lipatan (seed 42), lalu latih regresi logistik ---
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
best_C, best = LR_C_CANDIDATES[0], -1.0
for C in LR_C_CANDIDATES:
    s = np.mean([f1_score(y_tr[v], LogisticRegression(C=C, max_iter=LR_MAX_ITER, solver="lbfgs", random_state=SEED)
                          .fit(X_tr[t], y_tr[t]).predict(X_tr[v]), average="macro") for t, v in skf.split(X_tr, y_tr)])
    print(f"  C={C:<6} CV Macro-F1={s:.4f}")
    if s > best: best, best_C = s, C
clf = LogisticRegression(C=best_C, max_iter=LR_MAX_ITER, solver="lbfgs", random_state=SEED).fit(X_tr, y_tr)

if CEK_DATA_UJI:
    print("Cek pada 504 foto uji ...")
    y_te, p = le.transform([id2cls[i] for i in test_ids]), clf.predict(fitur(test_ids))
    print(f"Macro-F1 uji = {f1_score(y_te, p, average='macro'):.4f} | Akurasi = {accuracy_score(y_te, p):.4f} "
          f"(notebook seed 42 skenario 100%: 0,9762)")

out = Path("/kaggle/working/dino_rgb_s42_100pct.joblib")   # nama & format yang dibaca app.py
joblib.dump({"clf": clf, "C": best_C, "label_classes": [str(c) for c in le.classes_],
             "seed": SEED, "scenario": "100%"}, out)
print(f"\nSelesai dalam {time.time() - t0:.0f} detik. C terpilih = {best_C} (notebook: 100)")
print("Model disimpan:", out, "-> unduh dari tab Output, taruh di folder models/ di samping app.py")
print(f"scikit-learn Kaggle = {sklearn.__version__} -> di laptop: pip install scikit-learn=={sklearn.__version__}")
