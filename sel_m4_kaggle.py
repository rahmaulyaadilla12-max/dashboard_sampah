# ============================================================
# SEL M4: latih model M4 (pseudo-label konsensus) dan M2 pembandingnya pada 18 label
# (2 foto per kelas, seed 42) untuk dashboard Streamlit. Mandiri: satu sel di notebook Kaggle BARU.
# Syarat: Add Input dataset "MWCD zip_ASML", Settings > Internet = On. GPU opsional.
# Hasil di /kaggle/working:  m4_konsensus_s42_2_kelas.joblib  dan  m2pl_s42_2_kelas.joblib
#   -> unduh dari tab Output, taruh di folder models/ di samping app.py.
# Langkah sama dengan notebook bagian 4, 7, 9–12, 26–27. M4 di notebook hanya ada di memori,
# jadi tidak ada di folder Output versi lama.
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
PL_QS = [None, 0.1, 0.25, 0.5, 1.0]   # kuota pseudo-label; None = mati
SKENARIO = {"2/kelas": 2}             # tambah "5/kelas": 5 bila perlu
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

# --- Bagian 26: fungsi pseudo-label (disalin dari notebook) ---
def fit_lr(X, y, C, balanced=False):
    return LogisticRegression(C=C, max_iter=LR_MAX_ITER, solver="lbfgs",
                              class_weight="balanced" if balanced else None).fit(X, y)

def select_lr_params(X, y, n_folds, seed):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    best_C, best = LR_C_CANDIDATES[0], -1.0
    for C in LR_C_CANDIDATES:
        s = np.mean([f1_score(y[v], LogisticRegression(C=C, max_iter=LR_MAX_ITER, solver="lbfgs", random_state=seed)
                              .fit(X[t], y[t]).predict(X[v]), average="macro") for t, v in skf.split(X, y)])
        if s > best: best, best_C = s, C
    return best_C

def pseudo_label(X_l, y_l, X_u, C, q):
    if q is None or len(X_u) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    clf = fit_lr(X_l, y_l, C)
    proba = clf.predict_proba(X_u)
    pred_lr, conf = clf.classes_[proba.argmax(1)], proba.max(1)
    protos = np.stack([X_l[y_l == c].mean(0) for c in clf.classes_])
    protos = protos / np.linalg.norm(protos, axis=1, keepdims=True)
    ok = pred_lr == clf.classes_[(X_u @ protos.T).argmax(1)]          # konsensus LR dan prototipe kelas
    kuota = int(round(q * len(X_u) / len(clf.classes_)))
    idx = []
    for c in clf.classes_:
        cand = np.flatnonzero(ok & (pred_lr == c))
        idx.extend(cand[np.argsort(-conf[cand])][:kuota])
    idx = np.array(sorted(idx), dtype=int)
    return idx, pred_lr[idx]

def train_with_pl(X_l, y_l, X_u, C, q):
    idx, y_pl = pseudo_label(X_l, y_l, X_u, C, q)
    if len(idx) == 0:
        return fit_lr(X_l, y_l, C), idx
    return fit_lr(np.vstack([X_l, X_u[idx]]), np.concatenate([y_l, y_pl]), C, balanced=True), idx

def select_q(X_l, y_l, X_u, C, seed):
    skf = StratifiedKFold(n_splits=min(N_FOLDS, int(np.bincount(y_l).min())), shuffle=True, random_state=seed)
    skor = {}
    for q in PL_QS:
        skor[q] = np.mean([f1_score(y_l[v], train_with_pl(X_l[t], y_l[t], X_u, C, q)[0].predict(X_l[v]), average="macro")
                           for t, v in skf.split(X_l, y_l)])
    return max(PL_QS, key=lambda t: (round(skor[t], 10), t is None, -(t or 0)))

# --- Bagian 27: L = k foto pertama per kelas pada urutan acak seed 42, U = sisa foto latih ---
feat = dict(zip(train_ids, X_tr))
rng = np.random.RandomState(SEED)
urutan = {c: rng.permutation([i for i in train_ids if id2cls[i] == c]).tolist() for c in CLASSES}
if CEK_DATA_UJI:
    print("Ekstrak fitur 504 foto uji ...")
    X_te, y_te = fitur(test_ids), le.transform([id2cls[i] for i in test_ids])

for scen, k in SKENARIO.items():
    L = [i for c in CLASSES for i in urutan[c][:k]]
    U = [i for c in CLASSES for i in urutan[c][k:]]
    X_l, y_l = np.stack([feat[i] for i in L]), le.transform([id2cls[i] for i in L])
    X_u = np.stack([feat[i] for i in U])
    C = select_lr_params(X_l, y_l, min(N_FOLDS, k), SEED)
    m2 = fit_lr(X_l, y_l, C)
    q = select_q(X_l, y_l, X_u, C, SEED)
    m4, idx = train_with_pl(X_l, y_l, X_u, C, q)
    tag = scen.replace("%", "pct").replace("/", "_")
    info = {"C": C, "label_classes": [str(c) for c in le.classes_], "seed": SEED, "scenario": scen}
    joblib.dump({"clf": m2, **info}, f"/kaggle/working/m2pl_s{SEED}_{tag}.joblib")
    joblib.dump({"clf": m4, "q": q, "n_pseudo": int(len(idx)), **info}, f"/kaggle/working/m4_konsensus_s{SEED}_{tag}.joblib")
    teks = f"{scen}: L={len(L)} U={len(U)} | C={C} | q={'mati' if q is None else q} | pseudo-label={len(idx)}"
    if CEK_DATA_UJI:
        f2, f4 = f1_score(y_te, m2.predict(X_te), average="macro"), f1_score(y_te, m4.predict(X_te), average="macro")
        teks += f" | Macro-F1 uji M2={f2:.4f} M4={f4:.4f}"
    print(teks)
print("(Notebook seed 42, 2/kelas: M2=0,8155  M4=0,8253  q=0,25  pseudo-label=495)")
print(f"\nSelesai dalam {time.time() - t0:.0f} detik. Unduh file m4_konsensus_... dan m2pl_... dari tab Output.")
print(f"scikit-learn Kaggle = {sklearn.__version__} -> di laptop: pip install scikit-learn=={sklearn.__version__}")
