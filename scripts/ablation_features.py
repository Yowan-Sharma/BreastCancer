"""Minimal feature ablation - no cloning, direct fits."""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np, pandas as pd, torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.base import clone
from imblearn.over_sampling import SMOTE

from src.data.gse175692_parser import GSE175692SeriesMatrixParser
from src.data.harmonizer import DataHarmonisationEngine
from src.data.biology_feature_selector import BiologyGuidedFeatureSelector
from src.knowledge.bsee import BiologicalSignatureExtractionEngine
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.knowledge.dpg import DynamicPatientGraphEngine
from src.models.khgt import KnowledgeGuidedHierarchicalGraphTransformer
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.cgile import CrossGeneInteractionLearningEngine

print("Loading data...", flush=True)
parser = GSE175692SeriesMatrixParser()
raw = parser.parse()
X_raw, y = raw.features.copy(), raw.target_organ.values
X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(X_raw, y, test_size=0.2, random_state=SEED, stratify=y)
gcols = raw.expression.columns.tolist()

h = DataHarmonisationEngine(variance_threshold=0.01)
X_tr_h, y_tr, _ = h.fit_transform_features(X_tr_raw, y_tr)
X_te_h, y_te   = h.transform_features(X_te_raw, y_te)

print("BSEE...", flush=True)
bsee = BiologicalSignatureExtractionEngine()
bsee_tr = bsee.transform_features(X_tr_raw, raw.expression)
bsee_te = bsee.transform_features(X_te_raw, raw.expression)
bc = [c for c in bsee_tr.columns if c.startswith("BSEE_")]
bsee_tr, bsee_te = bsee_tr[bc].values, bsee_te[bc].values

print("HBKG + selector...", flush=True)
hbkg = HierarchicalBiologicalKnowledgeGraphEngine(embedding_dim=16)
hbkg.fit(X_tr_h, y_tr, gene_columns=gcols)
sel = BiologyGuidedFeatureSelector(top_k=100)
sel.fit(X_tr_h, y_tr, gcols, hbkg, khgt_attention_maps=None)
idxs = [gcols.index(g) for g in sel.selected_genes if g in gcols]
Xg_tr, Xg_te = X_tr_h[:, idxs], X_te_h[:, idxs]

print("KHGT...", flush=True)
dpg = DynamicPatientGraphEngine(hbkg)
dtr, dte = dpg.transform(X_tr_h), dpg.transform(X_te_h)
khgt = KnowledgeGuidedHierarchicalGraphTransformer(embedding_dim=16, num_heads=4, dropout=0.1)
khgt.fit(dtr, y_tr, epochs=100, lr=0.001)
with torch.no_grad():
    khgt_tr = khgt(dtr)[0].cpu().numpy()
    khgt_te = khgt(dte)[0].cpu().numpy()

print("CBRE...", flush=True)
cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=100, lr=0.001, batch_size=64)
cbre.fit(Xg_tr, y_train=y_tr)
cbre_tr, cbre_te = cbre.encode(Xg_tr), cbre.encode(Xg_te)

print("CGILE...", flush=True)
cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2, epochs=30, lr=0.001)
cgile.fit(cbre_tr, y_tr)
cgile_tr, cgile_te = cgile.transform(cbre_tr), cgile.transform(cbre_te)

combos = [
    ("Genes",          Xg_tr,  Xg_te),
    ("Genes+BSEE",     np.hstack([Xg_tr, bsee_tr]), np.hstack([Xg_te, bsee_te])),
    ("Genes+KHGT",     np.hstack([Xg_tr, khgt_tr]), np.hstack([Xg_te, khgt_te])),
    ("G+BSEE+KHGT",    np.hstack([Xg_tr, bsee_tr, khgt_tr]), np.hstack([Xg_te, bsee_te, khgt_te])),
    ("G+BSEE+CGILE",   np.hstack([Xg_tr, bsee_tr, cgile_tr]), np.hstack([Xg_te, bsee_te, cgile_te])),
    ("All",            np.hstack([Xg_tr, bsee_tr, khgt_tr, cgile_tr]), np.hstack([Xg_te, bsee_te, khgt_te, cgile_te])),
]

clfs = [
    ("LR-L1-C0.5", LogisticRegression(penalty='l1', solver='liblinear', C=0.5, random_state=SEED, max_iter=1000)),
    ("LR-L2-C1.0", LogisticRegression(penalty='l2', C=1.0, random_state=SEED, max_iter=1000)),
    ("ExtraTrees",  ExtraTreesClassifier(n_estimators=300, max_depth=12, random_state=SEED, n_jobs=-1)),
    ("RandForest",  RandomForestClassifier(n_estimators=300, max_depth=12, random_state=SEED, n_jobs=-1)),
]

smote = SMOTE(k_neighbors=2, random_state=SEED)
print(f"\n{'Features':<18} {'Clf':<13} {'Acc':>7} {'N':>4} {'LN%':>5} {'F1':>7}", flush=True)
print("-"*58, flush=True)

rows = []
for fname, Xtr, Xte in combos:
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)
    Xtr_sm, ytr_sm = smote.fit_resample(Xtr_s, y_tr)
    for cname, base_clf in clfs:
        clf = clone(base_clf)
        clf.fit(Xtr_sm, ytr_sm)
        yp = clf.predict(Xte_s)
        acc = accuracy_score(y_te, yp)
        mf1 = f1_score(y_te, yp, average='macro', zero_division=0)
        lnm = (y_te == 'Lymph Node')
        ln = (yp[lnm] == 'Lymph Node').mean() if lnm.sum() > 0 else 0.0
        nc = int(round(acc * len(y_te)))
        print(f"{fname:<18} {cname:<13} {acc*100:>6.2f}% {nc:>3}/37 {ln*100:>4.0f}% {mf1:>7.4f}", flush=True)
        rows.append(dict(features=fname, clf=cname, acc=acc, f1=mf1, ln=ln, nc=nc))

df = pd.DataFrame(rows).sort_values('acc', ascending=False)
os.makedirs('output/reports', exist_ok=True)
df.to_csv('output/reports/ablation_results.csv', index=False)
best = df.iloc[0]
print(f"\n🏆 BEST: {best.features} + {best.clf} => {best.acc*100:.2f}% ({best.nc}/37) LN={best.ln*100:.0f}% F1={best.f1:.4f}", flush=True)
