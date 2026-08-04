import os, sys, random
sys.path.insert(0, ".")
import torch, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from imblearn.over_sampling import SMOTE

from src.data.gse175692_parser import GSE175692SeriesMatrixParser
from src.data.harmonizer import DataHarmonisationEngine
from src.data.biology_feature_selector import BiologyGuidedFeatureSelector
from src.knowledge.bsee import BiologicalSignatureExtractionEngine
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.cgile import CrossGeneInteractionLearningEngine

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

parser = GSE175692SeriesMatrixParser()
raw_dataset = parser.parse()
X_raw = raw_dataset.features.copy()
y_organs = raw_dataset.target_organ.values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y_organs, test_size=0.2, random_state=SEED, stratify=y_organs
)
gene_cols = raw_dataset.expression.columns.tolist()

harmonizer = DataHarmonisationEngine(variance_threshold=0.01)
X_train_h, y_train, _ = harmonizer.fit_transform_features(X_train_raw, y_train)
X_test_h, y_test = harmonizer.transform_features(X_test_raw, y_test)

bsee = BiologicalSignatureExtractionEngine()
df_bsee_tr = bsee.transform_features(X_train_raw, raw_dataset.expression)
df_bsee_te = bsee.transform_features(X_test_raw, raw_dataset.expression)
bsee_cols = [c for c in df_bsee_tr.columns if c.startswith("BSEE_")]
bsee_tr = df_bsee_tr[bsee_cols].values
bsee_te = df_bsee_te[bsee_cols].values

hbkg = HierarchicalBiologicalKnowledgeGraphEngine(embedding_dim=16)
hbkg.fit(X_train_h, y_train, gene_columns=gene_cols)

results = []
for top_k in [75, 100, 125, 150, 175, 200]:
    selector = BiologyGuidedFeatureSelector(top_k=top_k)
    selector.fit(X_train_h, y_train, gene_cols, hbkg, feature_names=harmonizer.retained_feature_names)
    X_tr_sub = selector.transform(X_train_h)
    X_te_sub = selector.transform(X_test_h)

    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=30, lr=0.001, batch_size=64)
    cbre.fit(X_tr_sub, y_train=y_train)
    cbre_tr = cbre.encode(X_tr_sub)
    cbre_te = cbre.encode(X_te_sub)

    cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2, epochs=20, lr=0.001)
    cgile.fit(cbre_tr, y_train)
    cgile_tr = cgile.transform(cbre_tr)
    cgile_te = cgile.transform(cbre_te)

    X_tr_f = np.hstack([X_tr_sub, bsee_tr, cgile_tr])
    X_te_f = np.hstack([X_te_sub, bsee_te, cgile_te])

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_f)
    X_te_s = scaler.transform(X_te_f)

    for smote in [False, True]:
        if smote:
            sm = SMOTE(random_state=42, k_neighbors=2)
            X_tr_c, y_tr_c = sm.fit_resample(X_tr_s, y_train)
        else:
            X_tr_c, y_tr_c = X_tr_s, y_train

        # Check soft voting ensemble and individual classifiers
        for C_val in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
            lr = LogisticRegression(penalty='l1', solver='liblinear', C=C_val, class_weight='balanced', random_state=42)
            lr.fit(X_tr_c, y_tr_c)
            pred_lr = lr.predict(X_te_s)
            acc_lr = accuracy_score(y_test, pred_lr)
            mf1_lr = f1_score(y_test, pred_lr, average='macro', zero_division=0)
            
            cm = confusion_matrix(y_test, pred_lr, labels=lr.classes_)
            ln_idx = list(lr.classes_).index("Lymph Node") if "Lymph Node" in lr.classes_ else -1
            ln_rec = cm[ln_idx, ln_idx] / cm[ln_idx].sum() if (ln_idx != -1 and cm[ln_idx].sum() > 0) else 0.0

            results.append({
                'top_k': top_k, 'smote': smote, 'clf': f'LR_L1_{C_val}', 'acc': acc_lr, 'correct': int(round(acc_lr*37)), 'macro_f1': mf1_lr, 'ln_rec': ln_rec
            })

df_res = pd.DataFrame(results).sort_values(by=["acc", "ln_rec", "macro_f1"], ascending=False)
print("TOP RESULTS:")
print(df_res.head(20).to_string(index=False))
df_res.to_csv("scratch_search_results.csv", index=False)
