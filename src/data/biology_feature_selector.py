import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.feature_selection import f_classif, mutual_info_classif


class BiologyGuidedFeatureSelector:
    """
    Biology-Guided Feature Selector
    Multi-criteria feature ranking combining:
    1. Differential Expression (ANOVA F-statistic)
    2. Biological Pathway Relevance (HBKG Pathway Membership count)
    3. HBKG Graph Centrality (Degrees & PageRank)
    4. KHGT Attention Importance (KGA Map Magnitude)
    5. Mutual Information with Target Organ Labels
    
    Fitted STRICTLY on training partition (N=147) to ensure 0 data leakage.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        top_k: int = 150
    ):
        self.top_k = top_k
        self.weights = weights if weights is not None else {
            "diff_expr": 0.20,
            "pathway_rel": 0.20,
            "graph_cent": 0.20,
            "khgt_attn": 0.20,
            "mutual_info": 0.20
        }
        self.selected_genes: List[str] = []
        self.selected_indices: List[int] = []
        self.feature_scores_df: pd.DataFrame = None

    @staticmethod
    def _min_max_scale(vec: np.ndarray) -> np.ndarray:
        v_min, v_max = np.min(vec), np.max(vec)
        if v_max - v_min < 1e-8:
            return np.zeros_like(vec, dtype=np.float32)
        return ((vec - v_min) / (v_max - v_min)).astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        gene_names: List[str],
        hbkg_engine: Any = None,
        khgt_attention_maps: Optional[Dict[str, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None
    ) -> "BiologyGuidedFeatureSelector":
        """
        Calculates multi-criteria biological ranking score S(g) for all genes.
        Fitted strictly on X_train, y_train.
        """
        n_samples, n_total = X_train.shape
        
        # If explicit feature_names provided (e.g. post-harmonization), map gene positions precisely
        if feature_names is not None:
            feat_to_idx = {f: i for i, f in enumerate(feature_names)}
            valid_gene_pairs = [(g, feat_to_idx[g]) for g in gene_names if g in feat_to_idx]
            target_genes = [p[0] for p in valid_gene_pairs]
            gene_indices_in_x = [p[1] for p in valid_gene_pairs]
            X_train_genes = X_train[:, gene_indices_in_x]
            n_genes = len(target_genes)
        else:
            n_genes = min(len(gene_names), n_total)
            X_train_genes = X_train[:, :n_genes]
            target_genes = gene_names[:n_genes]
            gene_indices_in_x = list(range(n_genes))

        # Pillar 1: Differential Expression (ANOVA F-statistic)
        f_vals, p_vals = f_classif(X_train_genes, y_train)
        f_vals = np.nan_to_num(f_vals, nan=0.0)
        s_diff = self._min_max_scale(f_vals)

        # Pillar 2 & 3: HBKG Pathway Relevance & Graph Centrality
        s_path = np.zeros(n_genes, dtype=np.float32)
        s_cent = np.zeros(n_genes, dtype=np.float32)

        if hbkg_engine is not None and getattr(hbkg_engine, "M_GP", None) is not None:
            M_GP = hbkg_engine.M_GP[:n_genes]
            pathway_counts = np.sum(M_GP > 0, axis=1)
            s_path = self._min_max_scale(pathway_counts)

            deg_in = np.sum(hbkg_engine.A_PPI[:n_genes, :n_genes] > 0, axis=0)
            deg_out = np.sum(hbkg_engine.A_PPI[:n_genes, :n_genes] > 0, axis=1)
            centrality = np.log1p(deg_in) + np.log1p(deg_out)
            s_cent = self._min_max_scale(centrality)

        # Pillar 4: KHGT / Biological Topology Attention Importance
        s_attn = np.zeros(n_genes, dtype=np.float32)
        if khgt_attention_maps is not None:
            attn_sum = np.zeros(n_genes, dtype=np.float32)
            for r in ["R_GG", "R_GP", "R_GH", "R_GO"]:
                if r in khgt_attention_maps:
                    attn = khgt_attention_maps[r]
                    if attn.ndim == 3:
                        m_attn = np.mean(attn, axis=(0, 1))
                        m_len = min(len(m_attn), n_genes)
                        attn_sum[:m_len] += m_attn[:m_len]
            s_attn = self._min_max_scale(attn_sum)
        elif hbkg_engine is not None and getattr(hbkg_engine, "A_PPI_norm", None) is not None:
            # Unsupervised fallback: prior PPI topology attention vector
            ppi_attn = np.sum(hbkg_engine.A_PPI_norm[:n_genes, :n_genes], axis=1)
            s_attn = self._min_max_scale(ppi_attn)

        # Pillar 5: Mutual Information
        mi_scores = mutual_info_classif(X_train_genes, y_train, random_state=42)
        s_mi = self._min_max_scale(mi_scores)

        # Composite Multi-Criteria Biological Score S(g)
        composite_score = (
            self.weights["diff_expr"] * s_diff +
            self.weights["pathway_rel"] * s_path +
            self.weights["graph_cent"] * s_cent +
            self.weights["khgt_attn"] * s_attn +
            self.weights["mutual_info"] * s_mi
        )

        df_scores = pd.DataFrame({
            "Gene": target_genes,
            "Composite_Score": composite_score,
            "ANOVA_F_Score": s_diff,
            "Pathway_Relevance": s_path,
            "Graph_Centrality": s_cent,
            "KHGT_Attention": s_attn,
            "Mutual_Information": s_mi
        }).sort_values(by="Composite_Score", ascending=False).reset_index(drop=True)

        self.feature_scores_df = df_scores
        
        # Select top K genes and map their exact X matrix indices
        k_eval = min(self.top_k, n_genes)
        self.selected_genes = df_scores["Gene"].head(k_eval).tolist()
        gene_to_matrix_idx = {g: idx for g, idx in zip(target_genes, gene_indices_in_x)}
        self.selected_indices = [gene_to_matrix_idx[g] for g in self.selected_genes if g in gene_to_matrix_idx]

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Slices input feature matrix X to the selected top_k gene columns."""
        if len(self.selected_indices) == 0:
            return X
        return X[:, self.selected_indices]

    def fit_transform(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        gene_names: List[str],
        hbkg_engine: Any = None,
        khgt_attention_maps: Optional[Dict[str, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None
    ) -> np.ndarray:
        self.fit(X_train, y_train, gene_names, hbkg_engine, khgt_attention_maps, feature_names=feature_names)
        return self.transform(X_train)
