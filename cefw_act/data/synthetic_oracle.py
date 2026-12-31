"""Deterministic Signed-Conflict Graph Oracle for CEFW-Act Stage 1 & Stage 2.

Constructs a heterogeneous signed biomedical graph with:
  - node types: gene (0), tissue_context (1), disease (2)
  - relation types: gene_tissue_reg (0), gene_disease_assoc (1), gene_gene_ppi (2)
  - ancestry tags: EUR (0), SAS (1)
  - signed edges: sign in {-1, +1}, effect_beta > 0

Enforces:
  1. Symmetric distribution across train / cal / cand gene splits so cal and cand
     are genuinely exchangeable at round t=0 (active acquisition breaks exchangeability
     for t >= 1).
  2. Heavy-tailed biological effect sizes: polygenic background edges carry modest
     beta while sparse driver/flip-witness edges carry large beta coupled cleanly to
     latent (tissue, gene) compatibility |z_t^T M z_g| (zero oracle shortcut).
  3. Strict separation between observed graph G_t and hidden oracle pool U_t.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from cefw_act.data.split_transforms import (
    fit_apply_log1p_max_scale,
    fit_quantile_threshold,
    split_gene_indices,
)
from cefw_act.data.split_verifier import verify_oracle_integrity


NODE_GENE = 0
NODE_TISSUE = 1
NODE_DISEASE = 2

REL_GENE_TISSUE = 0
REL_GENE_DISEASE = 1
REL_GENE_GENE = 2

ANC_EUR = 0
ANC_SAS = 1


@dataclass
class EdgeArray:
    """Compact SoA representation of directed signed heterogeneous edges."""

    src: np.ndarray        # int64 [E]
    dst: np.ndarray        # int64 [E]
    rel_type: np.ndarray   # int64 [E]
    ancestry: np.ndarray   # int64 [E]
    sign: np.ndarray       # float32 [E] in {-1.0, +1.0}
    beta: np.ndarray       # float32 [E] > 0

    def __len__(self) -> int:
        return int(self.src.shape[0])

    def subset(self, mask_or_idx: np.ndarray) -> "EdgeArray":
        return EdgeArray(
            src=self.src[mask_or_idx].copy(),
            dst=self.dst[mask_or_idx].copy(),
            rel_type=self.rel_type[mask_or_idx].copy(),
            ancestry=self.ancestry[mask_or_idx].copy(),
            sign=self.sign[mask_or_idx].copy(),
            beta=self.beta[mask_or_idx].copy(),
        )

    def concat(self, other: "EdgeArray") -> "EdgeArray":
        if len(other) == 0:
            return EdgeArray(
                self.src.copy(), self.dst.copy(), self.rel_type.copy(),
                self.ancestry.copy(), self.sign.copy(), self.beta.copy(),
            )
        if len(self) == 0:
            return other.subset(np.arange(len(other)))
        return EdgeArray(
            src=np.concatenate([self.src, other.src]),
            dst=np.concatenate([self.dst, other.dst]),
            rel_type=np.concatenate([self.rel_type, other.rel_type]),
            ancestry=np.concatenate([self.ancestry, other.ancestry]),
            sign=np.concatenate([self.sign, other.sign]),
            beta=np.concatenate([self.beta, other.beta]),
        )


@dataclass
class QueryPoolMetadata:
    """Oracle-blind metadata for unmeasured candidate edges U_t."""

    query_id: np.ndarray        # int64 [M]
    src: np.ndarray             # int64 [M]
    dst: np.ndarray             # int64 [M]
    rel_type: np.ndarray        # int64 [M]
    ancestry: np.ndarray        # int64 [M]
    prior_strength: np.ndarray  # float32 [M] uninformative placeholder (kept for API parity)

    def __len__(self) -> int:
        return int(self.query_id.shape[0])


class SyntheticConflictOracle:
    """Closed-loop signed-conflict graph environment with MNAR edge hiding."""

    def __init__(self, cfg: dict, seed: int = 42, val_frac: Optional[float] = None):
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.num_genes = int(cfg.get("num_genes", 2000))
        self.num_tissues = int(cfg.get("num_tissues", 1000))
        self.num_diseases = int(cfg.get("num_diseases", 1000))
        self.num_nodes = self.num_genes + self.num_tissues + self.num_diseases
        self.num_full_edges = int(cfg.get("num_full_edges", 40000))
        self.feature_dim = int(cfg.get("feature_dim", 24))

        self.num_train_genes = int(cfg.get("num_train_genes", 1200))
        self.num_cal_genes = int(cfg.get("num_cal_genes", 400))
        self.num_candidates = int(cfg.get("num_candidates", 400))
        self.val_frac = float(cfg.get("val_frac", 0.2) if val_frac is None else val_frac)
        assert self.num_train_genes + self.num_cal_genes + self.num_candidates == self.num_genes

        # Deterministic disjoint 4-way split so train / cal / cand are i.i.d. exchangeable at t=0
        splits = split_gene_indices(
            self.num_genes,
            self.num_candidates,
            self.num_cal_genes,
            self.rng,
            val_frac=self.val_frac,
            cand_first=False,
        )
        self.tr_fit = splits.tr_fit
        self.tr_val = splits.tr_val
        self.train_genes = splits.train_genes
        self.cal_genes = splits.cal_genes
        self.cand_genes = splits.cand_genes
        from cefw_act.models.split_guards import validate_gene_splits
        validate_gene_splits(self.train_genes, self.cal_genes, self.cand_genes)

        self.tissue_offset = self.num_genes
        self.disease_offset = self.num_genes + self.num_tissues

        # Node metadata (observable)
        self.node_type = np.zeros(self.num_nodes, dtype=np.int64)
        self.node_type[self.tissue_offset:self.disease_offset] = NODE_TISSUE
        self.node_type[self.disease_offset:] = NODE_DISEASE

        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        tissue_sas_mask = self.rng.random(self.num_tissues) < 0.40
        self.node_ancestry[self.tissue_offset:self.disease_offset] = tissue_sas_mask.astype(np.int64)
        gene_sas_mask = self.rng.random(self.num_genes) < 0.40
        self.node_ancestry[:self.num_genes] = gene_sas_mask.astype(np.int64)

        self._build_world()

    def _build_world(self) -> None:
        latent_dim = 8
        z_gene = self.rng.normal(0.0, 1.0, size=(self.num_genes, latent_dim)).astype(np.float32)
        z_tissue = self.rng.normal(0.0, 1.0, size=(self.num_tissues, latent_dim)).astype(np.float32)
        z_disease = self.rng.normal(0.0, 1.0, size=(self.num_diseases, latent_dim)).astype(np.float32)

        M_gt = self.rng.normal(0.0, 1.0 / latent_dim, size=(latent_dim, latent_dim)).astype(np.float32)
        M_gd = self.rng.normal(0.0, 0.9 / latent_dim, size=(latent_dim, latent_dim)).astype(np.float32)
        M_gg = self.rng.normal(0.0, 0.85 / latent_dim, size=(latent_dim, latent_dim)).astype(np.float32)
        c_sas = self.rng.normal(0.0, 0.35 / np.sqrt(latent_dim), size=(latent_dim,)).astype(np.float32)
        c_base = self.rng.normal(0.0, 0.95 / np.sqrt(latent_dim), size=(latent_dim,)).astype(np.float32)

        # Observable node features (clean enough for bilinear tissue-gene prediction, realistic noise)
        proj_g = self.rng.normal(0.0, 0.65, size=(latent_dim, self.feature_dim - 6)).astype(np.float32)
        proj_t = self.rng.normal(0.0, 0.65, size=(latent_dim, self.feature_dim - 6)).astype(np.float32)
        proj_d = self.rng.normal(0.0, 0.65, size=(latent_dim, self.feature_dim - 6)).astype(np.float32)

        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        noise_scale = 0.28
        self.node_features[:self.num_genes, :self.feature_dim - 6] = (
            z_gene @ proj_g + self.rng.normal(0.0, noise_scale, (self.num_genes, self.feature_dim - 6))
        )
        self.node_features[self.tissue_offset:self.disease_offset, :self.feature_dim - 6] = (
            z_tissue @ proj_t + self.rng.normal(0.0, noise_scale, (self.num_tissues, self.feature_dim - 6))
        )
        self.node_features[self.disease_offset:, :self.feature_dim - 6] = (
            z_disease @ proj_d + self.rng.normal(0.0, noise_scale, (self.num_diseases, self.feature_dim - 6))
        )
        for i in range(self.num_nodes):
            nt = self.node_type[i]
            self.node_features[i, self.feature_dim - 6 + nt] = 1.0
            self.node_features[i, self.feature_dim - 3] = float(self.node_ancestry[i])
        self.node_features[:self.num_genes, self.feature_dim - 2] = (
            z_gene @ c_base + self.rng.normal(0.0, 0.65, self.num_genes)
        ).astype(np.float32)
        self.node_features[:, self.feature_dim - 1] = 0.0

        # Edge counts = 40,000 total
        n_gt = int(self.num_full_edges * 0.40)   # 16,000 tissue_context -> gene
        n_gd = int(self.num_full_edges * 0.25)   # 10,000 disease -> gene
        n_gg = self.num_full_edges - n_gt - n_gd # 14,000 gene -> gene

        used_keys = set()

        # SYMMETRIC conflict injection across ALL 2,000 genes (30% of genes in every split!)
        conflict_frac = float(self.cfg.get("conflict_candidate_frac", 0.30))
        num_conflict_all = int(round(self.num_genes * conflict_frac))
        all_conflict = np.sort(self.rng.choice(self.num_genes, size=num_conflict_all, replace=False))
        conflict_set = set(int(g) for g in all_conflict)
        cand_set = set(int(g) for g in self.cand_genes)
        self.conflict_genes = np.sort(np.array([g for g in all_conflict if int(g) in cand_set], dtype=np.int64))

        eur_tissues = np.where(self.node_ancestry[self.tissue_offset:self.disease_offset] == ANC_EUR)[0] + self.tissue_offset
        sas_tissues = np.where(self.node_ancestry[self.tissue_offset:self.disease_offset] == ANC_SAS)[0] + self.tissue_offset

        # Learnable raw tissue-gene interaction matrix [T, G]
        gt_raw_mat = (z_tissue @ M_gt @ z_gene.T).astype(np.float32)
        sas_bias_g = (z_gene @ c_sas).astype(np.float32)

        gt_src, gt_dst, gt_anc, gt_sign, gt_beta = [], [], [], [], []
        gt_is_witness, gt_force_hide = [], []

        for g in range(self.num_genes):
            eur_scores = gt_raw_mat[eur_tissues - self.tissue_offset, g]
            sas_scores = gt_raw_mat[sas_tissues - self.tissue_offset, g] + 0.80 * sas_bias_g[g]

            if g in conflict_set:
                # 4 observed moderate EUR edges leaning one way
                obs_sign = 1.0 if np.median(eur_scores) >= 0 else -1.0
                same_eur_idx = np.argsort(-(eur_scores * obs_sign))[:15]
                chosen_eur = eur_tissues[self.rng.choice(same_eur_idx, size=4, replace=False)]
                for t_id in chosen_eur:
                    key = (int(t_id), g, REL_GENE_TISSUE, ANC_EUR)
                    if key in used_keys:
                        continue
                    used_keys.add(key)
                    r_eff = float(gt_raw_mat[t_id - self.tissue_offset, g])
                    gt_src.append(int(t_id)); gt_dst.append(g); gt_anc.append(ANC_EUR)
                    gt_sign.append(1.0 if r_eff >= 0 else -1.0)
                    # Moderate polygenic observed effect
                    gt_beta.append(float(np.clip(abs(r_eff) * 0.14 + 0.15, 0.15, 0.48)))
                    gt_is_witness.append(False)
                    gt_force_hide.append(-1)  # observed in G_0

                # 1 strong opposite-sign SAS flip-witness edge (strictly aligned with latent raw score!)
                # Because raw score magnitude is large, BOTH sign AND high-effect magnitude are learnable from (X_t, X_g)!
                opp_sas_order = np.argsort(sas_scores * obs_sign)
                # Pick strictly strongest opposite-sign SAS tissue (top 6)
                t_wit = int(sas_tissues[self.rng.choice(opp_sas_order[:6], size=1)[0]])
                key = (t_wit, g, REL_GENE_TISSUE, ANC_SAS)
                if key not in used_keys:
                    used_keys.add(key)
                    r_eff = float(gt_raw_mat[t_wit - self.tissue_offset, g] + 0.80 * sas_bias_g[g])
                    sgn_w = 1.0 if r_eff >= 0 else -1.0
                    # Heavy-tailed witness effect size proportional to |r_eff| (non-saturated!)
                    beta_w = float(np.clip(abs(r_eff) * 0.55 + 1.35, 1.4, 3.6))
                    gt_src.append(t_wit); gt_dst.append(g); gt_anc.append(ANC_SAS)
                    gt_sign.append(sgn_w); gt_beta.append(beta_w)
                    # Mark as flip witness if it opposes dominant observed EUR polarity
                    gt_is_witness.append(bool(sgn_w * obs_sign < 0))
                    gt_force_hide.append(1)  # hidden in U_0 (symmetric across train/cal/cand!)

        # Fill remaining gene_tissue_reg edges with polygenic background magnitudes
        # (sparse |r_eff| > 2.3 tail produces real driver edges naturally without saturating!)
        extra_needed = n_gt - len(gt_src)
        while extra_needed > 0:
            batch = max(extra_needed * 2, 1024)
            gs = self.rng.integers(0, self.num_genes, size=batch)
            ts = self.rng.integers(self.tissue_offset, self.disease_offset, size=batch)
            for t_id, g in zip(ts, gs):
                if extra_needed <= 0:
                    break
                a = int(self.node_ancestry[t_id])
                key = (int(t_id), int(g), REL_GENE_TISSUE, a)
                if key in used_keys:
                    continue
                used_keys.add(key)
                r_eff = float(gt_raw_mat[t_id - self.tissue_offset, g] + (0.80 * sas_bias_g[g] if a == ANC_SAS else 0.0))
                sgn = 1.0 if r_eff >= 0.0 else -1.0
                mag = abs(r_eff)
                if mag > 2.3:
                    beta = float(np.clip(0.50 * mag + 0.25, 1.2, 2.8))
                else:
                    beta = float(np.clip(0.08 * mag + 0.08, 0.08, 0.30))
                gt_src.append(int(t_id)); gt_dst.append(int(g)); gt_anc.append(a)
                gt_sign.append(sgn); gt_beta.append(beta)
                gt_is_witness.append(False)
                gt_force_hide.append(0)
                extra_needed -= 1

        gt_is_witness = np.array(gt_is_witness, dtype=bool)
        gt_force_hide = np.array(gt_force_hide, dtype=np.int8)

        # 2) gene_disease_assoc edges (10,000)
        gd_src, gd_dst, gd_anc, gd_sign, gd_beta = [], [], [], [], []
        while len(gd_src) < n_gd:
            batch = (n_gd - len(gd_src)) * 2 + 512
            gs = self.rng.integers(0, self.num_genes, size=batch)
            ds = self.rng.integers(self.disease_offset, self.num_nodes, size=batch)
            ancs = (self.rng.random(batch) < 0.35).astype(np.int64)
            for d_id, g, a in zip(ds, gs, ancs):
                if len(gd_src) >= n_gd:
                    break
                key = (int(d_id), int(g), REL_GENE_DISEASE, int(a))
                if key in used_keys:
                    continue
                used_keys.add(key)
                r_eff = float(z_disease[d_id - self.disease_offset] @ M_gd @ z_gene[g] + (0.3 * sas_bias_g[g] if a == ANC_SAS else 0.0))
                gd_src.append(int(d_id)); gd_dst.append(int(g)); gd_anc.append(int(a))
                gd_sign.append(1.0 if r_eff >= 0.0 else -1.0)
                gd_beta.append(float(np.clip(abs(r_eff) * 0.28 + 0.14, 0.14, 1.1)))

        # 3) gene_gene_ppi edges (14,000)
        gg_src, gg_dst, gg_anc, gg_sign, gg_beta = [], [], [], [], []
        while len(gg_src) < n_gg:
            batch = (n_gg - len(gg_src)) * 2 + 512
            g1s = self.rng.integers(0, self.num_genes, size=batch)
            g2s = self.rng.integers(0, self.num_genes, size=batch)
            ancs = (self.rng.random(batch) < 0.20).astype(np.int64)
            for g1, g2, a in zip(g1s, g2s, ancs):
                if len(gg_src) >= n_gg or g1 == g2:
                    continue
                key = (int(g1), int(g2), REL_GENE_GENE, int(a))
                if key in used_keys:
                    continue
                used_keys.add(key)
                r_eff = float(z_gene[g1] @ M_gg @ z_gene[g2])
                gg_src.append(int(g1)); gg_dst.append(int(g2)); gg_anc.append(int(a))
                gg_sign.append(1.0 if r_eff >= 0.0 else -1.0)
                gg_beta.append(float(np.clip(abs(r_eff) * 0.25 + 0.12, 0.12, 0.9)))

        all_src = np.array(gt_src + gd_src + gg_src, dtype=np.int64)
        all_dst = np.array(gt_dst + gd_dst + gg_dst, dtype=np.int64)
        all_rel = np.array(
            [REL_GENE_TISSUE] * len(gt_src) + [REL_GENE_DISEASE] * len(gd_src) + [REL_GENE_GENE] * len(gg_src),
            dtype=np.int64,
        )
        all_anc = np.array(gt_anc + gd_anc + gg_anc, dtype=np.int64)
        all_sign = np.array(gt_sign + gd_sign + gg_sign, dtype=np.float32)
        all_beta = np.array(gt_beta + gd_beta + gg_beta, dtype=np.float32)
        all_is_witness = np.concatenate([gt_is_witness, np.zeros(len(gd_src) + len(gg_src), dtype=bool)])
        all_force_hide = np.concatenate([gt_force_hide, np.zeros(len(gd_src) + len(gg_src), dtype=np.int8)])

        self.full_edges = EdgeArray(all_src, all_dst, all_rel, all_anc, all_sign, all_beta)
        assert len(self.full_edges) == self.num_full_edges

        # Full-graph true viability logits eta_true(v)
        base_bio = 0.70 * (z_gene @ c_base).astype(np.float32)
        direct_eff = np.zeros(self.num_genes, dtype=np.float32)
        for s, d, r, a, sg, bt in zip(all_src, all_dst, all_rel, all_anc, all_sign, all_beta):
            if d < self.num_genes:
                if r == REL_GENE_TISSUE:
                    w = 1.25 if a == ANC_SAS else 0.70
                    direct_eff[d] += sg * bt * w
                elif r == REL_GENE_DISEASE:
                    direct_eff[d] += sg * bt * 0.45
        ppi_eff = np.zeros(self.num_genes, dtype=np.float32)
        ppi_deg = np.zeros(self.num_genes, dtype=np.float32)
        gg_mask = all_rel == REL_GENE_GENE
        for s, d, sg, bt in zip(all_src[gg_mask], all_dst[gg_mask], all_sign[gg_mask], all_beta[gg_mask]):
            ppi_eff[d] += sg * bt * (base_bio[s] + 0.15 * direct_eff[s])
            ppi_deg[d] += 1.0
        ppi_eff /= np.maximum(np.sqrt(ppi_deg), 1.0)

        noise = self.rng.normal(0.0, float(self.cfg.get("oracle_noise_std", 0.15)), self.num_genes).astype(np.float32)
        raw_logit = base_bio + 0.65 * direct_eff + 0.25 * ppi_eff + noise
        target_prev = float(self.cfg.get("viability_target_prev", 0.42))
        thresh = fit_quantile_threshold(raw_logit, self.tr_fit, 1.0 - target_prev)
        self.label_threshold = thresh
        self.true_logit = (raw_logit - thresh).astype(np.float32)
        self.true_label = (self.true_logit >= 0.0).astype(np.int64)

        # MNAR edge hiding (~50% of SAS & tissue_context regulatory edges)
        deg = np.bincount(all_dst, minlength=self.num_nodes).astype(np.float32)
        deg_norm = np.clip(deg / max(float(np.percentile(deg[:self.num_genes], 95)), 1.0), 0.0, 1.0)
        hide_sas = float(self.cfg.get("hide_sas_rate", 0.62))
        hide_eur_t = float(self.cfg.get("hide_eur_tissue_rate", 0.36))
        low_deg_boost = float(self.cfg.get("hide_low_deg_boost", 0.18))

        is_hidden = np.zeros(self.num_full_edges, dtype=bool)
        for i in range(self.num_full_edges):
            if all_force_hide[i] == -1:
                is_hidden[i] = False
                continue
            if all_force_hide[i] == 1:
                is_hidden[i] = True
                continue
            r, a, d = all_rel[i], all_anc[i], all_dst[i]
            if r == REL_GENE_TISSUE or a == ANC_SAS:
                base_p = hide_sas if a == ANC_SAS else hide_eur_t
                if r == REL_GENE_DISEASE:
                    base_p *= 0.40
                elif r == REL_GENE_GENE:
                    base_p *= 0.25
                p_hide = float(np.clip(base_p + low_deg_boost * (1.0 - deg_norm[d]), 0.05, 0.90))
                is_hidden[i] = self.rng.random() < p_hide

        # Also keep ~30% of train force-hidden witnesses revealed in G_0 so the offline
        # world model sees authentic high-beta SAS examples inside G_0 during replay training,
        # while keeping cal_genes and cand_genes strictly symmetric (0% revealed) at t=0.
        train_set = set(int(g) for g in self.train_genes)
        for i in range(self.num_full_edges):
            if all_force_hide[i] == 1 and int(all_dst[i]) in train_set and self.rng.random() < 0.30:
                is_hidden[i] = False

        self.all_force_hide = all_force_hide
        self.all_is_witness = all_is_witness
        self.is_hidden_0 = is_hidden.copy()
        self.obs_edges_0 = self.full_edges.subset(~is_hidden)
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))

        # Recompute observed degree feature from G_0 ONLY, scaled strictly on tr_fit (zero leakage!)
        obs_deg = np.bincount(self.obs_edges_0.dst, minlength=self.num_nodes).astype(np.float32)
        self.node_features[:, self.feature_dim - 1], self.obs_deg_scale = fit_apply_log1p_max_scale(
            obs_deg, self.tr_fit
        )
        self.summary_mask_feat_cols: Tuple[int, ...] = (self.feature_dim - 1,)

        sas_or_t = (all_rel == REL_GENE_TISSUE) | (all_anc == ANC_SAS)
        self.hidden_fraction_sas_tissue = float(is_hidden[sas_or_t].mean())

        # Build oracle pool U_0: hidden gene_tissue_reg edges incident to candidate genes + null pairs
        hidden_idx = np.where(is_hidden)[0]
        cand_hidden_idx = np.array(
            [i for i in hidden_idx if int(all_dst[i]) in cand_set and int(all_rel[i]) == REL_GENE_TISSUE],
            dtype=np.int64,
        )
        # Note: ALSO compute full reference using ONLY cand_hidden_idx (so 100% queryable pool!)
        self.full_cand_hidden_edges = self.full_edges.subset(cand_hidden_idx)
        self.all_hidden_edges = self.full_edges.subset(hidden_idx)

        q_src, q_dst, q_rel, q_anc = [], [], [], []
        q_outcome, q_beta, q_witness, q_prior = [], [], [], []
        pool_keys = set()

        for i in cand_hidden_idx:
            s, d, r, a = int(all_src[i]), int(all_dst[i]), int(all_rel[i]), int(all_anc[i])
            pool_keys.add((s, d, r, a))
            q_src.append(s); q_dst.append(d); q_rel.append(r); q_anc.append(a)
            q_outcome.append(1 if all_sign[i] > 0 else -1)
            q_beta.append(float(all_beta[i]))
            q_witness.append(bool(all_is_witness[i]))
            q_prior.append(0.0)

        # Add null edges (outcome = 0) with genuinely weak latent |raw_effect| (learnable via bilinear compatibility!)
        null_ratio = float(self.cfg.get("null_pool_ratio", 0.35))
        n_null = int(round(len(q_src) * null_ratio / max(1.0 - null_ratio, 0.1)))
        null_added = 0
        attempts = 0
        while null_added < n_null and attempts < n_null * 30:
            attempts += 1
            g = int(self.rng.choice(self.cand_genes))
            t_id = int(self.rng.integers(self.tissue_offset, self.disease_offset))
            a = int(self.node_ancestry[t_id])
            key = (t_id, g, REL_GENE_TISSUE, a)
            if key in used_keys or key in pool_keys:
                continue
            compat = abs(float(gt_raw_mat[t_id - self.tissue_offset, g] + (0.80 * sas_bias_g[g] if a == ANC_SAS else 0.0)))
            if compat > 0.65:
                continue
            pool_keys.add(key)
            q_src.append(t_id); q_dst.append(g); q_rel.append(REL_GENE_TISSUE); q_anc.append(a)
            q_outcome.append(0)
            q_beta.append(0.0)
            q_witness.append(False)
            q_prior.append(0.0)
            null_added += 1

        n_q = len(q_src)
        perm = self.rng.permutation(n_q)
        self._q_src = np.array(q_src, dtype=np.int64)[perm]
        self._q_dst = np.array(q_dst, dtype=np.int64)[perm]
        self._q_rel = np.array(q_rel, dtype=np.int64)[perm]
        self._q_anc = np.array(q_anc, dtype=np.int64)[perm]
        self._q_prior = np.array(q_prior, dtype=np.float32)[perm]
        self._oracle_outcome = np.array(q_outcome, dtype=np.int64)[perm]
        self._oracle_beta = np.array(q_beta, dtype=np.float32)[perm]
        self._oracle_is_witness = np.array(q_witness, dtype=bool)[perm]
        self._queried_mask = np.zeros(n_q, dtype=bool)
        self.round_idx = 0

        self.assert_no_leakage()

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)
        self.round_idx = 0
        self.assert_no_leakage()

    def assert_no_leakage(self) -> None:
        if len(self.tr_val) > 0:
            verify_oracle_integrity(
                self,
                train_fit_genes=self.tr_fit,
                val_genes=self.tr_val,
                context="SyntheticConflictOracle",
            )
        else:
            verify_oracle_integrity(self, context="SyntheticConflictOracle")

    def get_unmeasured_queries(self) -> QueryPoolMetadata:
        idx = np.where(~self._queried_mask)[0]
        return QueryPoolMetadata(
            query_id=idx.astype(np.int64),
            src=self._q_src[idx].copy(),
            dst=self._q_dst[idx].copy(),
            rel_type=self._q_rel[idx].copy(),
            ancestry=self._q_anc[idx].copy(),
            prior_strength=self._q_prior[idx].copy(),
        )

    def get_full_reference_edges(self) -> EdgeArray:
        return self.obs_edges_0.concat(self.full_cand_hidden_edges)

    def query(self, query_ids: np.ndarray) -> Tuple[EdgeArray, dict]:
        query_ids = np.asarray(query_ids, dtype=np.int64)
        if len(np.unique(query_ids)) != len(query_ids):
            raise AssertionError("Duplicate query_ids in batch!")
        if np.any(self._queried_mask[query_ids]):
            raise AssertionError("Attempted to re-query already revealed edge!")

        self._queried_mask[query_ids] = True
        outcomes = self._oracle_outcome[query_ids]
        betas = self._oracle_beta[query_ids]
        witnesses = self._oracle_is_witness[query_ids]

        non_null = outcomes != 0
        new_edges = EdgeArray(
            src=self._q_src[query_ids[non_null]].copy(),
            dst=self._q_dst[query_ids[non_null]].copy(),
            rel_type=self._q_rel[query_ids[non_null]].copy(),
            ancestry=self._q_anc[query_ids[non_null]].copy(),
            sign=outcomes[non_null].astype(np.float32),
            beta=betas[non_null].astype(np.float32),
        )
        self.obs_edges = self.obs_edges.concat(new_edges)
        self.round_idx += 1
        self.assert_no_leakage()

        info = {
            "num_queried": int(len(query_ids)),
            "num_revealed_non_null": int(non_null.sum()),
            "num_null": int((~non_null).sum()),
            "num_flip_witnesses": int(witnesses.sum()),
            "outcomes": outcomes.copy(),
            "betas": betas.copy(),
            "is_witness": witnesses.copy(),
            "dst_genes": self._q_dst[query_ids].copy(),
        }
        return new_edges, info

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "num_nodes": self.num_nodes,
            "num_genes": self.num_genes,
            "num_tissues": self.num_tissues,
            "num_diseases": self.num_diseases,
            "num_full_edges": len(self.full_edges),
            "num_obs_edges_0": len(self.obs_edges_0),
            "num_oracle_pool_0": int(len(self._q_src)),
            "num_oracle_non_null": int((self._oracle_outcome != 0).sum()),
            "num_oracle_null": int((self._oracle_outcome == 0).sum()),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_conflict_genes_cand": int(len(self.conflict_genes)),
            "hidden_fraction_sas_tissue": round(self.hidden_fraction_sas_tissue, 4),
            "viability_prevalence": round(float(self.true_label.mean()), 4),
            "candidate_viability_prevalence": round(float(self.true_label[self.cand_genes].mean()), 4),
            "cal_viability_prevalence": round(float(self.true_label[self.cal_genes].mean()), 4),
        }
