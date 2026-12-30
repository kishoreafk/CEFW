"""Stage 3 Real-World Open-Data Proxy Replay Environment (T2D).

Uses real open-access biomedical tables from:
  - Open Targets 26.09 -> 26.12 T2D target associations (ot_t2d_2609_2612_merged.parquet)
  - eQTL Catalogue Release 8 SuSiE high-PIP uncollapsed multi-edges across 8 T2D tissues
    (eqtl_r8_highpip_edges.parquet)
  - Pan-UKBB EUR / CSA gene-level T2D evidence (pan_ukbb_t2d_gene_eur_csa.parquet)
    — explicitly clips the 31 negative csa_missing_frac outliers to [0, 1] before z-scoring!
  - gnomAD v4.1 gene constraint metrics (gnomad_v41_primekg_genes.parquet)
  - Optional gene-gene interactions from Open Targets 26.09/output/interaction/ (if reachable),
    otherwise falls back cleanly to observed-only co-tissue/shared-variant gene-gene edges
    derived strictly from G_0 (zero leakage of held-out tissues or CSA!).

Held-out Oracle Pool U_0:
  - 4 held-out eQTL r8 tissues: adipose_visceral, pancreas, liver, PISA_islet
  - Pan-UKBB CSA gene-level signed evidence edges
  - Real null (gene, heldout_tissue) pairs with no high-PIP SuSiE credible set
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from cefw_act.data.split_verifier import (
    assert_unique_keys,
    deduplicate_by_key,
    verify_oracle_integrity,
)
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    ANC_SAS,
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    QueryPoolMetadata,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)


OBS_TISSUES_DEFAULT = [
    "QTD000116_GTEx_v10_adipose",
    "QTD000356_GTEx_v10_blood",
    "QTD000090_FUSION_adipose",
    "QTD000554_van_de_Bunt_islet",
]

HELDOUT_TISSUES_DEFAULT = [
    "QTD000121_GTEx_v10_adipose_visceral",
    "QTD000296_GTEx_v10_pancreas",
    "QTD000266_GTEx_v10_liver",
    "QTD000574_PISA_islet",
]


def _zscore_cols(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return np.clip((x - mu) / sd, -6.0, 6.0).astype(np.float32)


class RealT2DProxyReplayOracle:
    """Closed-loop T2D tissue/ancestry replay oracle built from verified open Parquet overlays."""

    def __init__(
        self,
        overlay_dir: str | Path,
        seed: int = 42,
        max_genes: int = 3200,
        num_candidates: int = 500,
        num_cal_genes: int = 500,
        obs_tissues: Optional[List[str]] = None,
        heldout_tissues: Optional[List[str]] = None,
        interaction_parquet: Optional[str | Path] = None,
    ):
        self.overlay_dir = Path(overlay_dir)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.obs_tissues = list(obs_tissues or OBS_TISSUES_DEFAULT)
        self.heldout_tissues = list(heldout_tissues or HELDOUT_TISSUES_DEFAULT)
        self.all_tissues = self.obs_tissues + self.heldout_tissues
        self.num_candidates = int(num_candidates)
        self.num_cal_genes = int(num_cal_genes)
        self.max_genes = int(max_genes)
        self.interaction_parquet = Path(interaction_parquet) if interaction_parquet else None
        self._build()

    def _build(self) -> None:
        ot = deduplicate_by_key(
            pl.read_parquet(self.overlay_dir / "ot_t2d_2609_2612_merged.parquet"),
            "targetId",
            sort_by=["targetId", "score_2612", "score_2609"],
            descending=[False, True, True],
            name="ot_t2d",
        )
        eq = pl.read_parquet(self.overlay_dir / "eqtl_r8_highpip_edges.parquet")
        pan = deduplicate_by_key(
            pl.read_parquet(self.overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet"),
            "gene_id",
            name="pan_ukbb_t2d",
        )
        gn = pl.read_parquet(self.overlay_dir / "gnomad_v41_primekg_genes.parquet")

        # Clip the 31 negative csa_missing_frac outliers to [0, 1] before z-scoring!
        n_neg_csa = int((pan["csa_missing_frac"] < 0).sum())
        n_gt1_csa = int((pan["csa_missing_frac"] > 1).sum())
        pan = pan.with_columns(pl.col("csa_missing_frac").clip(0.0, 1.0).alias("csa_missing_frac"))
        self.clipped_csa_outliers = {"lt_0": n_neg_csa, "gt_1": n_gt1_csa}

        # Deduplicate gnomAD by Ensembl gene_id
        gn_ens = gn.filter(pl.col("gene_id").str.starts_with("ENSG")).unique(subset=["gene_id"], keep="first")

        # Keep genes present in Open Targets 26.09/26.12 AND eQTL r8 AND Pan-UKBB
        common_ids = sorted(
            set(ot["targetId"].to_list())
            & set(eq["gene_id"].to_list())
            & set(pan["gene_id"].to_list())
        )
        # Keep genes that also have gnomAD v4.1 metrics when possible
        gn_set = set(gn_ens["gene_id"].to_list())
        common_with_gn = [g for g in common_ids if g in gn_set]
        if len(common_with_gn) >= 2000:
            common_ids = common_with_gn

        # Prioritize informative genes with real eQTL multi-tissue presence + OT 26.09/26.12 coverage
        eq_counts = eq.filter(pl.col("gene_id").is_in(common_ids)).group_by("gene_id").agg(
            pl.col("tissue").n_unique().alias("nt"),
            pl.len().alias("ne"),
        )
        ot_sub = ot.filter(pl.col("targetId").is_in(common_ids)).select(
            ["targetId", "symbol", "score_2609", "score_2612", "delta", "gwas_cs_2612", "chembl_2612", "genetic_2612"]
        )
        assert_unique_keys(ot_sub, "targetId", name="ot_sub_t2d")
        assert_unique_keys(eq_counts, "gene_id", name="eq_counts_t2d")
        assert_unique_keys(pan, "gene_id", name="pan_t2d")
        assert_unique_keys(gn_ens, "gene_id", name="gn_ens_t2d")
        joined_meta = (
            ot_sub.join(eq_counts, left_on="targetId", right_on="gene_id", how="inner")
            .join(pan, left_on="targetId", right_on="gene_id", how="inner")
            .join(gn_ens.drop("gene"), left_on="targetId", right_on="gene_id", how="left")
            .sort(["nt", "score_2612", "ne"], descending=[True, True, True])
        )
        assert_unique_keys(joined_meta, "targetId", name="joined_meta_t2d")
        if len(joined_meta) > self.max_genes:
            # Take mix: top multi-tissue genes + stratified sample of newly added 26.12 targets
            new_2612 = joined_meta.filter((pl.col("score_2609").fill_null(0.0) == 0.0) & (pl.col("score_2612") > 0.0))
            rest = joined_meta.filter(~((pl.col("score_2609").fill_null(0.0) == 0.0) & (pl.col("score_2612") > 0.0)))
            keep_rest = max(self.max_genes - len(new_2612), 1000)
            joined_meta = pl.concat([rest.head(keep_rest), new_2612.head(self.max_genes - keep_rest)])

        self.gene_ids = joined_meta["targetId"].to_list()
        self.gene_symbols = joined_meta["symbol"].to_list()
        self.num_genes = len(self.gene_ids)
        self.gene_to_idx = universe.gene_to_idx
        gene_to_idx = self.gene_to_idx

        # Nodes: [genes | 8 eQTL r8 tissues | EUR_panel, CSA_panel, T2D_disease]
        self.num_tissues = len(self.all_tissues)
        self.num_anc_panels = 2
        self.tissue_offset = self.num_genes
        self.eur_panel_id = self.num_genes + self.num_tissues
        self.csa_panel_id = self.eur_panel_id + 1
        self.disease_offset = self.eur_panel_id
        self.num_nodes = self.num_genes + self.num_tissues + 3  # + EUR, CSA, T2D_node
        self.t2d_node_id = self.num_nodes - 1

        tissue_to_nid = {t: self.tissue_offset + i for i, t in enumerate(self.all_tissues)}

        self.node_type = np.zeros(self.num_nodes, dtype=np.int64)
        self.node_type[self.tissue_offset:self.disease_offset] = NODE_TISSUE
        self.node_type[self.disease_offset:] = NODE_DISEASE

        # Observable ancestry tag: mark genes with high CSA coverage vs depleted (median split on clipped csa_missing_frac)
        csa_miss = np.nan_to_num(joined_meta["csa_missing_frac"].to_numpy().astype(np.float32), nan=1.0)
        csa_miss = np.clip(csa_miss, 0.0, 1.0)
        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        # Genes with low csa_missing_frac (richer CSA evidence) = 1; depleted = 0 (for MVCP group audit!)
        self.node_ancestry[:self.num_genes] = (csa_miss <= float(np.median(csa_miss))).astype(np.int64)
        # Mark held-out CSA panel node as SAS/CSA=1
        self.node_ancestry[self.csa_panel_id] = ANC_SAS
        # Mark held-out tissues with mixed panel tags (PISA islet / pancreas / liver / visceral)
        for t in self.heldout_tissues:
            if "islet" in t or "pancreas" in t:
                self.node_ancestry[tissue_to_nid[t]] = ANC_SAS

        # Labels: REAL Open Targets 26.09 (train) vs 26.12 (eval — tracks temporal discovery!)
        score_2609 = np.nan_to_num(joined_meta["score_2609"].to_numpy().astype(np.float32), nan=0.0)
        score_2612 = np.nan_to_num(joined_meta["score_2612"].to_numpy().astype(np.float32), nan=0.0)
        self.score_2609 = score_2609
        self.score_2612 = score_2612
        self.is_new_2612 = (score_2609 == 0.0) & (score_2612 > 0.0)
        self.has_chembl_2612 = np.nan_to_num(joined_meta["chembl_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
        self.has_gwas_cs_2612 = np.nan_to_num(joined_meta["gwas_cs_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0

        # Binary target viability threshold: top 35% of OT 26.12 T2D overall association score
        thr = float(np.quantile(score_2612, 0.65))
        self.true_label = (score_2612 >= thr).astype(np.int64)
        self.label_2609 = (score_2609 >= float(np.quantile(score_2609, 0.65))).astype(np.int64)

        # Observable node features (STRICTLY gnomAD + Pan-UKBB EUR + clipped csa_missing_frac + node type + obs deg)
        # ZERO 26.12 leakage, ZERO CSA beta leakage, ZERO held-out tissue leakage!
        gn_cols = ["lof.oe", "lof.pLI", "lof.pNull", "lof.pRec", "lof.oe_ci.upper", "lof.z_score", "mis.oe", "mis.oe_ci.upper", "mis.z_score"]
        eur_cols = ["n_vars_eur", "csa_missing_frac", "max_nlp_eur", "mean_nlp_eur", "n_sig_eur_1e3", "eur_lead_beta", "eur_lead_se", "eur_lead_af_case"]
        feat_raw = np.column_stack([joined_meta[c].to_numpy().astype(np.float32) for c in (gn_cols + eur_cols)])
        feat_z = _zscore_cols(feat_raw)

        # Append node-type one-hot (3), ancestry tag (1), obs log-deg placeholder (1) = 5 extra dims
        # STRICT ZERO LEAKAGE: neither score_2609 (defines label_2609) nor score_2612 is placed in node_features!
        self.feature_dim = feat_z.shape[1] + 5
        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        self.node_features[:self.num_genes, :feat_z.shape[1]] = feat_z
        # Give each tissue/panel node a neutral small-norm prior vector matching observed mean-gene scale
        t_rng = np.random.default_rng(self.seed + 777)
        self.node_features[self.tissue_offset:, :feat_z.shape[1]] = t_rng.normal(0.0, 0.15, (self.num_nodes - self.tissue_offset, feat_z.shape[1])).astype(np.float32)
        for i in range(self.num_nodes):
            nt = self.node_type[i]
            self.node_features[i, feat_z.shape[1] + nt] = 1.0
            self.node_features[i, feat_z.shape[1] + 3] = float(self.node_ancestry[i])

        # Aggregate real eQTL Catalogue r8 SuSiE high-PIP edges per (gene, tissue)
        eq_f = eq.filter(pl.col("gene_id").is_in(self.gene_ids))
        eq_agg = eq_f.group_by(["gene_id", "tissue"]).agg([
            pl.col("beta").mean().alias("mean_beta"),
            pl.col("se").mean().alias("mean_se"),
            pl.col("pip").max().alias("max_pip"),
            pl.len().alias("n_cs"),
        ])

        obs_src, obs_dst, obs_rel, obs_anc, obs_sign, obs_beta = [], [], [], [], [], []
        hid_src, hid_dst, hid_rel, hid_anc, hid_sign, hid_beta = [], [], [], [], [], []
        obs_t_set = set(self.obs_tissues)
        hid_t_set = set(self.heldout_tissues)
        obs_gene_net: Dict[int, float] = {}
        hid_edge_keys = set()
        obs_edge_keys = set()

        for row in eq_agg.iter_rows(named=True):
            gid = gene_to_idx[row["gene_id"]]
            t_name = row["tissue"]
            tid = tissue_to_nid[t_name]
            mb = float(row["mean_beta"])
            mse = max(float(row["mean_se"]), 0.05)
            sgn = 1.0 if mb >= 0.0 else -1.0
            # Effect strength weighted by PIP and precision (bounded realistic beta)
            bt = float(np.clip(abs(mb) * (0.5 + 0.5 * float(row["max_pip"])) + 0.1 * abs(mb / mse), 0.10, 3.0))
            anc = int(self.node_ancestry[tid])
            if t_name in obs_t_set:
                obs_src.append(tid); obs_dst.append(gid); obs_rel.append(REL_GENE_TISSUE)
                obs_anc.append(anc); obs_sign.append(sgn); obs_beta.append(bt)
                obs_gene_net[gid] = obs_gene_net.get(gid, 0.0) + sgn * bt
                obs_edge_keys.add((tid, gid, REL_GENE_TISSUE, anc))
            elif t_name in hid_t_set:
                hid_src.append(tid); hid_dst.append(gid); hid_rel.append(REL_GENE_TISSUE)
                hid_anc.append(anc); hid_sign.append(sgn); hid_beta.append(bt)
                hid_edge_keys.add((tid, gid, REL_GENE_TISSUE, anc))

        # Pan-UKBB EUR gene-level signed evidence in G_0; CSA gene-level signed evidence held out in U_0!
        sh_eur_b = np.nan_to_num(joined_meta["sh_eur_beta"].to_numpy().astype(np.float32), nan=0.0)
        sh_eur_se = np.maximum(np.nan_to_num(joined_meta["sh_eur_se"].to_numpy().astype(np.float32), nan=1.0), 0.05)
        sh_csa_b = np.nan_to_num(joined_meta["sh_csa_beta"].to_numpy().astype(np.float32), nan=0.0)
        sh_csa_se = np.maximum(np.nan_to_num(joined_meta["sh_csa_se"].to_numpy().astype(np.float32), nan=1.0), 0.05)
        sh_conflict = np.nan_to_num(joined_meta["sh_eur_csa_sign_conflict"].to_numpy().astype(np.int64), nan=0)

        for gid in range(self.num_genes):
            eb = float(sh_eur_b[gid])
            if abs(eb) > 1e-6:
                esg = 1.0 if eb >= 0 else -1.0
                ebt = float(np.clip(abs(eb) * 2.0 + 0.1 * abs(eb / sh_eur_se[gid]), 0.10, 2.5))
                obs_src.append(self.eur_panel_id); obs_dst.append(gid); obs_rel.append(REL_GENE_DISEASE)
                obs_anc.append(ANC_EUR); obs_sign.append(esg); obs_beta.append(ebt)
                obs_gene_net[gid] = obs_gene_net.get(gid, 0.0) + esg * ebt
                obs_edge_keys.add((self.eur_panel_id, gid, REL_GENE_DISEASE, ANC_EUR))

            cb = float(sh_csa_b[gid])
            if abs(cb) > 1e-6:
                csg = 1.0 if cb >= 0 else -1.0
                cbt = float(np.clip(abs(cb) * 2.0 + 0.1 * abs(cb / sh_csa_se[gid]), 0.10, 2.5))
                hid_src.append(self.csa_panel_id); hid_dst.append(gid); hid_rel.append(REL_GENE_DISEASE)
                hid_anc.append(ANC_SAS); hid_sign.append(csg); hid_beta.append(cbt)
                hid_edge_keys.add((self.csa_panel_id, gid, REL_GENE_DISEASE, ANC_SAS))

        # Gene-gene interaction edges (real OT 26.09 interaction parquet if supplied, else observed-only co-tissue/shared-var!)
        self.gene_gene_source = "observed_eqtl_shared_variant_coreg"
        gg_added = 0
        if self.interaction_parquet is not None and self.interaction_parquet.exists():
            inter = pl.read_parquet(self.interaction_parquet)
            cols = inter.columns
            if "targetA" in cols and "targetB" in cols:
                inter_f = inter.filter(
                    pl.col("targetA").is_in(self.gene_ids) & pl.col("targetB").is_in(self.gene_ids)
                )
                if "scoring" in cols:
                    inter_f = inter_f.sort("scoring", descending=True)
                inter_f = inter_f.head(15000)
                for r in inter_f.iter_rows(named=True):
                    a_id = gene_to_idx[r["targetA"]]
                    b_id = gene_to_idx[r["targetB"]]
                    if a_id == b_id:
                        continue
                    sc = float(r.get("scoring") or 0.5)
                    obs_src.append(a_id); obs_dst.append(b_id); obs_rel.append(REL_GENE_GENE)
                    obs_anc.append(ANC_EUR); obs_sign.append(1.0); obs_beta.append(float(np.clip(sc, 0.15, 1.5)))
                    gg_added += 1
                self.gene_gene_source = f"open_targets_2609_interaction ({gg_added} edges)"

        if gg_added == 0:
            # Build strictly OBSERVED-only gene-gene edges via shared lead eQTL variants in obs_tissues
            eq_obs = eq_f.filter(pl.col("tissue").is_in(self.obs_tissues)).select(["gene_id", "variant", "beta"])
            by_var = eq_obs.group_by("variant").agg(
                pl.col("gene_id").alias("genes"),
                pl.col("beta").alias("betas"),
            ).filter(pl.col("genes").list.len() >= 2)
            gg_seen = set()
            for r in by_var.iter_rows(named=True):
                gs = r["genes"]; bs = r["betas"]
                if len(gs) > 12:
                    continue
                for i in range(len(gs)):
                    for j in range(i + 1, len(gs)):
                        ga = gene_to_idx[gs[i]]; gb = gene_to_idx[gs[j]]
                        if ga == gb:
                            continue
                        key = (min(ga, gb), max(ga, gb))
                        if key in gg_seen:
                            continue
                        gg_seen.add(key)
                        sg = 1.0 if (bs[i] * bs[j]) >= 0 else -1.0
                        obs_src.extend([ga, gb]); obs_dst.extend([gb, ga])
                        obs_rel.extend([REL_GENE_GENE, REL_GENE_GENE])
                        obs_anc.extend([ANC_EUR, ANC_EUR])
                        obs_sign.extend([sg, sg])
                        obs_beta.extend([0.5, 0.5])
                        gg_added += 2
                        if gg_added >= 12000:
                            break
                    if gg_added >= 12000:
                        break
                if gg_added >= 12000:
                    break
            self.gene_gene_source = f"observed_eqtl_shared_variant_coreg ({gg_added} edges)"

        self.obs_edges_0 = EdgeArray(
            np.array(obs_src, dtype=np.int64),
            np.array(obs_dst, dtype=np.int64),
            np.array(obs_rel, dtype=np.int64),
            np.array(obs_anc, dtype=np.int64),
            np.array(obs_sign, dtype=np.float32),
            np.array(obs_beta, dtype=np.float32),
        )
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))

        # Compute observed node degree feature from G_0 ONLY
        obs_deg = np.bincount(self.obs_edges_0.dst, minlength=self.num_nodes).astype(np.float32)
        self.node_features[:, feat_z.shape[1] + 4] = np.log1p(obs_deg) / max(float(np.log1p(obs_deg).max()), 1.0)

        # Split genes symmetrically into train / cal / cand (ensuring real held-out tissue conflicts in cand & cal!)
        g_perm = self.rng.permutation(self.num_genes)
        self.cand_genes = np.sort(g_perm[:self.num_candidates].astype(np.int64))
        self.cal_genes = np.sort(g_perm[self.num_candidates:self.num_candidates + self.num_cal_genes].astype(np.int64))
        self.train_genes = np.sort(g_perm[self.num_candidates + self.num_cal_genes:].astype(np.int64))
        cand_set = set(int(g) for g in self.cand_genes)

        # Build candidate-incident real hidden oracle pool U_0 (held-out tissues + Pan-UKBB CSA + null pairs)
        cand_hid_mask = np.array([int(d) in cand_set for d in hid_dst], dtype=bool)
        hid_src_arr = np.array(hid_src, dtype=np.int64)
        hid_dst_arr = np.array(hid_dst, dtype=np.int64)
        hid_rel_arr = np.array(hid_rel, dtype=np.int64)
        hid_anc_arr = np.array(hid_anc, dtype=np.int64)
        hid_sign_arr = np.array(hid_sign, dtype=np.float32)
        hid_beta_arr = np.array(hid_beta, dtype=np.float32)

        self.full_cand_hidden_edges = EdgeArray(
            hid_src_arr[cand_hid_mask], hid_dst_arr[cand_hid_mask], hid_rel_arr[cand_hid_mask],
            hid_anc_arr[cand_hid_mask], hid_sign_arr[cand_hid_mask], hid_beta_arr[cand_hid_mask],
        )

        # Real flip witnesses: held-out edge sign OPPOSES observed G_0 polarity (or real EUR/CSA sign conflict!)
        q_src, q_dst, q_rel, q_anc, q_out, q_beta, q_wit = [], [], [], [], [], [], []
        for s, d, r, a, sg, bt in zip(
            self.full_cand_hidden_edges.src, self.full_cand_hidden_edges.dst,
            self.full_cand_hidden_edges.rel_type, self.full_cand_hidden_edges.ancestry,
            self.full_cand_hidden_edges.sign, self.full_cand_hidden_edges.beta,
        ):
            net_obs = obs_gene_net.get(int(d), 0.0)
            if int(r) == REL_GENE_DISEASE and int(s) == self.csa_panel_id:
                is_w = bool((sh_conflict[int(d)] == 1) and (bt >= 0.35))
            else:
                is_w = bool((net_obs != 0.0) and (sg * net_obs < 0.0) and (bt >= 0.35))
            q_src.append(int(s)); q_dst.append(int(d)); q_rel.append(int(r)); q_anc.append(int(a))
            q_out.append(1 if sg >= 0 else -1)
            q_beta.append(float(bt))
            q_wit.append(is_w)

        # Add real null (gene, heldout_tissue) pairs (no high-PIP SuSiE credible set observed in that tissue)
        n_null = int(round(len(q_src) * 0.30))
        null_added = 0
        attempts = 0
        used_q = set(zip(q_src, q_dst, q_rel, q_anc))
        while null_added < n_null and attempts < n_null * 20:
            attempts += 1
            g = int(self.rng.choice(self.cand_genes))
            t_name = self.heldout_tissues[int(self.rng.integers(0, len(self.heldout_tissues)))]
            tid = tissue_to_nid[t_name]
            a = int(self.node_ancestry[tid])
            key = (tid, g, REL_GENE_TISSUE, a)
            if key in used_q or key in obs_edge_keys or key in hid_edge_keys:
                continue
            used_q.add(key)
            q_src.append(tid); q_dst.append(g); q_rel.append(REL_GENE_TISSUE); q_anc.append(a)
            q_out.append(0); q_beta.append(0.0); q_wit.append(False)
            null_added += 1

        # Also store held-out tissue observations on train/cal ONLY for post-hoc evaluation? NO — strictly excluded from G_0!
        perm = self.rng.permutation(len(q_src))
        self._q_src = np.array(q_src, dtype=np.int64)[perm]
        self._q_dst = np.array(q_dst, dtype=np.int64)[perm]
        self._q_rel = np.array(q_rel, dtype=np.int64)[perm]
        self._q_anc = np.array(q_anc, dtype=np.int64)[perm]
        self._q_prior = np.zeros(len(q_src), dtype=np.float32)
        self._oracle_outcome = np.array(q_out, dtype=np.int64)[perm]
        self._oracle_beta = np.array(q_beta, dtype=np.float32)[perm]
        self._oracle_is_witness = np.array(q_wit, dtype=bool)[perm]
        self._queried_mask = np.zeros(len(q_src), dtype=bool)
        self.round_idx = 0

        # Refresh tissue node features as average of connected observed G_0 genes (zero leakage!)
        for tid in range(self.tissue_offset, self.disease_offset):
            m = (self.obs_edges_0.src == tid) & (self.obs_edges_0.dst < self.num_genes)
            if m.sum() > 0:
                self.node_features[tid, :feat_z.shape[1]] = self.node_features[self.obs_edges_0.dst[m], :feat_z.shape[1]].mean(axis=0)
        # EUR panel summary from observed G_0
        m_eur = (self.obs_edges_0.src == self.eur_panel_id) & (self.obs_edges_0.dst < self.num_genes)
        if m_eur.sum() > 0:
            self.node_features[self.eur_panel_id, :feat_z.shape[1]] = self.node_features[self.obs_edges_0.dst[m_eur], :feat_z.shape[1]].mean(axis=0)

        self.assert_no_leakage()

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)
        self.round_idx = 0
        self.assert_no_leakage()

    def assert_no_leakage(self) -> None:
        verify_oracle_integrity(self, context="RealT2DProxyReplayOracle")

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
        outs = self._oracle_outcome[query_ids]
        betas = self._oracle_beta[query_ids]
        wits = self._oracle_is_witness[query_ids]
        nn = outs != 0
        new_edges = EdgeArray(
            src=self._q_src[query_ids[nn]].copy(),
            dst=self._q_dst[query_ids[nn]].copy(),
            rel_type=self._q_rel[query_ids[nn]].copy(),
            ancestry=self._q_anc[query_ids[nn]].copy(),
            sign=outs[nn].astype(np.float32),
            beta=betas[nn].astype(np.float32),
        )
        self.obs_edges = self.obs_edges.concat(new_edges)
        self.round_idx += 1
        self.assert_no_leakage()
        return new_edges, {
            "num_queried": int(len(query_ids)),
            "num_revealed_non_null": int(nn.sum()),
            "num_null": int((~nn).sum()),
            "num_flip_witnesses": int(wits.sum()),
            "outcomes": outs.copy(),
            "betas": betas.copy(),
            "is_witness": wits.copy(),
            "dst_genes": self._q_dst[query_ids].copy(),
        }

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "num_nodes": self.num_nodes,
            "num_genes": self.num_genes,
            "num_tissues": self.num_tissues,
            "obs_tissues": self.obs_tissues,
            "heldout_tissues": self.heldout_tissues,
            "gene_gene_source": self.gene_gene_source,
            "clipped_csa_outliers": self.clipped_csa_outliers,
            "num_obs_edges_0": len(self.obs_edges_0),
            "num_oracle_pool_0": int(len(self._q_src)),
            "num_oracle_non_null": int((self._oracle_outcome != 0).sum()),
            "num_oracle_null": int((self._oracle_outcome == 0).sum()),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_new_2612_targets": int(self.is_new_2612.sum()),
            "num_chembl_2612": int(self.has_chembl_2612.sum()),
            "num_gwas_cs_2612": int(self.has_gwas_cs_2612.sum()),
        }
