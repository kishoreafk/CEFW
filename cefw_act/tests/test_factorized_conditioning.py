"""Unit tests for factorized shared-base conditioning, observed-support freezing, and multi-relation replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES, RealADv4Oracle, RealT2Dv4Oracle
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    ANC_SAS,
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
    SyntheticConflictOracle,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTScorer,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    outcome_val_to_idx,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.factorized import compute_observed_support
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.scripts.run_g2_g3_surgical import audit_u0_per_study

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cefw_act/cache"


def _make_anc0_only_graph(seed: int = 7, num_genes: int = 40, num_tissues: int = 6, feat_dim: int = 12):
    rng = np.random.default_rng(seed)
    num_nodes = num_genes + num_tissues
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_type[num_genes:] = NODE_TISSUE
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []
    # Causal eQTL edges strictly with anc = 0
    for g in range(num_genes):
        for t in rng.choice(num_tissues, size=2, replace=False):
            srcs.append(num_genes + int(t))
            dsts.append(g)
            rels.append(REL_GENE_TISSUE)
            ancs.append(ANC_EUR)
            signs.append(float(rng.choice([-1.0, 1.0])))
            betas.append(float(rng.uniform(0.3, 1.5)))
    # Structural PPI edges strictly with anc = 0
    for _ in range(num_genes):
        a, b = rng.choice(num_genes, size=2, replace=False)
        srcs.append(int(a))
        dsts.append(int(b))
        rels.append(REL_GENE_GENE)
        ancs.append(ANC_EUR)
        signs.append(1.0)
        betas.append(0.5)

    edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )
    labels = rng.integers(0, 2, size=num_nodes).astype(np.int64)
    return node_features, node_type, node_ancestry, edges, labels, num_genes, num_tissues


def _make_mock_primekg_cache(num_genes: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_ctx = 12
    ppi_pairs = [(int(i), int((i + 1) % num_genes)) for i in range(0, min(num_genes, 400), 2)]
    ctx_edges = [(int(i % n_ctx), int(i), "pathway") for i in range(min(num_genes, 300))]
    return {
        "num_ctx_nodes": n_ctx,
        "pkg_deg_feats": rng.normal(0.0, 1.0, size=(num_genes, 6)).astype(np.float32),
        "ppi_pairs": ppi_pairs,
        "ctx_edges": ctx_edges,
        "n_raw_edges": len(ppi_pairs) + len(ctx_edges),
        "n_stripped_t2d_edges": 0,
        "n_stripped_ad_edges": 0,
        "genes_matched_primekg": num_genes,
    }


def test_anc1_matches_anc0_before_and_after_anc0_only_training():
    """Acceptance Criterion 1: On anc=0-only G_0, anc=1 matches anc=0 before and after offline training."""
    torch.manual_seed(123)
    device = torch.device("cpu")
    node_features, node_type, node_ancestry, edges, labels, num_genes, num_tissues = _make_anc0_only_graph()
    obs_rels, obs_ancs = compute_observed_support(edges, num_rel_types=4, num_ancestries=2)
    assert bool(obs_ancs[0]) is True
    assert bool(obs_ancs[1]) is False

    # 1. EgoSubgraphCache: anc=1 delta slots and sas_net stay zero when anc=1 absent from G_0
    ego_cache = EgoSubgraphCache(
        num_nodes=len(node_type),
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )
    assert ego_cache.has_observed_anc1 is False
    aug_a0 = ego_cache.get_augmented_summary(0, num_genes, REL_GENE_TISSUE, ANC_EUR, 1.0, 0.9)
    aug_a1 = ego_cache.get_augmented_summary(0, num_genes, REL_GENE_TISSUE, ANC_SAS, 1.0, 0.9)
    np.testing.assert_allclose(aug_a1, aug_a0, atol=1e-6)

    # 2. Scorer: ChannelDecoupledSignedHGT matches anc=1 vs anc=0 BEFORE and AFTER anc=0-only training
    scorer = ChannelDecoupledSignedHGT(
        in_dim=node_features.shape[1],
        hidden_dim=32,
        num_heads=4,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.0,
    )
    scorer.eval()
    sub_a0 = ego_cache.extract_local_2hop_tensors(
        [0, 1, 2],
        extra_edges=[
            (num_genes, REL_GENE_TISSUE, ANC_EUR, 1.0, 0.9),
            (num_genes + 1, REL_GENE_TISSUE, ANC_EUR, -1.0, 0.7),
            (num_genes + 2, REL_GENE_DISEASE, ANC_EUR, 1.0, 1.1),
        ],
        device=device,
    )
    sub_a1 = ego_cache.extract_local_2hop_tensors(
        [0, 1, 2],
        extra_edges=[
            (num_genes, REL_GENE_TISSUE, ANC_SAS, 1.0, 0.9),
            (num_genes + 1, REL_GENE_TISSUE, ANC_SAS, -1.0, 0.7),
            (num_genes + 2, REL_GENE_DISEASE, ANC_SAS, 1.0, 1.1),
        ],
        device=device,
    )
    with torch.no_grad():
        l0_init, h0_init = scorer.forward_subgraph(**sub_a0)
        l1_init, h1_init = scorer.forward_subgraph(**sub_a1)
    torch.testing.assert_close(l1_init, l0_init, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(h1_init, h0_init, atol=1e-6, rtol=0.0)

    train_genes = np.arange(0, 28, dtype=np.int64)
    val_genes = np.arange(28, num_genes, dtype=np.int64)
    scorer, _ = train_base_scorer(
        scorer,
        node_features,
        node_type,
        edges,
        train_genes,
        val_genes,
        labels,
        {"lr": 0.01, "weight_decay": 0.01, "epochs": 12},
        device,
    )
    # Verify unobserved ancestry residuals & sas_sum weights stayed strictly zero despite AdamW weight decay
    assert torch.all(scorer.causal_layer1.rel_att_scale_anc_res == 0.0)
    assert torch.all(scorer.causal_layer1.rel_msg_scale_anc_res == 0.0)
    assert torch.all(scorer.causal_layer1.rel_msg_gate_anc_res == 0.0)
    assert torch.all(scorer.signed_readout_anc_res.weight == 0.0)
    assert torch.all(scorer.causal_stat_proj[0].weight[:, 7] == 0.0)
    assert torch.all(scorer.gamma_gate[0].weight[:, scorer.hidden_dim + 7] == 0.0)
    assert torch.all(scorer.conflict_readout.weight[:, 7] == 0.0)
    assert torch.all(scorer.head[0].weight[:, scorer.hidden_dim * 2 + 7] == 0.0)

    with torch.no_grad():
        l0_post, h0_post = scorer.forward_subgraph(**sub_a0)
        l1_post, h1_post = scorer.forward_subgraph(**sub_a1)
    torch.testing.assert_close(l1_post, l0_post, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(h1_post, h0_post, atol=1e-6, rtol=0.0)

    # 3. Build anc=0-only replay dataset
    tr_data, va_data = build_masked_edge_replay_data(
        edges,
        ego_cache,
        scorer,
        allowed_dst_genes=np.arange(num_genes, dtype=np.int64),
        tissue_range=(num_genes, num_genes + num_tissues),
        node_ancestry=node_ancestry,
        device=device,
        seed=42,
        max_pos_edges=60,
        neg_null_ratio=0.35,
    )
    xv = torch.from_numpy(va_data["cls_xv"][:8]).to(device)
    xu = torch.from_numpy(va_data["cls_xu"][:8]).to(device)
    rel = torch.from_numpy(va_data["cls_rel"][:8]).to(device)
    anc0 = torch.zeros_like(rel)
    anc1 = torch.ones_like(rel)
    oidx = torch.full_like(rel, 2)

    # 4. World models BEFORE and AFTER anc=0-only training
    wm = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4, dropout=0.0)
    member = CEFWProbabilisticMember(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4, dropout=0.0)
    jepa = EMAGraphJEPA(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4)
    vproxy = VariationalEIGProxy(ego_dim=ego_cache.ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=4)

    for m in (wm, member, jepa, vproxy):
        m.eval()

    with torch.no_grad():
        # Before training
        for model in (wm, member):
            zv, zu = model.encode(xv), model.encode(xu)
            torch.testing.assert_close(
                model.predict_outcome_logits(zv, zu, rel, anc1),
                model.predict_outcome_logits(zv, zu, rel, anc0),
                atol=1e-6, rtol=0.0,
            )
            zp0, d0 = model.rollout(zv, zu, rel, anc0, oidx)
            zp1, d1 = model.rollout(zv, zu, rel, anc1, oidx)
            torch.testing.assert_close(zp1, zp0, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(d1, d0, atol=1e-6, rtol=0.0)

        jzv, jzu = jepa.encode(xv), jepa.encode(xu)
        torch.testing.assert_close(
            jepa.predict_latent(jzv, jzu, rel, anc1),
            jepa.predict_latent(jzv, jzu, rel, anc0),
            atol=1e-6, rtol=0.0,
        )
        e0, p0 = vproxy.compute_eig_scores(xv, xu, rel, anc0)
        e1, p1 = vproxy.compute_eig_scores(xv, xu, rel, anc1)
        np.testing.assert_allclose(e1, e0, atol=1e-6)
        np.testing.assert_allclose(p1, p0, atol=1e-6)

    # Train all 4 models on anc=0-only replay with non-zero weight decay
    wm, _ = train_cefw_world_model(
        wm, tr_data, va_data, {"epochs": 8, "batch_size": 32, "weight_decay": 0.01}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    ens = CEFWProbabilisticEnsemble(ego_dim=ego_cache.ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4, dropout=0.0)
    ens, _ = train_cefw_ensemble(
        ens, tr_data, va_data, {"ens_epochs": 8, "ens_batch_size": 32, "ens_eval_every": 8, "weight_decay": 0.01}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    member = ens.members[0]
    jepa, _ = train_ema_jepa_baseline(
        jepa, tr_data, va_data, {"epochs": 8, "batch_size": 32}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    vproxy = train_go_cbed_proxy(
        vproxy, tr_data, ego_cache.get_ego_summaries(train_genes.tolist()), labels[train_genes],
        {"epochs": 8}, device, observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )

    # After training: anc residuals remain strictly 0 and anc=1 outputs match anc=0 outputs
    assert torch.all(wm.anc_emb.residual == 0.0)
    assert torch.all(wm.bil_mat.anc_residual == 0.0)
    assert torch.all(member.anc_emb.residual == 0.0)
    assert torch.all(member.bil_mat.anc_residual == 0.0)
    assert torch.all(jepa.anc_emb.residual == 0.0)
    assert torch.all(vproxy.anc_emb.residual == 0.0)

    with torch.no_grad():
        for model in (wm, member):
            model.eval()
            zv, zu = model.encode(xv), model.encode(xu)
            torch.testing.assert_close(
                model.predict_outcome_logits(zv, zu, rel, anc1),
                model.predict_outcome_logits(zv, zu, rel, anc0),
                atol=1e-6, rtol=0.0,
            )
            zp0, d0 = model.rollout(zv, zu, rel, anc0, oidx)
            zp1, d1 = model.rollout(zv, zu, rel, anc1, oidx)
            torch.testing.assert_close(zp1, zp0, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(d1, d0, atol=1e-6, rtol=0.0)

        jepa.eval()
        jzv, jzu = jepa.encode(xv), jepa.encode(xu)
        torch.testing.assert_close(
            jepa.predict_latent(jzv, jzu, rel, anc1),
            jepa.predict_latent(jzv, jzu, rel, anc0),
            atol=1e-6, rtol=0.0,
        )
        e0, p0 = vproxy.compute_eig_scores(xv, xu, rel, anc0)
        e1, p1 = vproxy.compute_eig_scores(xv, xu, rel, anc1)
        np.testing.assert_allclose(e1, e0, atol=1e-6)
        np.testing.assert_allclose(p1, p0, atol=1e-6)


def test_t2d_multi_relation_replay_trains_gene_disease_without_u0_overlap():
    """Acceptance Criterion 2: Multi-relation replay trains REL_GENE_DISEASE on RealT2Dv4Oracle with zero U_0 overlap."""
    device = torch.device("cpu")
    max_genes = 1000
    pkg_cache = _make_mock_primekg_cache(max_genes)
    oracle = RealT2Dv4Oracle(
        overlay_dir=CACHE_DIR / "faim_overlays",
        primekg_dir=CACHE_DIR / "primekg_meta",
        gtex_path=CACHE_DIR / "gtex_v10_median_tpm.gct.gz",
        esm2_map=None,
        esm2_pca_dim=0,
        seed=42,
        max_genes=max_genes,
        num_candidates=60,
        num_cal_genes=80,
        primekg_cache=pkg_cache,
    )
    obs_rels, obs_ancs = compute_observed_support(oracle.obs_edges_0, num_rel_types=4, num_ancestries=2)
    assert bool(obs_rels[REL_GENE_TISSUE]) is True
    assert bool(obs_rels[REL_GENE_DISEASE]) is True
    assert bool(obs_ancs[ANC_EUR]) is True
    assert bool(obs_ancs[ANC_SAS]) is False

    ego_0 = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=32, num_heads=4, num_rel_types=4, causal_rel_types=CAUSAL_REL_TYPES
    )
    scorer.set_observed_support(obs_rels, obs_ancs)
    scorer.freeze()

    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0,
        ego_0,
        scorer,
        allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry,
        device=device,
        seed=42,
        max_pos_edges=300,
        neg_null_ratio=0.30,
        target_rel_types=(REL_GENE_TISSUE, REL_GENE_DISEASE),
        tissue_matched_neg=True,
    )

    # Verify both relations appear in positives (EUR GWAS covers ~99% of T2D genes)
    for split in (tr_data, va_data):
        assert np.any((split["cls_rel"] == REL_GENE_TISSUE) & (split["cls_outcome"] != 0))
        assert np.any((split["cls_rel"] == REL_GENE_TISSUE) & (split["cls_outcome"] == 0))
        assert np.any((split["cls_rel"] == REL_GENE_DISEASE) & (split["cls_outcome"] != 0))
        assert np.all(split["cls_anc"] == ANC_EUR)
        assert np.all(split["tr_anc"] == ANC_EUR)

    # Verify strictly zero overlap with U_0 (no cand_genes, no CSA panel, no held-out tissues)
    queries = oracle.get_unmeasured_queries()
    u0_dst_set = set(queries.dst.tolist())
    assert len(u0_dst_set & set(allowed.tolist())) == 0
    # Also verify CSA panel summary never appears in replay cls_xu
    csa_summary = ego_0.get_ego_summaries([oracle.csa_panel_id])[0]
    for split in (tr_data, va_data):
        diffs = np.linalg.norm(split["cls_xu"] - csa_summary[None, :], axis=1)
        assert np.all(diffs > 1e-4)

    # Verify non-zero gradients on REL_GENE_DISEASE row of rel_emb and bil_mat, and zero grad on anc=1
    member = CEFWProbabilisticMember(ego_dim=ego_0.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4).to(device)
    member.set_observed_support(obs_rels, obs_ancs)
    xv = torch.from_numpy(tr_data["cls_xv"][:64]).to(device)
    xu = torch.from_numpy(tr_data["cls_xu"][:64]).to(device)
    rel = torch.from_numpy(tr_data["cls_rel"][:64]).to(device)
    anc = torch.from_numpy(tr_data["cls_anc"][:64]).to(device)
    y = torch.from_numpy(outcome_val_to_idx(tr_data["cls_outcome"][:64])).to(device)

    member.zero_grad()
    logits = member.predict_outcome_logits(member.encode(xv), member.encode(xu), rel, anc)
    loss = F.cross_entropy(logits, y)
    loss.backward()

    assert member.rel_emb.residual.grad is not None
    assert member.bil_mat.rel_residual.grad is not None
    assert float(member.rel_emb.residual.grad[REL_GENE_DISEASE].abs().sum().item()) > 0.0
    assert float(member.bil_mat.rel_residual.grad[REL_GENE_DISEASE].abs().sum().item()) > 0.0
    assert float(member.anc_emb.residual.grad[ANC_SAS].abs().sum().item()) == 0.0
    assert float(member.bil_mat.anc_residual.grad[ANC_SAS].abs().sum().item()) == 0.0

    # Verify audit_u0_per_study shows zero diag_anc0_raw vs raw gap after training
    ens = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4)
    ens, _ = train_cefw_ensemble(
        ens, tr_data, va_data, {"ens_epochs": 6, "ens_batch_size": 64, "ens_eval_every": 6},
        device, base_seed=42, observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    audit = audit_u0_per_study(ens, ego_0, oracle, scorer, va_data, t_out=1.0, device=device)
    assert audit["u0_all_raw"]["nll_3c"] == audit["u0_all_diag_anc0_raw"]["nll_3c"]
    assert audit["u0_all_raw"]["ece_nn"] == audit["u0_all_diag_anc0_raw"]["ece_nn"]
    for st_name, st_info in audit["per_study"].items():
        if "diag_anc0_raw" in st_info:
            assert st_info["raw"]["nll_3c"] == st_info["diag_anc0_raw"]["nll_3c"]
            assert st_info["raw"]["ece_nn"] == st_info["diag_anc0_raw"]["ece_nn"]


def test_synthetic_multi_ancestry_learns_anc1_residuals():
    """Acceptance Criterion 3: On SyntheticConflictOracle with ANC_SAS in G_0, anc=1 residuals receive gradients and diverge."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    syn_cfg = {
        "num_genes": 120,
        "num_tissues": 30,
        "num_diseases": 20,
        "num_full_edges": 1200,
        "feature_dim": 24,
        "num_train_genes": 72,
        "num_cal_genes": 24,
        "num_candidates": 24,
    }
    oracle = SyntheticConflictOracle(syn_cfg, seed=42)
    obs_rels, obs_ancs = compute_observed_support(oracle.obs_edges_0, num_rel_types=3, num_ancestries=2)
    assert bool(obs_ancs[ANC_EUR]) is True
    assert bool(obs_ancs[ANC_SAS]) is True

    ego_0 = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        num_rel_types=3,
    )
    assert ego_0.has_observed_anc1 is True

    # Scorer learns non-zero anc=1 residuals and sas_sum channel weights
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=32, num_heads=4, num_rel_types=3, causal_rel_types=(REL_GENE_TISSUE, REL_GENE_DISEASE)
    )
    tr_fit = oracle.train_genes[:56]
    tr_val = oracle.train_genes[56:]
    scorer, _ = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val, oracle.true_label, {"lr": 0.01, "epochs": 12}, device,
    )
    assert float(scorer.causal_layer1.rel_att_scale_anc_res[:, ANC_SAS, :].abs().sum().item()) > 0.0
    assert float(scorer.causal_layer1.rel_msg_scale_anc_res[:, ANC_SAS, :].abs().sum().item()) > 0.0
    assert float(scorer.signed_readout_anc_res.weight[:, 1::2].abs().sum().item()) > 0.0
    assert float(scorer.causal_stat_proj[0].weight[:, 7].abs().sum().item()) > 0.0
    assert float(scorer.conflict_readout.weight[:, 7].abs().sum().item()) > 0.0

    # World models learn non-zero anc=1 residuals
    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry, device=device, seed=42,
        max_pos_edges=250, neg_null_ratio=0.35,
        target_rel_types=(REL_GENE_TISSUE, REL_GENE_DISEASE),
    )
    assert np.any(tr_data["cls_anc"] == ANC_SAS)
    assert np.any((tr_data["cls_rel"] == REL_GENE_DISEASE) & (tr_data["cls_outcome"] != 0))
    assert np.any((tr_data["cls_rel"] == REL_GENE_DISEASE) & (tr_data["cls_outcome"] == 0))

    wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=3)
    wm, _ = train_cefw_world_model(
        wm, tr_data, va_data, {"epochs": 10, "batch_size": 64}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    assert float(wm.anc_emb.residual[ANC_SAS].abs().sum().item()) > 0.0
    assert float(wm.bil_mat.anc_residual[ANC_SAS].abs().sum().item()) > 0.0

    ens = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=3)
    ens, _ = train_cefw_ensemble(
        ens, tr_data, va_data, {"ens_epochs": 10, "ens_batch_size": 64, "ens_eval_every": 10}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    assert float(ens.members[0].anc_emb.residual[ANC_SAS].abs().sum().item()) > 0.0
    assert float(ens.members[0].bil_mat.anc_residual[ANC_SAS].abs().sum().item()) > 0.0

    jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=3)
    jepa, _ = train_ema_jepa_baseline(
        jepa, tr_data, va_data, {"epochs": 10, "batch_size": 64}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    assert float(jepa.anc_emb.residual[ANC_SAS].abs().sum().item()) > 0.0


def test_ad_oracle_handles_absent_gene_disease_and_anc1():
    """Verify RealADv4Oracle with target_rel_types=CAUSAL_REL_TYPES cleanly handles absent REL_GENE_DISEASE and anc=1."""
    device = torch.device("cpu")
    max_genes = 1000
    pkg_cache = _make_mock_primekg_cache(max_genes)
    oracle = RealADv4Oracle(
        ad_overlay_dir=CACHE_DIR / "ad_overlays",
        gnomad_path=CACHE_DIR / "faim_overlays/gnomad_v41_primekg_genes.parquet",
        primekg_dir=CACHE_DIR / "primekg_meta",
        gtex_path=CACHE_DIR / "gtex_v10_median_tpm.gct.gz",
        esm2_map=None,
        esm2_pca_dim=0,
        seed=42,
        max_genes=max_genes,
        num_candidates=60,
        num_cal_genes=80,
        primekg_cache=pkg_cache,
    )
    obs_rels, obs_ancs = compute_observed_support(oracle.obs_edges_0, num_rel_types=4, num_ancestries=2)
    assert bool(obs_rels[REL_GENE_TISSUE]) is True
    assert bool(obs_rels[REL_GENE_DISEASE]) is False
    assert bool(obs_ancs[ANC_SAS]) is False

    ego_0 = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )
    # AD feat_dim=43 (39 core + 4 type/anc) and ego_dim=43+40+43+8=134 after static count removal
    assert ego_0.feat_dim == 43
    assert ego_0.rel_stat_dim == 40
    assert ego_0.ego_dim == 134

    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=32, num_heads=4, num_rel_types=4, causal_rel_types=CAUSAL_REL_TYPES
    )
    scorer.set_observed_support(obs_rels, obs_ancs)
    scorer.freeze()

    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=42,
        max_pos_edges=200, neg_null_ratio=0.30, target_rel_types=CAUSAL_REL_TYPES, tissue_matched_neg=True,
    )
    assert np.all(tr_data["cls_rel"] == REL_GENE_TISSUE)
    assert np.all(tr_data["cls_anc"] == ANC_EUR)


def test_factorized_vmap_mixed_observed_counts_parity():
    """vmap over stacked FactorizedEmbedding and FactorizedBilinear with counts (0, 1, >1) matches sequential execution."""
    from torch.func import functional_call, stack_module_state, vmap
    from cefw_act.models.factorized import FactorizedBilinear, FactorizedEmbedding

    torch.manual_seed(17)
    masks_rel = [
        [False, False, False, False],  # 0 observed
        [True, False, False, False],   # 1 observed
        [True, False, True, False],    # >1 observed
    ]
    masks_anc = [
        [False, False],  # 0 observed
        [True, False],   # 1 observed
        [True, True],    # >1 observed
    ]

    embs = []
    bils = []
    for r_m, a_m in zip(masks_rel, masks_anc):
        e = FactorizedEmbedding(4, 8)
        b = FactorizedBilinear(4, 2, rank=4)
        with torch.no_grad():
            e.residual.copy_(torch.randn_like(e.residual))
            b.rel_residual.copy_(torch.randn_like(b.rel_residual))
            b.anc_residual.copy_(torch.randn_like(b.anc_residual))
        e.set_observed_mask(r_m)
        b.set_observed_support(r_m, a_m)
        # Re-inject non-zero values into unobserved rows to verify forward masking is also branchless
        with torch.no_grad():
            e.residual.add_(0.5)
            b.rel_residual.add_(0.5)
            b.anc_residual.add_(0.5)
        embs.append(e)
        bils.append(b)

    rel_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    anc_idx = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    # Stacked vmap execution for FactorizedEmbedding
    e_params, e_buffers = stack_module_state(embs)
    e_vmap_out = vmap(lambda p, b: functional_call(embs[0], (p, b), (rel_idx,)))(e_params, e_buffers)
    e_seq_out = torch.stack([e(rel_idx) for e in embs], dim=0)
    torch.testing.assert_close(e_vmap_out, e_seq_out, atol=1e-6, rtol=0.0)
    # Count 0 and 1 must produce outputs identical to base for all indices
    for mi in (0, 1):
        torch.testing.assert_close(e_vmap_out[mi], embs[mi].base.unsqueeze(0).expand(4, -1), atol=1e-6, rtol=0.0)
    # Count >1: unobserved indices 1, 3 equal base; observed indices 0, 2 differ from base
    torch.testing.assert_close(e_vmap_out[2, 1], embs[2].base, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(e_vmap_out[2, 3], embs[2].base, atol=1e-6, rtol=0.0)
    assert not torch.allclose(e_vmap_out[2, 0], embs[2].base)
    assert not torch.allclose(e_vmap_out[2, 2], embs[2].base)

    # Stacked vmap execution for FactorizedBilinear
    b_params, b_buffers = stack_module_state(bils)
    b_vmap_out = vmap(lambda p, b: functional_call(bils[0], (p, b), (rel_idx, anc_idx)))(b_params, b_buffers)
    b_seq_out = torch.stack([b(rel_idx, anc_idx) for b in bils], dim=0)
    torch.testing.assert_close(b_vmap_out, b_seq_out, atol=1e-6, rtol=0.0)
    for mi in (0, 1):
        torch.testing.assert_close(b_vmap_out[mi], bils[mi].base.unsqueeze(0).expand(4, -1, -1), atol=1e-6, rtol=0.0)

