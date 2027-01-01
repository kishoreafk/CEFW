"""Camera-ready scientific closure guard tests (Phase 1 — Anti-Goodhart Mode).

Verifies:
1. `canonical_locked.yaml` satisfies non-sharpening OOD LOTO bounds, matched baseline
   epoch budgets, and nominal conformal alpha:
   - `world_model.loto_t_nn_min >= 1.0`
   - `world_model.loto_decoupled_center_temp is True`
   - `jepa_baseline.epochs >= 35`
   - `go_cbed_baseline.epochs >= 30`
   - `conformal.alpha == 0.10`
2. Read-only `flipped_top50_witnesses` trace logging in `run_locked_episode` records
   complete per-round witness metadata without altering RNG state, scoring, acquisition,
   conformal traces, or `summarize_canonical_run` compatibility.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.data.synthetic_oracle import EdgeArray, QueryPoolMetadata
from cefw_act.models.baselines_wm import EMAGraphJEPA, VariationalEIGProxy
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, CEFWWorldModel
from cefw_act.scripts import run_canonical_locked as rcl

ROOT = Path(__file__).resolve().parents[1]


def test_canonical_locked_yaml_camera_ready_guards() -> None:
    """Guard canonical_locked.yaml against sharpening LOTO temperatures, shortened
    neural baseline budgets, or altered nominal conformal alpha."""
    cfg = yaml.safe_load(
        (ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8")
    )

    wm = cfg["world_model"]
    assert float(wm["loto_t_nn_min"]) >= 1.0
    assert float(wm["loto_t_nn_min"]) == pytest.approx(1.0)
    assert wm["loto_decoupled_center_temp"] is True

    assert int(cfg["jepa_baseline"]["epochs"]) >= 35
    assert int(cfg["go_cbed_baseline"]["epochs"]) >= 30
    assert float(cfg["conformal"]["alpha"]) == pytest.approx(0.10)


class _ToyWitnessOracle:
    """Minimal deterministic oracle with gene symbols and tissue names for testing
    read-only `flipped_top50_witnesses` trace logging in `run_locked_episode`."""

    def __init__(self) -> None:
        self.num_genes = 12
        self.all_tissues = ["whole_blood", "pancreas", "liver"]
        self.tissue_offset = self.num_genes
        self.num_tissues = len(self.all_tissues)
        self.num_nodes = self.num_genes + self.num_tissues

        self.gene_ids = [f"ENSG{i:011d}" for i in range(self.num_genes)]
        self.gene_symbols = [f"GENE{i}" for i in range(self.num_genes)]

        self.cal_genes = np.arange(0, 6, dtype=np.int64)
        self.cand_genes = np.arange(6, 12, dtype=np.int64)

        self.node_features = np.zeros((self.num_nodes, 16), dtype=np.float32)
        for i in range(self.num_genes):
            self.node_features[i, 0] = float(i) * 0.1
        self.node_type = np.zeros(self.num_nodes, dtype=np.int64)
        self.node_type[self.tissue_offset :] = 1
        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        self.node_ancestry[self.cand_genes[::2]] = 1

        self.label_2609 = np.array([1, 0, 1, 0, 1, 0] + [1, 0, 1, 0, 1, 0], dtype=np.int64)
        self.true_label = self.label_2609.copy()
        self.score_2612 = np.linspace(0.1, 0.9, self.num_genes, dtype=np.float32)
        self.is_new_2612 = np.zeros(self.num_genes, dtype=bool)
        self.has_clinical_2612 = np.zeros(self.num_genes, dtype=bool)

        # Base observed edges (1 per gene from whole_blood)
        self.obs_edges_0 = EdgeArray(
            src=np.full(self.num_genes, self.tissue_offset, dtype=np.int64),
            dst=np.arange(self.num_genes, dtype=np.int64),
            rel_type=np.zeros(self.num_genes, dtype=np.int64),
            ancestry=np.zeros(self.num_genes, dtype=np.int64),
            sign=np.ones(self.num_genes, dtype=np.float32),
            beta=np.full(self.num_genes, 0.2, dtype=np.float32),
        )

        # Hidden query pool targeting cand_genes (6..11) from pancreas (idx 1) and liver (idx 2)
        self._q_src = np.array(
            [self.tissue_offset + 1, self.tissue_offset + 2, self.tissue_offset + 1, self.tissue_offset + 2],
            dtype=np.int64,
        )
        self._q_dst = np.array([6, 7, 8, 9], dtype=np.int64)
        self._q_rel = np.array([0, 0, 0, 0], dtype=np.int64)
        self._q_anc = np.array([1, 0, 1, 0], dtype=np.int64)
        self._q_prior = np.zeros(4, dtype=np.float32)
        self._oracle_outcome = np.array([1, 1, -1, 0], dtype=np.int64)
        self._oracle_beta = np.array([0.8, 0.6, -0.5, 0.0], dtype=np.float32)
        # Genes 6 and 7 are flip witnesses; gene 8 is non-witness; gene 9 is null
        self._oracle_is_witness = np.array([True, True, False, False], dtype=bool)
        self.reset_closed_loop()

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)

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

    def query(self, query_ids: np.ndarray):
        query_ids = np.asarray(query_ids, dtype=np.int64)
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


def test_run_locked_episode_flipped_top50_witnesses_logging_and_purity(monkeypatch) -> None:
    """Verify read-only `flipped_top50_witnesses` trace logging in `run_locked_episode`
    records exact witness metadata per round, stays deterministic, and preserves full
    backward compatibility with `conformal_traces` and `summarize_canonical_run`."""
    oracle = _ToyWitnessOracle()
    device = torch.device("cpu")

    # Deterministic mock scorer whose logit for gene g increases with sum of incident edge betas
    def _mock_predict_logits(scorer, node_features, node_type, edges, gene_indices, dev):
        logits = np.zeros(len(gene_indices), dtype=np.float64)
        for i, g in enumerate(gene_indices):
            mask = edges.dst == int(g)
            beta_sum = float(edges.beta[mask].sum()) if np.any(mask) else 0.0
            logits[i] = -0.5 + 0.05 * int(g) + 2.0 * beta_sum
        return logits, None

    monkeypatch.setattr(rcl, "predict_logits", _mock_predict_logits)

    cfg = yaml.safe_load(
        (ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8")
    )
    cfg["ego_cache"] = {"k_hops": 2, "max_neighbors_hop1": 8, "max_neighbors_hop2": 4}
    cfg["acquisition"]["rounds"] = 2
    cfg["acquisition"]["batch_size"] = 2
    cfg["acquisition"]["stability_top_k"] = 3
    cfg["conformal"]["top_k_pool"] = 6

    ego_raw = rcl.make_ego_cache(oracle, cfg)
    ego_dim = ego_raw.ego_dim
    det_wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4
    ).to(device)
    jepa = EMAGraphJEPA(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    go_init = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).state_dict()

    # Full-reference candidate logits: genes 6, 7, 11 are in Top-3 (`stab_k = 3`)
    cand_logits_full = np.array([2.5, 2.2, 0.2, 0.1, 0.3, 2.0], dtype=np.float64)

    ep1, trace1 = rcl.run_locked_episode(
        policy_name="cefw_canonical",
        oracle=oracle,
        scorer=object(),
        det_wm=det_wm,
        ens_wm=ens_wm,
        jepa=jepa,
        go_init_state=go_init,
        delta_res_std=0.1,
        t_out_loto=1.0,
        t_scorer=1.0,
        cand_logits_full=cand_logits_full,
        cfg=cfg,
        disease="t2d",
        device=device,
        seed=42,
        save_trace=True,
        ego_raw_0=ego_raw,
    )

    # Run a second time to verify exact read-only determinism
    ep2, trace2 = rcl.run_locked_episode(
        policy_name="cefw_canonical",
        oracle=oracle,
        scorer=object(),
        det_wm=det_wm,
        ens_wm=ens_wm,
        jepa=jepa,
        go_init_state=go_init,
        delta_res_std=0.1,
        t_out_loto=1.0,
        t_scorer=1.0,
        cand_logits_full=cand_logits_full,
        cfg=cfg,
        disease="t2d",
        device=device,
        seed=42,
        save_trace=True,
        ego_raw_0=ego_raw,
    )
    assert ep1 == ep2
    assert trace1 == trace2

    # Round 0 always starts with empty flipped_top50_witnesses
    assert ep1["rounds"][0]["round"] == 0
    assert ep1["rounds"][0]["flipped_top50_witnesses"] == []

    # Across rounds 1..2, all 4 queries are consumed (batch_size=2, rounds=2), so both
    # Top-3 witness genes (6 and 7) must be logged with complete metadata.
    all_logged = []
    prev_cum = 0
    for r_entry in ep1["rounds"][1:]:
        flips = r_entry["flipped_top50_witnesses"]
        assert isinstance(flips, list)
        assert len(flips) == r_entry["cum_top50_witnesses"] - prev_cum
        prev_cum = r_entry["cum_top50_witnesses"]
        for item in flips:
            for key in (
                "gene_idx",
                "gene_id",
                "gene_name",
                "round",
                "acquired_tissue",
                "acquired_ancestry",
                "rank_before",
                "rank_after",
                "score_before",
                "score_after",
                "delta_score",
            ):
                assert key in item
            assert item["round"] == r_entry["round"]
            assert item["acquired_tissue"] in {"pancreas", "liver"}
            assert item["acquired_ancestry"] in {0, 1}
            assert 1 <= item["rank_before"] <= len(oracle.cand_genes)
            assert 1 <= item["rank_after"] <= len(oracle.cand_genes)
            assert item["delta_score"] == pytest.approx(
                round(item["score_after"] - item["score_before"], 5), abs=1e-5
            )
            assert item["delta_score"] > 0.0
            all_logged.append(item)

    assert {item["gene_idx"] for item in all_logged} == {6, 7}
    assert {item["gene_id"] for item in all_logged} == {"ENSG00000000006", "ENSG00000000007"}
    assert {item["gene_name"] for item in all_logged} == {"GENE6", "GENE7"}

    # Backward compatibility with summarize_canonical_run and conformal_traces
    assert trace1 is not None
    assert len(trace1["rounds"]) == len(ep1["rounds"])
    summary = rcl.summarize_canonical_run(
        per_seed={"42": {"j50_0": ep1["rounds"][0]["top50_jaccard"], "policies": {"cefw_canonical": ep1}}},
        policies=["cefw_canonical"],
        elapsed_sec=1.0,
    )
    assert "policy_summary" in summary
    assert "cefw_canonical" in summary["policy_summary"]
    assert summary["policy_summary"]["cefw_canonical"]["cum_top50_witnesses_mean"] == pytest.approx(2.0)
