"""Unit tests for cefw_act.data.split_verifier and build_ad_overlay deduplication."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cefw_act.data.split_verifier import (
    assert_unique_keys,
    deduplicate_by_key,
    verify_disjoint_splits,
    verify_gene_splits,
    verify_oracle_integrity,
)
from cefw_act.scripts.build_ad_overlay import merge_ot_2609_2612


def test_verify_gene_splits_passes_for_disjoint_nonempty_splits():
    counts = verify_gene_splits(
        train_genes=np.array([0, 1, 2]),
        val_genes=np.array([3, 4]),
        cal_genes=np.array([5, 6]),
        cand_genes=np.array([7, 8, 9]),
        num_genes=10,
        context="unit_test",
    )
    assert counts == {"train_genes": 3, "val_genes": 2, "cal_genes": 2, "cand_genes": 3}


@pytest.mark.parametrize(
    "train,val,cal,cand",
    [
        ([0, 1, 2], [2, 3], [4, 5], [6, 7]),       # train-val overlap
        ([0, 1, 2], [3, 4], [2, 5], [6, 7]),       # train-cal overlap
        ([0, 1, 2], [3, 4], [5, 6], [1, 7]),       # train-cand overlap
        ([0, 1, 2], [3, 4], [5, 6], [6, 7]),       # cal-cand overlap
        ([], [3, 4], [5, 6], [7, 8]),              # empty train
        ([0, 1], [], [5, 6], [7, 8]),              # empty val
        ([0, 1], [3, 4], [], [7, 8]),              # empty cal
        ([0, 1], [3, 4], [5, 6], []),              # empty cand
        ([0, 0, 1], [3, 4], [5, 6], [7, 8]),       # internal duplicate
        ([0, 1], [3, 4], [5, 6], [7, 99]),         # out-of-range index
    ],
)
def test_verify_gene_splits_rejects_invalid_splits(train, val, cal, cand):
    with pytest.raises(AssertionError):
        verify_gene_splits(
            train_genes=np.array(train, dtype=np.int64),
            val_genes=np.array(val, dtype=np.int64),
            cal_genes=np.array(cal, dtype=np.int64),
            cand_genes=np.array(cand, dtype=np.int64),
            num_genes=10,
            context="unit_test",
        )


def test_assert_unique_keys_rejects_duplicate_target_id_and_nulls():
    df_dup = pl.DataFrame({"targetId": ["ENSG1", "ENSG2", "ENSG1"], "score_2612": [0.1, 0.2, 0.3]})
    with pytest.raises(AssertionError, match="duplicate keys"):
        assert_unique_keys(df_dup, "targetId", name="ot_test")

    df_null = pl.DataFrame({"targetId": ["ENSG1", None], "score_2612": [0.1, 0.2]})
    with pytest.raises(AssertionError, match="null"):
        assert_unique_keys(df_null, "targetId", name="ot_test")


def test_deduplicate_by_key_is_deterministic_independent_of_row_order():
    df_a = pl.DataFrame({
        "targetId": ["ENSG2", "ENSG1", "ENSG2", "ENSG3"],
        "score_2612": [0.2, 0.5, 0.9, 0.4],
    })
    df_b = df_a.reverse()

    out_a = deduplicate_by_key(df_a, "targetId", sort_by=["targetId", "score_2612"], descending=[False, True])
    out_b = deduplicate_by_key(df_b, "targetId", sort_by=["targetId", "score_2612"], descending=[False, True])

    assert out_a.to_dict(as_series=False) == out_b.to_dict(as_series=False)
    assert out_a["targetId"].to_list() == ["ENSG1", "ENSG2", "ENSG3"]
    assert out_a.filter(pl.col("targetId") == "ENSG2")["score_2612"].to_list() == [0.9]


def test_build_ad_overlay_merge_deduplicates_df_2612_and_df_2609_deterministically():
    df_2612 = pl.DataFrame({
        "targetId": ["ENSG1", "ENSG1", "ENSG2"],
        "symbol": ["G1", "G1", "G2"],
        "score_2612": [0.3, 0.8, 0.5],
        "genetic_2612": [0.1, 0.2, 0.3],
        "clinical_2612": [0.0, 0.5, 0.0],
        "lit_2612": [0.1, 0.1, 0.2],
        "animal_2612": [0.0, 0.0, 0.1],
        "gwas_cs_2612": [0.2, 0.4, 0.1],
        "chembl_2612": [0.0, 0.5, 0.0],
    })
    df_2609 = pl.DataFrame({
        "targetId": ["ENSG1", "ENSG3", "ENSG3"],
        "score_2609": [0.25, 0.1, 0.6],
    })

    merged = merge_ot_2609_2612(df_2612, df_2609)
    assert_unique_keys(merged, "targetId", name="merged")
    assert sorted(merged["targetId"].to_list()) == ["ENSG1", "ENSG2", "ENSG3"]
    row1 = merged.filter(pl.col("targetId") == "ENSG1")
    assert np.isclose(row1["score_2612"][0], 0.8)
    assert np.isclose(row1["score_2609"][0], 0.25)
    row3 = merged.filter(pl.col("targetId") == "ENSG3")
    assert np.isclose(row3["score_2609"][0], 0.6)


def test_verify_oracle_integrity_detects_train_val_subset_violation(small_synthetic_oracle):
    oracle = small_synthetic_oracle
    tr_fit = oracle.train_genes[:40]
    # Inject a cal_gene into val_genes -> must fail deterministically
    bad_val = np.concatenate([oracle.train_genes[40:], oracle.cal_genes[:1]])
    with pytest.raises(AssertionError, match="split overlap"):
        verify_oracle_integrity(oracle, train_fit_genes=tr_fit, val_genes=bad_val)
