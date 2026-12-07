# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Host-side checks for the perf gate's kernel pairing.

The gate judges a kernel by label, so an arm that renames a kernel or splits it
into stages still pairs with the arm doing the same work under one symbol.
"""

from benchmarks.benchmark_gdn_all import canon_rows, kernel_gain_rows, short

PT = (8, 16, 16384)


def _sweep(rows, phase="bwd"):
    return {PT: {"profile": {phase: {n: {"ms": ms, "count": 1} for n, ms in rows.items()}}}}


def _cp_sweep(rows, phase):
    return {PT: {"cp": {"profile": {phase: {n: {"ms": ms, "count": 1} for n, ms in rows.items()}}}}}


def test_ppu_symbols_share_the_label_of_the_work_they_do():
    assert short("pre_process_fwd_kernel_merged") == short("chunk_cp_fwd_kernel_h") == "cp_pre_fwd"
    for name in ("pre_process_fwd_stage1_h", "pre_process_fwd_stage2_m"):
        assert short(name) == "cp_pre_fwd"
    for name in ("pre_process_bwd_kernel_merged", "pre_process_bwd_stage1_dh", "pre_process_bwd_stage2_dm_v2"):
        assert short(name) == short("chunk_cp_bwd_kernel_dh") == "cp_pre_bwd"
    # dw is lifted out of dqkwg, not added to it
    assert short("chunk_bwd_kernel_dw") == short("chunk_bwd_kernel_dqkwg") == "bwd_dqkwg"


def test_canon_rows_sums_the_split_and_drops_non_fla():
    rows = canon_rows(_sweep({
        "chunk_bwd_kernel_dqkwg": 0.5,
        "chunk_bwd_kernel_dw": 0.25,
        "aten::copy_": 5.0,
    })[PT], "bwd")
    assert rows == {"bwd_dqkwg": {"ms": 0.75, "count": 2.0}}


def test_split_kernel_pairs_with_the_arm_that_fuses_it():
    base = [_sweep({"chunk_bwd_kernel_dqkwg": 1.0})]
    opt = [_sweep({"chunk_bwd_kernel_dqkwg": 0.5, "chunk_bwd_kernel_dw": 0.25})]
    units, unpaired = kernel_gain_rows(base, opt, [PT], 0.02, 0.008)
    assert not unpaired
    assert [(u["phase"], u["short"]) for u in units] == [("bwd", "bwd_dqkwg")]
    assert (units[0]["base_ms"], units[0]["opt_ms"]) == (1.0, 0.75)
    assert not units[0]["regressed"]


def test_split_kernel_is_judged_on_the_sum_not_its_main_part():
    base = [_sweep({"chunk_bwd_kernel_dqkwg": 1.0})]
    opt = [_sweep({"chunk_bwd_kernel_dqkwg": 0.5, "chunk_bwd_kernel_dw": 0.75})]
    units, unpaired = kernel_gain_rows(base, opt, [PT], 0.02, 0.008)
    assert not unpaired
    assert units[0]["opt_ms"] == 1.25
    assert len(units[0]["regressed"]) == 1


def test_renamed_cp_preprocess_pairs_across_arms():
    base = [_cp_sweep({"chunk_cp_fwd_kernel_h": 8.8}, "fwd")]
    opt = [_cp_sweep({"pre_process_fwd_kernel_merged": 8.3}, "fwd")]
    units, unpaired = kernel_gain_rows(base, opt, [PT], 0.02, 0.008, phases=("cp_fwd",))
    assert not unpaired
    assert units[0]["short"] == "cp_pre_fwd"
    assert (units[0]["base_ms"], units[0]["opt_ms"]) == (8.8, 8.3)


def test_staged_cp_preprocess_sums_into_one_row():
    base = [_cp_sweep({"chunk_cp_bwd_kernel_dh": 15.0}, "bwd")]
    opt = [_cp_sweep({"pre_process_bwd_stage1_dh": 7.0, "pre_process_bwd_stage2_dm_v2": 7.5}, "bwd")]
    units, unpaired = kernel_gain_rows(base, opt, [PT], 0.02, 0.008, phases=("cp_bwd",))
    assert not unpaired
    assert units[0]["short"] == "cp_pre_bwd"
    assert units[0]["opt_ms"] == 14.5


def test_kernel_only_one_arm_launches_stays_unpaired():
    base = [_sweep({"chunk_bwd_kernel_dqkwg": 1.0})]
    opt = [_sweep({"chunk_bwd_kernel_dqkwg": 1.0, "prepare_wy_repr_bwd_kernel": 0.5})]
    units, unpaired = kernel_gain_rows(base, opt, [PT], 0.02, 0.008)
    assert [u["kernel"] for u in units] == ["bwd_dqkwg"]
    assert [(u["kernel"], u["why"]) for u in unpaired] == [("prepare_wy_bwd", "launched by one arm only")]
