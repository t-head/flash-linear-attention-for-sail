# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Host-only tests for the gate's config-matched re-measurement.

Each arm draws its own autotune configs, so an untouched kernel can run at
different num_stages in the two arms and read as a regression. The confirm pass
re-measures a blocked point with both arms on the configs the PR arm actually
ran, and replaces the evidence for that point only when the two runs are
comparable. It never widens a tolerance.
"""

import json
import sys
import types

import pytest

from benchmarks import benchmark_gdn_all as gate

PT = (16, 32, 16384)
FWD_K = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
BWD_K = "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"
BWD_SHORT = "bwd_dhu_blockdim64"


def _row(bwd_ms):
    return dict(H=PT[0], HV=PT[1], T=PT[2], e2e=dict(total=100),
                profile=dict(fwd={FWD_K: {"ms": 1.0, "count": 1}},
                             bwd={BWD_K: {"ms": bwd_ms, "count": 1}}))


def _write_grids(path, opt_bwd, sweeps=4):
    meta = dict(profile_iters=50, shapes=[(PT[0], PT[1])], seqlens=[PT[2]])
    for arm, bwd in (("base", 1.0), ("opt", opt_bwd)):
        for index in range(sweeps):
            (path / f"grid_{arm}_s{index}.json").write_text(
                json.dumps(dict(meta=meta, results=[_row(bwd)])))


def _write_confirm(path, base_bwd, opt_bwd, sweeps=4):
    (path / "confirm.json").write_text(json.dumps(dict(
        points=[dict(H=PT[0], HV=PT[1], T=PT[2],
                     base=[_row(base_bwd) for _ in range(sweeps)],
                     opt=[_row(opt_bwd) for _ in range(sweeps)],
                     pinned=[BWD_K], configs={})],
        notes=[],
        before=dict(regressions=[dict(kernel=BWD_SHORT, phase="bwd", H=PT[0], HV=PT[1],
                                      T=PT[2], delta_ms=0.5, tol_ms=0.02)],
                    failing=[]))))


def _args(path, *extra):
    return gate.build_parser().parse_args([
        "--out-dir", str(path), "--gate-phase", "total", "--gate-gain-level", "kernel",
        "--sweeps", "4", "--drop-sweeps", "0", *extra,
    ])


# ---------------------------------------------------------------- the gate side


def test_blocked_point_that_holds_its_speed_at_matched_configs_passes(tmp_path):
    _write_grids(tmp_path, 1.5)
    assert gate.run_gate(_args(tmp_path)) == 2
    _write_confirm(tmp_path, 1.0, 1.0)
    assert gate.run_gate(_args(tmp_path)) == 0
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert [p["H"] for p in payload["confirm"]["points"]] == [PT[0]]
    assert payload["confirm"]["before"]["regressions"][0]["kernel"] == BWD_SHORT
    assert payload["kernel_gain"]["regressions"] == []
    report = (tmp_path / "gate.md").read_text()
    assert "## Config-matched re-measurement" in report
    assert f"first pass blocked on kernel {BWD_SHORT} bwd H={PT[0]} HV={PT[1]} T={PT[2]}" in report


def test_slowdown_that_survives_matched_configs_still_fails(tmp_path):
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.5)
    assert gate.run_gate(_args(tmp_path)) == 2
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert len(payload["kernel_gain"]["regressions"]) == 1


def test_a_run_without_a_confirm_pass_is_unchanged(tmp_path):
    _write_grids(tmp_path, 1.0)
    assert gate.run_gate(_args(tmp_path)) == 0
    assert "confirm" not in json.loads((tmp_path / "gate.json").read_text())
    assert "Config-matched" not in (tmp_path / "gate.md").read_text()


def test_a_judged_cold_sweep_does_not_block_the_swap(tmp_path):
    # A cold sweep writes compile_s/compile_count into its record and the gate
    # reads them before the warm-up drop, so a re-measurement that never ran cold
    # is not missing evidence the verdict is built on.
    _write_grids(tmp_path, 1.5)
    cold = json.loads((tmp_path / "grid_opt_s0.json").read_text())
    cold["results"][0]["compile_s"] = 12.0
    cold["results"][0]["compile_count"] = 3
    (tmp_path / "grid_opt_s0.json").write_text(json.dumps(cold))
    _write_confirm(tmp_path, 1.0, 1.0)
    assert gate.run_gate(_args(tmp_path)) == 0


def test_re_measurement_that_answers_another_question_is_not_used(tmp_path):
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0, sweeps=3)
    assert gate.run_gate(_args(tmp_path)) == 2
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert payload["confirm"]["points"] == []
    assert "3 sweep(s) against the 4/4 judged here" in payload["confirm"]["notes"][0]


def test_unreadable_confirm_keeps_the_measured_verdict(tmp_path):
    _write_grids(tmp_path, 1.5)
    (tmp_path / "confirm.json").write_text("{not json")
    assert gate.run_gate(_args(tmp_path)) == 2
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert "not readable" in payload["confirm"]["notes"][0]


def test_confirm_record_missing_a_judged_field_is_not_used(tmp_path):
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    payload = json.loads((tmp_path / "confirm.json").read_text())
    for row in payload["points"][0]["base"]:
        row.pop("profile")
    (tmp_path / "confirm.json").write_text(json.dumps(payload))
    assert gate.run_gate(_args(tmp_path)) == 2
    notes = json.loads((tmp_path / "gate.json").read_text())["confirm"]["notes"]
    assert "missing a field the judged sweeps carry" in notes[0]


def test_confirm_for_a_point_no_sweep_measured_is_not_used(tmp_path):
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    payload = json.loads((tmp_path / "confirm.json").read_text())
    payload["points"][0]["H"] = 24
    payload["points"][0]["HV"] = 24
    (tmp_path / "confirm.json").write_text(json.dumps(payload))
    assert gate.run_gate(_args(tmp_path)) == 2
    notes = json.loads((tmp_path / "gate.json").read_text())["confirm"]["notes"]
    assert "not measured in every judged sweep" in notes[0]


def test_confirm_record_that_times_fewer_kernels_is_not_used(tmp_path):
    # The fields are all there; the timings behind them are not. An empty
    # profile would drop the blocked kernel's row and leave the verdict judging
    # a smaller set of kernels than it blocked on.
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    payload = json.loads((tmp_path / "confirm.json").read_text())
    for row in payload["points"][0]["opt"]:
        row["profile"]["bwd"] = {}
    (tmp_path / "confirm.json").write_text(json.dumps(payload))
    assert gate.run_gate(_args(tmp_path)) == 2
    notes = json.loads((tmp_path / "gate.json").read_text())["confirm"]["notes"]
    assert "does not time every kernel" in notes[0]


@pytest.mark.parametrize("change", [
    "route", "last_sweep", "both_retries", "count", "missing_count", "missing_stage_time",
])
def test_confirmation_preserves_the_launches_behind_a_shared_label(tmp_path, change):
    merged = "pre_process_fwd_kernel_merged"
    stages = ("pre_process_fwd_stage1_h", "pre_process_fwd_stage2_m")

    def row(arm, sweep, retry):
        split = (change == "missing_stage_time" or (change == "route" and arm == "opt")
                 or (change == "last_sweep" and not retry and arm == "opt" and sweep == 3)
                 or (change == "both_retries" and retry))
        names = stages if split else (merged,)
        ms = 1.5 if arm == "opt" and not retry else 1.0
        profile = {name: dict(ms=ms / len(names), count=1) for name in names}
        return dict(H=PT[0], HV=PT[1], T=PT[2], cp=dict(fwd=10, profile=dict(fwd=profile)))

    meta = dict(cp=True, profile_iters=50, shapes=[PT[:2]], seqlens=[PT[2]])
    point = dict(H=PT[0], HV=PT[1], T=PT[2], pinned=[merged, *stages])
    for arm in ("base", "opt"):
        point[arm] = [row(arm, i, True) for i in range(4)]
        for i in range(4):
            grid = dict(meta=meta, results=[row(arm, i, False)])
            (tmp_path / f"grid_{arm}_s{i}.json").write_text(json.dumps(grid))
    last = point["opt"][-1]["cp"]["profile"]["fwd"]
    if change == "count":
        last[merged]["count"] = 2
    if change == "missing_count":
        del last[merged]["count"]
    if change == "missing_stage_time":
        del last[stages[0]]["ms"]
    (tmp_path / "confirm.json").write_text(json.dumps(dict(points=[point])))

    assert gate.run_gate(_args(tmp_path, "--gate-phase", "cp_fwd")) == 2
    result = json.loads((tmp_path / "gate.json").read_text())
    assert result["kernel_gain"]["regressions"][0]["kernel"] == "cp_pre_fwd"
    assert "launch" in result["confirm"]["notes"][0]


def test_no_gate_confirm_keeps_the_measured_verdict(tmp_path):
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    assert gate.run_gate(_args(tmp_path, "--no-gate-confirm")) == 2
    assert "confirm" not in json.loads((tmp_path / "gate.json").read_text())


def test_a_confirm_record_missing_a_judged_phase_is_not_used(tmp_path):
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    payload = json.loads((tmp_path / "confirm.json").read_text())
    for row in payload["points"][0]["base"]:
        row["e2e"].pop("total")
    (tmp_path / "confirm.json").write_text(json.dumps(payload))
    assert gate.run_gate(_args(tmp_path)) == 2
    notes = json.loads((tmp_path / "gate.json").read_text())["confirm"]["notes"]
    assert "does not time every kernel and phase" in notes[0]


def test_a_confirm_record_whose_phase_is_not_a_number_is_not_used(tmp_path):
    # A NaN never compares greater than a margin, so a phase the re-measurement
    # never measured would read as "no regression" rather than as a missing value.
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    payload = json.loads((tmp_path / "confirm.json").read_text())
    for row in payload["points"][0]["opt"]:
        row["e2e"]["total"] = float("nan")
    (tmp_path / "confirm.json").write_text(json.dumps(payload))
    assert gate.run_gate(_args(tmp_path)) == 2
    notes = json.loads((tmp_path / "gate.json").read_text())["confirm"]["notes"]
    assert "no usable timing for total" in notes[0]


def test_a_confirm_record_whose_kernel_row_has_no_time_is_not_used(tmp_path):
    # kernel_gain_rows drops a row it cannot pair, so the blocked regression
    # would disappear from the re-judged verdict instead of being measured again.
    _write_grids(tmp_path, 1.5)
    _write_confirm(tmp_path, 1.0, 1.0)
    payload = json.loads((tmp_path / "confirm.json").read_text())
    for row in payload["points"][0]["base"]:
        row["profile"]["bwd"][BWD_K]["ms"] = 0
    (tmp_path / "confirm.json").write_text(json.dumps(payload))
    assert gate.run_gate(_args(tmp_path)) == 2
    notes = json.loads((tmp_path / "gate.json").read_text())["confirm"]["notes"]
    assert f"no usable timing for bwd/{BWD_SHORT}" in notes[0]


# ------------------------------------------------------------ the evidence side


def _worker(path, arm, sweep, rec, applied=None, tags=None, kernels=None):
    meta = dict(pins=dict(source="pins.json", applied=applied or {}, skipped=[],
                          tags=tags or {}),
                kernels=kernels or {})
    (path / f"confirm_{arm}_{PT[0]}x{PT[1]}_T{PT[2]}_s{sweep}.json").write_text(
        json.dumps(dict(meta=meta, results=[rec])))


def _identity(src="abc", deps=None, wrap=None):
    part = dict(src=src, file="f", file_name="chunk.py", deps=deps or {})
    return [dict(part, wrap=wrap or {}, candidates=[])]


def _applied(cfg=None):
    cfg = cfg or dict(kwargs={"BLOCK_SIZE": 64}, num_warps=8, num_stages=2,
                      num_ctas=1, maxnreg=None, hooks=False)
    return {f"{BWD_K}|('k',)": cfg}


def _tags(status="pinned"):
    return {f"{BWD_K}|('k',)": status}


def _entry(path, sweeps=2, drop=0, labels=None, **kw):
    for sweep in range(sweeps):
        for arm in ("base", "opt"):
            _worker(path, arm, sweep, _row(1.0), **kw)
    return gate._confirm_entry(path, PT[0], PT[1], PT[2], sweeps, drop,
                               {BWD_SHORT} if labels is None else labels)


def test_matched_run_is_accepted(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags(),
                        kernels={BWD_K: _identity()})
    assert why is None
    assert entry["pinned"] == [BWD_K]
    assert len(entry["base"]) == len(entry["opt"]) == 2


def test_arms_on_different_configs_are_refused(tmp_path):
    other = _applied(dict(kwargs={"BLOCK_SIZE": 64}, num_warps=8, num_stages=4,
                          num_ctas=1, maxnreg=None, hooks=False))
    _worker(tmp_path, "base", 0, _row(1.0), applied=_applied(), tags=_tags(),
            kernels={BWD_K: _identity()})
    _worker(tmp_path, "opt", 0, _row(1.0), applied=other, tags=_tags(),
            kernels={BWD_K: _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, {BWD_SHORT})
    assert entry is None and "did not end up on the same configs" in why


def test_kernel_without_a_recorded_identity_is_refused(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags())
    assert entry is None and "no usable code identity was recorded" in why


def test_kernel_whose_function_cannot_be_named_is_refused(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags(),
                        kernels={BWD_K: [None]})
    assert entry is None and "no usable code identity was recorded" in why


def test_kernel_that_is_the_same_code_only_in_name(tmp_path):
    _worker(tmp_path, "base", 0, _row(1.0), applied=_applied(), tags=_tags(),
            kernels={BWD_K: _identity("base")})
    _worker(tmp_path, "opt", 0, _row(1.0), applied=_applied(), tags=_tags(),
            kernels={BWD_K: _identity("opt")})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, {BWD_SHORT})
    assert entry is None and "not the same code in both arms" in why


def test_changed_candidates_with_the_same_kernel_body_are_refused(tmp_path):
    for arm, warps in (("base", 4), ("opt", 8)):
        identity = _identity()
        identity[0]["candidates"] = [dict(num_warps=warps)]
        _worker(tmp_path, arm, 0, _row(1.0), applied=_applied(), tags=_tags(),
                kernels={BWD_K: identity})
    entry, why = gate._confirm_entry(tmp_path, *PT, 1, 0, {BWD_SHORT})
    assert entry is None and "not the same code" in why


def test_blocked_kernel_left_on_its_own_draw_is_refused(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags("unpinned"),
                        kernels={BWD_K: _identity()})
    assert entry is None and "on its own draw" in why


def test_blocked_kernel_that_was_not_pinned_is_refused(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags(),
                        kernels={BWD_K: _identity()}, labels={BWD_SHORT, "cp_pre_bwd"})
    assert entry is None and "not among the pinned ones" in why


def test_a_key_outside_the_blocked_label_left_on_its_own_draw_is_refused(tmp_path):
    # The phase and total cells of the same record sum every kernel, so a kernel
    # nobody blocked on still has to sit on its pin.
    tags = _tags()
    tags[f"{FWD_K}|('j',)"] = "unpinned"
    entry, why = _entry(tmp_path, applied=_applied(), tags=tags,
                        kernels={BWD_K: _identity()})
    assert entry is None and "on its own draw" in why


def test_a_symbol_behind_the_blocked_label_that_was_not_pinned_is_refused(tmp_path):
    # A label can be the sum of several symbols, so a pinned label says nothing
    # about a symbol behind it that no pin covers.
    dqkwg = "chunk_bwd_kernel_dqkwg"
    applied = {f"{dqkwg}|('k',)": _applied()[f"{BWD_K}|('k',)"]}
    row = _row(1.0)
    row["profile"]["bwd"][dqkwg] = {"ms": 0.4, "count": 1}
    row["profile"]["bwd"]["chunk_bwd_kernel_dw"] = {"ms": 0.2, "count": 1}
    for arm in ("base", "opt"):
        _worker(tmp_path, arm, 0, row, applied=applied, tags={f"{dqkwg}|('k',)": "pinned"},
                kernels={dqkwg: _identity(), "chunk_bwd_kernel_dw": _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, {"bwd_dqkwg"})
    assert entry is None and "chunk_bwd_kernel_dw" in why


def test_an_identity_that_left_a_part_unread_is_refused(tmp_path):
    part = dict(src="abc", file="f", file_name="chunk.py", deps=None)
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags(),
                        kernels={BWD_K: [dict(part, wrap={}, candidates=[])]})
    assert entry is None and "no usable code identity was recorded" in why


def test_a_blocked_label_nothing_was_timed_behind_is_refused(tmp_path):
    row = _row(1.0)
    row["profile"]["bwd"] = {}
    for arm in ("base", "opt"):
        _worker(tmp_path, arm, 0, row, applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, {BWD_SHORT})
    assert entry is None and "neither arm timed" in why


def test_a_point_with_no_named_cell_compares_every_pinned_kernel(tmp_path):
    # Nothing says which cell blocked, so the pass falls back to comparing every
    # kernel it pinned rather than to comparing nothing.
    for arm, src in (("base", "base"), ("opt", "opt")):
        _worker(tmp_path, arm, 0, _row(1.0), applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity(src)})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, set())
    assert entry is None and "not the same code in both arms" in why


def test_a_kernel_the_pr_changed_outside_the_blocked_label_is_not_refused(tmp_path):
    # The blocked cell is one kernel's own time; what another kernel compiles is
    # not part of the question that cell asks.
    applied = _applied()
    applied[f"{FWD_K}|('j',)"] = _applied()[f"{BWD_K}|('k',)"]
    tags = {f"{BWD_K}|('k',)": "pinned", f"{FWD_K}|('j',)": "pinned"}
    for sweep in range(2):
        for arm, src in (("base", "base"), ("opt", "opt")):
            _worker(tmp_path, arm, sweep, _row(1.0), applied=applied, tags=tags,
                    kernels={BWD_K: _identity("same"), FWD_K: _identity(src)})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 2, 0, {BWD_SHORT})
    assert why is None and entry is not None


def test_a_blocked_phase_compares_every_kernel_it_timed(tmp_path):
    # A phase cell sums every kernel it launched, so a kernel the PR changed is
    # part of what the cell measures even though nothing named it.
    for arm, src in (("base", "base"), ("opt", "opt")):
        _worker(tmp_path, arm, 0, _row(1.0), applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity(src)})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, set(), {"bwd"})
    assert entry is None and "not the same code in both arms" in why


def test_a_kernel_the_pr_changed_in_another_phase_is_not_refused(tmp_path):
    # The blocked cell is the bwd phase; what the fwd phase compiles is not part
    # of the question that cell asks.
    applied = _applied()
    applied[f"{FWD_K}|('j',)"] = _applied()[f"{BWD_K}|('k',)"]
    tags = {f"{BWD_K}|('k',)": "pinned", f"{FWD_K}|('j',)": "pinned"}
    for sweep in range(2):
        for arm, src in (("base", "base"), ("opt", "opt")):
            _worker(tmp_path, arm, sweep, _row(1.0), applied=applied, tags=tags,
                    kernels={BWD_K: _identity("same"), FWD_K: _identity(src)})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 2, 0, set(), {"bwd"})
    assert why is None and entry is not None


def test_a_total_cell_compares_both_launch_phases(tmp_path):
    applied = _applied()
    applied[f"{FWD_K}|('j',)"] = _applied()[f"{BWD_K}|('k',)"]
    tags = {f"{BWD_K}|('k',)": "pinned", f"{FWD_K}|('j',)": "pinned"}
    for arm, src in (("base", "base"), ("opt", "opt")):
        _worker(tmp_path, arm, 0, _row(1.0), applied=applied, tags=tags,
                kernels={BWD_K: _identity("same"), FWD_K: _identity(src)})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, set(), {"total"})
    assert entry is None and "not the same code in both arms" in why


def test_a_kernel_in_a_blocked_phase_that_was_not_pinned_is_refused(tmp_path):
    row = _row(1.0)
    row["profile"]["bwd"]["chunk_bwd_kernel_dw"] = {"ms": 0.2, "count": 1}
    for arm in ("base", "opt"):
        _worker(tmp_path, arm, 0, row, applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity(), "chunk_bwd_kernel_dw": _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, set(), {"bwd"})
    assert entry is None and "chunk_bwd_kernel_dw" in why


def test_a_kernel_without_an_autotuner_behind_a_blocked_cell_is_not_compared(tmp_path):
    # No autotuner means no draw: its time is the same in both passes, so a
    # matched-config re-measurement has nothing to account for in it.
    row = _row(1.0)
    row["profile"]["bwd"]["chunk_bwd_kernel_dw"] = {"ms": 0.2, "count": 1}
    for sweep in range(2):
        for arm in ("base", "opt"):
            _worker(tmp_path, arm, sweep, row, applied=_applied(), tags=_tags(),
                    kernels={BWD_K: _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 2, 0, set(), {"bwd"})
    assert why is None and entry is not None


def test_a_blocked_phase_nothing_was_timed_in_is_refused(tmp_path):
    for arm in ("base", "opt"):
        _worker(tmp_path, arm, 0, _row(1.0), applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, set(), {"cp_bwd"})
    assert entry is None and "neither arm timed an autotuned kernel in the blocked " \
                             "phase cp_bwd" in why


def test_a_blocked_phase_with_no_kernels_to_compare_is_refused(tmp_path):
    for arm in ("base", "opt"):
        _worker(tmp_path, arm, 0, _row(1.0), applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, set(), {"latency"})
    assert entry is None and "names no kernels" in why


def test_flagged_phases_reads_only_this_point():
    gate_json = dict(failing=[dict(H=PT[0], HV=PT[1], T=PT[2], phase="bwd"),
                              dict(H=PT[0], HV=PT[1], T=PT[2], phase="total"),
                              dict(H=PT[0], HV=PT[1], T=4096, phase="fwd")])
    assert gate.flagged_phases(gate_json, PT) == {"bwd", "total"}


def test_one_usable_sweep_is_refused(tmp_path):
    entry, why = _entry(tmp_path, sweeps=2, drop=1, applied=_applied(), tags=_tags(),
                        kernels={BWD_K: _identity()})
    assert entry is None and "fewer than 2 usable sweeps" in why


def test_a_failed_re_measurement_is_refused(tmp_path):
    rec = _row(1.0)
    rec["cp_error"] = "RuntimeError: boom"
    for arm in ("base", "opt"):
        _worker(tmp_path, arm, 0, rec, applied=_applied(), tags=_tags(),
                kernels={BWD_K: _identity()})
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, {BWD_SHORT})
    assert entry is None and "failed (RuntimeError: boom)" in why


def test_a_worker_that_ran_without_pins_is_refused(tmp_path):
    for arm in ("base", "opt"):
        (tmp_path / f"confirm_{arm}_{PT[0]}x{PT[1]}_T{PT[2]}_s0.json").write_text(
            json.dumps(dict(meta={}, results=[_row(1.0)])))
    entry, why = gate._confirm_entry(tmp_path, PT[0], PT[1], PT[2], 1, 0, {BWD_SHORT})
    assert entry is None and "ran without --pin-json" in why


def test_flags_name_the_points_and_kernels_a_verdict_blocks_on():
    verdict = dict(kernel_gain=dict(regressions=[
        dict(kernel=BWD_SHORT, H=16, HV=32, T=16384),
        dict(kernel="cp_pre_bwd", H=8, T=16384),
    ]), failing=[dict(H=8, HV=16, T=16384, phase="cp_total")])
    assert gate.flagged_points(verdict) == [(8, 8, 16384), (8, 16, 16384), (16, 32, 16384)]
    assert gate.flagged_kernels(verdict, (16, 32, 16384)) == {BWD_SHORT}
    assert gate.flagged_kernels(verdict, (8, 16, 16384)) == set()


def test_pin_map_merges_every_opt_sweep(tmp_path):
    (tmp_path / "grid_opt_s0.json").write_text(json.dumps(dict(
        meta={}, results=[], autotune_cfg={BWD_K: {"('k',)": dict(num_stages=4)}})))
    (tmp_path / "grid_opt_s1.json").write_text(json.dumps(dict(
        meta={}, results=[], autotune_cfg={BWD_K: {"('j',)": dict(num_stages=2)}})))
    assert gate.opt_pin_map(tmp_path) == {BWD_K: {"('k',)": dict(num_stages=4),
                                                  "('j',)": dict(num_stages=2)}}


# ------------------------------------------------------- the pass as a whole


def _blocked_gate(path):
    (path / "gate.json").write_text(json.dumps(dict(
        kernel_gain=dict(regressions=[dict(kernel=BWD_SHORT, H=PT[0], HV=PT[1], T=PT[2])]))))


def _stub_workers(monkeypatch, rc=0):
    monkeypatch.setattr(gate, "opt_pin_map", lambda out: {BWD_K: _applied()})
    monkeypatch.setattr(gate, "make_cache", lambda args, prefix: "cache")
    monkeypatch.setattr(gate, "cleanup_cache", lambda args, cache: None)
    monkeypatch.setattr(gate, "run_worker", lambda *a, **kw: rc)


def test_a_refused_point_is_still_written_to_confirm_json(tmp_path, monkeypatch):
    # A refusal that never reaches the report cannot be told apart from a pass
    # that never ran.
    _blocked_gate(tmp_path)
    _stub_workers(monkeypatch)
    args = _args(tmp_path)
    payload = gate.confirm_flagged(args, [("opt", "repo", "opt"), ("base", "repo", "base")],
                                   [(PT[0], PT[1])], lambda msg: None, 10.0, 0.0)
    assert payload["points"] == [] and payload["notes"]
    assert json.loads((tmp_path / "confirm.json").read_text())["notes"] == payload["notes"]


def test_a_pass_without_the_budget_for_it_still_reports_why(tmp_path, monkeypatch):
    _blocked_gate(tmp_path)
    _stub_workers(monkeypatch)
    args = _args(tmp_path, "--pod-timeout", "1")
    payload = gate.confirm_flagged(args, [("opt", "repo", "opt"), ("base", "repo", "base")],
                                   [(PT[0], PT[1])], lambda msg: None, 10.0, 0.0)
    assert payload["points"] == [] and "were not re-measured" in payload["notes"][0]
    assert json.loads((tmp_path / "confirm.json").read_text())["notes"] == payload["notes"]


# ------------------------------------------------------------- the pinning side


class _Cfg:
    def __init__(self, kwargs, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None,
                 pre_hook=None, post_hook=None, ir_override=None):
        self.kwargs = kwargs
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas
        self.maxnreg = maxnreg
        self.pre_hook = pre_hook
        self.post_hook = post_hook
        self.ir_override = ir_override


class _Tuner:
    """Draws its own config on the first launch of a key, like a real autotuner."""

    def __init__(self, name, configs):
        self.fn = types.SimpleNamespace(__name__=name)
        self.configs = configs
        self.cache = {}
        self.used = []

    def run(self, *args, **kwargs):
        key = ("k",)
        self.used.append(self.cache.get(key, self.configs[0]))
        self.cache.setdefault(key, self.configs[0])
        return "out"


def _fake_triton(monkeypatch, base=_Tuner):
    """A triton whose Autotuner is a fresh subclass, as a new process would have."""
    module = types.ModuleType("triton")
    module.Config = lambda **kw: _Cfg(kw["kwargs"], num_warps=kw["num_warps"],
                                      num_stages=kw["num_stages"], num_ctas=kw["num_ctas"],
                                      maxnreg=kw["maxnreg"])
    Autotuner = type("Autotuner", (base,), {})
    runtime = types.ModuleType("triton.runtime")
    autotuner_mod = types.ModuleType("triton.runtime.autotuner")
    autotuner_mod.Autotuner = Autotuner
    module.runtime, runtime.autotuner = runtime, autotuner_mod
    for name, mod in (("triton", module), ("triton.runtime", runtime),
                      ("triton.runtime.autotuner", autotuner_mod)):
        monkeypatch.setitem(sys.modules, name, mod)
    return Autotuner


def _pins_file(tmp_path, pins):
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    return tmp_path / "pins.json"


def test_first_launch_draws_and_every_later_launch_reads_the_pin(tmp_path, monkeypatch):
    own, wanted = _Cfg({"BLOCK_SIZE": 64}, num_stages=2), _Cfg({"BLOCK_SIZE": 64}, num_stages=4)
    Autotuner = _fake_triton(monkeypatch)
    tuner = Autotuner(BWD_K, [own])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))
    assert state["applied"] == {}
    tuner.run()
    tuner.run()
    assert tuner.used[0] is own
    assert gate._cfg_fields(tuner.used[1]) == gate._cfg_fields(wanted)
    assert state["tags"][f"{BWD_K}|('k',)"] == "pinned"
    assert state["applied"][f"{BWD_K}|('k',)"]["num_stages"] == 4


def test_a_tuner_that_only_exists_after_the_pins_are_installed_is_pinned(tmp_path, monkeypatch):
    # The backends a blocked point is usually blocked on are imported on first
    # use, inside the measurement, so they do not exist yet when pins are installed.
    own, wanted = _Cfg({"BLOCK_SIZE": 64}, num_stages=2), _Cfg({"BLOCK_SIZE": 64}, num_stages=4)
    Autotuner = _fake_triton(monkeypatch)
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))
    tuner = Autotuner(BWD_K, [own])
    tuner.run()
    tuner.run()
    assert tuner.used[0] is own
    assert gate._cfg_fields(tuner.used[1]) == gate._cfg_fields(wanted)
    assert state["tags"][f"{BWD_K}|('k',)"] == "pinned"


def test_two_tuners_of_one_name_are_both_pinned(tmp_path, monkeypatch):
    own, wanted = _Cfg({"BLOCK_SIZE": 64}, num_stages=2), _Cfg({"BLOCK_SIZE": 64}, num_stages=4)
    Autotuner = _fake_triton(monkeypatch)
    first, second = Autotuner(BWD_K, [own]), Autotuner(BWD_K, [own])
    gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))
    for tuner in (first, second):
        tuner.run()
        tuner.run()
        assert gate._cfg_fields(tuner.used[1]) == gate._cfg_fields(wanted)


def test_a_key_the_pins_do_not_name_stays_on_its_own_draw(tmp_path, monkeypatch):
    own = _Cfg({"BLOCK_SIZE": 64}, num_stages=2)
    Autotuner = _fake_triton(monkeypatch)
    tuner = Autotuner(BWD_K, [own])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('other',)": {}}}))
    tuner.run()
    tuner.run()
    assert tuner.used == [own, own]
    assert state["applied"] == {}
    assert state["tags"][f"{BWD_K}|('k',)"] == "unpinned"


class _ReloadingTuner(_Tuner):
    """A tuner that reloads a config of its own between launches."""

    def run(self, *args, **kwargs):
        self.cache[("k",)] = self.configs[0]
        return super().run(*args, **kwargs)


def test_a_cache_that_reloads_its_own_config_is_recorded_as_violated(tmp_path, monkeypatch):
    own, wanted = _Cfg({"BLOCK_SIZE": 64}, num_stages=2), _Cfg({"BLOCK_SIZE": 64}, num_stages=4)
    Autotuner = _fake_triton(monkeypatch, _ReloadingTuner)
    tuner = Autotuner(BWD_K, [own])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))
    tuner.run()
    assert state["tags"][f"{BWD_K}|('k',)"] == "pinned"
    tuner.run()
    assert state["tags"][f"{BWD_K}|('k',)"].startswith("violated")
    assert gate._cfg_fields(tuner.used[1]) == gate._cfg_fields(own)
    # The report line is written once, not once per launch.
    assert len(state["skipped"]) == 1


def test_a_config_that_differs_only_in_ir_override_is_not_the_pinned_one(tmp_path, monkeypatch):
    own = _Cfg({"BLOCK_SIZE": 64}, ir_override="own")
    wanted = _Cfg({"BLOCK_SIZE": 64}, ir_override="pinned")
    Autotuner = _fake_triton(monkeypatch, _ReloadingTuner)
    tuner = Autotuner(BWD_K, [own])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))
    tuner.run()
    assert state["tags"][f"{BWD_K}|('k',)"] == "pinned"
    tuner.run()
    assert state["tags"][f"{BWD_K}|('k',)"].startswith("violated")


def test_a_recorded_config_with_a_hook_is_not_pinned(tmp_path, monkeypatch):
    own = _Cfg({"BLOCK_SIZE": 64})
    Autotuner = _fake_triton(monkeypatch)
    tuner = Autotuner(BWD_K, [own])
    want = gate._cfg_fields(_Cfg({"BLOCK_SIZE": 64}, num_stages=4))
    want["hooks"] = True
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": want}}))
    tuner.run()
    tuner.run()
    assert tuner.used == [own, own]
    assert state["applied"] == {}
    assert "carries a hook" in state["skipped"][0]


def test_a_config_reloaded_before_the_launch_still_runs_the_pin(tmp_path, monkeypatch):
    # fla's CachedAutotuner reloads a config of its own before every launch under
    # FLA_CACHE_MODE=always, outside the tuner this wraps, so pinning only after
    # the launch would leave the measured launch on fla's pick.
    own, wanted = _Cfg({"BLOCK_SIZE": 64}, num_stages=2), _Cfg({"BLOCK_SIZE": 64}, num_stages=4)
    Autotuner = _fake_triton(monkeypatch)
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))

    class _OuterReloading(Autotuner):
        def run(self, *args, **kwargs):
            self.cache[("k",)] = self.configs[0]
            return super().run(*args, **kwargs)

    tuner = _OuterReloading(BWD_K, [own])
    tuner.run()
    tuner.run()
    assert [gate._cfg_fields(c) for c in tuner.used] == [gate._cfg_fields(wanted)] * 2
    assert state["tags"][f"{BWD_K}|('k',)"] == "pinned"
    assert state["skipped"] == []


def test_a_launch_that_leaves_the_pin_gone_is_recorded_as_violated(tmp_path, monkeypatch):
    # The key is no longer in the cache to look at after the launch, so checking
    # only what the cache still holds would read the run as pinned.
    own, wanted = _Cfg({"BLOCK_SIZE": 64}, num_stages=2), _Cfg({"BLOCK_SIZE": 64}, num_stages=4)

    class _ForgettingTuner(_Tuner):
        def run(self, *args, **kwargs):
            out = super().run(*args, **kwargs)
            if len(self.used) > 1:
                self.cache.pop(("k",), None)
            return out

    Autotuner = _fake_triton(monkeypatch, _ForgettingTuner)
    tuner = Autotuner(BWD_K, [own])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(wanted)}}))
    tuner.run()
    assert state["tags"][f"{BWD_K}|('k',)"] == "pinned"
    tuner.run()
    assert gate._cfg_fields(tuner.used[1]) == gate._cfg_fields(wanted)
    assert state["tags"][f"{BWD_K}|('k',)"].startswith("violated")


def test_a_tuner_no_pin_names_is_recorded_as_unpinned(tmp_path, monkeypatch):
    own = _Cfg({"BLOCK_SIZE": 64})
    Autotuner = _fake_triton(monkeypatch)
    tuner = Autotuner("other_kernel", [own, _Cfg({"BLOCK_SIZE": 32})])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(own)}}))
    tuner.run()
    assert state["tags"]["other_kernel|('k',)"] == "unpinned"
    assert state["applied"] == {}


def test_a_single_candidate_tuner_no_pin_names_has_no_draw_to_record(tmp_path, monkeypatch):
    own = _Cfg({"BLOCK_SIZE": 64})
    Autotuner = _fake_triton(monkeypatch)
    tuner = Autotuner("other_kernel", [own])
    state = gate.install_pins(_pins_file(tmp_path, {BWD_K: {"('k',)": gate._cfg_fields(own)}}))
    tuner.run()
    assert state["tags"] == {}
    assert state["applied"] == {}


def test_a_pinned_worker_needs_a_warm_up(tmp_path):
    # The launch that puts a key into the cache runs the tuner's own draw, so a
    # worker with no warm-up would time that draw and still report pinned keys.
    args = gate.build_parser().parse_args([
        "--mode", "bench", "--out", str(tmp_path / "worker.json"),
        "--pin-json", str(_pins_file(tmp_path, {BWD_K: {"('k',)": {}}})), "--warmup", "0",
    ])
    assert gate.cmd_bench(args) == 3
    assert not (tmp_path / "worker.json").exists()


def test_pinned_config_prefers_the_tuners_own_candidate(tmp_path, monkeypatch):
    candidate = _Cfg({"BLOCK_SIZE": 64}, num_stages=4)
    tuner = _Tuner(BWD_K, [_Cfg({"BLOCK_SIZE": 64}, num_stages=2), candidate])
    want = gate._cfg_fields(candidate)
    assert gate._pinned_config(tuner, want, types.SimpleNamespace(Config=_Cfg)) is candidate


@pytest.mark.parametrize("field", ["num_warps", "num_stages", "maxnreg"])
def test_pinned_config_rebuilds_what_the_tuner_does_not_offer(field):
    tuner = _Tuner(BWD_K, [_Cfg({"BLOCK_SIZE": 64})])
    want = gate._cfg_fields(_Cfg({"BLOCK_SIZE": 64}))
    want[field] = 7
    cfg = gate._pinned_config(tuner, want, types.SimpleNamespace(
        Config=lambda **kw: _Cfg(kw["kwargs"], num_warps=kw["num_warps"],
                                 num_stages=kw["num_stages"], num_ctas=kw["num_ctas"],
                                 maxnreg=kw["maxnreg"])))
    assert cfg is not tuner.configs[0] and getattr(cfg, field) == 7


def test_pinned_config_rebuild_carries_an_ir_override():
    tuner = _Tuner(BWD_K, [_Cfg({"BLOCK_SIZE": 64})])
    want = gate._cfg_fields(_Cfg({"BLOCK_SIZE": 64}))
    want["ir_override"] = "ttgir"
    cfg = gate._pinned_config(tuner, want, types.SimpleNamespace(
        Config=lambda **kw: _Cfg(kw["kwargs"], num_warps=kw["num_warps"],
                                 num_stages=kw["num_stages"], num_ctas=kw["num_ctas"],
                                 maxnreg=kw["maxnreg"], ir_override=kw.get("ir_override"))))
    assert cfg is not tuner.configs[0] and cfg.ir_override == "ttgir"


def test_candidates_are_compared_as_data_not_as_objects():
    a, b = _Tuner(BWD_K, [_Cfg({"BLOCK_SIZE": 64}, num_stages=2)]), \
        _Tuner(BWD_K, [_Cfg({"BLOCK_SIZE": 64}, num_stages=2)])
    assert gate._candidates(a) == gate._candidates(b)
    b.configs = [_Cfg({"BLOCK_SIZE": 128}, num_stages=2)]
    assert gate._candidates(a) != gate._candidates(b)


class _FakeAutotuner:
    def __init__(self, fn, configs=()):
        self.fn, self.configs, self.cache = fn, list(configs), {}


class _FakeHeuristics:
    def __init__(self, fn):
        self.fn = fn


def test_a_kernel_autotuned_outside_its_heuristics_is_still_named(monkeypatch):
    # @triton.autotune can sit outside @triton.heuristics, and the object under
    # the tuner then has no __name__ of its own.
    def kernel():
        pass

    tuner = _FakeAutotuner(_FakeHeuristics(kernel))
    unnamed = _FakeAutotuner(types.SimpleNamespace(fn=None))
    module = types.ModuleType("fla.fake")
    module.tuner, module.wrapped, module.unnamed = tuner, _FakeHeuristics(tuner), unnamed
    autotuner_mod = types.ModuleType("triton.runtime.autotuner")
    autotuner_mod.Autotuner = _FakeAutotuner
    runtime = types.ModuleType("triton.runtime")
    runtime.autotuner = autotuner_mod
    root = types.ModuleType("triton")
    root.runtime = runtime
    for name, mod in (("triton", root), ("triton.runtime", runtime),
                      ("triton.runtime.autotuner", autotuner_mod), ("fla.fake", module)):
        monkeypatch.setitem(sys.modules, name, mod)
    assert gate._tuner_fn(tuner) is kernel
    assert gate._tuner_fn(unnamed) is None
    assert gate._autotuners() == {"kernel": [tuner]}


# ----------------------------------------------------------- the identity side


def _jit(py):
    """A JIT-style wrapper: it carries the name, and its own source is not readable."""
    return types.SimpleNamespace(__name__=py.__name__, fn=py)


def _helper():
    return 1


_helper.__module__ = "fla.fake"


def _kernel_alone():
    return 1


def _kernel_calling_a_helper():
    return _helper()


def _unreadable(name):
    ns = {}
    exec(f"def {name}():\n    return 1\n", ns)  # noqa: S102 - a function with no source
    ns[name].__module__ = "fla.fake"
    return ns[name]


def test_identity_reads_the_python_function_behind_a_jit_wrapper():
    ident = gate._kernel_identity(_FakeAutotuner(_jit(_kernel_alone), []))
    assert ident is not None
    assert ident["src"] and ident["file"] and ident["file_name"].endswith(".py")
    assert ident["deps"] == {} and ident["wrap"] == {} and ident["candidates"] == []


def test_identity_follows_the_fla_helper_a_kernel_calls():
    ident = gate._kernel_identity(_FakeAutotuner(_jit(_kernel_calling_a_helper), []))
    assert ident is not None and ident["deps"]["_helper"]["src"]
    assert ident["deps"]["_helper"]["file_name"].endswith(".py")


def test_two_trees_of_the_same_code_share_one_identity():
    first = gate._kernel_identity(_FakeAutotuner(_jit(_kernel_calling_a_helper), []))
    second = gate._kernel_identity(_FakeAutotuner(_jit(_kernel_calling_a_helper), []))
    assert first == second


def test_a_helper_that_cannot_be_read_leaves_no_identity(monkeypatch):
    monkeypatch.setitem(_kernel_calling_a_helper.__globals__, "_helper",
                        _unreadable("hidden_helper"))
    assert gate._kernel_identity(_FakeAutotuner(_jit(_kernel_calling_a_helper), [])) is None


def test_a_kernel_whose_own_source_cannot_be_read_leaves_no_identity():
    assert gate._kernel_identity(_FakeAutotuner(_jit(_unreadable("hidden_kernel")), [])) is None


def test_identity_follows_the_hook_that_filters_the_candidates():
    tuner = _FakeAutotuner(_jit(_kernel_alone), [])
    tuner.prune_configs_by = {"early_config_prune": _helper}
    ident = gate._kernel_identity(tuner)
    assert ident is not None and ident["wrap"]["prune_configs_by.early_config_prune"]["src"]


def test_a_hook_that_cannot_be_read_leaves_no_identity():
    tuner = _FakeAutotuner(_jit(_kernel_alone), [])
    tuner.prune_configs_by = {"early_config_prune": _unreadable("hidden_hook")}
    assert gate._kernel_identity(tuner) is None


def test_identity_follows_the_heuristics_wrapped_around_a_kernel():
    # A heuristic decides the constexprs the kernel is compiled with, so it is
    # part of what the kernel runs even when the kernel's own text never changed.
    heur = _FakeHeuristics(_jit(_kernel_alone))
    heur.values = {"BLOCK_SIZE": _helper}
    ident = gate._kernel_identity(_FakeAutotuner(heur, []))
    assert ident is not None and ident["wrap"]["fn.values.BLOCK_SIZE"]["src"]


def test_a_heuristic_that_cannot_be_read_leaves_no_identity():
    heur = _FakeHeuristics(_jit(_kernel_alone))
    heur.values = {"BLOCK_SIZE": _unreadable("hidden_value")}
    assert gate._kernel_identity(_FakeAutotuner(heur, [])) is None


def _values_with_a_lambda():
    return {
        "USE_WINDOW": lambda args: _helper(args),
    }


def test_a_heuristic_written_as_a_dict_literal_lambda_is_still_followed():
    # inspect.getsource of such a lambda is a fragment rather than a module, so
    # the names in it have to be read without parsing it as one.
    heur = _FakeHeuristics(_jit(_kernel_alone))
    heur.values = _values_with_a_lambda()
    ident = gate._kernel_identity(_FakeAutotuner(heur, []))
    assert ident is not None
    assert ident["wrap"]["fn.values.USE_WINDOW"]["deps"]["_helper"]["src"]
