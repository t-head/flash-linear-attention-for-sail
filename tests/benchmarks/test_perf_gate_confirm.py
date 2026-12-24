# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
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


# ------------------------------------------------------------ the evidence side


def _worker(path, arm, sweep, rec, applied=None, tags=None, kernels=None):
    meta = dict(pins=dict(source="pins.json", applied=applied or {}, skipped=[],
                          tags=tags or {}),
                kernels=kernels or {})
    (path / f"confirm_{arm}_{PT[0]}x{PT[1]}_T{PT[2]}_s{sweep}.json").write_text(
        json.dumps(dict(meta=meta, results=[rec])))


def _identity(src="abc"):
    return [dict(src=src, file="f", file_name="chunk.py", candidates=[])]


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


def test_blocked_kernel_left_on_its_own_draw_is_refused(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags("unpinned"),
                        kernels={BWD_K: _identity()})
    assert entry is None and "on its own draw" in why


def test_blocked_kernel_that_was_not_pinned_is_refused(tmp_path):
    entry, why = _entry(tmp_path, applied=_applied(), tags=_tags(),
                        kernels={BWD_K: _identity()}, labels={BWD_SHORT, "cp_pre_bwd"})
    assert entry is None and "not among the pinned ones" in why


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


# ------------------------------------------------------------- the pinning side


class _Cfg:
    def __init__(self, kwargs, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None,
                 pre_hook=None, post_hook=None):
        self.kwargs = kwargs
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas
        self.maxnreg = maxnreg
        self.pre_hook = pre_hook
        self.post_hook = post_hook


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


def _fake_triton(monkeypatch):
    """A triton whose Autotuner is a fresh subclass, as a new process would have."""
    module = types.ModuleType("triton")
    module.Config = lambda **kw: _Cfg(kw["kwargs"], num_warps=kw["num_warps"],
                                      num_stages=kw["num_stages"], num_ctas=kw["num_ctas"],
                                      maxnreg=kw["maxnreg"])
    Autotuner = type("Autotuner", (_Tuner,), {})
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
