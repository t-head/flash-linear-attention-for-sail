# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Host-only tests for the PPU GDN gate and its PR report."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

from benchmarks import benchmark_gdn_all as gate


def test_training_grid_matches_both_ci_tiers():
    workflow = Path(__file__).parents[2] / ".github/workflows/ppu-gdn-perf-gate.yml"
    full, fast = re.findall(r"^ +shapes=([\dx,]+)$", workflow.read_text(), re.MULTILINE)
    args = gate.build_parser().parse_args(["--shapes-preset", "train"])
    expected = [(2, 4), (2, 6), (2, 8), (4, 8), (4, 16), (8, 16), (8, 24), (16, 16), (16, 32)]
    assert sorted(gate.parse_shapes_spec(full)) == gate.resolve_shapes(args) == expected
    assert gate.parse_shapes_spec(fast) == [(8, 16)]


def test_full_report_plots_every_training_point(tmp_path):
    args = gate.build_parser().parse_args([
        "--out-dir", str(tmp_path), "--shapes-preset", "train", "--gate-gain-level", "phase", "--gate-phase", "all",
    ])
    shapes = gate.resolve_shapes(args)
    meta = dict(shapes=shapes, seqlens=[16384], cp=True, cp_api=True)
    for arm in ("base", "opt"):
        rows = [dict(H=h, HV=hv, T=16384, e2e=dict(total=100 + i if arm == "base" else 100), cp=dict(fwd=2, bwd=3))
                for i, (h, hv) in enumerate(shapes)]
        for index in range(4):
            (tmp_path / f"grid_{arm}_s{index}.json").write_text(json.dumps(dict(meta=meta, results=rows)))
    assert gate.run_gate(args) == 0
    report = (tmp_path / "gate.md").read_text()
    assert json.loads(re.search(r"x-axis (.*)", report)[1]) == [f"{h}x{hv}" for h, hv in shapes]
    assert json.loads(re.search(r"bar (.*)", report)[1]) == [(100 + i) / 100 for i in range(len(shapes))]
    assert report.split("## All points")[1].count("| 16384 |") == len(shapes)


def test_compiler_listener_counts_misses_and_preserves_existing_listener():
    events = []
    compilation = SimpleNamespace(listener=lambda **event: events.append(event["cache_hit"]))
    triton = SimpleNamespace(knobs=SimpleNamespace(compilation=compilation))
    _, samples = gate._track_compilation(triton)
    times = SimpleNamespace(ir_initialization=100000, total_lowering=1200000, store_results=200000)
    for hit in (True, False):
        compilation.listener(times=times, cache_hit=hit)
    assert events == [True, False]
    assert samples == [1.5]


def test_legacy_compiler_timing(monkeypatch):
    compiler = SimpleNamespace(compile=lambda src: src.upper())
    triton = SimpleNamespace(compiler=compiler, compile=compiler.compile)
    ticks = iter([1.0, 3.5])
    monkeypatch.setattr(gate.time, "perf_counter", lambda: next(ticks))
    _, samples = gate._track_compilation(triton)
    assert triton.compile is compiler.compile
    assert compiler.compile(src="kernel") == "KERNEL"
    assert samples == [2.5]


def test_gate_separates_cold_cost_from_paired_speedup(tmp_path):
    for arm, compile_s, timings in (("base", 10, [1, 10, 20, 30]), ("opt", 15, [100, 5, 20, 15])):
        for index, total in enumerate(timings):
            meta = {"shapes": [[8, 16]], "seqlens": [16384]}
            row = dict(H=8, HV=16, T=16384, e2e=dict(total=total))
            if not index:
                meta["cold"] = dict(compile_s=compile_s, compile_count=3, grid_s=compile_s + 5, source="test", complete=True)
                row["compile_s"] = compile_s
            (tmp_path / f"grid_{arm}_s{index}.json").write_text(json.dumps(dict(meta=meta, results=[row])))
    args = gate.build_parser().parse_args(["--out-dir", str(tmp_path), "--gate-gain-level", "phase", "--sweeps", "4"])
    assert gate.run_gate(args) == 0
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert payload["sweeps"]["used"] == 3
    assert payload["cold"]["compile_s"] == {"delta_s": 5, "delta_pct": 50}
    assert payload["pooled"]["total"] == 2
    report = (tmp_path / "gate.md").read_text()
    assert "mermaid" not in report
    assert "## Kernels" in report and "## All points" in report
    assert "| 8x16 | 20.000 | 15.000 | 2.000× | +100.0% |" in report
    assert "| Triton compile | 10.00 s | 15.00 s | +5.00 s | +50.0%" in report
    assert "| 8x16 | 16384 | 10.00 s | 15.00 s | +5.00 s | +50.0%" in report


def test_compilation_cost_follows_first_use_order():
    base = dict(complete=True, source="listener", compile_s=12, compile_count=3, grid_s=18)
    opt = dict(base, compile_s=10)
    b = {(2, 8, 16384): {"compile_s": 12}, (4, 8, 16384): {"compile_s": 0}}
    o = {(2, 8, 16384): {"compile_s": 9}, (4, 8, 16384): {"compile_s": 1}}
    cold = gate._cold_comparison(base, opt, b, o)
    assert [p["delta_pct"] for p in cold["points"]] == [-25.0, None]
    report = "\n".join(gate._cold_lines(cold))
    assert "| 2x8 | 16384 | 12.00 s | 9.00 s | -3.00 s | -25.0% |" in report
    assert "| 4x8 | 16384 | 0.00 s | 1.00 s | +1.00 s | — |" in report
    assert "compile_s" not in gate._cold_comparison(base, opt, b, dict(reversed(o.items())))


def test_missing_or_incompatible_compile_data_has_no_delta():
    base = dict(complete=True, source="listener", compile_s=12, grid_s=18)
    assert not gate._cold_lines(gate._cold_comparison(None, None, {}, {}))
    for opt in (None, dict(base, complete=False), dict(base, source="calls"), dict(base, compile_s=None)):
        cold = gate._cold_comparison(base, opt, {}, {})
        assert "compile_s" not in cold
        assert "unavailable" in "\n".join(gate._cold_lines(cold))


def test_chart_keeps_gqa_pairs_and_sequence_lengths_separate():
    cells = [dict(H=h, HV=8, T=t, phase="total", speedup=v, base_ms=v, opt_ms=1)
             for h, t, v in [(2, 8192, 1.2), (4, 8192, 0.9), (2, 16384, 1.1)]]
    report = "\n".join(gate._speedup_lines(cells))
    assert report.count("xychart-beta") == 1
    assert "T = 16384" in report and "| 2x8 | 1.100 | 1.000 | 1.100× | +10.0% |" in report
    assert 'x-axis ["2x8", "4x8"]' in report
    assert "bar [1.2000, 0.9000]" in report
    assert "-10.0%" in report
    assert not gate._speedup_lines([{"phase": "cp_fwd"}])


def test_warm_retry_fits_after_expensive_cold_pair(tmp_path, monkeypatch):
    args = gate.build_parser().parse_args(["--gate", "--sweeps", "4", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(gate, "provision_base", lambda args, log: ("base", "repo", None))
    monkeypatch.setattr(gate, "preflight", lambda *args: None)
    monkeypatch.setattr(gate, "make_cache", lambda args, prefix: prefix)
    monkeypatch.setattr(gate, "pod_budget_left", lambda *args: 1080)
    elapsed = [0]
    monkeypatch.setattr(gate.time, "monotonic", lambda: elapsed[0])

    def worker(args, arm, repo, tag, cache, out, *rest, **kwargs):
        elapsed[0] += 4700 if out.endswith("_s0.json") else 35
        Path(out).touch()
        return 0

    def aggregate(args):
        if (tmp_path / "grid_base_r0.json").exists():
            return 0
        (tmp_path / "gate.json").write_text('{"verdict":"infra","cells":[{"reason":"unstable"}]}')
        return 3

    monkeypatch.setattr(gate, "run_worker", worker)
    monkeypatch.setattr(gate, "run_aggregate", aggregate)
    assert gate.cmd_all(args) == 0
    assert (tmp_path / "grid_opt_r0.json").exists()
    assert not gate.needs_remeasure(tmp_path, 70, gate.PUBLISH_MARGIN_S + 69)[0]


def test_regression_with_legacy_grid_still_blocks(tmp_path):
    for arm, total in (("base", 1), ("opt", 1.25)):
        for index in range(4):
            row = dict(H=16, T=16384, e2e=dict(total=total))
            (tmp_path / f"grid_{arm}_s{index}.json").write_text(json.dumps(dict(meta={}, results=[row])))
    args = gate.build_parser().parse_args(["--out-dir", str(tmp_path), "--gate-gain-level", "phase"])
    assert gate.run_gate(args) == 2
    report = (tmp_path / "gate.md").read_text()
    assert "Compilation time" not in report
    assert "0.800× | -20.0%" in report


def test_noise_breach_inside_sweep_scatter_does_not_block(tmp_path):
    # Median speedup 0.939 sits 0.011 under the 0.950 bar, but the sweeps span
    # 0.926..0.980 -- wider than twice the breach -- so the point is board noise,
    # not a regression. The paired margin cancels common jitter; a real slowdown
    # reads consistently across sweeps. It is reported as non-blocking noise.
    opt_totals = [108, 107, 106, 102]
    for arm in ("base", "opt"):
        for index in range(4):
            total = 100 if arm == "base" else opt_totals[index]
            row = dict(H=16, T=16384, e2e=dict(total=total))
            (tmp_path / f"grid_{arm}_s{index}.json").write_text(json.dumps(dict(meta={}, results=[row])))
    args = gate.build_parser().parse_args([
        "--out-dir", str(tmp_path), "--gate-gain-level", "phase",
        "--gate-tol", "0.05", "--sweeps", "4", "--drop-sweeps", "0",
    ])
    assert gate.run_gate(args) == 0
    report = (tmp_path / "gate.md").read_text()
    assert "## Noise" in report
    assert "## Infra problems" not in report
    assert "non-blocking" in report


_FWD_K = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
_BWD_K = "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"


def _write_kernel_grids(path, opt_fwd, opt_bwd):
    meta = dict(profile_iters=50, shapes=[(16, 32)], seqlens=[16384])
    for arm in ("base", "opt"):
        for index in range(4):
            fwd = 1.0 if arm == "base" else opt_fwd[index]
            bwd = 1.0 if arm == "base" else opt_bwd[index]
            row = dict(H=16, HV=32, T=16384, e2e=dict(total=100),
                       profile=dict(fwd={_FWD_K: {"ms": fwd, "count": 1}},
                                    bwd={_BWD_K: {"ms": bwd, "count": 1}}))
            (path / f"grid_{arm}_s{index}.json").write_text(json.dumps(dict(meta=meta, results=[row])))


def _kernel_gate_args(path):
    return gate.build_parser().parse_args([
        "--out-dir", str(path), "--gate-phase", "total", "--gate-gain-level", "kernel",
        "--sweeps", "4", "--drop-sweeps", "0",
    ])


def test_kernel_noise_is_non_blocking(tmp_path):
    # fwd_h median +2.3% but one sweep held its speed (min margin <= 0) and the
    # scatter swallows the breach -> noise: unstable=yes yet pass=yes, verdict PASS.
    _write_kernel_grids(tmp_path, [1.015, 1.021, 1.025, 1.060], [1.0, 1.0, 1.0, 1.0])
    assert gate.run_gate(_kernel_gate_args(tmp_path)) == 0
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert len(payload["noise"]) == 1
    assert payload["kernel_gain"]["regressions"] == []
    unit = {u["kernel"]: u for u in payload["kernel_gain"]["units"]}["fwd_h_blockdim64"]
    assert unit["unstable"] == 1 and unit["regressed"] == 0
    report = (tmp_path / "gate.md").read_text()
    row = [l for l in report.splitlines() if l.startswith("| fwd | fwd_h_blockdim64")]
    assert row and row[0].endswith("| yes | yes |")


def test_kernel_noise_does_not_hide_a_consistent_regression(tmp_path):
    # Same noise on fwd_h, but bwd_dhu breaches in every sweep (min margin > 0):
    # a consistent slowdown stays a regression however wide the scatter, so the
    # verdict is FAIL and the noise point does not mask it.
    _write_kernel_grids(tmp_path, [1.015, 1.021, 1.025, 1.060], [1.5, 1.5, 1.5, 1.5])
    assert gate.run_gate(_kernel_gate_args(tmp_path)) == 2
    payload = json.loads((tmp_path / "gate.json").read_text())
    regs = payload["kernel_gain"]["regressions"]
    assert len(regs) == 1 and regs[0]["kernel"] == "bwd_dhu_blockdim64"


def test_every_sweep_breaching_is_a_regression_not_noise(tmp_path):
    # opt [1.1, 1.1, 1.4, 1.1] vs base 1.0: every sweep is over the 2% allowance,
    # so the large spread (0.30 ms) does not make it noise -- it is a regression.
    _write_kernel_grids(tmp_path, [1.1, 1.1, 1.4, 1.1], [1.0, 1.0, 1.0, 1.0])
    assert gate.run_gate(_kernel_gate_args(tmp_path)) == 2
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert len(payload["kernel_gain"]["regressions"]) == 1
    assert payload["noise"] == []


def _write_kernel_grids_with_src(path, opt_fwd, opt_bwd, fwd_changed=False):
    # Fake arm trees so the verdict can read kernel source: identical text means
    # the PR left the kernel unchanged; a different body means it changed.
    fwd_src = f"def {_FWD_K}(x):\n    return x + 1\n"
    fwd_opt = f"def {_FWD_K}(x):\n    return x + 2\n" if fwd_changed else fwd_src
    bwd_src = f"def {_BWD_K}(x):\n    return x * 2\n"
    repos = {}
    for arm, fwd in (("base", fwd_src), ("opt", fwd_opt)):
        ops = path / arm / "fla" / "ops"
        ops.mkdir(parents=True, exist_ok=True)
        (ops / "k.py").write_text(fwd + "\n" + bwd_src)
        repos[arm] = str(path / arm)
    meta = dict(profile_iters=50, shapes=[(16, 32)], seqlens=[16384])
    for arm in ("base", "opt"):
        m = dict(meta, repo=repos[arm])
        for index in range(4):
            fwd = 1.0 if arm == "base" else opt_fwd[index]
            bwd = 1.0 if arm == "base" else opt_bwd[index]
            row = dict(H=16, HV=32, T=16384, e2e=dict(total=100),
                       profile=dict(fwd={_FWD_K: {"ms": fwd, "count": 1}},
                                    bwd={_BWD_K: {"ms": bwd, "count": 1}}))
            (path / f"grid_{arm}_s{index}.json").write_text(
                json.dumps(dict(meta=m, results=[row])))


def test_unchanged_kernel_consistent_breach_is_non_blocking(tmp_path):
    # fwd_h breaches in every sweep, but its source is byte-identical between the
    # arms: the PR cannot have slowed it, so the gap is autotune pick / board noise
    # and the verdict PASSes with the point reported as non-blocking noise.
    _write_kernel_grids_with_src(tmp_path, [1.1, 1.1, 1.1, 1.1], [1.0, 1.0, 1.0, 1.0])
    assert gate.run_gate(_kernel_gate_args(tmp_path)) == 0
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert payload["kernel_gain"]["regressions"] == []
    assert len(payload["noise"]) == 1
    unit = {u["kernel"]: u for u in payload["kernel_gain"]["units"]}["fwd_h_blockdim64"]
    assert unit["regressed"] == 0 and unit["unchanged"] == 1


def test_changed_kernel_consistent_breach_still_blocks(tmp_path):
    # Same breach, but the opt arm's fwd_h body differs: a real code change is
    # judged strictly, so the consistent slowdown stays a regression.
    _write_kernel_grids_with_src(tmp_path, [1.1, 1.1, 1.1, 1.1], [1.0, 1.0, 1.0, 1.0],
                                 fwd_changed=True)
    assert gate.run_gate(_kernel_gate_args(tmp_path)) == 2
    payload = json.loads((tmp_path / "gate.json").read_text())
    regs = payload["kernel_gain"]["regressions"]
    assert len(regs) == 1 and regs[0]["kernel"] == "fwd_h_blockdim64"
