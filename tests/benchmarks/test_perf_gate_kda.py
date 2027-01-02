# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Host-only regression tests for the KDA training gate."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import benchmark_gdn_all as gate

SCOPE = Path(__file__).parents[2] / ".github/workflows/scripts/kda-scope.sh"
VERDICT = SCOPE.parent / "perf-gate/verdict.py"


@pytest.mark.parametrize(("before", "after", "expected"), [
    ([], ["fla/ops/kda/chunk.py"], "perf"),
    ([], ["fla/ops/kda/backends/ppu/kernel.py", "fla/ops/utils/cumsum.py"], "perf"),
    ([], ["fla/layers/kda.py"], "skip"),
    (["fla/ops/kda/gate.py"], ["fla/ops/common/gate.py"], "perf"),
    ([], ["tests/ops/test_kda.py"], "ut"),
    ([], [".github/workflows/scripts/casecmd-kda.list"], "ut"),
    ([], [".github/workflows/scripts/kda_cases.py"], "ut"),
    ([], ["fla/ops/kda/backends/triton_ascend/chunk_bwd.py", "fla/ops/kda/README.md"], "skip"),
    ([], ["fla/ops/precond_kda/chunk.py", "fla/ops/gated_delta_rule/chunk.py", "fla/ops/utils/cumsum.py"], "skip"),
    ([], [".github/workflows/ppu-kda-perf-gate.yml", "benchmarks/benchmark_gdn_all.py"], "skip"),
])
def test_kda_scope(tmp_path, before, after, expected):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    def snapshot(paths, *parents):
        git("read-tree", "--empty")
        for name in paths:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            git("add", name)
        tree = git("write-tree")
        return git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit-tree", tree, "-m", "test", *parents)

    git("init", "-q")
    base = snapshot(before)
    head = snapshot(after, "-p", base)
    target = snapshot([*before, "fla/ops/kda/target_only.py"], "-p", base)
    result = subprocess.check_output(["bash", SCOPE, target, head], cwd=tmp_path, text=True)
    assert result.splitlines() == {"perf": [f"base={base}", "ut=true"], "ut": ["ut=true"], "skip": []}[expected]


def test_kda_case_selection(tmp_path):
    module = Path("tests/ops/test_kda.py")
    path = tmp_path / module
    path.parent.mkdir(parents=True)
    source = "def test_chunk(): pass\n@pytest.mark.parametrize('n', [1])\ndef test_other(n): pass\n"
    path.write_text(source)
    git = ["git", "-C", tmp_path, "-c", "user.name=Test", "-c", "user.email=test@example.org"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", module], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)

    def select(content):
        path.write_text(content)
        cmd = [sys.executable, SCOPE.parent / "kda_cases.py", "HEAD"]
        return subprocess.check_output(cmd, cwd=tmp_path, text=True).splitlines()

    fixed = (SCOPE.parent / "casecmd-kda.list").read_text().splitlines()
    assert select(source.replace("test_chunk(): pass", "test_chunk(): assert True")) == fixed
    assert select(source.replace("[1]", "[2]") + "def test_new(): pass\n") == [
        *fixed,
        f"python -m pytest -v {module}::test_other --durations=10",
        f"python -m pytest -v {module}::test_new --durations=10",
    ]
    assert select("import os\n" + source) == [f"python -m pytest -v {module} --durations=10"]


def test_kda_training_inputs(monkeypatch):
    from unittest.mock import MagicMock

    torch = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    beta = MagicMock()
    torch.randn.side_effect = lambda *shape, **kwargs: beta if shape == (gate.B, 64, 2) else MagicMock()
    op = MagicMock()
    fwd, bwd = gate._make_kda_fns(64, 2, op)
    fwd()
    bwd()
    kwargs = op.call_args.kwargs
    assert kwargs["use_qk_l2norm_in_kernel"] and kwargs["use_beta_sigmoid_in_kernel"]
    assert kwargs["beta"] is beta.bfloat16.return_value
    assert torch.autograd.grad.call_args.args[1][4] is kwargs["beta"]


def test_kda_worker_uses_the_same_operator_for_confirm(monkeypatch):
    args = gate.build_parser().parse_args(["--operator", "kda", "--no-cp", "--shapes", "96,48", "--seq-lens", "8192"])
    assert gate.resolve_shapes(args) == [(48, 48), (96, 96)]
    commands = []
    monkeypatch.setattr(gate, "_run_logged", lambda cmd, *a, **kw: commands.append(cmd))
    for pins in (None, "pins.json"):
        gate.run_worker(args, "base", "repo", "tag", "cache", "out", "48x48", "8192", pin_json=pins)
    for command in commands:
        worker = gate.build_parser().parse_args(command[3:])
        assert worker.operator == "kda" and not worker.cp
    args.shapes = "96x48"
    with pytest.raises(SystemExit, match="equal key and value heads"):
        gate.resolve_shapes(args)


def test_kda_verdict_matches_the_provisioned_checkouts(tmp_path):
    repo = tmp_path / "pr"
    subprocess.run(["git", "init", "-q", repo], check=True)
    git = ["git", "-C", repo, "-c", "user.name=Test", "-c", "user.email=test@example.org"]
    for name in ("base", "head"):
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", name], check=True)
    base = subprocess.check_output([*git, "rev-parse", "HEAD^"], text=True).strip()
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    args = gate.build_parser().parse_args([
        "--operator", "kda", "--opt-repo", str(repo), "--base-mode", "git", "--base-ref", base, "--out-dir", str(tmp_path),
    ])
    checkout, _, cleanup = gate.provision_base(args, print)
    try:
        report = dict(
            operator="kda",
            verdict="pass",
            base=dict(commit=gate.repo_commit(checkout, full=True)),
            opt=dict(commit=gate.repo_commit(repo, full=True)),
        )
    finally:
        cleanup()
    path = tmp_path / "gate.json"
    cmd = [sys.executable, VERDICT, path, "true", "--expect", "kda", base, head]
    assert subprocess.run(cmd).returncode == 3
    path.write_text(json.dumps(report))
    assert subprocess.run(cmd).returncode == 0
    for change in (dict(operator="gdn"), dict(base=dict(commit=head)), dict(opt=dict(commit=base)), dict(opt=None)):
        path.write_text(json.dumps(report | change))
        assert subprocess.run(cmd).returncode == 3


@pytest.mark.parametrize(("scenario", "expected"), [
    ("stable", 0), ("slow", 2), ("empty", 3), ("partial", 3), ("zero", 3), ("mixed", 3),
])
def test_kda_kernel_regression_with_unchanged_total(tmp_path, scenario, expected):
    for arm in ("base", "opt"):
        meta = dict(operator="kda", shapes=[[48, 48], [96, 96]], seqlens=[8192], profile_iters=50)
        meta["kda_in_kernel_qk_beta"] = scenario != "mixed" or arm == "opt"
        kernel = "chunk_kda_bwd_kernel_intra" + ("_safe_gate" if arm == "opt" else "")
        rows = []
        for h in (48, 96):
            profile = {
                "fwd": {"kda_gate_chunk_cumsum_vector_kernel": dict(ms=0.5, count=1)},
                "bwd": {"chunk_bwd_kernel_dv_local": dict(ms=0.3, count=1), kernel: dict(ms=1.0, count=1)},
            }
            rows.append(dict(H=h, HV=h, T=8192, e2e=dict(fwd=4, bwd=10, total=14), profile=profile))
        bwd = rows[0]["profile"]["bwd"]
        if arm == "opt" and scenario == "slow":
            bwd[kernel]["ms"] = 1.1
        if arm == "opt" and scenario == "empty":
            bwd.clear()
        for i in range(4):
            if i == 2 and arm == "opt":
                # Only one of the three retained sweeps still times this kernel.
                if scenario == "partial":
                    del bwd[kernel]
                elif scenario == "zero":
                    bwd[kernel]["ms"] = 0.0
            (tmp_path / f"grid_{arm}_s{i}.json").write_text(json.dumps(dict(meta=meta, results=rows)))
    args = gate.build_parser().parse_args([
        "--operator", "kda", "--out-dir", str(tmp_path), "--gate", "--gate-phase", "fwd,bwd,total", "--sweeps", "4",
    ])
    assert gate.run_aggregate(args) == expected
    result = json.loads((tmp_path / "gate.json").read_text())
    assert result["operator"] == "kda"
    assert result["sweeps"]["used"] == 3
    assert len(result["cells"]) == 6
    assert len(result["kernel_gain"]["units"]) == 3
    assert [r["H"] for r in result["kernel_gain"]["regressions"]] == ([48] if expected == 2 else [])
    if expected == 3:
        if scenario == "mixed":
            assert any("different Q/K normalization" in p for p in result["problems"])
        else:
            kind = "inconsistent" if scenario == "partial" else "missing"
            assert any(f"{kind} KDA bwd kernel profile" in p for p in result["problems"])
    assert "KDA performance gate" in (tmp_path / "gate.md").read_text()
    assert "raw BF16 beta logits" in (tmp_path / "gate.md").read_text()
    assert "KDA" in (tmp_path / "tables.md").read_text()
