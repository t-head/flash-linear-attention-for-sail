# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Select a KDA training grid and regression policy after the path check."""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

DECLARATION = re.compile(
    r"\[(perf|refactor)(?::([^\]]*))?\]|^(perf|refactor)(?:\(([^)]*)\))?!?:",
    re.IGNORECASE,
)


def policy(title, labels, subjects):
    labels = {label.lower() for label in labels}
    full = "perf-full" in labels or bool(subjects and "[perf-full]" in subjects[0].lower())
    claims = set()
    for label in labels:
        if re.fullmatch(r"(?:perf|refactor)(?::[a-z0-9]+)?", label):
            name, _, scope = label.partition(":")
            if scope in {"", "kda", "m890p", "890p"}:
                claims.add(name)
    for text in [title, *subjects]:
        for tag, target, prefix, scope in DECLARATION.findall(text.lower()):
            if (target or scope) in {"", "kda", "m890p", "890p"}:
                claims.add(tag or prefix)
    if claims:
        return ("perf" if "perf" in claims else "refactor"), "full"
    return "advisory", "full" if full else "fast"


def check_report(data, report, base, head, tier):
    verdict = data["verdict"]
    if (data["operator"] != "kda" or data["base"]["commit"] != base or data["opt"]["commit"] != head
            or verdict not in {"pass", "fail"}):
        raise ValueError("Missing or mismatched KDA verdict")
    heads = [48, 96] if tier == "full" else [48]
    expected = {(h, h, 8192, phase) for h in heads for phase in ("fwd", "bwd", "total")}
    cells = data["cells"]
    grid = {(c["H"], c.get("HV", c["H"]), c["T"], c["phase"]) for c in cells}
    if len(cells) != len(expected) or grid != expected:
        raise ValueError("Incomplete KDA grid")
    sweeps = data["sweeps"]
    if min(sweeps["files_base"], sweeps["files_opt"]) < 4 or sweeps["used"] < 3:
        raise ValueError("Incomplete paired sweeps")
    gain = data["kernel_gain"]
    phases = {u["phase"] for u in gain["units"] if u["points"] >= len(heads) and u["kernel"]}
    if gain["level"] != "kernel" or not {"fwd", "bwd"} <= phases:
        raise ValueError("Missing per-kernel profiles")
    for row in [*cells, *gain["units"]]:
        for field in ("base_ms", "opt_ms", "speedup"):
            if not math.isfinite(row[field]) or row[field] <= 0:
                raise ValueError("Invalid KDA timing")
    if report.split("\n", 1)[0] != f"# KDA performance gate on ZW-M890P: {verdict.upper()}":
        raise ValueError("Mismatched KDA summary")
    return verdict


def measurement(action):
    out = Path(os.environ["REPORT_DIR"])
    base, head = os.environ["MERGE_BASE"], os.environ["PR_HEAD"]
    mode, tier = os.environ["POLICY"], os.environ["TIER"]
    key = [os.environ["PR_NUMBER"], os.environ["TARGET"], base, head, mode, tier]
    if action == "replay":
        try:
            if json.loads((out / "policy.json").read_text()) != key:
                return
            check_report(json.loads((out / "gate.json").read_text()), (out / "gate.md").read_text(), base, head, tier)
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            print("::notice::No matching KDA result. Measuring again.")
            return
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            print("hit=true", file=f)
        return

    data = json.loads((out / "gate.json").read_text())
    verdict = check_report(data, (out / "gate.md").read_text(), base, head, tier)
    if mode == "advisory" and verdict == "fail":
        print("::warning::KDA regression reported under the advisory policy.")
    (out / "policy.json").write_text(json.dumps(key))


if __name__ == "__main__":
    if sys.argv[1] in {"replay", "validate"}:
        measurement(sys.argv[1])
        sys.exit(0)
    with open(os.environ["GITHUB_EVENT_PATH"]) as f:
        pr = json.load(f)["pull_request"]
    subjects = subprocess.check_output(
        ["git", "log", "--format=%s", f"{sys.argv[1]}..{sys.argv[2]}"], text=True, errors="replace",
    ).splitlines()
    mode, tier = policy(pr["title"], [label["name"] for label in pr["labels"]], subjects)
    print(f"policy={mode}")
    print(f"tier={tier}")
