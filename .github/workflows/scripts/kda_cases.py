# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Select the M890P training suite plus changed KDA tests in the PR merge checkout."""

import ast
import subprocess
import sys
from pathlib import Path

MODULE = Path("tests/ops/test_kda.py")


def split_tests(source):
    tests, shared = {}, []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            tests[node.name] = ast.dump(node)
        else:
            shared.append(ast.dump(node))
    return tests, shared


def select_cases(base):
    cases = Path(__file__).with_name("casecmd-kda.list").read_text().splitlines()
    if not base:
        return cases
    full = [f"python -m pytest -v {MODULE} --durations=10"]
    try:
        before = subprocess.check_output(["git", "-c", f"safe.directory={Path.cwd()}", "show", f"{base}:{MODULE}"])
    except subprocess.CalledProcessError:
        return full
    old, old_shared = split_tests(before)
    new, shared = split_tests(MODULE.read_bytes())
    if shared != old_shared or old.keys() - new.keys():
        return full
    selected = {arg for line in cases if not line.startswith("#") for arg in line.split()}
    for name, definition in new.items():
        target = f"{MODULE}::{name}"
        if definition != old.get(name) and target not in selected:
            cases.append(f"python -m pytest -v {target} --durations=10")
    return cases


if __name__ == "__main__":
    print(*select_cases(sys.argv[1]), sep="\n")
