# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Host-only checks for GDN gate review approvals and explicit reruns."""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / ".github/workflows/scripts/perf-gate/can_replay.py"
can_replay = runpy.run_path(str(SCRIPT))["can_replay"]


@pytest.mark.parametrize(("event", "action", "attempt", "expected"), [
    ("pull_request_review", "submitted", "1", True),
    ("pull_request_review", "submitted", "3", False),
    ("pull_request", "edited", "1", True),
    ("pull_request", "labeled", "1", True),
    ("pull_request", "unlabeled", "1", True),
    ("pull_request", "reopened", "1", True),
    ("pull_request", "edited", "2", False),
    ("pull_request", "synchronize", "1", False),
    ("pull_request", "ready_for_review", "1", False),
    ("workflow_dispatch", "", "1", False),
])
def test_replay_without_attempt_lookup(event, action, attempt, expected):
    def unexpected(path):
        pytest.fail(f"unexpected attempt lookup {path}")

    assert can_replay(event, action, attempt, unexpected) is expected


@pytest.mark.parametrize(("conclusion", "jobs", "expected"), [
    ("action_required", 0, True),
    ("action_required", 1, False),
    ("failure", 2, False),
    ("success", 2, False),
    ("cancelled", 0, False),
])
def test_second_review_attempt(conclusion, jobs, expected):
    responses = {"": {"run_attempt": 1, "conclusion": conclusion}, "/jobs?per_page=1": {"total_count": jobs}}
    assert can_replay("pull_request_review", "submitted", "2", responses.get) is expected


def test_unavailable_attempt_history_measures_again():
    def unavailable(path):
        raise TimeoutError

    assert not can_replay("pull_request_review", "submitted", "2", unavailable)
    assert not can_replay("pull_request_review", "submitted", "2", lambda path: {})
