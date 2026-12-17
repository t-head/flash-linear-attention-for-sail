# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Identify events eligible to reuse a matching GDN gate verdict."""

import json
import os
import sys
import urllib.request


def get_attempt(path):
    url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['REPO']}/actions/runs/{os.environ['GITHUB_RUN_ID']}/attempts/1"
    request = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def can_replay(event, action, attempt, get=get_attempt):
    if event == "pull_request":
        return attempt == "1" and action in {"edited", "labeled", "unlabeled", "reopened"}
    if event != "pull_request_review":
        return False
    if attempt == "1":
        return True
    if attempt != "2":
        return False

    # approval can advance the attempt counter before any job starts
    try:
        first = get("")
        if first["conclusion"] != "action_required" or first["run_attempt"] != 1:
            return False
        if get("/jobs?per_page=1")["total_count"] != 0:
            return False
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"::notice::Cannot verify the first review attempt ({type(exc).__name__}), measuring again")
        return False
    print("::notice::First review attempt was action_required with no jobs, checking the stored verdict")
    return True


if __name__ == "__main__":
    sys.exit(0 if can_replay(os.environ["EVENT"], os.environ["ACTION"], os.environ["RUN_ATTEMPT"]) else 1)
