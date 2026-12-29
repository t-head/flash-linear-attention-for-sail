# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Exercise the actual PPU workflow scope decisions in a disposable release repository."""

import ast
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from benchmarks.benchmark_gdn_all import is_fla_kernel, short

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / '.github/workflows'
PERF = 'ppu-gdn-perf-gate'
UT = 'fla-ut-test-ppu'
RELEASE = 'v0.6.2'
BOARD = 'ZW-M890P'
GDN = 'fla/ops/gated_delta_rule/chunk_fwd_intra.py'


def workflow(name):
    return yaml.load((WORKFLOWS / f'{name}.yml').read_text(), Loader=yaml.BaseLoader)


def git(repo, *args):
    return subprocess.check_output(
        ['git', *args], cwd=repo, text=True,
        env={'PATH': os.environ['PATH'], 'HOME': str(repo), 'GIT_CONFIG_NOSYSTEM': '1'},
    ).strip()


def checkout(repo, path):
    git(repo, 'init', '-q')
    git(repo, 'config', 'user.name', 'Workflow fixture')
    git(repo, 'config', 'user.email', 'fixture@example.invalid')
    git(repo, 'commit', '--allow-empty', '-qm', 'root')
    git(repo, 'commit', '--allow-empty', '-qm', 'base')
    git(repo, 'update-ref', f'refs/remotes/origin/{RELEASE}', 'HEAD')
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text('change')
    git(repo, 'add', path)
    git(repo, 'commit', '-qm', 'change')
    helper = '.github/workflows/scripts/perf-gate/can_replay.py'
    (repo / helper).parent.mkdir(parents=True, exist_ok=True)
    (repo / helper).write_bytes((ROOT / helper).read_bytes())


def scope(repo, name, *, tier='fast', **overrides):
    config = workflow(name)
    job = next(iter(config['jobs'].values()))
    body = next(step['run'] for step in job['steps'] if step.get('id') == 'scope')
    out = repo / 'output'
    out.write_text('')
    env = dict(config['env'], PATH=os.environ['PATH'], HOME=str(repo), GITHUB_OUTPUT=str(out),
               BOARD=BOARD, EVENT='pull_request', ACTION='opened', RUN_ATTEMPT='1',
               BASE_REF=RELEASE, IS_FORK='false', KDA='false', RUN_KDA='false')
    env.update(overrides)
    body = body.replace("${{ github.event_name }}", env['EVENT']).replace("${{ inputs.tier || 'fast' }}", tier)
    body = body.replace('/wl_nas/devops/fla-ci/perf/heads/', '$HOME/heads/')
    subprocess.run(['bash', '-ec', body], cwd=repo, env=env, check=True)
    return dict(row.split('=', 1) for row in out.read_text().splitlines())


def test_ppu_suite_paths():
    commands = (WORKFLOWS / 'scripts/casecmd.list').read_text().splitlines()
    paths = set()
    for line in commands:
        if not line or line.startswith('#'):
            continue
        subprocess.run(['sh', '-n', '-c', line], check=True)
        paths.update(re.findall(r'tests/[\w/]+\.py', line))
    backend = ROOT / 'fla/ops/gated_delta_rule/backends/ppu.py'
    common = ROOT / 'fla/ops/common/backends/ppu'
    if not backend.exists() and not common.exists():
        paths.discard('tests/ops/test_gdn_ppu.py')
    assert 'tests/ops/test_gdn.py' in paths and 'tests/ops/test_gdn_kernels.py' in paths
    pattern = workflow(UT)['env']['UT_PATHS']
    for path in sorted(paths):
        assert (ROOT / path).is_file(), path
        assert re.search(pattern, path), path


def test_release_defaults():
    assert RELEASE in workflow('ci')['on']['pull_request']['branches']
    inputs = workflow(PERF)['on']['workflow_dispatch']['inputs']
    assert inputs['base_ref']['default'] == RELEASE
    assert inputs['tier']['default'] == 'fast'


@pytest.mark.parametrize(('path', 'title', 'ut', 'tier'), [
    (GDN, '', True, 'fast'),
    (GDN, '[Perf] GDN', True, 'full'),
    ('fla/modules/causal_conv1d/ops.py', 'refactor(gdn): conv', True, 'full'),
    ('fla/ops/kda/chunk.py', 'perf(kda): tune', True, None),
    ('fla/ops/common/backends/triton_ascend/foo.py', '', False, None),
    ('tests/ops/test_gdn_ppu.py', '', True, None),
    ('tests/models/utils.py', '', True, None),
    ('README.md', '[Perf] notes', False, None),
    ('.github/workflows/scripts/perf-gate/verdict.py', '[Perf] reporting', False, 'fast'),
])
def test_path_scope(tmp_path, path, title, ut, tier):
    checkout(tmp_path, path)
    assert scope(tmp_path, UT)['run'] == str(ut).lower()
    result = scope(tmp_path, PERF, PR_TITLE=title)
    assert result['run'] == str(tier is not None).lower()
    assert result.get('tier') == tier
    if tier:
        assert result['block'] == str(bool(title)).lower()
        assert result['sweeps'] == '4'
        assert result['seqlens'] == '16384'
        assert len(result['shapes'].split(',')) == (1 if tier == 'fast' else 9)


def test_kda_training_selection(tmp_path):
    source = ast.parse((ROOT / 'tests/ops/test_kda.py').read_text())
    functions = {node.name for node in source.body if isinstance(node, ast.FunctionDef)}
    cases = (WORKFLOWS / 'scripts/casecmd-kda.list').read_text()
    targets = set(re.findall(r'tests/ops/test_kda\.py::(\w+)', cases))
    assert {'test_chunk', 'test_gate', 'test_fused_recurrent'} <= targets <= functions
    checkout(tmp_path, 'fla/ops/kda/chunk.py')
    for run in ('true', 'false'):
        result = scope(tmp_path, UT, KDA='true', RUN_KDA=run)
        assert result['run'] == result['kda_only'] == 'true'
        assert result['kda'] == run
    assert scope(tmp_path, PERF, PR_TITLE='[Perf] KDA training')['run'] == 'false'


def test_manual_and_non_release(tmp_path):
    checkout(tmp_path, 'README.md')
    assert scope(tmp_path, UT, BASE_REF='')['run'] == 'true'
    for tier in ('fast', 'full'):
        result = scope(tmp_path, PERF, EVENT='workflow_dispatch', tier=tier)
        assert result['tier'] == tier and result['block'] == 'true'
    assert scope(tmp_path, PERF, BASE_REF='main')['run'] == 'false'


def test_fork_workflow_change(tmp_path):
    checkout(tmp_path, '.github/workflows/ppu-gdn-perf-gate.yml')
    assert scope(tmp_path, PERF, IS_FORK='true')['run'] == 'false'


def test_replay_requires_matching_base_and_policy(tmp_path):
    checkout(tmp_path, GDN)
    result = scope(tmp_path, PERF)
    assert result['base_sha'] == git(tmp_path, 'rev-parse', 'HEAD^')
    stored = tmp_path / 'heads' / git(tmp_path, 'rev-parse', 'HEAD')
    stored.mkdir(parents=True)
    (stored / f'{BOARD}.policy').write_text('block=false tier=fast grid=' + result['grid'] + '\n')
    (stored / f'{BOARD}.gate.json').write_text('{}')
    assert scope(tmp_path, PERF, ACTION='edited')['replay'] == 'true'
    assert scope(tmp_path, PERF, ACTION='edited', RUN_ATTEMPT='2')['run'] == 'true'
    assert scope(tmp_path, PERF, ACTION='labeled', PR_LABELS='perf')['run'] == 'true'
    assert scope(tmp_path, PERF, EVENT='workflow_dispatch')['run'] == 'true'
    # Move the comparison point without changing HEAD or the grid of shapes.
    git(tmp_path, 'update-ref', f'refs/remotes/origin/{RELEASE}', 'HEAD^^')
    moved = scope(tmp_path, PERF, ACTION='edited')
    assert moved['run'] == 'true' and moved['replay'] == 'false'
    assert moved['grid'] != result['grid']


@pytest.mark.parametrize(('suffix', 'label'), [
    ('fwd_kernel_h_ppu', 'fwd_h_blockdim64'),
    ('bwd_kernel_dhu_ppu', 'bwd_dhu_blockdim64'),
    ('fwd_kernel_inter_solve', 'fwd_inter_solve'),
    ('fwd_kernel_intra_sub_chunk', 'fwd_intra_sub_chunk'),
    ('fwd_kernel_wy', 'recompute_w_u'),
    ('bwd_kernel_wy_dqkg', 'bwd_wy_dqkg'),
])
def test_kernel_names(suffix, label):
    name = 'chunk_gated_delta_rule_' + suffix
    assert is_fla_kernel(name) and short(name) == label
