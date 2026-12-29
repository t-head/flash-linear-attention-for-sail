# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""GDN and KDA end-to-end and per-kernel benchmark campaigns.

For dense BF16 KDA training use ``--operator kda --heads 96,48 --seq-lens 8192``
with a KDA-capable baseline. CP and standalone launch units are GDN-only.

Single-file merge of three former helpers:
  * bench_kernel_grid.py -- measure one (arm, H, T) grid point with torch.profiler
  * run_all.sh           -- paired-by-H campaign driver with cold caches
  * aggregate.py         -- markdown tables (T1 E2E, T2/T3 per-kernel, optional T4 CP)

Modes
-----
all        Drive the campaign: for each H run opt then base back-to-back, each
           arm with its own fresh Triton cache, then aggregate tables.
           Run inside the GPU container, or on the host with
           ``--docker-container <name>`` (the container must see /cpfs at the
           same absolute paths as the host, otherwise the worker cwd fails).
bench      Worker: measure ONE arm over the H x T grid and write
           ``grid_<arm>_H<H>.json``. Requires torch + the PPU runtime.
aggregate  Rebuild ``tables.md`` from the JSONs already in --out-dir.
           Pure stdlib; no GPU/torch needed.

Ratio convention: speedup = base_ms / opt_ms  (> 1 means the opt arm is faster).

Cold-cache rule: each arm gets a brand-new TRITON_CACHE_DIR per campaign.
PYTHONPATH selects the fla tree; every JSON records the resolved fla file and
the repo HEAD commit in ``meta`` (verify them before trusting a table).

Examples
--------
Host, full campaign via docker:
  python3 benchmark_gdn_all.py --docker-container relax-ppu

Inside the container:
  python benchmark_gdn_all.py --mode all --out-dir out

Smoke (2 min, one grid point, numbers are NOT conclusions):
  python benchmark_gdn_all.py --mode all --heads 8 --seq-lens 4096 \
      --warmup 2 --repeats 3 --profile-iters 2 --out-dir out/_smoke

Tables only (e.g. after moving JSONs around):
  python benchmark_gdn_all.py --mode aggregate --out-dir out --include-cp

Single-kernel mode (default ``--kernels all`` = whole module):
  python benchmark_gdn_all.py --list-kernels
  python benchmark_gdn_all.py --docker-container relax-ppu \
      --kernels fwd_h,bwd_dhu --heads 8,16,32 --seq-lens 16384
Each unit is timed on its own (CUDA events + profiler) on a context built once
per (H, T), and the campaign writes a K table instead of T1/T2/T3.

Baseline provisioning (``--base-mode``; default ``auto``)
-------------------------------------------------------
CI usually has only a clean checkout of the PR and no prepared base tree.
``auto`` picks the first available: ``repo`` (``--base-repo`` has fla/) ->
``archive`` (``--base-archive`` = wheel/zip/tar.gz, fully offline) ->
``git`` (``--base-ref`` = branch/tag/sha, cut as a ``git worktree`` from
``--opt-repo``) -> ``pip`` (``--base-version``, needs an index).

For PR gating the base arm must be the *target branch*, not fla-0.5.2, or every
PR looks ~1.6x faster and a regression cannot be detected.

CI gate
-------
  # 1) CI training grid from #31, one cold sweep and three paired measurements
  python3 benchmark_gdn_all.py --docker-container <ct> --device 0 \
      --opt-repo "$PWD" --base-mode git --base-ref origin/v0.6.0 \
      --shapes-preset train --seq-lens 16384 --sweeps 4 --gate --gate-phase all \
      --gate-tol 0.05 --out-dir out/ci_$BUILD_ID

  # 2) offline / no git history: ship a pinned wheel or sdist with the runner
  python3 benchmark_gdn_all.py ... --base-mode archive \
      --base-archive /opt/baseline/flash_linear_attention-0.5.2-py3-none-any.whl

  # 3) preflight only: resolve the base arm and print its identity
  python3 benchmark_gdn_all.py --base-mode archive --base-archive <pkg> \
      --provision-only --out-dir out/ci_preflight

The first module sweep records cumulative Triton compiler time and grid wall
time separately in ``gate.json`` and ``gate.md``. The s0 worker files attribute
compilations to the first point that needs them. Later points reuse the cache.
Neither cost affects the verdict.

``--sweeps N`` runs the full H x T grid N times per arm and ``--drop-sweeps``
drops the first (compile/clock-ramp) sweeps; the gate judges the median of the
remaining paired speedups. Every kernel is judged on its own time: one that
gets slower than ``max(--gate-kernel-tol * its own time,
--gate-kernel-tol-abs)`` fails the run, because a loss inside a single kernel
disappears once it is averaged into the e2e total. The relative bound is 2% by
default and the absolute floor 8 us; they meet at 400 us, so a short kernel
(the cumsum pass is 3..31 us) is judged on the floor and a longer one on its
own size, with no step in the allowance at the knee. A breach counts as
evidence only while that point's own sweeps agree within twice it; scatter
twice the breach or wider makes the point noise -- reported but not blocking,
since the paired margin cancels common jitter and a real slowdown reads
consistently across sweeps. Kernel rows need
``--profile-iters > 0``; ``--gate-gain-level phase`` falls back to judging the
pooled phase speedup instead (the per-phase median over the grid, the same
number the verdict prints) while still printing the per-kernel table, just
without judging on it. The e2e total keeps its own regression check
either way. No gain is required: a run that leaves the kernels where they
were is a pass.

Each arm autotunes on its own, so an untouched kernel can land on different
configs in the two arms and read as a regression the noise rule cannot see --
every sweep of one job shares that job's draw. When a point is blocked, it is
therefore measured again in fresh processes with both arms forced onto the
configs the opt arm actually ran, and the verdict is re-judged on that evidence
under the same tolerances (``--no-gate-confirm`` turns the pass off). The swap
only happens when both arms ended up on identical configs and every autotuned
kernel behind a blocked cell is the same code with the same candidates in both
arms, so a PR that narrowed a candidate list keeps its verdict.

``--min-speedup`` adds a gain bar on top (the best kernel at kernel level, the
judged phase at phase level), and ``--gate-gain-phase`` picks the phases that
bar covers. The CI gate does not set one. Exit codes: 0 pass, 2 regression, 3
infra/config.
"""
import argparse
import contextlib
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

B = 1
HEAD_DIM = 128
CHUNK = 64

DEFAULT_OPT_REPO = "/cpfs/share/murong/rebase_fla_to_0.5.2"
DEFAULT_BASE_REPO = "/cpfs/share/murong/fla_v052_base"

FLA_MARKERS = ("chunk_gated", "chunk_fwd", "chunk_bwd", "chunk_local_cumsum",
               "chunk_kda", "kda_gate", "chunk_gla_fwd_kernel_o", "fused_beta_sigmoid_", "l2norm_fwd_kernel", "l2norm_bwd_kernel",
               "recompute_w_u", "prepare_wy", "gdn_gate", "merge_fwd_bwd",
               "pre_process", "solve_tril", "chunk_scaled_dot", "causal_conv",
               # v0.6.0 split the CP pre-process into chunk_cp_fwd_kernel_h /
               # chunk_cp_bwd_kernel_dh (chunk_fwd.py / chunk_bwd.py) plus
               # chunk_cp_fwd_bwd_kernel_merge (chunk_merge.py); the old
               # pre_process/merge markers above never match those names.
               "chunk_cp_fwd", "chunk_cp_bwd")


# ---------------------------------------------------------------------------
# measurement (worker side; torch is imported lazily so host modes stay light)
# ---------------------------------------------------------------------------
def setup_fla(operator="gdn"):
    import fla
    if operator == "kda":
        from fla.ops.kda import chunk_kda
        return chunk_kda, fla.__file__
    from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule as gdr
    return gdr, fla.__file__


def _l2norm(x, eps=1e-6):
    x_f32 = x.float()
    rstd = (x_f32 * x_f32).sum(-1, keepdim=True).add(eps).rsqrt()
    return (x_f32 * rstd).to(x.dtype)


def prepare_inputs(T, H, HV=None):
    """Tensors of one grid point. H is the key-head count (Hg); HV the value-head
    count. HV=None means group=1 (HV==H, non-GQA). A GQA point passes HV>H: q/k
    carry Hg heads, v/g/beta/h0/do/dht carry HV -- the contract the op and the CP
    wrappers fold on (``if H != HV``).
    """
    import torch
    import torch.nn.functional as F
    device = "cuda"
    K = V = HEAD_DIM
    HV = H if HV is None else HV
    scale = K ** (-0.5)
    torch.manual_seed(42)
    q = _l2norm(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16))
    k = _l2norm(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16))
    v = torch.randn(B, T, HV, V, device=device, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32)) / 16
    beta = torch.randn(B, T, HV, device=device, dtype=torch.float32).sigmoid()
    h0 = torch.randn(B, HV, K, V, device=device, dtype=torch.float32)
    do = torch.randn_like(v)
    dht = torch.randn(B, HV, K, V, device=device, dtype=torch.float32) / 8
    cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
    return dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, h0=h0, do=do,
                dht=dht, cu_seqlens=cu_seqlens)


def cleanup_cuda():
    import torch
    try:
        torch.cuda.synchronize()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def bench_event(fn, warmup=10, repeats=50):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sum(times) / len(times)


def _cp_context(cu_seqlens):
    """A CP context for a single card that still runs all four launches.

    A real rank is either the first or the last of its group, so the wrappers
    skip one launch each; the flags are forced to "interior rank" here. The
    group only exists to give dist.get_rank something to accept -- no GPU
    tensor is ever handed to gloo, and measure_cp replaces the rank itself.
    """
    import torch.distributed as dist

    from fla.ops.cp.context import FLACPContext

    if dist.is_available() and dist.is_initialized():
        group = dist.group.WORLD
    else:
        try:
            import socket
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            dist.init_process_group(
                "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            group = dist.group.WORLD
        except Exception:  # noqa: BLE001 - no CPU backend: init_process_group needs no GPU
            group = object()
    return FLACPContext(
        group=group, cu_seqlens=cu_seqlens, is_first_rank=False, is_last_rank=False,
        pre_num_ranks=1, post_num_ranks=1)


def _cp_inputs(d):
    """w/u/g plus the local dv, computed outside the timed region."""
    from fla.ops.common.chunk_o import chunk_bwd_dv_local
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2
    cu = d["cu_seqlens"]
    g = chunk_local_cumsum(d["g"], chunk_size=CHUNK, scale=RCP_LN2, cu_seqlens=cu)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=d["k"], v=d["v"], g=g, beta=d["beta"], cu_seqlens=cu, chunk_size=CHUNK)
    dv = chunk_bwd_dv_local(
        q=d["q"], k=d["k"], g=g, do=d["do"], scale=d["scale"], cu_seqlens=cu,
        chunk_size=CHUNK)
    return g, w, u, dv


def profile_rows(rec, phase):
    """Per-kernel rows of one gate phase on one point record.

    The e2e phases are profiled on the module-level grid; the cp phases are
    profiled on the pre-process wrappers, whose kernels never appear in that
    grid. Both are judged the same way, so both are reachable from here.
    """
    if not rec:
        return {}
    if phase in ("fwd", "bwd"):
        return (rec.get("profile") or {}).get(phase) or {}
    if phase == "cp_fwd":
        return ((rec.get("cp") or {}).get("profile") or {}).get("fwd") or {}
    if phase == "cp_bwd":
        return ((rec.get("cp") or {}).get("profile") or {}).get("bwd") or {}
    return {}


CP_KERNEL_PHASES = ("fwd", "bwd", "cp_fwd", "cp_bwd")

# A gate phase names a container, a profile names launch phases: the kernels a
# blocked cell sums are the ones the launch phases behind it timed.
PHASE_LAUNCHES = {
    "fwd": ("fwd",),
    "bwd": ("bwd",),
    "total": ("fwd", "bwd"),
    "cp_fwd": ("cp_fwd",),
    "cp_bwd": ("cp_bwd",),
    "cp_total": ("cp_fwd", "cp_bwd"),
}


def cp_api():
    """(ok, reason): does this tree expose the CP wrappers this harness times?

    ``--cp`` says what was asked for, not what the arm can do: a baseline that
    predates fla/ops/cp has no wrappers, and every point would fail with an
    ImportError. Recording the capability separately lets the gate skip the cp
    phases for that baseline instead of calling the whole run infrastructure.
    """
    try:
        import fla.ops.cp.chunk_delta_h as ccp
    except Exception as e:  # noqa: BLE001 - any import failure means "no cp"
        return False, f"{type(e).__name__}: {e}"
    missing = [n for n in ("chunk_gated_delta_rule_fwd_h_pre_process",
                           "chunk_gated_delta_rule_bwd_dhu_pre_process",
                           "all_gather_into_tensor") if not hasattr(ccp, n)]
    if missing:
        return False, "missing " + ", ".join(missing)
    return True, ""


def measure_cp(d, warmup, repeats, profile_iters=0):
    """Time both CP pre-process wrappers with the collective stubbed out.

    Going through the wrappers (instead of launching the kernels by hand) keeps
    the grid, BLOCK_SIZE and constexpr routing identical to production, so a
    wrapper change cannot leave this harness measuring a shape nobody runs.
    """
    import torch
    import torch.distributed as dist

    import fla.ops.cp.chunk_delta_h as ccp
    from fla.utils import IS_PPU

    # On PPU the dispatch wrapper routes to the backend module, which holds its
    # own all_gather reference; stub both so the collective stays out of the timing.
    # A base arm cut from before the backend split has only the mainline reference.
    ccp_ppu = None
    if IS_PPU:
        with contextlib.suppress(ModuleNotFoundError):
            import fla.ops.cp.backends.ppu.chunk_delta_h as ccp_ppu

    g, w, u, dv = _cp_inputs(d)
    hv = u.shape[2]
    kd, vd = d["k"].shape[-1], d["v"].shape[-1]
    ag_hm = torch.zeros(
        CP_FAKE_RANKS, hv, kd, vd + kd, dtype=torch.float32, device=u.device)
    ctx = _cp_context(d["cu_seqlens"])
    orig_gather = ccp.all_gather_into_tensor
    orig_gather_ppu = ccp_ppu.all_gather_into_tensor if ccp_ppu is not None else None
    orig_rank = dist.get_rank

    def stub(t, group=None):
        return ag_hm, None

    def fake_rank(group=None):
        return CP_FAKE_RANK

    ccp.all_gather_into_tensor = stub
    if ccp_ppu is not None:
        ccp_ppu.all_gather_into_tensor = stub
    dist.get_rank = fake_rank
    try:
        def fwd_fn():
            return ccp.chunk_gated_delta_rule_fwd_h_pre_process(
                k=d["k"], w=w, u=u, g=g, chunk_size=CHUNK,
                cu_seqlens=d["cu_seqlens"], context=ctx)

        def bwd_fn():
            return ccp.chunk_gated_delta_rule_bwd_dhu_pre_process(
                q=d["q"], k=d["k"], w=w, do=d["do"], dv=dv, g=g, scale=d["scale"],
                cu_seqlens=d["cu_seqlens"], dht=None, context=ctx, chunk_size=CHUNK)

        out = dict(fwd=bench_event(fwd_fn, warmup, repeats),
                   bwd=bench_event(bwd_fn, warmup, repeats))
        # The pre-process and merge kernels are judged on their own time like
        # every other kernel, so the same pass profiles the wrappers. It is the
        # only place they can be seen: the e2e grid never launches them.
        if profile_iters > 0:
            out["profile"] = {"fwd": profile_phase(fwd_fn, 3, profile_iters),
                              "bwd": profile_phase(bwd_fn, 3, profile_iters)}
        else:
            out["profile"] = {"fwd": {}, "bwd": {}}
    finally:
        ccp.all_gather_into_tensor = orig_gather
        if ccp_ppu is not None:
            ccp_ppu.all_gather_into_tensor = orig_gather_ppu
        dist.get_rank = orig_rank
    out["total"] = out["fwd"] + out["bwd"]
    return out


def _make_fns(d, gdr_fn):
    import torch
    q, k, v, g, beta = d["q"], d["k"], d["v"], d["g"], d["beta"]
    do, dht = d["do"], d["dht"]
    kwargs = dict(scale=d["scale"], initial_state=d["h0"],
                  output_final_state=True, cu_seqlens=d["cu_seqlens"])

    def fwd():
        with torch.no_grad():
            gdr_fn(q=q, k=k, v=v, g=g, beta=beta, **kwargs)

    q_g = q.detach().requires_grad_(True)
    k_g = k.detach().requires_grad_(True)
    v_g = v.detach().requires_grad_(True)
    g_g = g.detach().requires_grad_(True)
    beta_g = beta.detach().requires_grad_(True)
    h0_g = d["h0"].detach().requires_grad_(True)
    params = [q_g, k_g, v_g, g_g, beta_g, h0_g]
    kwargs_g = dict(kwargs, initial_state=h0_g)
    o, fs = gdr_fn(q=q_g, k=k_g, v=v_g, g=g_g, beta=beta_g, **kwargs_g)
    loss = (o * do).sum()
    if fs is not None:
        loss = loss + (fs * dht).sum()

    def bwd():
        torch.autograd.grad(loss, params, retain_graph=True)

    return fwd, bwd


def _make_kda_fns(T, H, chunk_kda):
    """Exercise the in-kernel Q/K normalization and beta activation used by KimiDeltaAttention."""
    import torch

    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float32)

    shape = (B, T, H, HEAD_DIM)
    q, k, v, g, do = [rand(*shape).bfloat16() for _ in range(5)]
    beta = rand(B, T, H).bfloat16()
    A_log = rand(H) * 0.1
    dt_bias = rand(H * HEAD_DIM) * 0.07 - 1
    params = (q, k, v, g, beta, A_log, dt_bias)
    for x in params:
        x.requires_grad_(True)

    def fwd():
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            disable_recompute=False,
        )[0]

    output = fwd()

    def bwd():
        torch.autograd.grad(output, params, do, retain_graph=True)

    return fwd, bwd


def profile_phase(fn, warmup=3, iters=5):
    import torch
    from torch.profiler import ProfilerActivity, profile
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        us = e.self_device_time_total
        if us <= 0:
            continue
        rows[e.key] = {"ms": us / 1000.0 / iters, "count": round(e.count / iters, 3)}
    return rows


# ---------------------------------------------------------------------------
# single-kernel mode (--kernels): one launch unit at a time
# ---------------------------------------------------------------------------
# Unit names follow the per-kernel table rows.  Every unit is one Python wrapper
# call that issues the kernel(s) of that row; `fwd_kkt_solve` is the only unit
# launched from the raw Triton entry point, because its wrapper
# (chunk_gated_delta_rule_fwd_intra) also runs recompute_w_u.  Both arms expose
# identical wrapper signatures, so one harness covers both (opt only adds
# USE_AIU and splits the dw kernel out inside chunk_bwd_dqkwg).
KERNEL_UNITS = (
    "local_cumsum",
    "fwd_kkt_solve",
    "recompute_w_u",
    "fwd_h",
    "fwd_o",
    "bwd_dv_local",
    "bwd_dhu",
    "bwd_dqkwg",
    "prepare_wy_bwd",
)

# The CP pre-process kernels only run when chunk_gated_delta_rule is handed a
# cp_context, which the module-level grid never passes. They are timed through
# their production wrappers with the all_gather stubbed out, so one unit covers
# the pre-process kernel plus the merge kernel in the order production issues
# them. The collective itself is not measured here.
CP_UNITS = ("cp_fwd", "cp_bwd")

# The merge kernel walks the gathered buffer as [num_ranks, HV, K, V+K] and
# touches rank - pre .. rank - 1 (fwd) and rank + 1 .. rank + post (bwd), so a
# one-rank world is not a valid stand-in: rank 0 indexes one slot outside the
# buffer and reads whatever follows it, which faults only when the allocation
# happens to end a slab (H=64 does, H=32 does not). Time the interior rank of a
# three-rank group instead -- the cheapest shape that still launches all four
# kernels -- and hand the wrapper a buffer with a slot on either side.
CP_FAKE_RANK = 1
CP_FAKE_RANKS = 3

# gate phase -> (container in the per-point grid JSON, key inside it)
PHASE_FIELDS = {
    "fwd": ("e2e", "fwd"),
    "bwd": ("e2e", "bwd"),
    "total": ("e2e", "total"),
    "cp_fwd": ("cp", "fwd"),
    "cp_bwd": ("cp", "bwd"),
    "cp_total": ("cp", "total"),
}


def parse_kernels(spec):
    """'all' -> ['all']; otherwise validate and return the requested units."""
    items = [x.strip() for x in (spec or "all").split(",") if x.strip()]
    if not items or items == ["all"]:
        return ["all"]
    bad = [x for x in items if x not in KERNEL_UNITS]
    if bad:
        raise SystemExit(f"unknown kernel unit(s): {bad}\n"
                         f"choose from: {', '.join(KERNEL_UNITS)} (or 'all')")
    return items


# per-rank (HV, Hg) training shapes from #31, including MHA at (16, 16)
TRAIN_HV_HG = ((4, 2), (6, 2), (8, 2), (8, 4), (16, 4), (16, 8), (16, 16), (24, 8), (32, 16))


def parse_shapes_spec(spec):
    """'HVxHg,...' -> [(Hg, HV), ...]; a bare int means group=1 (HV==Hg)."""
    out = []
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "x" in tok.lower():
            hv_s, h_s = tok.lower().split("x", 1)
            hv, h = int(hv_s), int(h_s)
        else:
            hv = h = int(tok)
        if h <= 0 or hv < h:
            raise SystemExit(f"bad shape '{tok}': need HV>=Hg>0 (format HVxHg)")
        if hv % h:
            raise SystemExit(f"bad shape '{tok}': HV={hv} is not a multiple of Hg={h}")
        out.append((h, hv))
    return out


def shapes_to_spec(shapes):
    """[(Hg, HV), ...] -> canonical 'HVxHg,...' string (driver -> worker)."""
    return ",".join(f"{hv}x{h}" for h, hv in shapes)


def resolve_shapes(args):
    """The (Hg, HV) grid to measure: --shapes-preset > --shapes > --heads.

    Deduplicated and sorted by (Hg, HV), so a group=1-only grid keeps the
    ascending-head order the CI tables have always printed.
    """
    preset = getattr(args, "shapes_preset", "") or ""
    if preset:
        if preset != "train":
            raise SystemExit(f"unknown --shapes-preset '{preset}' (only 'train')")
        shapes = [(hg, hv) for hv, hg in TRAIN_HV_HG]
    elif getattr(args, "shapes", "") or "":
        shapes = parse_shapes_spec(args.shapes)
    else:
        shapes = [(h, h) for h in (int(x) for x in args.heads.split(",") if x.strip())]
    if not shapes:
        raise SystemExit("no head shapes to measure")
    if getattr(args, "operator", "gdn") == "kda" and any(h != hv for h, hv in shapes):
        raise SystemExit("the KDA training grid requires equal key and value heads")
    return sorted(set(shapes))


def pt_key(rec):
    """Point key of a result record: (Hg, HV, T). An old record with no HV is
    group=1, so HV defaults to H and its key/order/labels are unchanged."""
    h = rec["H"]
    return (h, rec.get("HV", h), rec["T"])


def shape_label(H, HV):
    """Row label of a point: '8' for group=1 (byte-identical to today), '8x16'
    (HgxHV) for a GQA point."""
    return str(H) if HV == H else f"{H}x{HV}"


def shape_col(H, HV):
    """Column label of a per-kernel table: 'H8' for group=1 (unchanged),
    'H8/HV16' for a GQA point."""
    return f"H{H}" if HV == H else f"H{H}/HV{HV}"


def point_prefix(H, HV):
    """Campaign-log prefix: 'H=  8' for group=1 (unchanged), adds HV when GQA."""
    return f"H={H:3d}" if HV == H else f"H={H:3d} HV={HV:3d}"


def pt_str(H, HV, T):
    """Gate-report point tag: 'H=8 T=4096' for group=1 (byte-identical to the
    pre-GQA string), 'H=8 HV=16 T=4096' for a GQA point."""
    return f"H={H}" + (f" HV={HV}" if HV != H else "") + f" T={T}"


def _with_hv(d, H, HV):
    """Add HV to a JSON-bound dict only for a GQA point, so a group=1 record
    keeps the exact pre-GQA schema (and the CI gate.json stays byte-identical)."""
    if HV != H:
        d["HV"] = HV
    return d


class GridCtx:
    """Lazily built fwd/bwd intermediates for one (Hg, HV, T) grid point."""

    def __init__(self, T, H, HV=None):
        self.d = prepare_inputs(T, H, HV)
        self._fwd_done = False
        self._bwd_done = False
        self.g = self.w = self.u = self.A = None
        self.h = self.v_new = self.o = None
        self.dv_local = None
        self.dh = self.dh0 = self.dv = None

    def fwd(self):
        if self._fwd_done:
            return
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
        from fla.ops.utils import chunk_local_cumsum
        from fla.ops.utils.constant import RCP_LN2
        d = self.d
        self.g = chunk_local_cumsum(d["g"], chunk_size=CHUNK, scale=RCP_LN2,
                                    cu_seqlens=d["cu_seqlens"])
        self.w, self.u, self.A = chunk_gated_delta_rule_fwd_intra(
            k=d["k"], v=d["v"], g=self.g, beta=d["beta"],
            cu_seqlens=d["cu_seqlens"], chunk_size=CHUNK)
        self.h, self.v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=d["k"], w=self.w, u=self.u, g=self.g, initial_state=d["h0"],
            output_final_state=True, cu_seqlens=d["cu_seqlens"], chunk_size=CHUNK)
        self.o = chunk_fwd_o(q=d["q"], k=d["k"], v=self.v_new, h=self.h,
                             g=self.g, scale=d["scale"],
                             cu_seqlens=d["cu_seqlens"], chunk_size=CHUNK)
        self._fwd_done = True

    def dv_local_tensor(self):
        if self.dv_local is None:
            from fla.ops.common.chunk_o import chunk_bwd_dv_local
            self.fwd()
            d = self.d
            self.dv_local = chunk_bwd_dv_local(
                q=d["q"], k=d["k"], g=self.g, do=d["do"], scale=d["scale"],
                cu_seqlens=d["cu_seqlens"], chunk_size=CHUNK)
        return self.dv_local

    def bwd(self):
        if self._bwd_done:
            return
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
        d = self.d
        dv = self.dv_local_tensor()
        self.dh, self.dh0, self.dv = chunk_gated_delta_rule_bwd_dhu(
            q=d["q"], k=d["k"], w=self.w, g=self.g, h0=d["h0"], dht=d["dht"],
            do=d["do"], dv=dv, scale=d["scale"],
            cu_seqlens=d["cu_seqlens"], chunk_size=CHUNK)
        self._bwd_done = True


def _kkt_solve_fn(ctx):
    """Launch the fused kkt+solve_tril kernel alone (bypasses fwd_intra)."""
    import torch

    from fla.ops.utils import prepare_chunk_indices
    from fla.utils import IS_PPU
    # kernel-unit launch: on PPU the tuned kernel lives in the backend copy,
    # while the mainline module keeps the upstream kernel
    if IS_PPU:
        from fla.ops.gated_delta_rule.backends.ppu.chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel
    else:
        from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel
    d = ctx.d
    k, beta, cu = d["k"], d["beta"], d["cu_seqlens"]
    Bs, T, H, K = k.shape
    HV = beta.shape[2]
    BC = 16
    chunk_indices = prepare_chunk_indices(cu, CHUNK)
    NT = len(chunk_indices)
    A = torch.zeros(Bs, T, HV, CHUNK, device=k.device, dtype=k.dtype)
    grid = (NT, Bs * HV)
    return lambda: chunk_gated_delta_rule_fwd_kkt_solve_kernel[grid](
        k=k, g=ctx.g, beta=beta, A=A, cu_seqlens=cu,
        chunk_indices=chunk_indices, T=T, H=H, HV=HV, K=K,
        BT=CHUNK, BC=BC)


def unit_fn(ctx, unit):
    """Return a zero-arg callable issuing exactly one kernel launch unit.

    All prerequisites are computed before returning, so nothing but the unit
    itself runs inside the timed region.
    """
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_dhu,
        chunk_gated_delta_rule_fwd_h,
    )
    from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
    from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2
    d = ctx.d
    cu, scale = d["cu_seqlens"], d["scale"]

    if unit == "local_cumsum":
        return lambda: chunk_local_cumsum(d["g"], chunk_size=CHUNK,
                                          scale=RCP_LN2, cu_seqlens=cu)
    if unit == "fwd_kkt_solve":
        ctx.fwd()  # only ctx.g is needed, but the setup is reused anyway
        return _kkt_solve_fn(ctx)
    if unit == "recompute_w_u":
        ctx.fwd()
        return lambda: recompute_w_u_fwd(k=d["k"], v=d["v"], beta=d["beta"],
                                         A=ctx.A, g=ctx.g, cu_seqlens=cu)
    if unit == "fwd_h":
        ctx.fwd()
        return lambda: chunk_gated_delta_rule_fwd_h(
            k=d["k"], w=ctx.w, u=ctx.u, g=ctx.g, initial_state=d["h0"],
            output_final_state=True, cu_seqlens=cu, chunk_size=CHUNK)
    if unit == "fwd_o":
        ctx.fwd()
        return lambda: chunk_fwd_o(q=d["q"], k=d["k"], v=ctx.v_new, h=ctx.h,
                                   g=ctx.g, scale=scale, cu_seqlens=cu,
                                   chunk_size=CHUNK)
    if unit == "bwd_dv_local":
        ctx.fwd()
        return lambda: chunk_bwd_dv_local(q=d["q"], k=d["k"], g=ctx.g,
                                          do=d["do"], scale=scale,
                                          cu_seqlens=cu, chunk_size=CHUNK)
    if unit == "bwd_dhu":
        dv = ctx.dv_local_tensor()
        return lambda: chunk_gated_delta_rule_bwd_dhu(
            q=d["q"], k=d["k"], w=ctx.w, g=ctx.g, h0=d["h0"], dht=d["dht"],
            do=d["do"], dv=dv, scale=scale, cu_seqlens=cu, chunk_size=CHUNK)
    if unit == "bwd_dqkwg":
        ctx.bwd()
        return lambda: chunk_bwd_dqkwg(
            q=d["q"], k=d["k"], v=ctx.v_new, w=ctx.w, g=ctx.g, h=ctx.h,
            dv=ctx.dv, do=d["do"], dh=ctx.dh, scale=scale,
            cu_seqlens=cu, chunk_size=CHUNK)
    if unit == "prepare_wy_bwd":
        ctx.bwd()
        # dw/du are produced by dqkwg + dhu; freeze them outside the timed region
        dq, dk, dw, _ = chunk_bwd_dqkwg(
            q=d["q"], k=d["k"], v=ctx.v_new, w=ctx.w, g=ctx.g, h=ctx.h,
            dv=ctx.dv, do=d["do"], dh=ctx.dh, scale=scale,
            cu_seqlens=cu, chunk_size=CHUNK)
        return lambda: prepare_wy_repr_bwd(
            k=d["k"], v=d["v"], beta=d["beta"], g=ctx.g, A=ctx.A,
            dw=dw, du=ctx.dv, cu_seqlens=cu)
    raise ValueError(f"unknown kernel unit: {unit}")


def measure_units(args, units, shapes, seqlens):
    """Time each unit alone (CUDA events) and record its device ms (profiler)."""
    results = []
    for (H, HV) in shapes:
        for T in seqlens:
            cleanup_cuda()
            pfx = point_prefix(H, HV)
            rec = dict(H=H, HV=HV, T=T, mode="kernel", kernels={})
            try:
                ctx = GridCtx(T, H, HV)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"
                print(f"[grid] {pfx} T={T:6d}  ERROR ctx: {rec['error']}", flush=True)
                results.append(rec)
                continue
            for unit in units:
                try:
                    fn = unit_fn(ctx, unit)
                    wall = bench_event(fn, args.warmup, args.repeats)
                    # profiling is the single largest cost of a campaign and the
                    # gate never reads it; --profile-iters 0 skips it entirely
                    prof = (profile_phase(fn, 3, args.profile_iters)
                            if args.profile_iters > 0 else {})
                    # only fla/triton rows count, matching the T2/T3 denominator;
                    # torch-native fills/reductions are kept aside as other_ms
                    parts = {k: v["ms"] for k, v in prof.items() if is_fla_kernel(k)}
                    other = sum(v["ms"] for k, v in prof.items() if not is_fla_kernel(k))
                    rec["kernels"][unit] = dict(wall=wall, ms=sum(parts.values()),
                                                other_ms=other, parts=parts)
                    print(f"[unit] {pfx} T={T:6d} {unit:14s} wall={wall:8.3f} "
                          f"dev={rec['kernels'][unit]['ms']:8.3f} other={other:6.3f} "
                          f"parts={{{', '.join(parts)}}}", flush=True)
                except Exception as e:  # noqa: BLE001 - keep going
                    msg = f"{type(e).__name__}: {e}"
                    rec["kernels"][unit] = dict(error=msg)
                    print(f"[unit] {pfx} T={T:6d} {unit:14s} ERROR {msg}", flush=True)
            results.append(rec)
            del ctx
            cleanup_cuda()
    return results


def repo_commit(repo, *, full=False):
    """Git HEAD of the fla tree; falls back to the package version, because a
    tree copied out of a release tarball (e.g. fla_v052_base) has no .git."""
    if not repo:
        return "unknown"
    try:
        cmd = ["git", "-C", repo, "rev-parse"]
        if not full:
            cmd.append("--short")
        r = subprocess.run([*cmd, "HEAD"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    try:
        with open(os.path.join(repo, "COMMIT")) as fh:
            first = fh.readline().strip()
        if first:
            return first
    except Exception:
        pass
    try:
        with open(os.path.join(repo, "fla", "__init__.py")) as fh:
            for line in fh:
                if line.startswith("__version__"):
                    return "v" + line.split("=", 1)[1].strip().strip("'\"")
    except Exception:
        pass
    return "unknown"


def repo_dirty(repo):
    """Tracked files with uncommitted changes (untracked junk is ignored)."""
    if not repo:
        return []
    try:
        r = subprocess.run(["git", "-C", repo, "status", "--porcelain",
                            "--untracked-files=no"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            return [ln[3:].strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


def _track_compilation(triton):
    """Collect compiler seconds in the isolated cold worker, outside device timings."""
    samples = []
    compilation = getattr(getattr(triton, "knobs", None), "compilation", None)
    if hasattr(compilation, "listener"):
        previous = compilation.listener

        def record(**event):
            if previous:
                previous(**event)
            if event.get("cache_hit") is False:
                times = event.get("times")
                # vendor SDKs can expose a listener with a different timing record
                if all(hasattr(times, key) for key in ("ir_initialization", "total_lowering", "store_results")):
                    samples.append((times.ir_initialization + times.total_lowering + times.store_results) / 1e6)

        compilation.listener = record
        return "Triton cache misses", samples

    # older SDKs bind the compiler from triton.compiler on the first JIT launch
    compiler = getattr(triton, "compiler", None)
    original = getattr(compiler, "compile", None)
    if callable(original):
        def timed_compile(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                samples.append(time.perf_counter() - start)

        compiler.compile = timed_compile
        if getattr(triton, "compile", None) is original:
            triton.compile = timed_compile
        return "Triton compiler calls (includes cache lookup)", samples
    return None, samples


def cmd_bench(args):
    """Worker: measure one arm over the grid and write a JSON (needs torch)."""
    if args.pin_json and args.warmup < 1:
        # The launch that puts a key into the cache runs the tuner's own draw, so
        # without a warm-up that draw would be a timed launch the record calls pinned.
        print("[pins] a pinned worker needs --warmup >= 1", flush=True)
        return 3
    import torch
    os.environ.pop("FLA_CI_ENV", None)
    # the worker may be started with cwd=<repo>; never trust a relative --out
    args.out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shapes = resolve_shapes(args)
    seqlens = [int(x) for x in args.seq_lens.split(",")]
    units = parse_kernels(args.kernels)
    kernel_mode = units != ["all"]
    op, fla_file = setup_fla(args.operator)
    pin_state = install_pins(args.pin_json) if args.pin_json else None
    if args.operator == "kda" and args.repo and not os.path.samefile(fla_file, os.path.join(args.repo, "fla", "__init__.py")):
        raise SystemExit(f"KDA loaded {fla_file} outside the requested checkout {args.repo}")
    if args.repo and not os.path.abspath(fla_file).startswith(os.path.abspath(args.repo) + os.sep):
        print(f"[warn] fla resolved outside --repo: {fla_file}", flush=True)
    meta = dict(tag=args.tag or args.arm, arm=args.arm, repo=args.repo, operator=args.operator,
                commit=repo_commit(args.repo, full=args.operator == "kda"), fla_file=fla_file,
                dirty=repo_dirty(args.repo),
                mode="kernel" if kernel_mode else "module", kernels=units,
                torch=torch.__version__, device=torch.cuda.get_device_name(0),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                triton_cache=os.environ.get("TRITON_CACHE_DIR", "<default>"),
                warmup=args.warmup, repeats=args.repeats,
                profile_iters=args.profile_iters, cp=bool(args.cp), cp_units=list(CP_UNITS),
                heads=sorted({h for h, _ in shapes}),
                shapes=[[h, hv] for h, hv in shapes],
                seqlens=seqlens, time=time.strftime("%F %T"))
    if args.operator == "kda":
        meta["kda_in_kernel_qk_beta"] = True
    if args.cp:
        # What this arm can do, as opposed to what was asked for: a baseline
        # without fla/ops/cp is skipped by the gate, not reported as infra.
        meta["cp_api"], meta["cp_api_reason"] = cp_api()
        if not meta["cp_api"]:
            print(f"[warn] --cp requested but this tree cannot time the CP wrappers: "
                  f"{meta['cp_api_reason']}", flush=True)
    print(f"[meta] arm={args.arm} mode={meta['mode']} commit={meta['commit']} "
          f"dirty={len(meta['dirty'])} files fla={fla_file} device={meta['device']} "
          f"cache={meta['triton_cache']}",
          flush=True)
    if kernel_mode:
        results = measure_units(args, units, shapes, seqlens)
    else:
        cold = _round_of(args.out) == (0, 0)
        if cold:
            import triton
            source, samples = _track_compilation(triton)
            grid_start = time.perf_counter()
        results = []
        for (H, HV) in shapes:
            for T in seqlens:
                cleanup_cuda()
                if cold:
                    before = len(samples)
                pfx = point_prefix(H, HV)
                rec = dict(H=H, HV=HV, T=T, mode="module")
                try:
                    if args.operator == "kda":
                        d = None
                        fwd_fn, bwd_fn = _make_kda_fns(T, H, op)
                    else:
                        d = prepare_inputs(T, H, HV)
                        fwd_fn, bwd_fn = _make_fns(d, op)
                    rec["e2e"] = dict(fwd=bench_event(fwd_fn, args.warmup, args.repeats),
                                      bwd=bench_event(bwd_fn, args.warmup, args.repeats))
                    rec["e2e"]["total"] = rec["e2e"]["fwd"] + rec["e2e"]["bwd"]
                    if args.profile_iters > 0:
                        rec["profile"] = {
                            "fwd": profile_phase(fwd_fn, 3, args.profile_iters),
                            "bwd": profile_phase(bwd_fn, 3, args.profile_iters),
                        }
                    else:
                        rec["profile"] = {"fwd": {}, "bwd": {}}
                    # The CP kernels sit behind cp_context, so they are invisible to
                    # the e2e numbers above; keep their failure local to the point so
                    # a CP-only problem still leaves the e2e verdict readable.
                    if args.cp and meta.get("cp_api"):
                        try:
                            rec["cp"] = measure_cp(d, args.warmup, args.repeats,
                                                   args.profile_iters)
                            print(f"[cp] {pfx} T={T:6d}  fwd={rec['cp']['fwd']:.3f} "
                                  f"bwd={rec['cp']['bwd']:.3f} "
                                  f"total={rec['cp']['total']:.3f} "
                                  f"nk_fwd={len(rec['cp']['profile']['fwd'])} "
                                  f"nk_bwd={len(rec['cp']['profile']['bwd'])}",
                                  flush=True)
                        except Exception as e:  # noqa: BLE001 - keep the e2e numbers
                            rec["cp_error"] = f"{type(e).__name__}: {e}"
                            print(f"[cp] {pfx} T={T:6d}  ERROR {rec['cp_error']}", flush=True)
                    # recompute_w_u reads A and g, which each arm's own producers
                    # compute by a different algorithm. Record what those tensors
                    # hold, so a kernel-time difference can be told from a data
                    # difference; k is the control that must come out identical.
                    if d is not None:
                        try:
                            from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
                            from fla.ops.utils import chunk_local_cumsum
                            from fla.ops.utils.constant import RCP_LN2
                            g_cum = chunk_local_cumsum(d["g"], chunk_size=CHUNK, scale=RCP_LN2,
                                                       cu_seqlens=d["cu_seqlens"])
                            _, _, A_mat = chunk_gated_delta_rule_fwd_intra(
                                k=d["k"], v=d["v"], g=g_cum, beta=d["beta"],
                                cu_seqlens=d["cu_seqlens"], chunk_size=CHUNK)
                            rec["inputs"] = {"A": _tensor_stats(A_mat), "g": _tensor_stats(g_cum),
                                             "k": _tensor_stats(d["k"])}
                            del g_cum, A_mat
                        except Exception as e:  # noqa: BLE001 - a diagnostic must not lose the point
                            rec["inputs_error"] = f"{type(e).__name__}: {e}"
                    del d, fwd_fn, bwd_fn
                    print(f"[grid] {pfx} T={T:6d}  e2e_fwd={rec['e2e']['fwd']:.3f} "
                          f"e2e_bwd={rec['e2e']['bwd']:.3f} total={rec['e2e']['total']:.3f} "
                          f"nk_fwd={len(rec['profile']['fwd'])} nk_bwd={len(rec['profile']['bwd'])}",
                          flush=True)
                except Exception as e:  # noqa: BLE001 - long campaign: keep going
                    rec["error"] = f"{type(e).__name__}: {e}"
                    print(f"[grid] {pfx} T={T:6d}  ERROR {rec['error']}", flush=True)
                if cold and source:
                    rec["compile_s"] = sum(samples[before:])
                    rec["compile_count"] = len(samples) - before
                results.append(rec)
                cleanup_cuda()
        if cold:
            complete = (not args.cp or meta["cp_api"]) and all("error" not in r and "cp_error" not in r for r in results)
            if not samples:
                for rec in results:
                    rec.pop("compile_s", None)
                    rec.pop("compile_count", None)
            meta["cold"] = dict(grid_s=time.perf_counter() - grid_start, complete=complete, source=source,
                                compile_s=sum(samples) if samples else None, compile_count=len(samples) or None)
            print(f"[cold] {args.arm} {meta['cold']}", flush=True)
    winners = autotune_winners()
    if pin_state is not None:
        meta["pins"] = dict(source=os.path.abspath(args.pin_json),
                            applied=pin_state["applied"], skipped=pin_state["skipped"],
                            tags=pin_state["tags"])
        meta["kernels"] = {name: sorted((_kernel_identity(t) for t in tuners), key=repr)
                           for name, tuners in _autotuners().items()}
        print(f"[pins] applied {len(pin_state['applied'])} config(s), "
              f"{len(pin_state['skipped'])} skipped", flush=True)
    _dump_json(args.out, dict(meta=meta, results=results, autotune=winners,
                              autotune_cfg=autotune_pin_map()))
    print(f"[autotune] recorded {len(winners)} kernel winner(s)", flush=True)
    print("[done] wrote", args.out, flush=True)
    return 0


# ---------------------------------------------------------------------------
# campaign driver (replaces run_all.sh)
# ---------------------------------------------------------------------------
def make_cache(args, prefix):
    """Fresh Triton cache dir, created inside the container when docker is used."""
    if args.docker_container:
        r = subprocess.run(["docker", "exec", args.docker_container,
                            "mktemp", "-d", f"/tmp/{prefix}XXXXXX"],
                           capture_output=True, text=True)
        path = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
        if path:
            return path
        print(f"[warn] mktemp inside container failed (rc={r.returncode}); "
              f"falling back to a random path", flush=True)
    return tempfile.mkdtemp(prefix=prefix)


def cleanup_cache(args, cache):
    if not cache.startswith("/tmp/tc_"):
        return  # never delete anything we did not create
    if args.docker_container:
        subprocess.run(["docker", "exec", args.docker_container, "rm", "-rf", cache],
                       check=False)
    else:
        shutil.rmtree(cache, ignore_errors=True)


# ---------------------------------------------------------------------------
# baseline provisioning (clean PR checkout with no prepared base tree)
# ---------------------------------------------------------------------------
def archive_stale_run(out_dir, log):
    """Move an earlier campaign's artifacts out of the directory.

    The gate pairs sweeps by index, so a leftover grid_opt_s2.json from a
    previous run would silently become an extra sweep and skew the median.
    This also catches a mix of legacy (_H<H>) and sweep (_s<N>) files.

    The verdict files travel with the grids: a campaign that ends without
    writing one (a bad --gate-phase, a sweep set it cannot judge) must not be
    published, remembered as this head's verdict, or re-measured on the strength
    of what an earlier campaign concluded there.
    """
    stale = sorted(glob.glob(os.path.join(out_dir, "grid_*.json")))
    stale += [fp for fp in (os.path.join(out_dir, name)
                            for name in ("gate.json", "gate.md", "tables.md"))
              if os.path.exists(fp)]
    if not stale:
        return
    dest = os.path.join(out_dir, "_stale", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(dest, exist_ok=True)
    for fp in stale:
        shutil.move(fp, os.path.join(dest, os.path.basename(fp)))
    log(f"[stale] moved {len(stale)} file(s) from an earlier run -> {dest}")


def looks_like_fla_tree(path):
    return bool(path) and os.path.isfile(os.path.join(path, "fla", "__init__.py"))


def find_fla_root(path, max_depth=3):
    """Directory holding fla/__init__.py (sdists usually nest one level)."""
    if looks_like_fla_tree(path):
        return path
    base_depth = os.path.abspath(path).count(os.sep)
    for root, dirs, _files in os.walk(path):
        if os.path.abspath(root).count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
            continue
        if looks_like_fla_tree(root):
            return root
    return None


def run_checked(cmd, cwd=None):
    print("[cmd] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[base] failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip()


def unpack_fla_archive(src, dest):
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest, exist_ok=True)
    # shutil infers the format from the suffix and has no entry for .whl, which
    # is a plain zip; every documented --base-archive spelling must work.
    fmt = "zip" if src.lower().endswith((".whl", ".zip")) else None
    shutil.unpack_archive(src, dest, format=fmt)
    root = find_fla_root(dest)
    if not root:
        raise SystemExit(f"[base] {src} does not contain fla/__init__.py")
    return root


def provision_base(args, log):
    """Resolve the base arm tree; returns (repo, kind, cleanup_or_None).

    Nothing is downloaded when --base-mode=repo/archive; pip mode is the only
    one that needs an index, and it caches the artifact under <out>/_baseline.
    """
    work = os.path.abspath(os.path.join(args.out_dir, "_baseline"))
    os.makedirs(work, exist_ok=True)
    mode = args.base_mode
    if mode == "auto":
        if looks_like_fla_tree(args.base_repo):
            mode = "repo"
        elif args.base_archive:
            mode = "archive"
        elif args.base_ref:
            mode = "git"
        else:
            mode = "pip"
    log(f"[base] mode={mode}")

    if mode == "repo":
        if not looks_like_fla_tree(args.base_repo):
            raise SystemExit(f"[base] --base-repo {args.base_repo} has no fla/__init__.py")
        if args.gate and os.path.abspath(args.base_repo) == os.path.abspath(DEFAULT_BASE_REPO):
            log("[base] WARNING: --gate with the built-in 0.5.2 tree as base. A PR gate "
                "must compare against the target branch (--base-mode git) or a pinned "
                "archive, otherwise a regression cannot be detected")
        log(f"[base] repo {args.base_repo} @ {repo_commit(args.base_repo)}")
        return args.base_repo, mode, None

    if mode == "archive":
        if not args.base_archive or not os.path.exists(args.base_archive):
            raise SystemExit("[base] --base-archive=<whl|zip|tar.gz> is required "
                             "(or use --base-mode repo/git/pip)")
        root = unpack_fla_archive(args.base_archive, os.path.join(work, "src"))
        log(f"[base] archive {args.base_archive} -> {root} @ {repo_commit(root)}")
        return root, mode, None

    if mode == "git":
        if not args.base_ref:
            raise SystemExit("[base] --base-ref=<branch|tag|sha> is required for git mode")
        if not os.path.exists(os.path.join(args.opt_repo, ".git")):
            raise SystemExit(f"[base] {args.opt_repo} is not a git checkout; "
                             "use --base-mode archive (offline) instead")
        dest = os.path.join(work, "worktree")
        if os.path.exists(dest):
            run_checked(["git", "-C", args.opt_repo, "worktree", "remove", "--force", dest])
        run_checked(["git", "-C", args.opt_repo, "worktree", "add", "--detach",
                     dest, args.base_ref])
        sha = run_checked(["git", "-C", dest, "rev-parse", "--short", "HEAD"])
        log(f"[base] git worktree {args.base_ref} -> {dest} ({sha})")
        # the worktree has no COMMIT file; pin the sha so meta shows the ref
        with open(os.path.join(dest, "COMMIT"), "w") as fh:
            fh.write(sha + "\n")

        def _cleanup():
            if args.keep_baseline:
                log(f"[base] keeping worktree {dest}")
                return
            subprocess.run(["git", "-C", args.opt_repo, "worktree", "remove",
                            "--force", dest], check=False)
        return dest, mode, _cleanup

    # pip: download once into <out>/_baseline/dist, then reuse the artifact
    dist = os.path.join(work, "dist")
    os.makedirs(dist, exist_ok=True)
    exts = (".whl", ".zip", ".tar.gz", ".tgz")
    pkgs = [f for f in sorted(os.listdir(dist)) if f.endswith(exts)]
    if not pkgs:
        req = f"flash-linear-attention=={args.base_version}"
        cmd = [sys.executable, "-m", "pip", "download", "--no-deps", "-d", dist, req]
        if args.pip_index_url:
            cmd += ["-i", args.pip_index_url]
        log(f"[base] {req} (needs an index; use --base-archive when offline)")
        run_checked(cmd)
        pkgs = [f for f in sorted(os.listdir(dist)) if f.endswith(exts)]
    if not pkgs:
        raise SystemExit(f"[base] pip download produced no package in {dist}")
    root = unpack_fla_archive(os.path.join(dist, pkgs[0]), os.path.join(work, "src"))
    log(f"[base] {pkgs[0]} -> {root} @ {repo_commit(root)}")
    return root, mode, None


def preflight(args, pairs, log):
    """Fail fast when a repo is missing or invisible inside the container."""
    for name, repo in pairs:
        if not looks_like_fla_tree(repo):
            raise SystemExit(f"[preflight] {name}: no fla/__init__.py under {repo}")
        if args.docker_container:
            inner = os.path.join(repo, "fla", "__init__.py")
            r = subprocess.run(["docker", "exec", args.docker_container,
                                "test", "-f", inner], check=False)
            if r.returncode != 0:
                raise SystemExit(f"[preflight] {name}: {repo} is not visible inside "
                                 f"{args.docker_container} (stale mount?)")
        log(f"[preflight] {name}: {repo} ok")
    if args.docker_container:
        # the worker writes its JSON into --out-dir from inside the container; if
        # that path is not the same mount, the file lands in the container's own
        # filesystem and the driver aborts only after a full cold sweep
        if subprocess.run(["docker", "exec", args.docker_container, "test", "-d", args.out_dir],
                          check=False).returncode != 0:
            raise SystemExit(f"[preflight] --out-dir {args.out_dir} is not visible inside "
                             f"{args.docker_container}; put it on a mount shared "
                             "with the container")
        if subprocess.run(["docker", "exec", args.docker_container, "test", "-w", args.out_dir],
                          check=False).returncode != 0:
            raise SystemExit(f"[preflight] --out-dir {args.out_dir} is not writable inside "
                             f"{args.docker_container}")
        log(f"[preflight] out-dir: {args.out_dir} ok (visible + writable in container)")


def _run_logged(cmd, arm, log_path, cwd=None, env=None):
    """Run one worker, echoing its output to the campaign log as it arrives.

    A pod that dies mid-sweep leaves only the campaign log behind, so the
    worker's own lines (per-point timings, CP errors, tracebacks) have to land
    there too -- otherwise the last progress before the kill is unknowable.
    """
    if not log_path:
        return subprocess.call(cmd, cwd=cwd, env=env)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with open(log_path, "a") as fh:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(f"[{arm}] {line}" if line.strip() else line)
            fh.flush()
    proc.wait()
    return proc.returncode


def run_worker(args, arm, repo, tag, cache, out_json, shapes_s, seqlens_s,
               log_path=None, pin_json=None):
    worker = [args.python, "-u", os.path.abspath(__file__), "--mode", "bench",
              "--operator", args.operator,
              "--arm", arm, "--repo", repo, "--tag", tag, "--out", out_json,
              "--shapes", shapes_s, "--seq-lens", seqlens_s,
              "--kernels", args.kernels,
              "--warmup", str(args.warmup), "--repeats", str(args.repeats),
              "--profile-iters", str(args.profile_iters)]
    if pin_json:
        # The path has to be visible to the worker, which in docker mode means
        # the same absolute path inside the container.
        worker += ["--pin-json", pin_json]
    # The worker parses its own command line and defaults to measuring the CP
    # units, so a campaign-level --no-cp has to travel with the command.
    if not args.cp:
        worker.append("--no-cp")
    if args.docker_container:
        inner = ["env", f"TRITON_CACHE_DIR={cache}", f"PYTHONPATH={repo}"] + worker
        cmd = ["docker", "exec", "-e", f"CUDA_VISIBLE_DEVICES={args.device}",
               "-w", repo, args.docker_container,
               "bash", "-c", 'unset FLA_CI_ENV; exec "$@"', "--"] + inner
        return _run_logged(cmd, arm, log_path)
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = cache
    env["PYTHONPATH"] = repo
    env["CUDA_VISIBLE_DEVICES"] = args.device
    env.pop("FLA_CI_ENV", None)
    return _run_logged(worker, arm, log_path, cwd=repo, env=env)


def flagged_points(gate):
    """(H, HV, T) of every point the verdict blocks on."""
    kg = gate.get("kernel_gain") or {}
    pts = set()
    for r in list(kg.get("regressions") or []) + list(gate.get("failing") or []):
        pts.add((int(r["H"]), int(r.get("HV", r["H"])), int(r["T"])))
    return sorted(pts)


def flagged_kernels(gate, pt):
    """Labels of the kernels this point is blocked on; empty for a phase cell."""
    kg = gate.get("kernel_gain") or {}
    return {r.get("kernel") for r in (kg.get("regressions") or [])
            if (int(r["H"]), int(r.get("HV", r["H"])), int(r["T"])) == pt}


def flagged_phases(gate, pt):
    """Gate phases this point is blocked on; empty when only kernel cells block."""
    return {r.get("phase") for r in (gate.get("failing") or [])
            if (int(r["H"]), int(r.get("HV", r["H"])), int(r["T"])) == pt}


def opt_pin_map(out_dir):
    """Every config the opt arm ran in the main sweeps, by kernel and autotune key."""
    pins = {}
    for fp in sorted(glob.glob(os.path.join(out_dir, "grid_opt_*.json")), key=_sweep_key):
        try:
            d = _read_json(fp)
        except (OSError, ValueError):
            continue
        for name, m in (d.get("autotune_cfg") or {}).items():
            pins.setdefault(name, {}).update(m)
    return pins


def _fla_symbols(rec):
    """(phase, symbol) of every fla kernel a record's profiles timed."""
    out = []
    for phase in CP_KERNEL_PHASES:
        for sym in profile_rows(rec, phase):
            if is_fla_kernel(sym):
                out.append((phase, sym))
    return out


def _part_ok(v):
    """One hash triple plus the helpers it pulls in, every part established."""
    if not isinstance(v, dict):
        return False
    if any(not isinstance(v.get(k), str) or not v[k] for k in ("src", "file", "file_name")):
        return False
    deps = v.get("deps")
    return isinstance(deps, dict) and all(_part_ok(d) for d in deps.values())


def _identity_ok(v):
    """Whether a recorded identity list established all of itself.

    An identity that left any part unread is not an identity: it would let a
    kernel whose code differs between the arms pass for the same code.
    """
    if not isinstance(v, list) or not v:
        return False
    for part in v:
        if not _part_ok(part) or not isinstance(part.get("wrap"), dict):
            return False
        for w in part["wrap"].values():
            # A constant a heuristic passes through is recorded as its repr.
            if not isinstance(w, str) and not _part_ok(w):
                return False
        if not isinstance(part.get("candidates"), list):
            return False
    return True


def _pinned_behind(symbols, names, what, s):
    """(symbols, None) when every one of them is pinned, else (None, why)."""
    unpinned = sorted(set(symbols) - set(names))
    if unpinned:
        return None, (f"sweep s{s}: {', '.join(unpinned)} run behind {what} and are not "
                      f"among the pinned kernels, so their code was not compared")
    return set(symbols), None


def _confirm_entry(out_dir, H, HV, T, sweeps, drop, labels, phases=()):
    """One point's pinned re-measurement, or (None, why it cannot be used).

    The evidence is only usable when both arms ended up on exactly the same
    configs for every kernel they launched, and when the kernels this point is
    judged on are the same code with the same candidates in both arms: every
    autotuned symbol behind a blocked kernel label, and every autotuned symbol a
    blocked phase cell timed. Anything else and the re-measurement would be
    comparing two different things, which is the mistake the pass exists to
    remove. A PR that narrowed a candidate list therefore keeps its verdict: the
    draw is part of what it changed.
    """
    rows = {}
    for arm in ("base", "opt"):
        rows[arm] = []
        for s in range(sweeps):
            fp = os.path.join(out_dir, f"confirm_{arm}_{H}x{HV}_T{T}_s{s}.json")
            try:
                d = _read_json(fp)
            except (OSError, ValueError) as e:
                return None, f"{arm} sweep s{s} is not readable ({e})"
            meta = d.get("meta") or {}
            hits = [r for r in (d.get("results") or []) if pt_key(r) == (H, HV, T)]
            if len(hits) != 1:
                return None, f"{arm} sweep s{s} has no record for the point"
            bad = hits[0].get("error") or hits[0].get("cp_error")
            if bad:
                return None, f"{arm} sweep s{s} failed ({bad})"
            if not meta.get("pins"):
                return None, f"{arm} sweep s{s} ran without --pin-json"
            rows[arm].append((meta, hits[0]))
    for s in range(sweeps):
        mb, mo = rows["base"][s][0], rows["opt"][s][0]
        applied_b = mb["pins"].get("applied") or {}
        applied_o = mo["pins"].get("applied") or {}
        if not applied_b or applied_b != applied_o:
            return None, (f"sweep s{s}: the arms did not end up on the same configs "
                          f"(base {len(applied_b)}, opt {len(applied_o)})")
        names = sorted({tag.split("|", 1)[0] for tag in applied_b})
        # Every key either arm launched has to sit on its pin, not only the ones
        # behind the blocked label: a kernel left on its own draw still puts its
        # own time into the phase and total cells of the same record.
        for arm, m in (("base", mb), ("opt", mo)):
            loose = sorted(t for t, v in (m["pins"].get("tags") or {}).items()
                           if v != "pinned")
            if loose:
                return None, (f"sweep s{s}: {arm} ran {', '.join(loose)} on its own "
                              f"draw, so the arms were not on matched configs")
        # A label can be the sum of several symbols, so a pinned label says
        # nothing about a symbol behind it that no pin covers; and a kernel the
        # PR did change is not what a re-measurement may call a draw. A blocked
        # phase cell sums every kernel it launched, so the same holds for each of
        # them: a cell is only withdrawn on code both arms share. Only autotuned
        # kernels are compared -- a kernel with no autotuner has no draw, so its
        # time is the same in both passes and pinning cannot hide anything in it.
        for arm, m in (("base", mb), ("opt", mo)):
            if not m.get("kernels"):
                return None, (f"sweep s{s}: no usable code identity was recorded for any "
                              f"kernel in the {arm} arm, so the two arms cannot be shown "
                              f"to run the same kernel")
        known = set(mb["kernels"]) | set(mo["kernels"])
        mine = set(names)
        if labels or phases:
            mine = set()
            if labels:
                if not labels <= {short(n) for n in names}:
                    return None, (f"sweep s{s}: the blocked kernel(s) {sorted(labels)} are not "
                                  f"among the pinned ones {sorted(names)}")
                behind = {sym for arm in ("base", "opt")
                          for _, sym in _fla_symbols(rows[arm][s][1])
                          if short(sym) in labels and sym in known}
                if not behind:
                    return None, (f"sweep s{s}: neither arm timed an autotuned kernel behind "
                                  f"the blocked {sorted(labels)}, so there is no draw to compare")
                part, why = _pinned_behind(behind, names, "a blocked label", s)
                if part is None:
                    return None, why
                mine |= part
            for ph in sorted(phases):
                launches = PHASE_LAUNCHES.get(ph)
                if launches is None:
                    return None, (f"sweep s{s}: the blocked phase {ph} names no kernels "
                                  f"this pass knows how to compare")
                contrib = {sym for arm in ("base", "opt")
                           for p, sym in _fla_symbols(rows[arm][s][1])
                           if p in launches and sym in known}
                if not contrib:
                    return None, (f"sweep s{s}: neither arm timed an autotuned kernel in the "
                                  f"blocked phase {ph}, so its draw cannot be compared")
                part, why = _pinned_behind(contrib, names, f"the blocked phase {ph}", s)
                if part is None:
                    return None, why
                mine |= part
        for name in sorted(mine):
            kb = (mb.get("kernels") or {}).get(name)
            ko = (mo.get("kernels") or {}).get(name)
            if not _identity_ok(kb) or not _identity_ok(ko):
                return None, (f"sweep s{s}: no usable code identity was recorded for "
                              f"{name} in the {'base' if not _identity_ok(kb) else 'opt'} "
                              f"arm, so the two arms cannot be shown to run the same kernel")
            if kb != ko:
                return None, (f"sweep s{s}: {name} is not the same code in both arms "
                              f"(source, file, helpers, hooks or candidate list differs), "
                              f"so a different draw cannot be blamed on the board")
    kept = {arm: [r for _, r in rows[arm][drop:]] for arm in rows}
    if min(len(kept["base"]), len(kept["opt"])) < 2:
        return None, "fewer than 2 usable sweeps after the warm-up drop"
    return dict(H=H, HV=HV, T=T, base=kept["base"], opt=kept["opt"],
                pinned=sorted({tag.split("|", 1)[0] for tag in rows["opt"][0][0]["pins"]["applied"]}),
                configs=dict(rows["opt"][0][0]["pins"]["applied"])), None


def confirm_flagged(args, arms, shapes, log, round_s, t_all, cold_s=0.0):
    """Re-measure the blocked points with both arms pinned to the same configs.

    Each arm autotunes on its own, so an untouched kernel can run at different
    num_stages in the two arms and read as a regression; the gate's own noise
    rule cannot see it, because every sweep of one job shares that job's draw.
    This pass measures the blocked points again in fresh processes, with both
    arms forced onto the configs the opt arm actually ran, and lets run_gate
    judge that evidence under the same tolerances. It never widens a tolerance
    and never invents a new rule: it only replaces the evidence for the points
    that were blocked.
    """
    try:
        gate = _read_json(os.path.join(args.out_dir, "gate.json"))
    except (OSError, ValueError):
        return None
    pts = flagged_points(gate)
    if not pts:
        return None
    pins = opt_pin_map(args.out_dir)
    before = dict(regressions=(gate.get("kernel_gain") or {}).get("regressions") or [],
                  failing=gate.get("failing") or [])

    def finish(payload):
        # Every outcome is written, not only the accepted ones: a refusal that
        # never reaches the report cannot be told apart from a pass that never ran.
        _dump_json(os.path.join(args.out_dir, "confirm.json"), payload)
        return payload

    if not pins:
        log("confirm: the opt arm recorded no autotune winners, nothing to pin")
        return finish(dict(points=[], notes=["no autotune winners were recorded, so no "
                                             "config-matched re-measurement was possible"],
                           before=before))
    if args.sweeps <= 0:
        log("confirm: legacy per-shape sweeps carry no paired rounds to re-measure")
        return finish(dict(points=[], notes=["the campaign measured one shape per file, so a "
                                             "point has no paired sweeps to re-measure"],
                           before=before))
    # The first sweep of each arm here pays for its own autotune, so the pass
    # costs a cold round plus the warm ones, scaled down to the points it covers.
    # A worker for one point still boots its own interpreter, CUDA context and
    # cache, which a share of a full-grid round does not contain.
    per_pt = ((cold_s + round_s * max(0, args.sweeps - 1)) / max(1, len(shapes))
              + CONFIRM_WORKER_STARTUP_S * 2 * args.sweeps)
    need = per_pt * len(pts)
    budget = pod_budget_left(args.pod_timeout, args.pod_start, t_all, time.time())
    if budget is not None and (round_s > 0 or cold_s > 0) and budget < need + PUBLISH_MARGIN_S:
        log(f"confirm: {len(pts)} blocked point(s), {budget / 60:.0f} min of budget left "
            f"and the pass needs about {need / 60:.0f} min; verdict stands as measured")
        return finish(dict(points=[], notes=[f"{len(pts)} blocked point(s) were not "
                                             f"re-measured: the pod had {budget / 60:.0f} "
                                             f"min left and the pass needs about "
                                             f"{need / 60:.0f} min"],
                           before=before))
    pin_path = os.path.join(args.out_dir, "confirm_pins.json")
    _dump_json(pin_path, pins)
    drop = min(max(args.drop_sweeps, 0), max(0, args.sweeps - 2))
    caches = {arm: make_cache(args, f"tc_{arm}_confirm_") for arm, _, _ in arms}
    progress = os.path.join(args.out_dir, "campaign.log")
    points, notes = [], []
    try:
        for (H, HV, T) in pts:
            # Earlier points cost more than the estimate said, so the budget is
            # read again per point rather than once for the whole pass.
            budget = pod_budget_left(args.pod_timeout, args.pod_start, t_all, time.time())
            if (budget is not None and (round_s > 0 or cold_s > 0)
                    and budget < per_pt + PUBLISH_MARGIN_S):
                notes.append(f"{pt_str(H, HV, T)}: not re-measured, the pod had "
                             f"{budget / 60:.0f} min left and one point needs about "
                             f"{per_pt / 60:.0f} min")
                continue
            spec = shapes_to_spec([(H, HV)])
            ok = True
            for s in range(args.sweeps):
                for arm, repo, tag in arms:
                    out_json = os.path.join(args.out_dir,
                                            f"confirm_{arm}_{H}x{HV}_T{T}_s{s}.json")
                    rc = run_worker(args, arm, repo, tag, caches[arm], out_json, spec,
                                    str(T), log_path=progress, pin_json=pin_path)
                    log(f"[confirm {arm} {H}x{HV} T={T} s{s}] rc={rc}")
                    if rc != 0:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                notes.append(f"{pt_str(H, HV, T)}: a re-measurement worker failed, so the "
                             f"verdict stands as measured")
                continue
            entry, why = _confirm_entry(args.out_dir, H, HV, T, args.sweeps, drop,
                                        flagged_kernels(gate, (H, HV, T)),
                                        flagged_phases(gate, (H, HV, T)))
            if entry is None:
                notes.append(f"{pt_str(H, HV, T)}: {why}")
                continue
            points.append(entry)
    finally:
        for cache in caches.values():
            cleanup_cache(args, cache)
    payload = finish(dict(points=points, notes=notes, before=before))
    log(f"confirm: {len(points)} point(s) re-measured with matched configs, "
        f"{len(notes)} left as measured")
    return payload


def cmd_all(args):
    t_all = time.time()      # everything this process does, provisioning included
    args.out_dir = os.path.abspath(args.out_dir)
    args.opt_repo = os.path.abspath(args.opt_repo)
    if args.base_repo:
        args.base_repo = os.path.abspath(args.base_repo)
    if args.base_archive:
        args.base_archive = os.path.abspath(args.base_archive)
    os.makedirs(args.out_dir, exist_ok=True)
    shapes = resolve_shapes(args)
    shapes_s = shapes_to_spec(shapes)
    progress = os.path.join(args.out_dir, "campaign.log")

    def log(msg):
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        with open(progress, "a") as fh:
            fh.write(line + "\n")

    archive_stale_run(args.out_dir, log)
    # A re-measurement from an earlier campaign in this directory would be read as
    # this run's evidence, so it never survives into a new one.
    for fp in glob.glob(os.path.join(args.out_dir, "confirm*.json")):
        os.remove(fp)

    arms = []
    cleanup = None
    base_repo = args.base_repo
    if not args.skip_base:
        base_repo, _kind, cleanup = provision_base(args, log)
    if not args.skip_opt:
        arms.append(("opt", args.opt_repo, args.tag_opt))
    if not args.skip_base:
        arms.append(("base", base_repo, args.tag_base))
    if not arms:
        log("ABORT: both arms skipped")
        return 1

    preflight(args, [(name, repo) for name, repo, _ in arms], log)

    caches = {arm: make_cache(args, f"tc_{arm}_grid_") for arm, _, _ in arms}
    log(f"campaign start arms={[a[0] for a in arms]} shapes={shapes_s} "
        f"seqlens={args.seq_lens} kernels={args.kernels} sweeps={args.sweeps} "
        f"out={args.out_dir}")
    log(f"caches={caches}")
    t0 = time.time()
    jobs = []
    if args.sweeps and args.sweeps > 0:
        # CI: N full-grid sweeps per arm; the gate medians the paired speedups
        for s in range(args.sweeps):
            for arm, repo, tag in arms:
                jobs.append((f"grid_{arm}_s{s}", arm, repo, tag, shapes_s))
        log(f"sweep mode: {args.sweeps} full grid(s) per arm")
    else:
        # legacy: one worker per shape, each measuring only that shape
        for (H, HV) in shapes:
            name_h = f"H{H}" if HV == H else f"H{H}x{HV}"
            for arm, repo, tag in arms:
                jobs.append((f"grid_{arm}_{name_h}", arm, repo, tag,
                             shapes_to_spec([(H, HV)])))
    warm_s = {}
    cold_s = 0.0
    for name, arm, repo, tag, shape_spec in jobs:
        out_json = os.path.join(args.out_dir, name + ".json")
        ts = time.monotonic()
        rc = run_worker(args, arm, repo, tag, caches[arm], out_json,
                        shape_spec, args.seq_lens, log_path=progress)
        elapsed = time.monotonic() - ts
        log(f"[{name}] rc={rc} elapsed={elapsed:.0f}s")
        if name == f"grid_{arm}_s0":
            cold_s += elapsed
        if args.sweeps > 1 and name != f"grid_{arm}_s0":
            warm_s[arm] = max(warm_s.get(arm, 0), elapsed)
        if rc != 0:
            log(f"ABORT: {name} failed (rc={rc}); partial JSONs kept in {args.out_dir}")
            if cleanup:
                cleanup()
            return 3 if args.gate else rc
        if not os.path.exists(out_json):
            log(f"ABORT: {name} produced no JSON")
            if cleanup:
                cleanup()
            return 3 if args.gate else 1
    t_campaign = time.time() - t0
    log(f"campaign done in {t_campaign:.0f}s")
    # retries reuse each arm's cache, so budget its slowest warm sweep
    round_s = sum(warm_s.values()) if warm_s else (t_campaign if args.sweeps > 0 else 0.0)
    rc = run_aggregate(args)
    if args.gate and getattr(args, "gate_confirm", True) and rc == 2:
        confirm = confirm_flagged(args, arms, shapes, log, round_s, t_all, cold_s)
        # Re-aggregate whenever the pass ran, not only when it accepted points:
        # a refusal that never reaches gate.json is indistinguishable from a
        # pass that never happened.
        if confirm is not None:
            rc = run_aggregate(args)
    # An unstable point is one the board could not resolve inside its own sweep
    # scatter, so what it needs is another sweep rather than a red check the
    # author has to argue with. A round re-measures the whole grid (a subset
    # sweep would change what "N paired sweeps" means from point to point) and
    # only runs while the pod still owns the budget for it.
    for attempt in range(max(0, args.gate_retry) if args.gate else 0):
        if rc != 3 or round_s <= 0:
            break
        # The pod budget was spent queueing and booting long before this process
        # started, which the pod itself cannot see; the runner stamps the moment
        # it submitted the job so that time is spent too.
        budget = pod_budget_left(args.pod_timeout, args.pod_start, t_all, time.time())
        go, why = needs_remeasure(args.out_dir, round_s, budget)
        log(f"re-measure: {why}")
        if not go:
            break
        for arm, repo, tag in arms:
            name = f"grid_{arm}_r{attempt}"
            ts = time.time()
            rcr = run_worker(args, arm, repo, tag, caches[arm],
                             os.path.join(args.out_dir, name + ".json"),
                             shapes_s, args.seq_lens, log_path=progress)
            log(f"[{name}] rc={rcr} elapsed={time.time() - ts:.0f}s")
            if rcr != 0:
                break
        rc = run_aggregate(args)
    if not args.keep_cache:
        for cache in caches.values():
            cleanup_cache(args, cache)
    if cleanup:
        cleanup()
    return rc


# ---------------------------------------------------------------------------
# aggregation (replaces aggregate.py; stdlib only)
# ---------------------------------------------------------------------------
def is_fla_kernel(name):
    n = name.lower()
    return any(m in n for m in FLA_MARKERS)


# One logical kernel reaches the profiler under several symbols: a backend may
# rename it, split it into stages, or lift a part of it into a kernel of its own.
# The label is what the two arms are paired on, so every symbol doing the same
# work has to land on the same label -- and the rows sharing one are summed.
KERNEL_LABELS = (
    ("chunk_kda_bwd_kernel_intra_safe_gate", "chunk_kda_bwd_kernel_intra"),
    ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "fwd_h_blockdim64"),
    ("chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64", "bwd_dhu_blockdim64"),
    ("chunk_gated_delta_rule_fwd_kkt_solve_kernel", "fwd_kkt_solve"),
    ("chunk_fwd_kernel_o", "fwd_o"),
    ("chunk_bwd_kernel_o", "bwd_o"),
    ("recompute_w_u_fwd_kernel", "recompute_w_u"),
    ("prepare_wy_repr_bwd_kernel", "prepare_wy_bwd"),
    ("chunk_bwd_kernel_dqkwg", "bwd_dqkwg"),
    # PPU lifts dw out of dqkwg into its own kernel; together they are the work
    # the other arm does in dqkwg alone, so they are judged as one row.
    ("chunk_bwd_kernel_dw", "bwd_dqkwg"),
    ("chunk_bwd_kernel_dv_local", "bwd_dv_local"),
    ("chunk_local_cumsum_scalar_kernel", "local_cumsum"),
    ("chunk_gated_delta_rule_fwd_intra", "fwd_intra"),
    # CP pre-process wrappers: the raw names only differ past the truncation
    # point, so they get a readable label of their own.
    ("chunk_gated_delta_rule_fwd_h_pre_process", "cp_pre_fwd"),
    ("chunk_gated_delta_rule_bwd_dhu_pre_process", "cp_pre_bwd"),
    ("merge_fwd_bwd_kernel", "cp_merge"),
    # v0.6.0 CP kernel names (the wrappers above keep their old names).
    ("chunk_cp_fwd_bwd_kernel_merge", "cp_merge"),
    ("chunk_cp_fwd_kernel_h", "cp_pre_fwd"),
    ("chunk_cp_bwd_kernel_dh", "cp_pre_bwd"),
    # The PPU CP pre-process family: one merged kernel, or the staged split of
    # the same work, against v0.6.0's chunk_cp_{fwd_kernel_h,bwd_kernel_dh}.
    ("pre_process_fwd_kernel_merged", "cp_pre_fwd"),
    ("pre_process_fwd_stage1_h", "cp_pre_fwd"),
    ("pre_process_fwd_stage2_m", "cp_pre_fwd"),
    ("pre_process_bwd_kernel_merged", "cp_pre_bwd"),
    ("pre_process_bwd_stage1_dh", "cp_pre_bwd"),
    ("pre_process_bwd_stage2_dm_v2", "cp_pre_bwd"),
)


def short(name):
    for marker, label in KERNEL_LABELS:
        if marker in name:
            return label
    return name[:44]


def canon_rows(rec, phase):
    """Profile rows folded onto their label, summing the symbols that share it.

    Pairing per symbol would compare a part against a whole wherever one arm
    splits a kernel, and report both halves as launched by one arm only.
    """
    out = {}
    for name, row in profile_rows(rec, phase).items():
        if not is_fla_kernel(name):
            continue
        cur = out.setdefault(short(name), {"ms": 0.0, "count": 0.0})
        cur["ms"] += row.get("ms") or 0.0
        cur["count"] += row.get("count") or 0.0
    return out


def _tensor_stats(x):
    """Zero/subnormal counts and the absolute range of one tensor.

    bf16 and fp32 share the fp32 exponent range, so one threshold covers both:
    below it a value is subnormal and can take a slow arithmetic path.
    """
    a = x.detach().abs()
    pos = a > 0
    n = int(pos.sum().item())
    return dict(dtype=str(x.dtype), numel=a.numel(), zeros=a.numel() - n,
                subnormal=int((pos & (a < 2.0 ** -126)).sum().item()),
                min_abs=float(a.masked_fill(~pos, float("inf")).min()) if n else 0.0,
                max_abs=float(a.max()))


def autotune_winners():
    """Chosen config per autotuned kernel, keyed by the autotuner's own key tuple.

    The arms can carry different candidate lists, so a per-kernel speed difference
    is only interpretable once the winner on each side is known.
    """
    from triton.runtime.autotuner import Autotuner
    out = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith("fla.") or mod is None:
            continue
        for obj in vars(mod).values():
            # @triton.heuristics wraps the autotuner, which wraps the JITFunction
            tuner = obj if isinstance(obj, Autotuner) else getattr(obj, "fn", None)
            if not isinstance(tuner, Autotuner) or not tuner.cache:
                continue
            fn = _tuner_fn(tuner)
            if fn is None:
                continue
            out[fn.__name__] = {repr(k): str(v) for k, v in tuner.cache.items()}
    return out


def _tuner_fn(tuner):
    """The named function an autotuner wraps, through any heuristics in between.

    A kernel can be autotuned on the outside of its heuristics, so what sits
    under the tuner is not always the JITFunction that carries the name.
    """
    fn = tuner.fn
    for _ in range(4):
        if getattr(fn, "__name__", None):
            return fn
        fn = getattr(fn, "fn", None)
        if fn is None:
            break
    return None


def _autotuners():
    """Every autotuned kernel fla has imported, by the wrapped function's name."""
    from triton.runtime.autotuner import Autotuner
    out = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith("fla.") or mod is None:
            continue
        for obj in vars(mod).values():
            # @triton.heuristics wraps the autotuner, which wraps the JITFunction
            tuner = obj if isinstance(obj, Autotuner) else getattr(obj, "fn", None)
            if not isinstance(tuner, Autotuner):
                continue
            fn = _tuner_fn(tuner)
            if fn is None:
                continue
            tuners = out.setdefault(fn.__name__, [])
            if not any(t is tuner for t in tuners):
                tuners.append(tuner)
    return out


def _plain(v):
    """A config value that survives a JSON round trip, or its repr when it cannot."""
    return v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)


def _cfg_fields(cfg):
    """The parts of a triton.Config another process needs to rebuild it."""
    return dict(kwargs={k: _plain(v) for k, v in dict(cfg.kwargs).items()},
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                num_ctas=getattr(cfg, "num_ctas", 1),
                maxnreg=getattr(cfg, "maxnreg", None),
                ir_override=_plain(getattr(cfg, "ir_override", None)),
                hooks=bool(getattr(cfg, "pre_hook", None) or getattr(cfg, "post_hook", None)))


def autotune_pin_map():
    """The winners again, structured: {kernel: {key repr: config fields}}."""
    out = {}
    for name, tuners in _autotuners().items():
        for tuner in tuners:
            for key, cfg in (tuner.cache or {}).items():
                out.setdefault(name, {})[repr(key)] = _cfg_fields(cfg)
    return out


def _candidates(tuner):
    rows = []
    for cfg in tuner.configs:
        f = _cfg_fields(cfg)
        rows.append([sorted(f["kwargs"].items()), f["num_warps"], f["num_stages"],
                     f["num_ctas"], f["maxnreg"]])
    return sorted(rows, key=repr)


def _py_fn(obj):
    """The Python function behind a tuner, through JIT and heuristics wrappers.

    What a kernel compiles is the text of a Python function; the JITFunction
    that carries its name is a wrapper whose own source cannot be read.
    """
    import inspect
    for _ in range(4):
        if inspect.isfunction(obj):
            return obj
        obj = getattr(obj, "fn", None)
        if obj is None:
            return None
    return None


def _src_id(py):
    """Source and file hashes of a Python function, or None when unreadable."""
    import hashlib
    import inspect
    try:
        src = inspect.getsource(py)
        path = inspect.getsourcefile(py)
    except (OSError, TypeError):
        return None
    if not src or not path or not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return dict(src=hashlib.sha256(src.encode()).hexdigest(),
                    file=hashlib.sha256(fh.read()).hexdigest(),
                    file_name=os.path.basename(path))


def _fla_callee(py, name):
    """The fla function a name in a kernel body resolves to, when it is one."""
    val = (getattr(py, "__globals__", None) or {}).get(name)
    if val is None:
        return None
    callee = _py_fn(val)
    if callee is None:
        return None
    mod = getattr(callee, "__module__", "") or ""
    return callee if mod == "fla" or mod.startswith("fla.") else None


def _names(src):
    """Every name a source text binds, parsed or not."""
    import ast
    import io
    import tokenize
    try:
        return [n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)]
    except (SyntaxError, ValueError):
        # The source of a lambda inside a dict literal is a fragment rather than
        # a module, and the names in it still have to count.
        return [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type == tokenize.NAME]


def _device_deps(py, seen, depth=0):
    """Identities of the fla helpers a kernel's body names, transitively.

    A device helper lives in another file, so a PR can change what a kernel
    compiles without touching the kernel's own text. Everything the body names
    that resolves to a function defined in fla is followed, and None comes back
    as soon as one of them cannot be read: an identity that cannot be
    established is not an identity.
    """
    import inspect
    import textwrap
    if depth > 5:
        return None
    try:
        names = _names(textwrap.dedent(inspect.getsource(py)))
    except (OSError, TypeError):
        return None
    out = {}
    for name in names:
        val = (getattr(py, "__globals__", None) or {}).get(name)
        if val is None or id(val) in seen:
            continue
        callee = _fla_callee(py, name)
        if callee is None or id(callee) in seen:
            continue
        seen.update((id(val), id(callee)))
        sid = _src_id(callee)
        sub = _device_deps(callee, seen, depth + 1) if sid else None
        if sid is None or sub is None:
            return None
        out[name] = dict(sid, deps=sub)
    return out


def _prune_ids(obj, depth=0):
    """Identities of the hooks and heuristics wrapped around a kernel.

    A heuristic decides the constexprs a kernel is compiled with and a prune
    hook decides which candidates it may draw from, so either changes what the
    kernel runs without touching its own text -- and either can be imported
    from another file, which the kernel's own file hash does not cover.
    """
    if depth > 4:
        return None
    out = {}
    for attr in ("prune_configs_by", "early_config_prune", "values"):
        v = getattr(obj, attr, None)
        if v is None:
            continue
        items = v.items() if isinstance(v, dict) else [(attr, v)]
        for label, fn in items:
            if not callable(fn):
                out[f"{attr}.{label}"] = repr(fn)
                continue
            py = _py_fn(fn)
            sid = _src_id(py) if py is not None else None
            sub = _device_deps(py, {id(py)}) if sid else None
            if sid is None or sub is None:
                return None
            out[f"{attr}.{label}"] = dict(sid, deps=sub)
    nxt = getattr(obj, "fn", None)
    if nxt is not None and nxt is not obj:
        sub = _prune_ids(nxt, depth + 1)
        if sub is None:
            return None
        out.update({f"fn.{k}": v for k, v in sub.items()})
    return out


def _kernel_identity(tuner):
    """What has to match before two arms' runs of one kernel count as the same code.

    The kernel's own source and file, the fla helpers its body calls, the hooks
    and heuristics wrapped around it, and its candidate list. Everything a PR
    can change about what this kernel compiles or chooses from belongs in here,
    because a comparison that misses one of them reads a code difference as a
    draw. None whenever any part cannot be read, which no comparison may read as
    "the same in both arms".
    """
    fn = _tuner_fn(tuner)
    py = _py_fn(fn) if fn is not None else None
    if py is None:
        return None
    own = _src_id(py)
    if own is None:
        return None
    deps = _device_deps(py, {id(py)})
    wrap = _prune_ids(tuner)
    if deps is None or wrap is None:
        return None
    return dict(own, deps=deps, wrap=wrap, candidates=_candidates(tuner))


PIN_FIELDS = ("kwargs", "num_warps", "num_stages", "num_ctas", "maxnreg", "ir_override")


def _pinned_config(tuner, want, triton):
    """The tuner's own candidate when it has the wanted one, else a rebuilt Config."""
    for cfg in tuner.configs:
        f = _cfg_fields(cfg)
        if all(f.get(k) == want.get(k) for k in PIN_FIELDS):
            return cfg
    # ir_override only exists on newer triton, so it is passed when it is set.
    extra = dict(ir_override=want["ir_override"]) if want.get("ir_override") is not None else {}
    return triton.Config(kwargs=dict(want["kwargs"]), num_warps=want["num_warps"],
                         num_stages=want["num_stages"], num_ctas=want["num_ctas"],
                         maxnreg=want["maxnreg"], **extra)


def install_pins(path):
    """Force the recorded winners onto this process' autotuners.

    Each arm draws its own configs, so the same untouched kernel can run at
    different num_stages in the two arms and read as a regression. Pinning makes
    both arms run the configs the opt arm actually used. The first launch of a key
    still runs the tuner's own draw -- that launch is a warm-up, and it is what
    puts the key into the cache -- and every launch after it reads the recorded
    config. Nothing is pinned that this arm never launches, so a kernel only one
    arm has is left alone, and a key the pin file does not name stays on its own
    draw and is reported as unpinned so a half-matched run cannot pass for a
    matched one.

    Pins are installed on the Autotuner class rather than on the tuners that are
    imported by now: the backends a blocked point is usually blocked on are
    imported on first use, inside the measurement, so a per-instance wrap would
    miss exactly those.

    Every launch is pinned before it runs and checked after it, rather than only
    the one that first filled the cache: fla's CachedAutotuner reloads a config of
    its own before every launch under FLA_CACHE_MODE=always, and a tuner that ran
    its own pick while the record still claimed a matched one is exactly what this
    pass exists to rule out. A tuner no pin names is recorded as unpinned rather
    than passing unnoticed.
    """
    import triton
    from triton.runtime.autotuner import Autotuner
    pins = _read_json(path)
    state = dict(applied={}, skipped=[], tags={})
    held = {}

    def note(msg):
        # Every launch runs through here, so a report line is written once
        # rather than once per launch.
        if msg not in state["skipped"]:
            state["skipped"].append(msg)

    def mark(tag, value):
        # A launch that ran something other than its pin has already happened, so
        # a later launch that sits on the pin again does not clear it.
        if value == "pinned" and state["tags"].get(tag, "").startswith("violated"):
            return
        state["tags"][tag] = value

    def on_pin(cfg, want, ident):
        return cfg is held.get(ident) or all(_cfg_fields(cfg).get(k) == want.get(k)
                                             for k in PIN_FIELDS)

    def pin(tuner, key, want, tag, ident):
        """Put one key on its pin; a pin that cannot be installed is a report line."""
        if want.get("hooks"):
            mark(tag, "skipped: the recorded config carries a hook")
            note(f"{tag}: the recorded config carries a hook")
            return False
        try:
            cfg = _pinned_config(tuner, want, triton)
        except Exception as e:  # noqa: BLE001 - an unusable pin is a report line
            mark(tag, f"skipped: {type(e).__name__}: {e}")
            note(f"{tag}: {type(e).__name__}: {e}")
            return False
        tuner.cache[key] = cfg
        held[ident] = cfg
        state["applied"][tag] = _cfg_fields(cfg)
        mark(tag, "pinned")
        return True

    def pin_before(tuner, wanted, name):
        """Put every key this tuner holds on its pin; return what the launch runs on."""
        armed = {}
        for key in list(tuner.cache):
            tag = f"{name}|{repr(key)}"
            want = wanted.get(repr(key))
            if want is None:
                state["tags"][tag] = "unpinned"
                continue
            # Two tuners can wrap functions of the same name, so what was
            # installed is remembered per tuner rather than per tag.
            ident = f"{id(tuner)}|{tag}"
            if on_pin(tuner.cache[key], want, ident) or pin(tuner, key, want, tag, ident):
                armed[ident] = (key, want, tag)
        return armed

    def pin_after(tuner, wanted, name, armed):
        """Check the launch left every pinned key on its pin, then pin what it added."""
        for ident, (key, want, tag) in armed.items():
            cfg = tuner.cache.get(key)
            if cfg is not None and on_pin(cfg, want, ident):
                continue
            mark(tag, "violated: the tuner's cache no longer held the pinned config")
            note(f"{tag}: the tuner's cache no longer holds the pinned config")
        for key in list(tuner.cache):
            tag = f"{name}|{repr(key)}"
            want = wanted.get(repr(key))
            if want is None:
                state["tags"][tag] = "unpinned"
                continue
            ident = f"{id(tuner)}|{tag}"
            if ident in armed:
                continue
            # A key that was pinned before and is gone from the cache has drawn
            # again on this launch; one that was never pinned is on its first.
            if ident in held:
                mark(tag, "violated: the tuner's cache no longer held the pinned config")
                note(f"{tag}: the tuner's cache no longer holds the pinned config")
            pin(tuner, key, want, tag, ident)

    if not getattr(Autotuner, "_fla_pinned", False):
        orig = Autotuner.run

        def run(self, *a, **kw):
            fn = _tuner_fn(self)
            name = fn.__name__ if fn is not None else "<unnamed>"
            wanted = pins.get(name)
            if wanted is None:
                out = orig(self, *a, **kw)
                # No pin names this tuner, so nothing could be enforced: the keys
                # it launched are recorded rather than passing for matched ones.
                # A single-candidate tuner has no draw to record.
                if len(getattr(self, "configs", ())) > 1:
                    for key in list(self.cache):
                        state["tags"][f"{name}|{repr(key)}"] = "unpinned"
                return out
            armed = pin_before(self, wanted, name)
            try:
                return orig(self, *a, **kw)
            finally:
                pin_after(self, wanted, name, armed)

        Autotuner.run = run
        Autotuner._fla_pinned = True
    return state


def _read_json(path):
    with open(path) as fh:
        return json.load(fh)


def _dump_json(path, obj):
    """Write JSON through a temporary name, so a reader never sees half a file.

    A pod killed at its timeout can die in the middle of the last write, and a
    truncated file is worse than a missing one: the readers that come after this
    process (the checks step, the replay cache, the next campaign) would fail on
    it rather than simply finding no verdict.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def _write_text(path, text):
    """Same rule for the reports: the bytes are either all there or none."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _grid_of(path):
    """(meta, results) of a grid file, or a hole when it cannot be read.

    Files are read long after the process that wrote them, so one broken JSON
    must not take a whole campaign's verdict down with it. A file that is not
    parseable joins the sweep list as a measurement that produced nothing, at the
    position its name says and stamped with its modification time, and the gate
    turns it into a named infrastructure problem.
    """
    try:
        j = _read_json(path)
        return j.get("meta", {}), list(j.get("results") or [])
    except (OSError, ValueError) as e:
        stamp = time.strftime("%F %T", time.localtime(os.path.getmtime(path)))
        return dict(time=stamp, unreadable=os.path.basename(path),
                    error=f"{type(e).__name__}: {e}"), []


def _round_of(path):
    """The round a grid file was measured in, or None when its name does not say.

    ``grid_opt_s2.json`` is the second sweep of the plan, ``grid_opt_r0.json`` the
    first re-measure round. A round is an identity, not a position: the two arms
    do not always end up holding the same set of them, and only the name outlives
    a copy that rewrites mtimes. A legacy ``grid_base_H32.json`` names no round.
    """
    tail = os.path.basename(path)[:-5].rsplit("_", 1)[-1]
    if len(tail) > 1 and tail[0] in "sr" and tail[1:].isdigit():
        return (0 if tail[0] == "s" else 1, int(tail[1:]))
    return None


def _round_name(rid):
    """How a round is written in a file name, for the report."""
    return f"{'s' if rid[0] == 0 else 'r'}{rid[1]}"


def _sweep_key(path):
    """Sort position of a grid file: the round it ran in, then its timestamp.

    The gate pairs base against opt round by round, so a file has to sit where
    its round happened -- which matters because an unreadable file has nothing
    but its mtime to offer, and a late mtime would slide it and every sweep after
    it one round sideways.
    """
    rid = _round_of(path)
    if rid is not None:
        return (rid[0], rid[1], "")
    return (0, 0, _grid_of(path)[0].get("time", ""))


def pair_rounds(rid_b, rid_o):
    """Positions of the sweeps that ran in the same round, as (base, opt) pairs.

    Pairing by list position instead assumes the two arms hold the same rounds,
    and a re-measure breaks that the moment one worker dies: base answers ``r1``
    while opt still holds ``r0`` as well, so position pairs base's ``r1`` against
    opt's ``r0`` -- two sweeps taken minutes apart on a differently loaded board --
    and drops opt's real ``r1`` without saying anything. That reads as a 1.14x
    win on an unchanged kernel. A round only one arm answered is not a pair: it is
    left out here and named as a gap by the caller.
    """
    if any(r is None for r in rid_b + rid_o):
        # Legacy runs name one worker per H and carry no round; position is all
        # there is, and their tables never claimed a paired ratio anyway.
        return [(i, i) for i in range(min(len(rid_b), len(rid_o)))]
    ib = {r: i for i, r in enumerate(rid_b)}
    io = {r: i for i, r in enumerate(rid_o)}
    return [(ib[r], io[r]) for r in sorted(set(ib) & set(io))]


def unpaired_rounds(rid_b, rid_o):
    """Rounds one arm measured and the other did not, as (arm, round) pairs."""
    if any(r is None for r in rid_b + rid_o):
        return []
    only_b = sorted(set(rid_b) - set(rid_o))
    only_o = sorted(set(rid_o) - set(rid_b))
    return [("base", r) for r in only_b] + [("opt", r) for r in only_o]


def _last_usable(metas):
    """The newest sweep that can say anything about the arm.

    One sweep's metadata describes what the arm was capable of (profile
    counters, the cp wrapper, the tree it ran from) and is read for the whole
    campaign, so a sweep whose file could not be read is stepped over instead of
    quoted: it would make a complete campaign look unconfigured.
    """
    for m in reversed(metas):
        if not m.get("unreadable"):
            return m
    return {}


def _combine(samples):
    """Median of the numeric leaves, merging dict structures key by key."""
    samples = [s for s in samples if s is not None]
    if not samples:
        return None
    if isinstance(samples[0], dict):
        keys = sorted(set().union(*[set(s) for s in samples]))
        return {k: _combine([s.get(k) for s in samples]) for k in keys}
    if isinstance(samples[0], (int, float)) and not isinstance(samples[0], bool):
        return median(samples)
    return samples[0]


def load_arm(out_dir, prefix, drop=0):
    """(point medians, one meta per sweep, one round id per sweep) of one arm."""
    data, metas, samples = {}, [], {}
    # matches legacy grid_<arm>_H<H>.json and CI grid_<arm>_s<N>.json, oldest
    # first so that drop removes the same warm-up sweep the gate drops
    files = sorted(glob.glob(os.path.join(out_dir, f"{prefix}_*.json")),
                   key=_sweep_key)
    rids = [_round_of(fp) for fp in files][drop:]
    for fp in files[drop:]:
        meta, results = _grid_of(fp)
        metas.append(meta)
        if meta.get("unreadable"):
            print(f"[warn] {fp} is not readable: {meta.get('error')}")
            continue
        for r in results:
            if "error" in r:
                print(f"[warn] error in {fp}: {r['error']}")
                continue
            samples.setdefault(pt_key(r), []).append(r)
    # Report the median of the sweep samples, the same quantity the gate judges;
    # keying by (H, HV, T) alone would keep whichever sweep loaded last.
    for pt, recs in samples.items():
        data[pt] = _combine(recs)
    return data, metas, rids


def fmt3(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) else "-"


def spd(base, opt):
    if isinstance(base, (int, float)) and isinstance(opt, (int, float)) and opt > 0:
        return base / opt
    return None


# A campaign whose arms never answered one round in common has no paired ratio to
# show. Dividing the two arm medians in its place would let the table claim a
# pairing it did not measure, so it passes this instead and the cell reads "-".
NO_PAIRS = (None, None)


def paired_spd(pairs, H, HV, T, container, key, base_ms, opt_ms):
    """Speedup as the gate computes it: median of the per-sweep ratios.

    Dividing two per-arm medians is a different number and can land on the
    other side of the gain bar (base [10, 10] vs opt [8, 12] gives 1.000x from
    the medians and 1.042x from the pairs). Falls back to the arm medians when
    there are no sweeps to pair, i.e. legacy one-worker-per-H runs.
    """
    sb, so = pairs
    if sb is None:
        return None
    vals = []
    for b, o in zip(sb, so):
        pb = (b.get((H, HV, T)) or {}).get(container) or {}
        po = (o.get((H, HV, T)) or {}).get(container) or {}
        if pb.get(key) and po.get(key):
            vals.append(pb[key] / po[key])
    if sb and len(vals) == min(len(sb), len(so)):
        return median(vals)
    return spd(base_ms, opt_ms)


def kernel_bound(base_ms, tol_rel, tol_abs):
    """Allowed slowdown of one kernel in ms, and the bound that set it."""
    rel_ms = tol_rel * base_ms
    return (rel_ms, "rel") if rel_ms > tol_abs else (tol_abs, "abs")


def kernel_knee(tol_rel, tol_abs):
    """Base time where the relative and absolute bounds meet, in ms."""
    return tol_abs / tol_rel if tol_rel > 0 else None


# How much wider a point's own sweep scatter has to be than the breach before
# the breach stops counting as evidence. On a clean board the same untouched
# 95 us kernel read 6 us apart across sweeps, so a 3 us breach inside that
# wobble is the board talking, not the code -- while a 200 us breach with the
# same wobble is a regression however jittery the point looks.
NOISE_FACTOR = 2.0


def point_is_unstable(margin, spread, lo):
    """True when the breach is ambiguous board noise, not a consistent slowdown.

    ``margin`` is how far past its own bar the median sweep reads, ``spread`` the
    range those same sweeps covered, ``lo`` the lowest per-sample margin. A breach
    is noise only when the scatter spans the passing side (``lo <= 0``: at least
    one sweep held its speed) and swallows the breach (``spread >= 2 * margin``).
    When every sweep breaches (``lo > 0``) the slowdown is consistent and stays a
    regression however wide the scatter -- a large spread alone is not noise.
    """
    return margin > 0 and spread >= NOISE_FACTOR * margin and lo <= 0


def kernel_gain_rows(sb, so, pts, tol_rel, tol_abs, phases=("fwd", "bwd")):
    """Per-kernel paired speedups, for a gain bar one kernel can clear.

    One kernel getting faster while the others hold their speed is a real win
    even when the e2e total dilutes it, and a kernel that gets slower is a real
    loss even when another kernel's gain hides it in the total. The bar
    therefore runs on kernels:
      * the best kernel's pooled ratio is what a gain claim has to clear;
      * a kernel that gets slower than its allowance at any point is a
        regression, unless that point's own sweeps scatter twice the breach or
        wider -- then it is reported as non-blocking noise instead of naming a
        kernel.

    The allowance is max(tol_rel * base, tol_abs): 2% of the kernel's own time
    or 8 us, whichever is larger. The two bounds meet at tol_abs / tol_rel
    (400 us for the defaults), so the rule changes there without a step in the
    allowed milliseconds -- below the knee a kernel is held to a fixed floor,
    above it to its own size. The floor exists because a short kernel moves in
    whole microseconds: in the H=8..128, T=4096..16384 grid the same 95 us
    recompute_w_u kernel, untouched by either arm, was measured 6 us (6.3%)
    apart, and its 370 us reading only 0.4 us apart -- a 2% relative bound
    would fail the short reading on noise and pass the long one.

    Rows are paired on the kernel label, not the profiler symbol, and symbols
    sharing a label are summed: an arm that renames a kernel or splits it into
    stages is still doing the same work. Only labels launched by both arms can
    be paired. One that an arm does not launch at all is reported separately
    instead of judged: its cost moved rather than changed, and the e2e total is
    what prices that move.

    ``phases`` selects which profiles participate: the e2e fwd/bwd of the
    module grid and the cp fwd/bwd of the pre-process wrappers. The CP kernels
    run only behind cp_context, so they are absent from the e2e grid and would
    otherwise be judged by their wrapper sum alone.
    """
    rows, unpaired = [], []
    for H, HV, T in pts:
        for ph in phases:
            names = set()
            for src in (sb, so):
                for sweep in src:
                    names |= set(canon_rows(sweep.get((H, HV, T)), ph))
            for name in sorted(names):
                pairs, in_base, in_opt = [], False, False
                for s_b, s_o in zip(sb, so):
                    pb = canon_rows(s_b.get((H, HV, T)), ph).get(name)
                    po = canon_rows(s_o.get((H, HV, T)), ph).get(name)
                    in_base = in_base or bool((pb or {}).get("ms"))
                    in_opt = in_opt or bool((po or {}).get("ms"))
                    if (pb or {}).get("ms") and (po or {}).get("ms"):
                        pairs.append((pb["ms"], po["ms"]))
                if not pairs:
                    unpaired.append(_with_hv(dict(
                        H=H, T=T, phase=ph, kernel=name,
                        why="launched by one arm only" if in_base != in_opt
                        else "never timed in the same sweep"), H, HV))
                    continue
                base_ms = median([b for b, _ in pairs])
                opt_ms = median([o for _, o in pairs])
                allowed, rule = kernel_bound(base_ms, tol_rel, tol_abs)
                # Apply the allowance pair by pair, then take the median margin.
                # Subtracting the two arm medians lets one disturbed sweep hide
                # a slowdown both other pairs exceed: base 1.00/1.04/1.08 ms
                # against opt 1.025/1.066/0.98 ms reads -0.015 ms from the
                # medians, yet two pairs are over their own 2% bound.
                deltas = [o - b for b, o in pairs]
                margins = [(o - b) - kernel_bound(b, tol_rel, tol_abs)[0]
                           for b, o in pairs]
                # Scatter of the margin across the paired sweeps: how much this
                # board wobbles on this one point. A breach the same wobble
                # swallows cannot be told from a point that held its speed, so
                # the row carries the evidence and the caller decides: scatter
                # twice the breach or wider reads as unstable.
                spread = max(margins) - min(margins) if len(margins) > 1 else 0.0
                rows.append(dict(
                    H=H, HV=HV, T=T, phase=ph, kernel=name, short=name,
                    speedup=median([b / o for b, o in pairs]),
                    base_ms=base_ms, opt_ms=opt_ms,
                    delta_ms=median(deltas), margin_ms=median(margins),
                    min_margin_ms=min(margins),
                    spread_ms=spread, tol_ms=allowed, rule=rule,
                    paired=len(pairs)))

    units = {}
    for r in rows:
        u = units.setdefault((r["phase"], r["kernel"]), dict(
            phase=r["phase"], kernel=r["kernel"], short=r["short"], points=[]))
        u["points"].append(r)
    out = []
    for u in units.values():
        pts_u = u.pop("points")
        u["speedup"] = median([p["speedup"] for p in pts_u])
        u["base_ms"] = median([p["base_ms"] for p in pts_u])
        u["opt_ms"] = median([p["opt_ms"] for p in pts_u])
        u["delta_ms"] = median([p["delta_ms"] for p in pts_u])
        u["margin_ms"] = median([p["margin_ms"] for p in pts_u])
        u["tol_ms"], u["rule"] = kernel_bound(u["base_ms"], tol_rel, tol_abs)
        u["n_points"] = len(pts_u)
        # A kernel sitting exactly on its allowance is not over it: the
        # comparison is on floats, and 3.06 - 3.00 is 0.06000000000000005.
        # The epsilon (1 ns) only absorbs that representation error.
        unstable, regressed = [], []
        for p in pts_u:
            if not p["margin_ms"] > 1e-9:
                continue
            row = _with_hv(dict(
                H=p["H"], T=p["T"], phase=p["phase"], speedup=p["speedup"],
                base_ms=p["base_ms"], opt_ms=p["opt_ms"],
                delta_ms=p["delta_ms"], margin_ms=p["margin_ms"],
                spread_ms=p["spread_ms"], tol_ms=p["tol_ms"], rule=p["rule"]),
                p["H"], p["HV"])
            (unstable if point_is_unstable(p["margin_ms"], p["spread_ms"],
                                           p["min_margin_ms"])
             else regressed).append(row)
        u["unstable"], u["regressed"] = unstable, regressed
        out.append(u)
    out.sort(key=lambda u: -u["speedup"])
    return out, unpaired


def _kernel_brief(u):
    """JSON shape of one kernel row (the full sweep-by-sweep detail is dropped)."""
    if not u:
        return None
    return dict(phase=u["phase"], kernel=u["short"], speedup=u["speedup"],
                base_ms=u["base_ms"], opt_ms=u["opt_ms"], delta_ms=u["delta_ms"],
                margin_ms=u.get("margin_ms"), tol_ms=u["tol_ms"],
                rule=u.get("rule"), points=u.get("n_points"),
                regressed=len(u.get("regressed") or []),
                unstable=len(u.get("unstable") or []))


def kernel_breakdown_lines(units, judged, tol_rel, tol_abs):
    """Markdown of one row per kernel: both medians, the gap, and how it reads.

    Every gate report gets this table, at both gain levels: whoever reads a verdict
    wants to know which kernel moved, and a bar chart gives no number to argue with.
    ``judged`` only labels the table -- whether these rows carry the verdict is the
    caller's decision.
    """
    if not units:
        return ["- nothing to break down: no kernel was timed in a sweep both arms "
                "answered, so the phase numbers are all this board measured"]
    out = ["- the diff columns are opt minus base, so a positive number means this "
           f"arm is slower; a kernel fails once it is over max({tol_rel * 100:.0f}%, "
           f"{tol_abs * 1e3:.0f} us) slower than base with sweeps that agree; a breach "
           "its own sweeps scatter twice or wider reads as noise (the unstable column) "
           "and does not block; the medians can average one slow point away, so the "
           "per-point rows stay the authority; "
           + ("this table is what the verdict judges" if judged
              else "the verdict above is on the phase numbers"), "",
           "| phase | kernel | base ms | opt ms | diff ms | diff % | unstable | pass |",
           "|---|---|---:|---:|---:|---:|:--:|:--:|"]
    for u in sorted(units, key=lambda u: u["speedup"]):
        delta = u["opt_ms"] - u["base_ms"]
        pct = delta / u["base_ms"] * 100 if u["base_ms"] else 0.0
        noise = bool(u.get("unstable"))
        out.append(f"| {u['phase']} | {u['short']} | {u['base_ms']:.3f} | "
                   f"{u['opt_ms']:.3f} | {delta:+.3f} | {pct:+.1f}% | "
                   f"{'yes' if noise else 'no'} | "
                   f"{'no' if u.get('regressed') else 'yes'} |")
    return out


def paired_kernel_spd(pairs, H, HV, T, phase, names, base_ms, opt_ms):
    """Speedup of one kernel (or a sum of kernels) over the paired sweeps.

    The same quantity the verdict judges: median of the per-sweep ratios.
    Dividing the two per-arm medians is a different number and can land on the
    other side of the bar (base 1.00/1.04/1.08 ms against opt 1.025/1.066/0.98
    reads 1.015x from the medians and 0.976x from the pairs). ``names=None``
    sums the torch-native rows, the table's `other` bucket.
    """
    sb, so = pairs
    if sb is None:
        return None
    vals = []
    for b, o in zip(sb, so):
        pb = profile_rows(b.get((H, HV, T)), phase)
        po = profile_rows(o.get((H, HV, T)), phase)
        if names is None:
            vb = sum(v["ms"] for k, v in pb.items() if not is_fla_kernel(k))
            vo = sum(v["ms"] for k, v in po.items() if not is_fla_kernel(k))
        else:
            if not all((pb.get(n) or {}).get("ms") and (po.get(n) or {}).get("ms")
                       for n in names):
                continue
            vb = sum(pb[n]["ms"] for n in names)
            vo = sum(po[n]["ms"] for n in names)
        if vb and vo:
            vals.append(vb / vo)
    if sb and len(vals) == min(len(sb), len(so)):
        return median(vals)
    return spd(base_ms, opt_ms)


def kernel_union_rows(grid_base, grid_opt, phase, T, shapes):
    """Ordered kernel list: by summed opt+base ms at T, descending."""
    totals = {}
    for (H, HV) in shapes:
        for src in (grid_opt, grid_base):
            rec = src.get((H, HV, T))
            if not rec:
                continue
            for k, v in profile_rows(rec, phase).items():
                if not is_fla_kernel(k):
                    continue
                totals[k] = totals.get(k, 0.0) + v["ms"]
    return [k for k, _ in sorted(totals.items(), key=lambda x: -x[1])]


def kernel_cell(grid_base, grid_opt, H, HV, T, phase, k, pick):
    rb = grid_base.get((H, HV, T))
    ro = grid_opt.get((H, HV, T))
    if pick == "fla":
        bv = profile_rows(rb, phase).get(k)
        ov = profile_rows(ro, phase).get(k)
        return (bv["ms"] if bv is not None else None,
                ov["ms"] if ov is not None else None)
    # 'other' bucket = sum of all non-fla rows
    if pick == "other":
        b_rows = profile_rows(rb, phase) if rb else {}
        o_rows = profile_rows(ro, phase) if ro else {}
        # An empty profile is a phase that was not profiled at all, not a
        # 0.000 ms bucket: printing a number there would read as a measurement.
        bb = (sum(v["ms"] for kk, v in b_rows.items()
                  if not is_fla_kernel(kk)) or None) if b_rows else None
        oo = (sum(v["ms"] for kk, v in o_rows.items()
                  if not is_fla_kernel(kk)) or None) if o_rows else None
        return bb, oo
    raise ValueError(pick)


def _meta_line(name, metas):
    # the oldest sweep that can answer: an unreadable file has no identity to
    # report, and listing one would put "?" where a commit belongs
    m = next((x for x in metas if not x.get("unreadable")), {})
    if not m:
        return None
    dirty = m.get("dirty")
    if isinstance(dirty, list):
        tag = f", dirty: {', '.join(dirty[:4])}" if dirty else ""
    else:
        tag = ", dirty tree" if dirty else ""
    return (f"- {name}: {m.get('fla_file', '?')} @ {m.get('commit', '?')} "
            f"(tag {m.get('tag', '?')}, device {m.get('device', '?')}, "
            f"torch {m.get('torch', '?')}{tag})")


def kernel_ms(rec, unit):
    if not rec:
        return None
    v = rec.get("kernels", {}).get(unit)
    return v.get("ms") if v else None


def paired_unit_spd(pairs, H, HV, T, unit, base_ms, opt_ms):
    """Speedup of one launch unit over the paired sweeps (--kernels runs)."""
    sb, so = pairs
    if sb is None:
        return None
    vals = []
    for b, o in zip(sb, so):
        vb = kernel_ms(b.get((H, HV, T)), unit)
        vo = kernel_ms(o.get((H, HV, T)), unit)
        if vb and vo:
            vals.append(vb / vo)
    if sb and len(vals) == min(len(sb), len(so)):
        return median(vals)
    return spd(base_ms, opt_ms)


def _kernel_cell(gb, go, H, HV, T, unit, pairs=None):
    b = kernel_ms(gb.get((H, HV, T)), unit)
    o = kernel_ms(go.get((H, HV, T)), unit)
    if b is None and o is None:
        return "-"
    # The table has to show the number the gate judges; the two per-arm
    # medians are only the fallback when there is no sweep to pair. A CI
    # campaign whose arms never answered the same round gets no fallback: a
    # ratio of two independent medians would read exactly like the paired
    # number it is not, so the cell stays a pair of timings.
    if pairs is NO_PAIRS:
        s = None
    else:
        s = (paired_unit_spd(pairs, H, HV, T, unit, b, o) if pairs else None) or spd(b, o)
    bs = f"{b:.3f}" if b is not None else "n/a"
    os_ = f"{o:.3f}" if o is not None else "n/a"
    return f"{bs}->{os_} ({s:.2f}x)" if s else f"{bs}->{os_}"


def aggregate_kernels(args, gb, go, mb, mo, pairs=None):
    """K tables for --kernels runs: one row per launch unit, one column per H."""
    gb = {k: v for k, v in gb.items() if v.get("mode") == "kernel"}
    go = {k: v for k, v in go.items() if v.get("mode") == "kernel"}
    if not gb and not go:
        print(f"[error] no kernel-mode records in {args.out_dir}")
        return 1
    shapes = sorted({(H, HV) for H, HV, _ in list(gb) + list(go)})
    ts = sorted({T for _, _, T in list(gb) + list(go)})
    tag_opt = (mo[0].get("tag") if mo else None) or "opt"
    tag_base = (mb[0].get("tag") if mb else None) or "base"

    totals, parts = {}, {}
    for rec in list(gb.values()) + list(go.values()):
        for unit, v in rec.get("kernels", {}).items():
            if "ms" in v:
                totals[unit] = totals.get(unit, 0.0) + v["ms"]
            parts.setdefault(unit, set()).update(v.get("parts", {}))
    units = [u for u, _ in sorted(totals.items(), key=lambda x: -x[1])]

    lines = []
    w = lines.append
    w(f"# GDN single-kernel: {tag_opt} vs {tag_base} — aggregated tables")
    w("")
    w("speedup = median of the per-sweep paired ratios, base/opt (> 1 = opt faster)"
      if pairs is not NO_PAIRS else
      "the arms never answered one round in common: no speedup below is a paired "
      "measurement, so the cells show the two timings without a ratio")
    w("ms = device time of the timed unit summed over its fla kernels only, the same "
      "denominator as the T2/T3 columns; torch-native fills/reductions are excluded "
      "into `other_ms` and `wall` adds launch overhead.")
    w(f"grid: base_pts={len(gb)} opt_pts={len(go)}  units={len(units)}")
    for name, metas in (("base", mb), ("opt", mo)):
        line = _meta_line(name, metas)
        if line:
            w(line)
    w("")

    for T in ts:
        w(f"## K_{T}. single-kernel @ T={T} — cell 'base -> opt (speedup)'")
        w("")
        w("| unit | " + " | ".join(shape_col(H, HV) for H, HV in shapes) + " |")
        w("|" + "---|" * (len(shapes) + 1))
        for unit in units:
            cells = [_kernel_cell(gb, go, H, HV, T, unit, pairs) for H, HV in shapes]
            if all(c == "-" for c in cells):
                continue
            w(f"| {unit} | " + " | ".join(cells) + " |")
        w("")

    multi = {u: sorted(v) for u, v in parts.items() if len(v) > 1}
    if multi:
        w("> note: units that launch more than one kernel are summed:")
        for unit, names in sorted(multi.items()):
            w(f"> - `{unit}`: {', '.join(names)}")
        w("> base@0.5.2 fuses dw into `chunk_bwd_kernel_dqkwg`; the opt arm splits it out,")
        w("> so `bwd_dqkwg` is already the functionally aligned comparison.")
        w("")

    txt = "\n".join(lines)
    out_fp = os.path.join(args.out_dir, "tables.md")
    _write_text(out_fp, txt + "\n")
    print(txt)
    print(f"[done] wrote {out_fp}", flush=True)
    return 0


def run_aggregate(args):
    # A rebuild reads the published grid files, so --sweeps is unset here. Take
    # the sweep selection from what is on disk: drop the same warm-up the gate
    # dropped and pair the same files, otherwise tables.md and the verdict
    # report different speedups for the same campaign.
    sb, _, _ = load_sweeps(args.out_dir, "grid_base")
    so, _, _ = load_sweeps(args.out_dir, "grid_opt")
    usable = min(len(sb), len(so))
    # Same selection as run_gate: keep at least two sweeps and drop the same
    # warm-up, or the table would pair different files than the verdict.
    drop = min(max(args.drop_sweeps, 0), max(0, usable - 2))
    gb, mb, rid_b = load_arm(args.out_dir, "grid_base", drop)
    go, mo, rid_o = load_arm(args.out_dir, "grid_opt", drop)
    cb, cbm, _ = (load_arm(args.out_dir, "cp_base", drop)
                  if args.include_cp else ({}, [], []))
    co, com, _ = (load_arm(args.out_dir, "cp_opt", drop)
                  if args.include_cp else ({}, [], []))
    if not gb and not go:
        print(f"[error] no grid_*.json found in {args.out_dir}")
        return 1

    # Every speedup below is the gate's quantity: the median of the per-sweep
    # paired ratios over the same retained sweeps the verdict uses, matched round
    # to round by the number in the file name and over the same readable ones.
    # Position would be enough while both arms hold every round, but a re-measure
    # whose worker died leaves one arm a round the other never answered, and then
    # the table would divide two sweeps taken minutes apart and still call the
    # result paired. A sweep whose file cannot be parsed is skipped by both, so a
    # campaign with a half-written file does not print tables whose numbers come
    # from a different pairing than the verdict.
    kept_b, kept_o = sb[drop:], so[drop:]
    keep = [(i, j) for i, j in pair_rounds(rid_b, rid_o)
            if not (mb[i].get("unreadable") or mo[j].get("unreadable"))]
    if keep:
        pairs = ([kept_b[i] for i, _ in keep], [kept_o[j] for _, j in keep])
    elif any(r is None for r in rid_b + rid_o):
        pairs = ([], [])            # legacy runs carry no round: arm medians stand
    else:
        pairs = NO_PAIRS

    shapes = sorted({(H, HV) for H, HV, _ in list(gb) + list(go)})
    ts = sorted({T for _, _, T in list(gb) + list(go)})
    tag_opt = (mo[0].get("tag") if mo else None) or "opt"
    tag_base = (mb[0].get("tag") if mb else None) or "base"
    if "kernel" in {m.get("mode", "module") for m in mb + mo}:
        if len({m.get("mode", "module") for m in mb + mo}) > 1:
            print(f"[warn] mixed module/kernel records in {args.out_dir}; "
                  f"keeping kernel-mode records only")
        return aggregate_kernels(args, gb, go, mb, mo, pairs)

    lines = []
    w = lines.append
    no_pair = pairs is NO_PAIRS
    # Cross-hardware detection: when the two arms record different devices the
    # ratio below is a cross-platform number, not a same-board A/B, and the
    # header has to say so -- a raw-ms table cannot tell a hardware gap from a
    # version gap on its own. --compare-mode auto picks the wording from the
    # devices each arm recorded; impl/device force it. A same-device CI run stays
    # on the impl wording, byte for byte.
    dev_b = next((m.get("device") for m in mb
                  if not m.get("unreadable") and m.get("device")), None)
    dev_o = next((m.get("device") for m in mo
                  if not m.get("unreadable") and m.get("device")), None)
    cmp_mode = getattr(args, "compare_mode", "auto")
    operator = _last_usable(mo or mb).get("operator", "gdn").upper()
    if cmp_mode == "auto":
        cmp_mode = "device" if (dev_b and dev_o and dev_b != dev_o) else "impl"
    if cmp_mode == "device":
        w(f"# {operator} cross-hardware: {tag_opt} vs {tag_base} — aggregated tables")
        w("")
        w(f"ratio = median of the per-round paired ratios, base/opt = "
          f"{tag_base}_ms / {tag_opt}_ms (> 1 = the '{tag_opt}' arm is faster)"
          if not no_pair else
          "the arms answered no round in common: the ratio columns below are left "
          "blank rather than filled with a ratio of two independent medians")
        w("CROSS-HARDWARE: the two arms ran on different devices (see the device")
        w("line below), so every ratio here mixes a hardware gap with any")
        w("implementation/version gap and is NOT a controlled same-board A/B.")
        w("Read the absolute ms columns and the device/commit provenance before")
        w("labelling either arm 'faster'.")
    else:
        w(f"# {operator}: {tag_opt} vs {tag_base} — aggregated tables")
        w("")
        w("speedup = median of the per-sweep paired ratios, base/opt (> 1 = opt faster)"
          if not no_pair else
          "the arms never answered one round in common: no speedup below is a paired "
          "measurement, and the columns are left blank rather than filled with a "
          "ratio of two independent medians")
    w(f"grid: base_pts={len(gb)} opt_pts={len(go)}"
      + (f"  cp: base_pts={len(cb)} opt_pts={len(co)}" if args.include_cp else ""))
    for name, metas in (("base", mb), ("opt", mo)):
        line = _meta_line(name, metas)
        if line:
            w(line)
    w("")

    # ---------------- Table 1: E2E ----------------
    w("## T1. Module-level E2E (chunk_gated_delta_rule, non-CP) — speedup = base/opt")
    w("")
    if no_pair:
        w("> the arms answered no round in common: the latencies below are measured,")
        w("> the speedup columns are left blank instead of a ratio of two medians.")
    else:
        w("> latencies are per-arm medians; the speedup column is the median of the")
        w("> per-sweep paired ratios, the same number the gate judges.")
    w("")
    w("| H | T | base_fwd | base_bwd | base_total | opt_fwd | opt_bwd | opt_total | fwd x | bwd x | total x |")
    w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (H, HV) in shapes:
        for T in ts:
            rb, ro = gb.get((H, HV, T)), go.get((H, HV, T))
            if not rb or not ro:
                continue
            b, o = rb["e2e"], ro["e2e"]
            w(f"| {shape_label(H, HV)} | {T} | {fmt3(b['fwd'])} | {fmt3(b['bwd'])} | {fmt3(b['total'])} | "
              f"{fmt3(o['fwd'])} | {fmt3(o['bwd'])} | {fmt3(o['total'])} | "
              f"{fmt3(paired_spd(pairs, H, HV, T, 'e2e', 'fwd', b['fwd'], o['fwd']))} | "
              f"{fmt3(paired_spd(pairs, H, HV, T, 'e2e', 'bwd', b['bwd'], o['bwd']))} | "
              f"{fmt3(paired_spd(pairs, H, HV, T, 'e2e', 'total', b['total'], o['total']))} |")
    w("")

    # ---------------- CP pre-process units (part of the grid records) ----------------
    if any("cp" in r for r in list(gb.values()) + list(go.values())):
        w("## T4cp. CP pre-process (pre_process + merge, single card, gather stubbed) — speedup = base/opt")
        w("")
        w("| H | T | base_fwd | base_bwd | opt_fwd | opt_bwd | fwd x | bwd x | total x |")
        w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (H, HV) in shapes:
            for T in ts:
                rb, ro = gb.get((H, HV, T)), go.get((H, HV, T))
                if not rb or not ro or "cp" not in rb or "cp" not in ro:
                    continue
                b, o = rb["cp"], ro["cp"]
                w(f"| {shape_label(H, HV)} | {T} | {fmt3(b['fwd'])} | {fmt3(b['bwd'])} | "
                  f"{fmt3(o['fwd'])} | {fmt3(o['bwd'])} | "
                  f"{fmt3(paired_spd(pairs, H, HV, T, 'cp', 'fwd', b['fwd'], o['fwd']))} | "
                  f"{fmt3(paired_spd(pairs, H, HV, T, 'cp', 'bwd', b['bwd'], o['bwd']))} | "
                  f"{fmt3(paired_spd(pairs, H, HV, T, 'cp', 'total', b['total'], o['total']))} |")
        w("")

    # ---------------- Table 2/3: per-kernel at each T ----------------
    def kernel_table(label, phase, T):
        """One per-kernel table; the speedup is the paired median."""
        w(f"## {label}_{phase}_{T}. per-kernel {phase} @ T={T}, "
          "cell 'base -> opt (speedup)'")
        w("")
        w("| kernel | " + " | ".join(shape_col(H, HV) for H, HV in shapes) + " |")
        w("|" + "---|" * (len(shapes) + 1))
        union = kernel_union_rows(gb, go, phase, T, shapes)
        for k in union:
            cells = []
            for (H, HV) in shapes:
                b, o = kernel_cell(gb, go, H, HV, T, phase, k, "fla")
                if b is None and o is None:
                    cells.append("-")
                    continue
                s = paired_kernel_spd(pairs, H, HV, T, phase, (k,), b, o)
                bs = f"{b:.3f}" if b is not None else "n/a"
                os_ = f"{o:.3f}" if o is not None else "n/a"
                cells.append(f"{bs}->{os_} ({s:.2f}x)" if s else f"{bs}->{os_}")
            w("| " + short(k) + " | " + " | ".join(cells) + " |")
        # other bucket
        cells = []
        for (H, HV) in shapes:
            b, o = kernel_cell(gb, go, H, HV, T, phase, None, "other")
            if b is None and o is None:
                cells.append("-")
                continue
            s = paired_kernel_spd(pairs, H, HV, T, phase, None, b, o)
            bs = f"{b:.3f}" if b is not None else "-"
            os_ = f"{o:.3f}" if o is not None else "-"
            cells.append(f"{bs}->{os_} ({s:.2f}x)" if s else f"{bs}->{os_}")
        w("| other(torch-native) | " + " | ".join(cells) + " |")
        return union

    def has_cp(grid):
        """This arm profiled the pre-process wrappers, so a cp table is possible."""
        return any(profile_rows(r, "cp_fwd") or profile_rows(r, "cp_bwd")
                   for r in grid.values())

    for T in ts:
        for phase, label in (("fwd", "T2"), ("bwd", "T3")):
            union = kernel_table(label, phase, T)
            # aligned combined row: base computes dw inside dqkwg; opt splits it out
            if phase == "bwd":
                dwk = [k for k in union if k == "chunk_bwd_kernel_dw"]
                qwk = [k for k in union if k == "chunk_bwd_kernel_dqkwg"]
                if dwk and qwk:
                    cells = []
                    for (H, HV) in shapes:
                        b1, o1 = kernel_cell(gb, go, H, HV, T, phase, qwk[0], "fla")
                        b2, o2 = kernel_cell(gb, go, H, HV, T, phase, dwk[0], "fla")
                        bb = None if (b1 is None and b2 is None) else (b1 or 0.0) + (b2 or 0.0)
                        oo = None if (o1 is None and o2 is None) else (o1 or 0.0) + (o2 or 0.0)
                        if bb is None and oo is None:
                            cells.append("-")
                            continue
                        s = paired_kernel_spd(
                            pairs, H, HV, T, phase, (qwk[0], dwk[0]), bb, oo)
                        bs = f"{bb:.3f}" if bb is not None else "n/a"
                        os_ = f"{oo:.3f}" if oo is not None else "n/a"
                        cells.append(f"{bs}->{os_} ({s:.2f}x)" if s else f"{bs}->{os_}")
                    w("| **bwd_dqkwg+bwd_dw (aligned)** | " + " | ".join(cells) + " |")
                    w("")
                    w("> note: base@0.5.2 computes the dw gradient fused inside `chunk_bwd_kernel_dqkwg`;")
                    w("> opt splits it into `chunk_bwd_kernel_dqkwg` + `chunk_bwd_kernel_dw`.")
                    w("> The aligned row sums both kernels for a like-for-like comparison.")
            w("")
        # The CP pre-process kernels are judged on their own time as well, and
        # they never show up in the e2e grid: this is the only table where their
        # speedup is visible.
        if has_cp(gb) and has_cp(go):
            for phase, label in (("cp_fwd", "T5cp"), ("cp_bwd", "T6cp")):
                kernel_table(label, phase, T)

    # ---------------- Table 4: CP kernels (optional input) ----------------
    if args.include_cp and (cb or co):
        cp_shapes = sorted({(H, HV) for H, HV, _ in list(cb) + list(co)})
        cp_ts = sorted({T for _, _, T in list(cb) + list(co)})
        for T in cp_ts:
            w(f"## T4_cp_{T}. CP pre-process kernels @ T={T} — cell 'base -> opt (speedup) [path]'")
            w("")
            for phase in ("fwd", "bwd", "bwd_merged"):
                w(f"### phase={phase}")
                w("")
                w("| H | base(ms) | opt(ms) | speedup | path base->opt |")
                w("|---:|---:|---:|---:|---|")
                for (H, HV) in cp_shapes:
                    rb, ro = cb.get((H, HV, T)), co.get((H, HV, T))
                    if not rb or not ro:
                        continue
                    pb = rb.get(phase)
                    po = ro.get(phase)
                    if not pb or not po:
                        continue
                    s = spd(pb["median"], po["median"])
                    w(f"| {shape_label(H, HV)} | {pb['median']:.4f} | {po['median']:.4f} | {s:.2f}x | "
                      f"{pb['path']}->{po['path']} |")
                w("")

    txt = "\n".join(lines)
    out_fp = os.path.join(args.out_dir, "tables.md")
    _write_text(out_fp, txt + "\n")
    print(txt)
    print(f"[done] wrote {out_fp}", flush=True)
    if args.gate:
        return run_gate(args)
    return 0


# ---------------------------------------------------------------------------
# CI gate: median-of-N paired sweeps + regression verdict
# ---------------------------------------------------------------------------
def load_sweeps(out_dir, prefix):
    """All grid JSONs of one arm, ordered by the round each was measured in.

    Records are kept even when the measurement failed: a point that never
    produced timings has to surface as an infrastructure problem, not vanish.
    The same holds for a file that cannot be parsed at all -- it stays in the
    list as a sweep with no points, so the count the gate reports is the count
    of sweeps that were attempted.
    """
    files = sorted(glob.glob(os.path.join(out_dir, f"{prefix}_*.json")),
                   key=_sweep_key)
    sweeps, metas = [], []
    for fp in files:
        meta, results = _grid_of(fp)
        metas.append(meta)
        sweeps.append({pt_key(r): r for r in results})
    return sweeps, metas, [_round_of(fp) for fp in files]


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _meta_ident(m):
    return (f"{m.get('tag', '?')} @ {m.get('commit', '?')} "
            f"({m.get('fla_file', '?')})")


# A pod that overruns its budget publishes nothing, which is worse than an
# honest red, so a re-measure leaves this much of the budget for the report.
PUBLISH_MARGIN_S = 600

# What one confirm worker pays before its first kernel: interpreter, CUDA
# context, the fla import and its own Triton cache.
CONFIRM_WORKER_STARTUP_S = 120


def pod_budget_left(pod_timeout_min, pod_start, t_process, now):
    """Seconds of pod budget left, or None when the campaign does not know it.

    Two hosts' clocks are involved: the stamp comes from the runner that
    submitted the job, the reading from the pod that runs it. Only one of the
    two mistakes is affordable -- a stamp that is in the future here would hand
    a re-measure a budget the campaign has already eaten, and a pod killed at
    its timeout publishes nothing -- so an impossible stamp is ignored and the
    time counted from this process' own start instead. A stamp that is merely
    older than the truth makes the guard refuse a round, which costs a look and
    not the report.
    """
    if pod_timeout_min <= 0:
        return None
    t_stamp = pod_start if 0 < pod_start <= now else t_process
    return pod_timeout_min * 60 - max(0.0, now - t_stamp)


def needs_remeasure(out_dir, round_s, budget_s=None):
    """(yes, why) for measuring one more sweep after an INFRA verdict.

    Only an unstable point is worth another sweep: a regression already is a
    measurement, and a dead pod or a dirty tree is not fixed by more of them.
    ``budget_s`` is the time the campaign still owns, or None when unknown.
    """
    try:
        d = _read_json(os.path.join(out_dir, "gate.json"))
    except (OSError, ValueError):
        return False, "no gate.json to read"
    pts = ((d.get("kernel_gain") or {}).get("unstable") or [])
    cells = [c for c in d.get("cells") or [] if c.get("reason") == "unstable"]
    if (d.get("verdict") or "") != "infra" or not (pts or cells):
        return False, f"verdict={d.get('verdict')} with no unstable point"
    if budget_s is not None and budget_s < round_s + PUBLISH_MARGIN_S:
        return False, (f"{len(pts) + len(cells)} unstable point(s) but only "
                       f"{budget_s / 60:.0f} min of budget left, a sweep needs "
                       f"{round_s / 60:.0f} min")
    return True, f"{len(pts) + len(cells)} unstable point(s) unreadable on this board"


def _cold_sweep(sweeps, metas, rounds):
    for grid, meta, rid in zip(sweeps, metas, rounds):
        if rid == (0, 0):
            return meta.get("cold"), grid
    return None, {}


def _cold_comparison(base, opt, base_grid, opt_grid):
    """Compare only complete s0 grids measured with the same instrumentation."""
    result = dict(base=base, opt=opt)
    # the first shape to use a shared binary pays for compiling it
    if list(base_grid) != list(opt_grid) or not all(arm and arm.get("complete") for arm in (base, opt)):
        return result
    for key in ("grid_s", "compile_s"):
        if key == "compile_s" and base.get("source") != opt.get("source"):
            continue
        b, o = base.get(key), opt.get(key)
        if b and o is not None:
            result[key] = dict(delta_s=o - b, delta_pct=100 * (o / b - 1))
    if "compile_s" in result:
        result["points"] = []
        for (h, hv, t), row in base_grid.items():
            b = row.get("compile_s")
            o = opt_grid[h, hv, t].get("compile_s")
            if b is not None and o is not None:
                result["points"].append(dict(H=h, HV=hv, T=t, base_s=b, opt_s=o, delta_s=o - b,
                                             delta_pct=100 * (o / b - 1) if b else None))
    return result


def _cold_lines(cold):
    if not (cold["base"] or cold["opt"]):
        return []
    lines = ["", "## Compilation time · cold sweep", "",
             "One sample per arm. These costs are informational. Lower is better.", "",
             "| Metric | Base | PR | PR − base | Change |", "|---|---:|---:|---:|---:|"]
    for key, title in (("compile_s", "Triton compile"), ("grid_s", "Grid incl. autotuning and profiling")):
        if key not in cold:
            lines.append(f"| {title} | — | — | — | unavailable |")
            continue
        delta = cold[key]
        lines.append(f"| {title} | {cold['base'][key]:.2f} s | {cold['opt'][key]:.2f} s | "
                     f"{delta['delta_s']:+.2f} s | {delta['delta_pct']:+.1f}% |")
    if "compile_s" in cold:
        b, o = cold["base"], cold["opt"]
        lines += ["", f"Summed {b['source']} · {b['compile_count']} base / {o['compile_count']} PR. "
                  "Each arm starts with its own empty cache."]
    if cold.get("points"):
        lines += ["", "Shared kernels count toward the first shape that compiles them.", "",
                  "| Hg × HV | T | Base compile | PR compile | PR − base | Change |",
                  "|---|---:|---:|---:|---:|---:|"]
        for p in cold["points"]:
            change = "—" if p["delta_pct"] is None else f"{p['delta_pct']:+.1f}%"
            lines.append(f"| {p['H']}x{p['HV']} | {p['T']} | {p['base_s']:.2f} s | {p['opt_s']:.2f} s | "
                         f"{p['delta_s']:+.2f} s | {change} |")
    return lines


def _speedup_lines(cells, operator="GDN"):
    """Render the same paired total speedups the gate judges, grouped by sequence length."""
    totals = [c for c in cells if c["phase"] == "total"]
    if not totals:
        return []
    lines = ["", "## Forward + backward speedup", "",
             "Median paired base / PR. Values above 1× are faster. Shapes use key × value heads (Hg × HV)."]
    for length in sorted({c["T"] for c in totals}):
        rows = [c for c in totals if c["T"] == length]
        labels = [f"{c['H']}x{c.get('HV', c['H'])}" for c in rows]
        if len(rows) > 1:
            values = [c["speedup"] for c in rows]
            lo = max(0, min(1, *values) - 0.05)
            hi = max(1, *values) + 0.05
            lines += ["", "```mermaid", "---", "config:", "  themeVariables:", "    xyChart:",
                      '      plotColorPalette: "#198780, #E48B32"', "---", "xychart-beta",
                      f'    title "{operator} speedup at T = {length}"',
                      f"    x-axis {json.dumps(labels)}",
                      f'    y-axis "Speedup (x)" {lo:.2f} --> {hi:.2f}',
                      "    bar [" + ", ".join(f"{v:.4f}" for v in values) + "]",
                      "    line [" + ", ".join(["1"] * len(values)) + "]", "```"]
        else:
            lines += ["", f"T = {length}"]
        lines += ["", "| Hg × HV | Base ms | PR ms | Speedup | Gain |", "|---|---:|---:|---:|---:|"]
        for label, row in zip(labels, rows):
            lines.append(f"| {label} | {row['base_ms']:.3f} | {row['opt_ms']:.3f} | "
                         f"{row['speedup']:.3f}× | {row['speedup'] - 1:+.1%} |")
    return lines


# Fields only the cold sweep writes. The gate reads them before it drops the
# warm-up sweeps, so a re-measured record that never ran as a cold sweep is not
# missing evidence the verdict is built on.
COLD_ONLY_FIELDS = frozenset(("compile_s", "compile_count"))


def _positive_finite(v):
    """A number a verdict can be built on: finite, above zero, and not a flag."""
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and v > 0)


def _judged_values(rec):
    """Every number the verdict reads out of one point record, by the name it reads it under.

    A phase cell reads a field of its container and a kernel cell reads the rows
    canon_rows folds onto a label, so a replacement record has to answer for both.
    """
    out = {}
    for phase, (box, key) in PHASE_FIELDS.items():
        container = rec.get(box)
        if isinstance(container, dict) and key in container:
            out[phase] = container[key]
    for phase in CP_KERNEL_PHASES:
        for label, row in canon_rows(rec, phase).items():
            out[f"{phase}/{label}"] = row.get("ms")
    return out


def _launch_counts(rec):
    """Raw FLA symbols and calls per iteration, before folding stages into labels."""
    counts = {}
    for phase, symbol in _fla_symbols(rec):
        row = profile_rows(rec, phase)[symbol]
        count = row.get("count")
        if not _positive_finite(count) or not _positive_finite(row.get("ms")):
            return None
        counts[phase, symbol] = count
    return counts


def _apply_confirm(out_dir, sb, so):
    """Swap the config-matched re-measurement in for the points it covers.

    Returns (points used, notes, what the first verdict was blocked on). A point
    is only replaced when the re-measurement answers the same question: the same
    number of judged sweeps, records carrying at least the fields the sweeps they
    replace carried, records timing every kernel and phase those sweeps timed
    with a usable number, and matching launches in both arms across all sweeps.
    """
    path = os.path.join(out_dir, "confirm.json")
    if not os.path.exists(path):
        return [], [], None
    try:
        d = _read_json(path)
    except (OSError, ValueError):
        return [], ["confirm.json is not readable; the verdict stands as measured"], None
    used, notes = [], list(d.get("notes") or [])
    for e in d.get("points") or []:
        pt = (int(e["H"]), int(e.get("HV", e["H"])), int(e["T"]))
        b, o = e.get("base") or [], e.get("opt") or []
        tag = pt_str(*pt)
        if len(b) != len(sb) or len(o) != len(so):
            notes.append(f"{tag}: the re-measurement holds {len(b)}/{len(o)} sweep(s) "
                         f"against the {len(sb)}/{len(so)} judged here, so it is not used")
            continue
        if not all(pt in s for s in sb + so):
            notes.append(f"{tag}: not measured in every judged sweep, so the "
                         f"re-measurement is not used")
            continue
        need = set()
        for s in sb + so:
            need |= set(s[pt])
        need -= COLD_ONLY_FIELDS
        if any(not need <= set(r) for r in b + o):
            notes.append(f"{tag}: a re-measured record is missing a field the judged "
                         f"sweeps carry, so it is not used")
            continue
        # A record that carries the right fields can still have timed nothing: an
        # empty profile would drop the blocked kernel's row altogether, and a
        # phase or a row whose time is not a usable number would leave the verdict
        # judging a value the re-measurement never measured.
        judged = {}
        for s in sb + so:
            for name, v in _judged_values(s[pt]).items():
                judged[name] = judged.get(name, False) or _positive_finite(v)
        thin, unusable = set(), set()
        for r in b + o:
            have = _judged_values(r)
            thin |= set(judged) - set(have)
            unusable |= {n for n in set(judged) & set(have)
                         if judged[n] and not _positive_finite(have[n])}
        if thin:
            notes.append(f"{tag}: a re-measured record does not time every kernel and "
                         f"phase the judged sweeps timed, so it is not used")
            continue
        if unusable:
            notes.append(f"{tag}: a re-measured record carries no usable timing for "
                         f"{', '.join(sorted(unusable))}, so it is not used")
            continue
        # A merged kernel and its split stages share a label. The replacement
        # covers the whole point, so every phase must keep the original route.
        records = [s[pt] for s in sb + so] + b + o
        launches = _launch_counts(records[0])
        if not launches or any(_launch_counts(r) != launches for r in records[1:]):
            notes.append(f"{tag}: incomplete or inconsistent kernel launch profiles "
                         "across arms or sweeps, so the re-measurement is not used")
            continue
        for i in range(len(sb)):
            sb[i][pt] = b[i]
            so[i][pt] = o[i]
        used.append(dict(H=pt[0], HV=pt[1], T=pt[2], pinned=e.get("pinned") or []))
    return used, notes, d.get("before")


def run_gate(args):
    """Judge PR regressions. 0 = pass, 2 = regression, 3 = infra/config."""
    sb, mb, rid_b = load_sweeps(args.out_dir, "grid_base")
    so, mo, rid_o = load_sweeps(args.out_dir, "grid_opt")
    if not sb or not so:
        print(f"[gate] no grid_base/grid_opt JSON in {args.out_dir}", flush=True)
        return 3
    if any(m.get("mode") == "kernel" for m in mb + mo):
        print("[gate] --gate expects module mode; drop --kernels", flush=True)
        return 3

    cold_base, cold_base_grid = _cold_sweep(sb, mb, rid_b)
    cold_opt, cold_opt_grid = _cold_sweep(so, mo, rid_o)
    cold = _cold_comparison(cold_base, cold_opt, cold_base_grid, cold_opt_grid)
    problems = []
    n_total = min(len(sb), len(so))
    drop = min(max(args.drop_sweeps, 0), max(0, n_total - 2))
    sb, so = sb[drop:], so[drop:]
    rid_b, rid_o = rid_b[drop:], rid_o[drop:]
    n = min(len(sb), len(so))
    if getattr(args, "gate_confirm", True):
        confirm_used, confirm_notes, confirm_before = _apply_confirm(args.out_dir, sb, so)
    else:
        # --no-gate-confirm has to mean the measured verdict, including when an
        # earlier run left a re-measurement behind in this directory.
        confirm_used, confirm_notes, confirm_before = [], [], None
    # Sweeps beyond what was asked for mean a re-measure round ran. The reader
    # has to see that: "used=4" of a 3-sweep plan is not the same campaign that
    # started, and an unstable point named after a re-measure is far worse news
    # than one that was only ever read once. Count the rounds, not the files: a
    # re-measure whose worker died leaves one arm the extra round alone.
    if any(r is not None for r in rid_b + rid_o):
        again = len({r for r in rid_b + rid_o if r is not None and r[0] == 1})
    else:
        # A legacy run (one worker per H) names no round at all, and never says
        # how many sweeps it wanted, so it cannot claim a re-measure either.
        again = n_total - args.sweeps if args.sweeps > 0 else 0
    remedy = (f"re-measured {again} round(s) and still unreadable" if again
              else "re-run to measure again")
    mb0, mo0 = _last_usable(mb), _last_usable(mo)
    operator = (mo0 or mb0).get("operator", "gdn")
    if any(m.get("operator", "gdn") != operator for m in mb + mo if not m.get("unreadable")):
        problems.append("cannot compare sweeps from different operators")
    if args.operator == "kda" and operator != "kda":
        problems.append("the requested KDA campaign did not produce KDA timings")
    if operator == "kda" and len({m.get("kda_in_kernel_qk_beta", False) for m in mb + mo if not m.get("unreadable")}) > 1:
        problems.append("cannot compare KDA sweeps with different Q/K normalization and beta activation settings")
    if n < 2:
        problems.append(f"only {n} usable sweep(s); need >=2 for a stable median")
    fb, fo = mb0.get("fla_file"), mo0.get("fla_file")
    if fb and fo and os.path.realpath(fb) == os.path.realpath(fo):
        problems.append(f"both arms resolved to the same fla tree: {fb}")
    for name, m in (("base", mb0), ("opt", mo0)):
        if m.get("dirty") and not args.allow_dirty:
            problems.append(f"{name} tree has tracked changes: {m['dirty']}")
    if mb0.get("torch") and mo0.get("torch") and mb0["torch"] != mo0["torch"]:
        problems.append(f"torch differs: base={mb0['torch']} opt={mo0['torch']}")

    phases = [p.strip() for p in args.gate_phase.split(",") if p.strip()]
    if "all" in phases:
        phases = ["total", "cp_fwd", "cp_bwd"]
    bad = [p for p in phases if p not in PHASE_FIELDS]
    if bad:
        print(f"[gate] unknown phase(s) {bad}; known: {sorted(PHASE_FIELDS)}", flush=True)
        return 3
    # The cp units are a different wrapper with its own autotune. An arm that
    # predates fla/ops/cp cannot produce them (meta.cp_api is the capability,
    # meta.cp is only the request), and reporting an unmeasured phase as if it
    # passed would be worse than saying it was skipped.
    skipped = []
    cp_ok = [bool(m.get("cp")) and bool(m.get("cp_api", True)) for m in (mb0, mo0)]
    if any(PHASE_FIELDS[p][0] == "cp" for p in phases) and not all(cp_ok):
        skipped = [p for p in phases if PHASE_FIELDS[p][0] == "cp"]
        phases = [p for p in phases if PHASE_FIELDS[p][0] != "cp"]
        why = [f"{name}=({m.get('cp_api_reason') or 'not requested'})"
               for name, m, can in (("base", mb0, cp_ok[0]), ("opt", mo0, cp_ok[1]))
               if not can]
        print(f"[gate] cp phases skipped: an arm cannot time them ({'; '.join(why)})",
              flush=True)
        if not phases:
            print("[gate] nothing left to judge after skipping the cp phases", flush=True)
            return 3

    # The gain bar covers the e2e phases only. A performance PR is not asked to
    # speed up the CP pre-process path as well, and its own tolerances already
    # guard against a regression there; applying --min-speedup to every phase
    # would fail an unchanged cp_fwd even when the main path clears the bar.
    # A CP-only change flips that around (--gate-gain-phase): its kernels run
    # behind cp_context and never move the e2e total, so it is judged on the cp
    # side instead. A requested phase joins the judged set, so gate.json carries
    # the pooled number the claim is made against; one that an arm did not
    # measure is a config problem rather than a bar dropped without a word.
    gain_request = [p.strip() for p in (args.gate_gain_phase or "").split(",") if p.strip()]
    unknown = [p for p in gain_request if p not in PHASE_FIELDS]
    if unknown:
        print(f"[gate] unknown gain phase(s) {unknown}; known: {sorted(PHASE_FIELDS)}",
              flush=True)
        return 3
    unmeasured = [p for p in gain_request if p not in phases and p in skipped]
    if unmeasured:
        print(f"[gate] gain phase(s) {unmeasured} were skipped (an arm did not measure "
              f"them); nothing to back the claim with", flush=True)
        return 3
    phases += [p for p in gain_request if p not in phases]
    fields = sorted({PHASE_FIELDS[p][0] for p in phases})

    # A point that errored (OOM, crash) or produced no e2e timings is a missing
    # measurement. Judging only the surviving points would let a run pass with
    # part of the grid silently unmeasured, so every gap becomes an infra
    # problem and the run is reported as such.
    ok = [{k for k, r in s.items() if "error" not in r and all(f in r for f in fields)}
          for s in sb + so]
    nb = len(sb)
    # A sweep whose JSON cannot be read at all (a pod killed mid-write leaves a
    # truncated file now and then) is a gap in the evidence rather than a
    # contradiction. It is named as a problem so the run stays infra, but it is
    # not required to hold every point: judging on the sweeps that did answer
    # keeps a report and a verdict where the alternative was silence.
    mbk, mok = mb[drop:], mo[drop:]
    hb = [bool(m.get("unreadable")) for m in mbk]
    ho = [bool(m.get("unreadable")) for m in mok]
    grid = set()
    for m in (mb0, mo0):
        if m.get("shapes") and m.get("seqlens"):
            grid |= {(int(s[0]), int(s[1]), int(t))
                     for s in m["shapes"] for t in m["seqlens"]}
        elif m.get("heads") and m.get("seqlens"):
            grid |= {(int(h), int(h), int(t)) for h in m["heads"] for t in m["seqlens"]}
    for arm, sw, sets, holes, rids in (("base", sb, ok[:nb], hb, rid_b),
                                       ("opt", so, ok[nb:], ho, rid_o)):
        profiles = {}
        for i, (s, ks) in enumerate(zip(sw, sets)):
            # Name the round, not the list position: a re-measure can leave one arm
            # a round the other does not have, and then the position says nothing
            # about when the sweep was actually taken.
            label = (f"{arm} round {_round_name(rids[i])}" if rids[i] is not None
                     else f"{arm} sweep {i + drop}")
            if holes[i]:
                meta = (mbk if arm == "base" else mok)[i]
                problems.append(f"{label}: {meta['unreadable']} is not readable "
                                f"({meta['error']})")
                continue
            if operator == "kda" and args.gate_gain_level == "kernel":
                for pt in sorted(ks):
                    for phase in ("fwd", "bwd"):
                        rows = canon_rows(s[pt], phase)
                        if not rows or not all(_positive_finite(row["ms"]) for row in rows.values()):
                            problems.append(f"{label}: {pt_str(*pt)} missing KDA {phase} kernel profile")
                        # Each revision may launch different kernels, but its own sweeps must agree.
                        changed = profiles.setdefault((pt, phase), set(rows)) ^ rows.keys()
                        if changed:
                            problems.append(f"{label}: {pt_str(*pt)} inconsistent KDA {phase} kernel "
                                            f"profile: {sorted(changed)}")
            failed = []
            for (H, HV, T) in sorted(set(s) - ks):
                miss = [f for f in fields if f not in s[(H, HV, T)]]
                failed.append((H, HV, T,
                               s[(H, HV, T)].get("error") or "missing " + "/".join(miss)))
            for H, HV, T, err in failed[:6]:
                problems.append(f"{label}: {pt_str(H, HV, T)} measurement failed ({err})")
            if len(failed) > 6:
                problems.append(f"{label}: ... and {len(failed) - 6} more failed point(s)")
            absent = sorted(grid - set(s)) if grid else []
            for H, HV, T in absent[:6]:
                problems.append(f"{label}: {pt_str(H, HV, T)} not measured")
            if len(absent) > 6:
                problems.append(f"{label}: ... and {len(absent) - 6} more unmeasured point(s)")

    # a point that failed in one arm only would silently drop out of the gate
    goodb = [ks for ks, bad in zip(ok[:nb], hb) if not bad]
    goodo = [ks for ks, bad in zip(ok[nb:], ho) if not bad]
    pb = set.intersection(*goodb) if goodb else set()
    po = set.intersection(*goodo) if goodo else set()
    if pb != po:
        problems.append(f"point sets differ: only-base={sorted(pb - po)[:6]}, "
                        f"only-opt={sorted(po - pb)[:6]}")
    if len(problems) > 12:
        problems = problems[:12] + [f"... {len(problems) - 12} more sweep problem(s)"]
    pts = sorted(pb & po)
    if not pts:
        # No judged point left. The old code returned here, which left the PR with
        # no gate.json and no answer -- and the sweep holes named above are the
        # only real finding the run has. Keep going so the report publishes them.
        print("[gate] no common (H,T) points between arms", flush=True)
        problems.append("no (H,T) point was measured successfully in both arms, so "
                        "nothing below is a judgement on the code")

    # Pair the rounds both arms answered in full; `used` then says how many
    # ratios the medians come from, not how many files were attempted. Pairing by
    # position instead would assume the arms hold the same rounds, and a re-measure
    # whose worker died breaks that: base answers r1 while opt still answers r0
    # too, and the two sweeps get divided against each other.
    idx = [(i, j) for i, j in pair_rounds(rid_b, rid_o) if not (hb[i] or ho[j])]
    for arm, rid in unpaired_rounds(rid_b, rid_o):
        problems.append(
            f"{arm} round {_round_name(rid)} has no "
            f"{('opt' if arm == 'base' else 'base')} sweep of that round to pair "
            f"with, so it is left out of every median")
    if len(idx) < 2:
        problems.append(f"only {len(idx)} readable sweep pair(s) left; need >=2 for a "
                        f"stable median")
    n = len(idx)
    # The kernel profiles are paired the same way as the numbers above.
    pb_sw, po_sw = [sb[i] for i, _ in idx], [so[j] for _, j in idx]
    cells = []
    # Two arms can share every point and still have no round in common: base
    # losing its first file to a killed pod, opt losing its second, leaves nothing
    # to pair. Computing a median of that would raise and cost the whole
    # campaign its report, so the empty case is skipped and the holes named above
    # carry the run out as infra.
    if idx:
        for H, HV, T in pts:
            for ph in phases:
                field, key = PHASE_FIELDS[ph]
                sp = [sb[i][(H, HV, T)][field][key] / so[j][(H, HV, T)][field][key]
                      for i, j in idx]
                cells.append(_with_hv(dict(
                    H=H, T=T, phase=ph, speedup=median(sp), min=min(sp), max=max(sp),
                    base_ms=median([sb[i][(H, HV, T)][field][key] for i, _ in idx]),
                    opt_ms=median([so[j][(H, HV, T)][field][key] for _, j in idx]),
                    reason=None), H, HV))

    def cell_tol(phase):
        return args.gate_tol_cp if PHASE_FIELDS[phase][0] == "cp" else args.gate_tol

    gain_phases = gain_request or [p for p in phases if PHASE_FIELDS[p][0] == "e2e"]

    # A gain claim is proved on one kernel, not on the sum of everything: the
    # best kernel has to clear the bar while the others hold their speed. The
    # e2e total stays a regression-only check, so a win in one kernel can no
    # longer be diluted out of existence. A run without profiling keeps the
    # phase-level bar; a gain requested on a cp phase is backed by the pooled
    # cp number instead.
    kernel_units, kernel_unpaired, kernel_mode = [], [], False
    # The gate phases name containers (e2e/cp); the profiles name launch
    # phases. Map one to the other so a judging phase selects the kernels that
    # belong to it: a cp-only run judges the pre-process kernels, not nothing.
    kernel_phases = []
    if any(PHASE_FIELDS[p][0] == "e2e" for p in phases):
        kernel_phases += ["fwd", "bwd"]
    if any(PHASE_FIELDS[p][0] == "cp" for p in phases):
        kernel_phases += ["cp_fwd", "cp_bwd"]
    gain_on_kernel = all(PHASE_FIELDS[p][0] == "e2e" for p in gain_phases)
    iters = [m.get("profile_iters") for m in (mb0, mo0)]
    has_prof = all(isinstance(i, int) and i > 0 for i in iters)
    if args.gate_gain_level == "kernel":
        if not has_prof:
            print("[gate] a kernel-level verdict needs per-kernel timings, but "
                  f"the arms ran with profile_iters={iters}; re-run the workers with "
                  f"--profile-iters > 0 or pass --gate-gain-level phase", flush=True)
            return 3
        kernel_units, kernel_unpaired = kernel_gain_rows(
            pb_sw, po_sw, pts, args.gate_kernel_tol, args.gate_kernel_tol_abs,
            kernel_phases)
        if not kernel_units:
            # Nothing to judge on, but that is a gap in the evidence rather than a
            # verdict on the code, and a run that publishes nothing is worse than an
            # honest red: say so, stay infra, and still write the report.
            print("[gate] no kernel has a timing from a round both arms answered, so "
                  f"no kernel gain can be judged ({len(kernel_unpaired)} unmatched "
                  f"kernel row(s), {sum(1 for x in hb + ho if x)} unreadable file(s))",
                  flush=True)
            problems.append(
                f"no kernel has a timing from a round both arms answered: "
                f"{len(kernel_unpaired)} unmatched kernel row(s) and "
                f"{sum(1 for x in hb + ho if x)} unreadable file(s) leave no kernel "
                f"gain to judge; {remedy}")
        else:
            kernel_mode = True
    elif has_prof:
        # A phase-level run draws the same kernel table: whoever reads a phase
        # verdict still wants to know which kernel moved. The rows describe and
        # do not judge -- every decision that could consume them below is guarded
        # on kernel_mode, so this cannot turn a passing run into a failing one.
        kernel_units, kernel_unpaired = kernel_gain_rows(
            pb_sw, po_sw, pts, args.gate_kernel_tol, args.gate_kernel_tol_abs,
            kernel_phases)

    # Two distinct failure modes: slower than base (a real regression) and
    # faster than base but below the requested bar (a shortfall).  Keeping them
    # apart stops the log from calling a 1.08x point a "regression". A kernel
    # gain is not a phase bar, so a phase-level run is the only one that
    # collects phase shortfalls.
    # A third kind sits between them: a breach the point's own sweeps do not
    # agree on, which says the window was disturbed rather than the code, and
    # is reported as non-blocking noise.
    regressions = []
    unstable_points = []
    for c in cells:
        c["tol"] = cell_tol(c["phase"])
        # How far below the bar the median reads, in the same ratio units as the
        # sweep range: the breach the point is blamed for.
        c["margin"] = 1.0 - c["tol"] - c["speedup"]
        if c["margin"] > 0:
            lo = 1.0 - c["tol"] - c["max"]
            if point_is_unstable(c["margin"], c["max"] - c["min"], lo):
                c["reason"] = "unstable"
                unstable_points.append(c)
            else:
                c["reason"] = "regression"
                regressions.append(c)

    kernel_best = kernel_units[0] if kernel_mode else None
    # Only a kernel-level verdict feeds kernel rows into the decision; a
    # phase-level run reports them and keeps the verdict on the phase numbers.
    kernel_regressions = ([u for u in kernel_units if u["regressed"]]
                          if kernel_mode else [])
    kernel_unstable = ([(u, p) for u in kernel_units for p in u["unstable"]]
                       if kernel_mode else [])
    # A breach the point's own paired sweeps scatter wider than is board noise,
    # not evidence of a regression. The margin pairs opt against base within each
    # sweep, so common jitter cancels and a real slowdown reads consistently across
    # sweeps (small scatter) and is named a regression above. A breach the scatter
    # swallows cannot be resolved by re-running -- the margin is inside the board's
    # own wobble -- so it is reported as noise and does not block the verdict.
    noise = []
    for u, p in kernel_unstable:
        noise.append(
            f"{u['short']} {p['phase']} {pt_str(p['H'], p.get('HV', p['H']), p['T'])} "
            f"is over its "
            f"{p['tol_ms']:.3f} ms bound by {p['margin_ms']:.3f} ms, but its "
            f"sweeps scatter {p['spread_ms']:.3f} ms, twice the breach or "
            f"wider: the point cannot resolve the bar it is held to, so it is noise")
    for c in unstable_points:
        noise.append(
            f"{pt_str(c['H'], c.get('HV', c['H']), c['T'])} {c['phase']} reads "
            f"{c['speedup']:.3f}x, "
            f"{c['margin'] * 100:.2f}% below its {c['tol']:.3f} bar, while its "
            f"own sweeps span {c['min']:.3f}..{c['max']:.3f}x: that scatter is "
            f"twice the breach or wider, so it is noise")
    kernel_shortfall = None
    # The best-kernel bar is an e2e claim: a cp-only gain is a different request
    # and keeps its phase-level number.
    gain_by_kernel = kernel_mode and gain_on_kernel
    if (gain_by_kernel and args.min_speedup > 0 and kernel_best
            and kernel_best["speedup"] < args.min_speedup):
        kernel_shortfall = kernel_best

    # A phase with no cell has no number to pool. Dropping the key is the honest
    # shape: every reader of gate.json formats what is left as a ratio, and a
    # null would only reach a format string.
    pooled = {}
    for ph in phases:
        vals = [c["speedup"] for c in cells if c["phase"] == ph]
        if vals:
            pooled[ph] = median(vals)
    # The bar applies to the pooled phase speedup, the same number the verdict
    # reports and the workflow re-checks: a per-point bar failed a real win at
    # 0.998x on a single (H,T) wobble the pooling is there to absorb.
    shortfalls = []
    if not gain_by_kernel and args.min_speedup > 0:
        for ph, v in pooled.items():
            if ph not in gain_phases or v >= args.min_speedup:
                continue
            pts_ph = [c for c in cells if c["phase"] == ph]
            shortfalls.append(dict(
                phase=ph, speedup=v, reason="shortfall",
                base_ms=median([c["base_ms"] for c in pts_ph]),
                opt_ms=median([c["opt_ms"] for c in pts_ph]),
                min=min(c["min"] for c in pts_ph),
                max=max(c["max"] for c in pts_ph), points=len(pts_ph)))
    failing = regressions
    blocked = bool(failing or kernel_regressions or kernel_shortfall or shortfalls)
    verdict = "infra" if problems else ("fail" if blocked else "pass")
    payload = dict(verdict=verdict, cold=cold, operator=operator,
                   thresholds=dict(gate_tol=args.gate_tol, gate_tol_cp=args.gate_tol_cp,
                                   min_speedup=args.min_speedup,
                                   gain_phases=gain_phases,
                                   gain_level="kernel" if kernel_mode else "phase",
                                   kernel_tol=args.gate_kernel_tol,
                                   kernel_tol_abs=args.gate_kernel_tol_abs,
                                   noise_factor=NOISE_FACTOR),
                   skipped_phases=skipped,
                   sweeps=dict(files_base=len(mb), files_opt=len(mo), used=n,
                               dropped=drop, remeasured=again),
                   pooled=pooled, problems=problems, noise=noise, cells=cells,
                   kernel_gain=dict(
                       level="kernel" if kernel_mode else "phase",
                       tol=dict(rel=args.gate_kernel_tol,
                                abs_ms=args.gate_kernel_tol_abs,
                                knee_ms=kernel_knee(args.gate_kernel_tol,
                                                    args.gate_kernel_tol_abs)),
                       best=_kernel_brief(kernel_best),
                       units=[_kernel_brief(u) for u in kernel_units],
                       # Judged rows only, so a phase-level run cannot ask for a
                       # re-measure round over kernels it does not gate on.
                       regressions=[dict(kernel=u["short"], **p)
                                    for u in kernel_regressions for p in u["regressed"]],
                       unstable=[dict(kernel=u["short"], **p)
                                 for u, p in kernel_unstable],
                       not_comparable=kernel_unpaired),
                   failing=[dict(H=c["H"], T=c["T"], phase=c["phase"],
                                 reason=c["reason"], speedup=c["speedup"],
                                 base_ms=c["base_ms"], opt_ms=c["opt_ms"],
                                 sweep_min=c["min"], sweep_max=c["max"],
                                 **({"HV": c["HV"]} if "HV" in c else {}))
                            for c in sorted(failing, key=lambda c: c["speedup"])],
                   base=dict(tag=mb0.get("tag"), commit=mb0.get("commit"),
                             fla_file=mb0.get("fla_file"), dirty=mb0.get("dirty"),
                             torch=mb0.get("torch"), device=mb0.get("device")),
                   opt=dict(tag=mo0.get("tag"), commit=mo0.get("commit"),
                            fla_file=mo0.get("fla_file"), dirty=mo0.get("dirty"),
                            torch=mo0.get("torch"), device=mo0.get("device")))
    if confirm_used or confirm_notes or confirm_before:
        payload["confirm"] = dict(points=confirm_used, notes=confirm_notes,
                                  before=confirm_before)
    _dump_json(os.path.join(args.out_dir, "gate.json"), payload)

    # Name the board in the headline: a PR carries one comment per board and the
    # two do not always agree, so an unlabelled FAIL has no answer to "which
    # machine?". The CI label is what the reader clicked; the device string is
    # what the pod actually held, so a mismatch between them shows up in the
    # title instead of being silently renamed away.
    label = os.environ.get("PERF_BOARD") or ""
    seen = "/".join(sorted({m.get("device") for m in (mo0, mb0) if m.get("device")}))
    board = label or seen
    if label and seen and label != seen:
        board = f"{label} (device {seen})"
    lines = [f"# {operator.upper()} performance gate{' on ' + board if board else ''}: "
             f"{verdict.upper()}", ""]
    lines.append(f"- opt: {_meta_ident(mo0)}")
    lines.append(f"- base: {_meta_ident(mb0)}")
    if operator == "kda":
        activation = ("raw BF16 beta logits, in-kernel Q/K normalization and beta sigmoid"
                      if mo0.get("kda_in_kernel_qk_beta") else "pre-activated FP32 beta, no in-kernel Q/K normalization")
        lines.append(f"- dense BF16 chunk_kda training, B={B}, D={HEAD_DIM}, raw gates, safe gate bound -5, "
                     f"{activation}, recompute enabled, CP off")
    # Say out loud when the paired count is smaller than the files on disk, so
    # "used=3 (dropped 0 of 4 pairs)" is not read as an arithmetic mistake.
    unread = sum(1 for x in hb + ho if x)
    note = f"- sweeps: used={n} (dropped {drop} of {n_total} pairs"
    note += f", {unread} file(s) unreadable" if unread else ""
    note += (") for paired device timings" if n else
             "); the arms never answered a round in common, so nothing below is a "
             "measurement")
    lines.append(note)
    lines.append("- noise rule: a breach counts as evidence only while the point's "
                 f"own sweeps agree within {NOISE_FACTOR:.0f}x it; scatter twice the "
                 "breach or wider makes the point noise -- reported below but not "
                 "blocking, since the paired margin cancels common jitter and a real "
                 "slowdown reads consistently across sweeps")
    if again:
        # Say so in the report: the extra sweeps are in every number below, and a
        # point that still scatters after a second look is different news from
        # one that was only ever read once.
        lines.append(f"- re-measure: {again} extra sweep round(s) ran after an unstable "
                     f"point; they are paired into the medians below")
    lines.append(f"- thresholds: speedup >= {1.0 - args.gate_tol:.3f} (e2e)"
                 + (f", >= {1.0 - args.gate_tol_cp:.3f} (cp)" if "cp" in fields else "")
                 + (f", >= {args.min_speedup:.3f} (min-speedup on the best kernel)"
                    if args.min_speedup > 0 and gain_by_kernel else "")
                 + (f", >= {args.min_speedup:.3f} (min-speedup on "
                    f"{', '.join(gain_phases)})"
                    if args.min_speedup > 0 and not gain_by_kernel else ""))
    if kernel_mode:
        knee = kernel_knee(args.gate_kernel_tol, args.gate_kernel_tol_abs)
        if knee is None:
            lines.append(f"- kernel tolerance: a kernel regresses once it is slower "
                         f"by more than {args.gate_kernel_tol_abs:.3f} ms")
        else:
            lines.append(f"- kernel tolerance: a kernel regresses once it is slower "
                         f"by more than {args.gate_kernel_tol * 100:.0f}% of its own "
                         f"time above {knee:.3f} ms, or "
                         f"{args.gate_kernel_tol_abs:.3f} ms below it (the bounds "
                         f"meet at {knee:.3f} ms)")
    if skipped:
        lines.append(f"- skipped phases: {', '.join(skipped)} (an arm did not measure them)")
    lines.append("- pooled: " + (", ".join(f"{ph} {v:.3f}x" for ph, v in pooled.items())
                                 or "nothing: no sweep was readable in both arms"))
    n_noise = len(kernel_unstable) + len(unstable_points)
    lines.append(f"- result: {len(regressions)} regression(s), "
                 f"{len(shortfalls)} shortfall(s)"
                 + (f", {len(kernel_regressions)} kernel regression(s)"
                    if kernel_mode else "")
                 + (f", {n_noise} noise point(s) (non-blocking)" if n_noise else "")
                 + f", {len(problems)} infra problem(s)")
    lines += _speedup_lines(cells, operator.upper())
    lines += _cold_lines(cold)
    if problems:
        lines += ["", "## Infra problems"] + [f"- {p}" for p in problems]
    if noise:
        lines += ["", f"## Noise ({len(noise)}) - breach inside the point's own sweep "
                  "scatter, reported but not blocking"] + [f"- {p}" for p in noise]
    if confirm_used or confirm_notes or confirm_before:
        lines += ["", "## Config-matched re-measurement", "",
                  "A blocked point was measured again in fresh processes with both "
                  "arms forced onto the configs the PR arm actually ran, then judged "
                  "under the same tolerances. A point is replaced only when both arms "
                  "ended up on the same configs, every kernel behind a blocked cell is "
                  "the same code with the same candidates in both arms, and the "
                  "re-measurement answers the same question; anything else stays as "
                  "measured."]
        for u in confirm_used:
            lines.append(f"- replaced {pt_str(u['H'], u['HV'], u['T'])} "
                         f"(pinned: {', '.join(u['pinned']) or 'nothing'})")
        for r in (confirm_before or {}).get("regressions") or []:
            lines.append(f"- first pass blocked on kernel {r.get('kernel')} "
                         f"{r.get('phase')} "
                         f"{pt_str(r['H'], r.get('HV', r['H']), r['T'])} "
                         f"+{r.get('delta_ms', 0.0):.3f} ms")
        for c in (confirm_before or {}).get("failing") or []:
            lines.append(f"- first pass blocked on {c.get('phase')} "
                         f"{pt_str(c['H'], c.get('HV', c['H']), c['T'])} "
                         f"{c.get('speedup', 0.0):.3f}x")
        lines += [f"- {n_}" for n_ in confirm_notes]
    if regressions:
        lines += ["", f"## Regressions ({len(regressions)}) - opt slower than base",
                  "",
                  "| H | T | phase | base ms | opt ms | speedup | regression | sweeps min..max |",
                  "|---:|---:|---|---:|---:|---:|---:|---|"]
        for c in sorted(regressions, key=lambda c: c["speedup"]):
            lines.append(f"| {shape_label(c['H'], c.get('HV', c['H']))} | {c['T']} | {c['phase']} | {c['base_ms']:.3f} | "
                         f"{c['opt_ms']:.3f} | {c['speedup']:.3f}x | "
                         f"-{(1 - c['speedup']) * 100:.1f}% | "
                         f"{c['min']:.3f}..{c['max']:.3f} |")
    if shortfalls:
        lines += ["", f"## Phase shortfalls ({len(shortfalls)}) - pooled speedup "
                  f"below --min-speedup {args.min_speedup:.3f}x",
                  "",
                  "| phase | base ms | opt ms | pooled speedup | gap to bar | "
                  "points | point x range |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for c in sorted(shortfalls, key=lambda c: c["speedup"]):
            lines.append(f"| {c['phase']} | {c['base_ms']:.3f} | "
                         f"{c['opt_ms']:.3f} | {c['speedup']:.3f}x | "
                         f"{(args.min_speedup - c['speedup']) * 100:.1f}% | "
                         f"{c['points']} | {c['min']:.3f}..{c['max']:.3f} |")
    head = "## Kernels" + (f" ({len(kernel_units)})" if kernel_units else "")
    lines += ["", head, ""] + kernel_breakdown_lines(
        kernel_units, kernel_mode, args.gate_kernel_tol, args.gate_kernel_tol_abs)
    if kernel_regressions:
        lines += ["", f"## Kernel regressions ({len(kernel_regressions)}) - slower "
                  f"than the tolerance allows", "",
                  "| H | T | phase | kernel | base ms | opt ms | slowdown ms | "
                  "allowed ms | over ms | bound |",
                  "|---:|---:|---|---|---:|---:|---:|---:|---:|---|"]
        for u in kernel_regressions:
            for p in u["regressed"]:
                lines.append(f"| {shape_label(p['H'], p.get('HV', p['H']))} | {p['T']} | {p['phase']} | {u['short']} | "
                             f"{p['base_ms']:.3f} | {p['opt_ms']:.3f} | "
                             f"{p['delta_ms']:.3f} | {p['tol_ms']:.3f} | "
                             f"{p['margin_ms']:.3f} | {p['rule']} |")
    if kernel_unpaired:
        lines += ["", f"## Kernels not comparable ({len(kernel_unpaired)})", "",
                  "| H | T | phase | kernel | why |", "|---:|---:|---|---|---|"]
        for r in kernel_unpaired:
            lines.append(f"| {shape_label(r['H'], r.get('HV', r['H']))} | {r['T']} | {r['phase']} | {r['kernel']} | "
                         f"{r['why']} |")
    if cells:
        lines += ["", "## All points (median of paired sweeps)",
                  "| H | T | " + " | ".join(f"{ph} x" for ph in phases) + " |",
                  "|---:|---:|" + "---:|" * len(phases)]
        by_pt = {}
        for c in cells:
            by_pt.setdefault((c["H"], c.get("HV", c["H"]), c["T"]), {})[c["phase"]] = c["speedup"]
        for (H, HV, T), d in sorted(by_pt.items()):
            lines.append(f"| {shape_label(H, HV)} | {T} | "
                         + " | ".join(f"{d[ph]:.3f}" for ph in phases) + " |")
    else:
        lines += ["", "## All points (median of paired sweeps)", "",
                  "- nothing to lay out: no sweep was readable in both arms, so the "
                  "infra rows above are the whole measurement"]
    gate_md = os.path.join(args.out_dir, "gate.md")
    _write_text(gate_md, "\n".join(lines) + "\n")

    print(f"[gate] {verdict.upper()}: {len(pts)} points x {len(phases)} phase(s), "
          f"sweeps used={n} dropped={drop}, pooled "
          + (", ".join(f"{ph}={v:.3f}x" for ph, v in pooled.items())
             or "nothing (no sweep readable in both arms)"), flush=True)
    if kernel_mode:
        knee = kernel_knee(args.gate_kernel_tol, args.gate_kernel_tol_abs)
        bound = (f"{args.gate_kernel_tol * 100:.0f}% above {knee:.3f} ms, "
                 f"{args.gate_kernel_tol_abs:.3f} ms below it" if knee is not None else
                 f"{args.gate_kernel_tol_abs:.3f} ms (absolute only)")
        print(f"[gate] kernel gain: best {kernel_best['short']} ({kernel_best['phase']}) "
              f"{kernel_best['speedup']:.3f}x of {len(kernel_units)} kernel(s), "
              f"tolerance {bound}", flush=True)
    if kernel_unstable or unstable_points:
        print(f"[gate] NOISE: {len(kernel_unstable) + len(unstable_points)} "
              f"breach(es) narrower than the point's own sweep scatter; reported "
              f"but not blocking (the paired margin cancels common jitter)", flush=True)
    for u in kernel_regressions:
        for p in u["regressed"]:
            print(f"[gate]   kernel {u['short']:<22s} {p['phase']:<4s} H={p['H']:<3d} "
                  f"T={p['T']:<6d} {p['base_ms']:9.3f} -> {p['opt_ms']:9.3f} ms   "
                  f"margin {p['margin_ms']:+.4f} ms over a {p['tol_ms']:.3f} ms "
                  f"bound ({p['rule']})", flush=True)
    if kernel_shortfall:
        print(f"[gate] KERNEL GAIN SHORTFALL: the best kernel {kernel_shortfall['short']} "
              f"is {kernel_shortfall['speedup']:.3f}x, below --min-speedup "
              f"{args.min_speedup:.3f}x", flush=True)
    if regressions:
        print("[gate] " + "!" * 72, flush=True)
        print(f"[gate] PERFORMANCE REGRESSION: {len(regressions)} of {len(cells)} cells "
              f"are slower than base by more than their phase tolerance", flush=True)
        for c in sorted(regressions, key=lambda c: c["speedup"]):
            print(f"[gate]   H={c['H']:<3d} T={c['T']:<6d} {c['phase']:<5s} "
                  f"{c['base_ms']:9.3f} -> {c['opt_ms']:9.3f} ms   "
                  f"{c['speedup']:.3f}x  (-{(1 - c['speedup']) * 100:5.1f}%)", flush=True)
        print("[gate] " + "!" * 72, flush=True)
    if shortfalls:
        print(f"[gate] IMPROVEMENT SHORTFALL: pooled speedup below "
              f"--min-speedup {args.min_speedup:.3f}x", flush=True)
        for c in sorted(shortfalls, key=lambda c: c["speedup"]):
            print(f"[gate]   {c['phase']:<5s} pooled {c['speedup']:.3f}x over "
                  f"{c['points']} point(s)  (need {args.min_speedup:.3f}x)", flush=True)
    for p in problems:
        print(f"[gate]   infra: {p}", flush=True)
    if failing or kernel_regressions or kernel_shortfall or kernel_unstable \
            or unstable_points:
        print(f"[gate] full list: {gate_md}", flush=True)
        print(f"[gate] per-kernel detail: {os.path.join(args.out_dir, 'tables.md')}", flush=True)
    print(f"[gate] wrote {gate_md} and gate.json", flush=True)
    if problems:
        return 3
    return 2 if blocked else 0


# ---------------------------------------------------------------------------
def build_parser():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description="GDN or KDA E2E and per-kernel benchmark campaign")
    ap.add_argument("--operator", choices=("gdn", "kda"), default="gdn")
    ap.add_argument("--mode", choices=("all", "bench", "aggregate"), default="all")
    # campaign
    ap.add_argument("--opt-repo", default=DEFAULT_OPT_REPO, help="fla tree of the opt arm")
    ap.add_argument("--base-repo", default=DEFAULT_BASE_REPO, help="fla tree of the base arm")
    ap.add_argument("--base-mode", choices=("auto", "repo", "archive", "git", "pip"),
                    default="auto",
                    help="how to obtain the base tree: repo | archive (offline) | "
                         "git worktree of --base-ref | pip download | auto")
    ap.add_argument("--base-archive", default="",
                    help="wheel/zip/tar.gz that contains fla/ (offline baseline)")
    ap.add_argument("--base-ref", default="",
                    help="git ref for --base-mode git (e.g. origin/main, tag, sha)")
    ap.add_argument("--base-version", default="0.5.2",
                    help="pypi version for --base-mode pip")
    ap.add_argument("--pip-index-url", default="", help="index url for --base-mode pip")
    ap.add_argument("--keep-baseline", action="store_true",
                    help="keep a provisioned git worktree after the run")
    ap.add_argument("--provision-only", action="store_true",
                    help="resolve --base-mode, print the base identity, then exit")
    ap.add_argument("--heads", default="8,16,32,48,64,128")
    ap.add_argument("--seq-lens", default="4096,8192,16384")
    ap.add_argument("--shapes", default="",
                    help="GQA head shapes as 'HVxHg,...' (e.g. 16x8,8x4); a bare "
                         "int means group=1 (HV==Hg). Overrides --heads when set")
    ap.add_argument("--shapes-preset", default="",
                    help="'train' selects the nine per-rank (HV,Hg) training pairs from #31")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--profile-iters", type=int, default=5)
    ap.add_argument("--tag-opt", default="opt")
    ap.add_argument("--tag-base", default="base")
    ap.add_argument("--out-dir", default=os.path.join(here, "out"))
    ap.add_argument("--docker-container", default="",
                    help="run workers via `docker exec -e CUDA_VISIBLE_DEVICES=<device>`")
    ap.add_argument("--device", default="0")
    ap.add_argument("--python", default="python", help="interpreter used inside the worker")
    ap.add_argument("--skip-opt", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--keep-cache", action="store_true",
                    help="keep the campaign Triton cache dirs (default: remove them)")
    ap.add_argument("--sweeps", type=int, default=0,
                    help="CI mode: run the whole grid N times per arm "
                         "(0 = legacy one worker per H)")
    ap.add_argument("--drop-sweeps", type=int, default=1,
                    help="gate: drop the first N sweeps (compile/clock ramp)")
    ap.add_argument("--gate-retry", type=int, default=1,
                    help="gate: extra sweeps to measure when the verdict is an "
                         "unreadable (unstable) point (0 = report it as it is)")
    ap.add_argument("--no-gate-confirm", dest="gate_confirm", action="store_false",
                    help="gate: do not re-measure a blocked point with both arms on "
                         "matched autotune configs (default: re-measure it)")
    ap.add_argument("--pod-timeout", type=float, default=0.0,
                    help="minutes this campaign may spend, so a re-measure can "
                         "refuse to overrun it (0 = unknown, no guard)")
    ap.add_argument("--pod-start", type=float, default=0.0,
                    help="epoch seconds when the pod was asked for, so the budget "
                         "above also counts the queue time this process cannot "
                         "see (0 = fall back to my own start)")
    ap.add_argument("--gate", action="store_true",
                    help="CI gate: judge median paired speedups, write gate.md/gate.json; "
                         "exit 2 on regression, 3 on infra/config problem")
    ap.add_argument("--gate-phase", default="total",
                    help="comma list of fwd,bwd,total,cp_fwd,cp_bwd,cp_total to gate on "
                         "('all' = total,cp_fwd,cp_bwd; default: total)")
    ap.add_argument("--gate-tol", type=float, default=0.03,
                    help="fail a point when its median speedup < 1 - tol (default 0.03)")
    ap.add_argument("--gate-tol-cp", type=float, default=0.05,
                    help="same bound for the cp_* phases; they are separate wrappers "
                         "with their own autotune, so the tolerance is a separate knob "
                         "(default 0.05)")
    ap.add_argument("--min-speedup", type=float, default=0.0,
                    help="also fail when the gain is below this speedup: the best "
                         "kernel at the default kernel level, the judged phase at "
                         "--gate-gain-level phase. Off by default, and the CI gate never "
                         "sets it: a run only has to hold its speed")
    ap.add_argument("--gate-gain-level", choices=("kernel", "phase"), default="kernel",
                    help="what the regression check judges. 'kernel' (default) checks "
                         "every kernel on its own time, and needs the workers to run "
                         "with --profile-iters > 0; 'phase' judges the pooled e2e total "
                         "instead. With --min-speedup it also picks what the bar is "
                         "proved on")
    ap.add_argument("--gate-kernel-tol", type=float, default=0.02,
                    help="a kernel may get this much slower (relative to its own time) "
                         "before the run looks at --gate-kernel-tol-abs: the allowance "
                         "is max(rel * base, abs), so either bound covers the loss. "
                         "The two meet at abs / rel (400 us for the defaults), so "
                         "shorter kernels are judged on the floor and longer ones on "
                         "the percentage (default 0.02)")
    ap.add_argument("--gate-kernel-tol-abs", type=float, default=0.008,
                    help="absolute floor for that bound in ms, so a short kernel is not "
                         "failed on launch jitter: the allowance is "
                         "max(rel * base, abs). The floor has to cover the measured "
                         "jitter of a short kernel, 6 us on a 95 us reading "
                         "(default 0.008 ms)")
    ap.add_argument("--gate-gain-phase", default="",
                    help="comma list of phases the gain bar applies to; listed phases "
                         "are added to the judged set (default: the e2e phases; a "
                         "CP-only change passes cp_total because those kernels never "
                         "move the e2e total)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="do not fail the gate on tracked changes in either tree")
    ap.add_argument("--include-cp", action="store_true",
                    help="aggregate also cp_{opt,base}_H*.json into T4 tables")
    ap.add_argument("--compare-mode", choices=("auto", "impl", "device"), default="auto",
                    help="how to word the aggregate header. 'impl' = a same-board "
                         "implementation A/B (base/opt, today's CI wording); 'device' "
                         "= cross-hardware, where the two arms ran on different GPUs "
                         "so the ratio mixes a hardware gap with a version gap; 'auto' "
                         "(default) picks 'device' when the devices the arms recorded "
                         "differ and 'impl' otherwise, so a same-device CI run is "
                         "unchanged and a PPU-vs-NVIDIA table labels itself")
    ap.add_argument("--no-cp", dest="cp", action="store_false",
                    help="skip the CP pre-process units measured inside the module grid")
    ap.add_argument("--kernels", default="all",
                    help="'all' = whole module (T1/T2/T3); or a comma list of launch "
                         "units from --list-kernels to time one kernel at a time (K tables)")
    ap.add_argument("--list-kernels", action="store_true",
                    help="print the selectable single-kernel units and exit")
    # bench worker
    ap.add_argument("--arm", choices=("opt", "base"), default="opt")
    ap.add_argument("--repo", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pin-json", default="",
                    help="bench worker: force the recorded autotune winners onto "
                         "this process' tuners (written by the gate's confirm pass)")
    return ap


def main():
    args = build_parser().parse_args()
    if args.operator == "kda":
        if args.list_kernels or args.kernels != "all" or args.include_cp:
            raise SystemExit("KDA supports only the dense module benchmark and its kernel profiles")
        args.cp = False
    if args.list_kernels:
        print("selectable units for --kernels (default: all):")
        for unit in KERNEL_UNITS:
            print(f"  {unit}")
        return 0
    if args.provision_only:
        args.out_dir = os.path.abspath(args.out_dir)
        os.makedirs(args.out_dir, exist_ok=True)
        repo, kind, cleanup = provision_base(args, lambda m: print(m, flush=True))
        inner = os.path.join(repo, "fla", "__init__.py")
        visible = None
        if args.docker_container:
            visible = subprocess.run(["docker", "exec", args.docker_container,
                                      "test", "-f", inner], check=False).returncode == 0
        print(json.dumps(dict(kind=kind, repo=repo, fla_file=inner,
                              commit=repo_commit(repo), docker=args.docker_container,
                              visible_in_container=visible), indent=1))
        if cleanup:
            cleanup()
        return 0
    parse_kernels(args.kernels)  # validate early, before any GPU work
    if args.gate:
        if args.mode == "bench":
            raise SystemExit("[gate] --gate only applies to --mode all/aggregate")
        if args.kernels != "all":
            raise SystemExit("[gate] --gate judges the module-level e2e total only; "
                             "kernel tables are informational - drop --kernels")
        if args.skip_base or args.skip_opt:
            raise SystemExit("[gate] --gate needs both arms")
        if args.mode == "all":
            usable = args.sweeps - max(args.drop_sweeps, 0) if args.sweeps > 0 else 0
            if usable < 2:
                raise SystemExit(f"[gate] need >=2 usable sweeps, got sweeps={args.sweeps} "
                                 f"- drop={args.drop_sweeps}; try --sweeps 3 --drop-sweeps 1")
    if args.mode == "bench":
        if not args.out:
            raise SystemExit("--out is required in bench mode")
        return cmd_bench(args)
    if args.mode == "aggregate":
        args.out_dir = os.path.abspath(args.out_dir)
        os.makedirs(args.out_dir, exist_ok=True)
        return run_aggregate(args)
    return cmd_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
