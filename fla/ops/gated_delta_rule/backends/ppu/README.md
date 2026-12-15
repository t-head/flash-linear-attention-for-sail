# M890P gated delta rule

Set `FLA_PPU_GDN=1` and `PPU_ENABLE_FP32_MMA=1` to enable the BF16 backend through `fla.ops.gated_delta_rule.chunk_gated_delta_rule`. It requires the PPU Triton Gluon API, including transpose-aware AIU shared-memory loads. The backend is disabled by default so older SDK runtimes retain the portable implementation.

The supported layout is `[B, T, H, D]` with 16 query/key heads, 32 or 48 value heads (HV) and 128 key/value dimensions. Gates and beta must be precomputed FP32 tensors, Q/K normalization must be enabled, and tensors must be contiguous on one M890P device. Initial and final states use FP32 `[B, HV, 128, 128]` storage. Dense calls with value-first state, unsupported shapes or dtypes, context parallelism and raw gates use the portable implementation. Dense batches above `65535 // HV` are split along the batch axis to stay within the device launch limit.

Forward prepares folded coefficients independently for groups of 32 tokens and carries FP32 state in registers. Double-buffered AIU loads overlap transfers with the state/output computation. Training retains the gated inverse and recomputes boundary states and residuals during backward.

After reconstructing W and U and computing the local value gradient, backward can run the forward state recomputation and reverse gradient scan independently. Graph capture and eager calls with at least 1,024 tokens across the batch use separate streams for these scans. Shorter eager calls use the caller's stream to avoid stream setup costs. Both scans finish before the shared chunk derivatives run.

The reverse scan keeps the state gradient in registers and prefetches the preceding chunk. Only W needs two shared-memory buffers. Grouped Q/K gradient reductions and normalization backward share an epilogue, preserving the BF16 intermediate rounding points.

The coefficient products and carried states accumulate in FP32. Exported coefficients and matrix operands are BF16. The independent gated-query contribution in the reverse scan uses FP32 operands with TF32 multiplication. A single-token tail computes its incoming-state gate contribution directly to avoid cancellation of independently rounded terms.

## M890P tuning

Set `FLA_CACHE_MODE=strict` before importing FLA to load the measured launch configurations in `fla/configs/ZW_M890P/`. This setting applies to all FLA kernels that use the config cache. The default `disabled` setting skips JSON lookup and lets Triton tune. `FLA_CONFIG_DIR` can point directly to a directory of replacement JSON files.

Each kernel uses its own key. All keys include tensor dtypes and the local Q/K and V head counts. The forward scan also distinguishes sequence count, initial and final states, state layout and packed inputs. The reverse scan distinguishes batch size and state gradients. Verification uses request count and chain width, so a TP shard can use a different tile from the full model. The bundled verification entries cover 32 and 64 requests, widths 2, 4 and 8, TP1 through TP8 in powers of two, and int32 slot IDs for both state pools.

Warm up representative shapes before graph capture. On a cache miss, Triton normally benchmarks the supported configurations. During graph capture or an in-place indexed state scan, it uses the first configuration directly. This keeps timing replays from advancing the live state more than once.

To export fresh measurements, set `TRITON_CACHE_DIR` to an empty directory and `FLA_CONFIG_DIR` to a separate output directory. Run the target workloads with `FLA_CACHE_MODE=disabled` and `FLA_CACHE_RESULTS=1`, then run the following command from the repository root.

```bash
python scripts/extract_triton_autotune_cache.py --triton-cache-dir "$TRITON_CACHE_DIR" --output-dir "$FLA_CONFIG_DIR"
```

## Packed inference

Pass contiguous Q/K/V, precomputed FP32 log-decay and beta, and contiguous device `cu_seqlens` (int32 or int64) to `chunk_gated_delta_rule`. Use `[1, T, H, D]` for the token inputs and one state per sequence. Offsets start at zero, never decrease and end at the number of valid tokens. Empty sequences keep their input state, or zero when no state was provided. Both state layouts work for packed inference. The backend rebuilds the chunk map on the device at every graph replay. Explicit chunk indices and calls requiring packed gradients use the portable implementation. Ordinary calls leave the original state unchanged.

## Indexed state cache

The serving helpers return BF16 outputs. Prefill and decode update the selected FP32 state slots in place. **Speculative verification writes candidate states to separate scratch storage and leaves the live pool unchanged.**

Use one layout throughout a session. The default is `[slots, HV, V, K]`, where `HV` is the local value head count. Pass `state_v_first=False` for `[slots, HV, K, V]` during prefill and decode. Supply one contiguous int32 or int64 slot index per request on the input device. Active requests require distinct indices within the pool. Empty requests can use a sentinel such as `-1`. Use a dedicated pool that does not alias input tensors or tensors retained for backward. Graph replay does not advance Python-side tensor version counters.

```python
from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace, prefill_inplace

with torch.no_grad():
    prompt = prefill_inplace(q, k, v, log_decay, beta, pool, slots, prompt_offsets)
    step = decode_inplace(
        next_q, next_k, next_v, raw_gate, raw_beta, A_log, dt_bias, pool, slots, step_offsets,
        single_token=True,
    )
```

Each helper normalizes Q/K internally. Prefill consumes activated gates. Decode accepts raw BF16 or FP32 gates and beta of the same dtype, FP32 `A_log` and BF16 or FP32 `dt_bias`, both with one element per local value head. Decode can read Q/K/V views split from a mixed projection if each head is contiguous. Use `single_token=True` only when every request has zero or one token. The default supports multiple tokens per request and shares FP32 normalization and activation work across value tiles.

The pool is contiguous, but the selected slots can be scattered. For example, offsets `[0, 1, 1, 2]` and indices `[7, -1, 2]` update slots 7 and 2. For value-first single-token decode, validation maps packed tokens to cache slots and computes the FP32 gate activations. For full-capacity graphs with 17 to 64 requests, the single-token kernel clears idle output rows as it encounters them. Larger or compacted graphs can interleave token and head tiles when many token rows are idle. Multi-token decode keeps the selected state tile in registers across all steps and writes it back once. Both modes preserve the reference reduction order. Key-first state uses the portable recurrent kernel.

Packed inference checks offsets before building the chunk map. The cache helpers also check slot ownership before updating state. Eager validation synchronizes to raise an input error. Captured graphs check metadata on the device on every replay. As with other asynchronous device assertions, invalid replay inputs can invalidate the device context. Keep tensor shapes and storage addresses fixed during replay, and update the contents of the offset and index buffers for each batch. Unused trailing output rows are zero.

Decode accepts 16, 8, 4 or 2 local Q/K heads with two or three value heads per Q/K head. A tensor-parallel group shares request IDs and each rank supplies its own head shard. Prefill and training require 16/32 or 16/48 heads.

### Indexed verification

For 1 to 64 uniform requests, pass both `checkpoints` and `scratch_ids` to `decode_inplace` with value-first state and `single_token=False`. Use a disjoint contiguous FP32 scratch pool of shape `[capacity, width, HV, 128, 128]`, one distinct scratch slot per request, and offsets `[0, width, ..., requests × width]`. Width is 2, 4 or 8 and includes the current token. A width of four verifies three drafts.

Each output position has a corresponding FP32 checkpoint at `checkpoints[scratch_ids[request], position]`. After acceptance, copy the selected checkpoint at index `committed_count - 1` into the corresponding persistent slot. Leave that slot untouched for a count of zero. These chains do not support branching trees or ragged draft lengths.
