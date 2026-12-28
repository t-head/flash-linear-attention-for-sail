# Gated DeltaNet training on M890P

Set `FLA_PPU_GDN=1` and `PPU_ENABLE_FP32_MMA=1` before importing FLA. The backend requires PPU Triton Gluon with transpose-aware AIU shared loads. It is disabled by default.

Call `fla.ops.gated_delta_rule.chunk_gated_delta_rule` with gradient recording enabled. At least one input must require gradients. This can be the initial state alone. Use contiguous dense tensors on one device.

- BF16 Q and K have 16 heads. BF16 V has 32 or 48 heads. Key and value dimensions are 128.
- Supply FP32 log-decay and beta, set `use_qk_l2norm_in_kernel=True` and use key-first FP32 state.
- The backend handles chunk sizes 32 and 64 with 32-token internal chunks. Chunk boundaries can change rounding relative to the portable 64-token implementation.
- Inference, packed sequences, context parallelism and unsupported inputs follow the existing dispatch path.

The forward pass retains the BF16 triangular inverse. Backward recomputes boundary states and residuals, and overlaps reconstruction with the reverse scan for batches with at least 1,024 tokens or during graph capture. Both scans accumulate state in FP32. The reverse scan uses TF32 multiplication for the gated query contribution. The output correction rounds the residual to BF16. The state update applies decay before rounding it.
