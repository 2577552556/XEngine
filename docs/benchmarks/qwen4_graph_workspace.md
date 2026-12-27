# Qwen4 SM120 graph workspace lifetime

A CUDA graph can outlive a cuBLAS workspace embedded in its kernel parameters.
In the offline Qwen4-35B-A3B BF16 TP1 experiment, the first batch-2 replay
after cycle 4 failed with CUDA 700 and Xid 31 (unmapped write). The fresh
batch-2 result and 42 intervening top-2 SHA-256 comparisons had all matched.

## Isolation

The reproduction used an RTX 6000D, driver 620.85.02, PyTorch 2.14.1+cu130,
and EvoKernels 0.2.10. The historical driver was 595.99.02. The offline
fixture is the Qwen4 graph replay diagnostic in Evolith revision 6b94ee8.

- Restoring stock graph replay for prefix observation and omitting recapture
  reproduced the failure. The candidate hooks had already been removed.
- Replacing the trials with captures of a single fill operation also invalidated
  a batch-2 pointer. The first 31 streams preserved it. The 32nd reused the
  original capture stream. The allocation disappeared after cache release.
- A BF16 matrix multiplication reproducer without model weights identified
  the same CUTLASS kernel. Its stale parameter matched the base address of
  the 32 MiB allocation in PyTorch's cuBLAS workspace map for that stream.
  CUDA driver buffer IDs were checked before replay to detect deallocation
  even if an address was subsequently reused.

## Regression

The runner owns a non-pooled stream for decode, verify and MTP capture.
It retains the native stream while graphs exist and reuses it for recapture.
No synchronization or pointer checks are added to token generation.

Run the following in an isolated SM120 worker container with CUDA available.

```sh
cd worker
python -m pytest -q tests/test_qwen4_graph_capture.py
```

The test checks that pooled streams wrap without aliasing the live stream,
then verifies a BF16 matrix product after cache release. The full offline
batch-12 A/A diagnostic produced 44 matching comparisons both with and
without the Evolith recapture guard. The final batch-2 SHA-256 was
`6aa0bf64742a022c008c4e6e0e0e1ffd3913c06a98468d81b93316ddbcba2933`.

With the patched 1.7.8 worker, the batch-1 A/A control used the fused up
kernel because batch 1 dispatches down projection to GEMV. All 44 comparisons
matched without recapture. In a separate stress test, all six buckets matched
after each of 32, 64 and 96 temporary captures and cache releases. The probe
tracked 807 distinct device pointers in the batch-2 graph across these captures.
