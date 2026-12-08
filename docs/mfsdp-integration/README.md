# MIMO SFT integration on upstream main

This branch is based on NVIDIA/Megatron-LM `main` at
`bd1fa83b3d70c40875b4f0cc9d0eaf01f67bd023` (December 8, 2026).
Each remaining fork port or pending PR has its own commit. This refresh does
not establish new training, memory or latency results.

The previous integration is preserved at
[`archive/mfsdp-before-main-refresh-20261208`](https://github.com/wujingyue/Megatron-LM/tree/archive/mfsdp-before-main-refresh-20261208)
(`9e12bcec005cb1c33cddf721ac52845e3ea52eb3`). The earlier measured source remains
at `12bf304f14793dce5fa21d42a5bd094d537ce825`, also preserved under
`archive/mfsdp-before-main-refresh-20261110`. Existing measurements remain pinned
to their original source.

## Original five fork ports

| Original commit | Change | Treatment in this refresh |
| --- | --- | --- |
| `407b7b7adbe10785f9258d48451f72dd061c5d1c` | Normalize MTP losses by the main-loss token count | Use upstream `7d2c1a12a` (#8997) and subsequent fixes. |
| `58cbbd104c9974f419f451ba68c5cd9e0109f0eb` | Configurable initial HybridEP reservation | Retain separately as `84e235a33`, with its regression and replay tests. |
| `3db309a972b3d86a590fc0ba847c104528b41b21` | Uneven MIMO bridge-gradient slicing and ordering | Retain separately as `341fc12d2`, with its regression tests. |
| `d644ca79520340ad93bf860ac3f7c3a1812fcee5` | Token-aligned packed-vision RoPE | Use upstream `075972a2e` (#8377). |
| `e5d286d3c2e998c4883f8e07d8e79051a6902e47` | GDP context-parallel startup warmup | Use upstream `53944a33c` (#8420) and the later CuDNN GDP backend (#8282). |

The original five commits remain accessible through the historical archive;
changes already upstream are not reapplied as duplicate patches.

## Pending changes included

| PR | Purpose | Pinned source head |
| --- | --- | --- |
| [#7322](https://github.com/NVIDIA/Megatron-LM/pull/7322) | Local optimizer parameters/gradients and DTensors at checkpoint boundaries | `9bc50d0a6ab9832bb770e6db9f19d2aebd7d2b48` |
| [#8609](https://github.com/NVIDIA/Megatron-LM/pull/8609) | MIMO wrapped-stage optimizer construction and module-local gradient statistics | `79e261599f32d1c81b7aede09c18110fbdda48f3` |
| [#9330](https://github.com/NVIDIA/Megatron-LM/pull/9330) | Copy and release completed autograd gradients individually | `47a1979323144b07ca5f5a26f978025ab8ba9547` |

Each row is carried in a separate integration commit. The #7322 port retains
main's gradient finalization modes, FP32 scaling, fused accumulation and
chained-optimizer state filtering. Local `.grad` views always have the optimizer
shard's shape, including while a larger DP-outer partial buffer accumulates.

The integration commits are `3a8527e8f` (#7322), `7a483c670` (#8609) and
`831b4185c` (#9330). Tests accompany their respective changes.

The #9330 port uses main's existing partial-gradient buffers and module-level
allocation event. Ordinary gradients are packed from their post-accumulation
hooks; fused gradients and manual scheduling retain module-end packing. It
retains main's fused-buffer prefetching and finalization modes without restoring
the removed configurable gradient-countdown API. Only the gradient-staging
files and their behavioral tests are taken from the pinned PR, not unrelated
branch changes. No performance benefit is inferred from this rebase.

Residual replay #8422 is now upstream (`b8feb3bf4`). Checkpoint compatibility
from #8605 is superseded by upstream #9334 (`8bb72c784`), which maps combined
residual keys only when checkpoint metadata requests them. The old unconditional
key remapping is omitted. External checkpoint loaders must supply that metadata.
The corrected #8312 parameter ownership implementation is also upstream.

## Optional historical recipe patches

The two patches below preserve the earlier measurements' BF16 vision RoPE
frequencies and token-ID MTP embeddings. They are optional reproduction settings,
not claims about correct pretrained semantics. The default branch retains
upstream behavior. Only the model-name comments differ from the previous integration;
the patch behavior is unchanged.

```bash
git apply --check docs/mfsdp-integration/vision-historical-bf16.patch \
    docs/mfsdp-integration/mtp-historical-token-input.patch
git apply docs/mfsdp-integration/vision-historical-bf16.patch \
    docs/mfsdp-integration/mtp-historical-token-input.patch
```

SHA-256, in the same order:

```text
f75c6bf634787a5031fb35b4cc5cac46b953ac9a588146bfa82248c1327b7a61
bdaf91e7b56a1670d0e532ddf90c960245b53f39de1aa931539bf81928f81720
```

## Precision and external integration

For explicit FP32 main gradients and FP32 communication in MFSDP v2:

```python
DistributedDataParallelConfig(
    use_megatron_fsdp=True,
    megatron_fsdp_version=2,
    grad_reduce_in_fp32=True,
    megatron_fsdp_main_params_dtype=torch.float32,
    megatron_fsdp_main_grads_dtype=torch.float32,
    megatron_fsdp_grad_comm_dtype=torch.float32,
)
```

For the historical inherited-gradient recipe, set `main_grads_dtype=None` and
`grad_reduce_in_fp32=False`, keeping `grad_comm_dtype=torch.float32`. BF16
parameter groups then store BF16 gradients; FP32 groups store FP32 gradients.
The legacy flag validates precision choices rather than overriding them.

Bridge/NeMo-RL still require compatible wide-residual decoder specifications,
ordinary-width MTP, checkpoint metadata, MIMO initialization/process groups,
explicit dtype forwarding and per-role optimizer/DDP configuration. A Core
checkout alone is not a complete reproduction. GTP communication precision
also requires checking actual operator inputs; FP32 main buffers alone do not
force every GTP collective input to FP32.

## Validation

Focused validation is recorded in `workspace/mfsdp-main-refresh-20261208`:

- OCI-JHB job `2754345`, account `coreai_dlalgo_mcore`, four GB300 GPUs.
- Verified the complete upstream input tree before applying the source overlay.
- 134 cases passed on each rank: gradient accumulation/finalization, fused and
  delayed gradients, local optimizer/checkpoint round trips, hybrid placements,
  residual/MTP replay, early gradient release and CUDA graphs. The eight
  early-copy cases retain strict `rtol=atol=0` comparisons with PyTorch.
- Six additional cases passed on each rank: standalone Muon replay, replicated
  and sharded parameter norms, and real HybridEP replay with default/reserved
  initial capacity. Another 12 retained-port/MIMO lifecycle cases passed.
- Black, isort, pylint, Ruff, syntax compilation and the registered kernel
  determinism coverage check passed. The formatter's optional mypy command was
  unavailable; no type-check result is claimed.

The runtime was Python 3.12.3, PyTorch `2.12.0a0+0291f960b6.nv26.04.48445190`,
TE `2.16.0+4220403e`. Additional Muon checks used main's exact locked Emerging
Optimizers 0.5.0 revision `81f30e48a82fde4574f21b1709ad50d3edc7e9ed` in a node-local
dependency overlay.

One additional existing test, `test_mcore_muon_adam_losses[fp32]`, fails its
numerical assertion in this runtime. Untouched upstream `bd1fa83b3` reproduces
the identical failure on all four ranks: 4/10 values differ, maximum absolute
difference `0.0009317285152322108` and relative difference
`0.0059815294519987025`. Both results are preserved; neither is counted as a
pass. The assertion and its tolerances remain unchanged.

No model-scale training or benchmark refresh is part of this rebase. Existing
loss/norm discrepancies remain unresolved; focused tests do not prove full-model
gradient equivalence. Instrumented memory timing is not training latency.
