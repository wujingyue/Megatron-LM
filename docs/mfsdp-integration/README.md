# MIMO SFT integration on upstream main

This branch is based on NVIDIA/Megatron-LM `main` at
`fa59fcdcc332b36adc73326222ef2880257d17f6` (December 14, 2026).
Each pending PR or fork port carried here has its own commit. This refresh does
not establish new training, memory or latency results.

The previous integration (based on `bd1fa83b3`) is preserved at
[`archive/mfsdp-before-main-refresh-20261214`](https://github.com/wujingyue/Megatron-LM/tree/archive/mfsdp-before-main-refresh-20261214)
(`8bab5a3ef914ce5b599fef0fa04ecdcf8cb45bec`). The integration before that is at
[`archive/mfsdp-before-main-refresh-20261208`](https://github.com/wujingyue/Megatron-LM/tree/archive/mfsdp-before-main-refresh-20261208)
(`9e12bcec005cb1c33cddf721ac52845e3ea52eb3`). The earlier measured source remains
at `12bf304f14793dce5fa21d42a5bd094d537ce825`, also preserved under
`archive/mfsdp-before-main-refresh-20261110`. Existing measurements remain pinned
to their original source.

## Original five fork ports

| Original commit | Change | Treatment in this refresh |
| --- | --- | --- |
| `407b7b7adbe10785f9258d48451f72dd061c5d1c` | Normalize MTP losses by the main-loss token count | Use upstream `7d2c1a12a` (#8997) and subsequent fixes. |
| `58cbbd104c9974f419f451ba68c5cd9e0109f0eb` | Configurable initial HybridEP reservation | Carried as `6a741ec0a`, from draft [#10572](https://github.com/NVIDIA/Megatron-LM/pull/10572) (head `030c0c55e`). |
| `3db309a972b3d86a590fc0ba847c104528b41b21` | Uneven MIMO bridge-gradient slicing and ordering | Carried as `788d8b8ce`, from draft [#10573](https://github.com/NVIDIA/Megatron-LM/pull/10573) (head `671598777`). |
| `d644ca79520340ad93bf860ac3f7c3a1812fcee5` | Token-aligned packed-vision RoPE | Use upstream `075972a2e` (#8377). |
| `e5d286d3c2e998c4883f8e07d8e79051a6902e47` | GDP context-parallel startup warmup | Use upstream `53944a33c` (#8420) and the later CuDNN GDP backend (#8282). |

The original five commits remain accessible through the historical archive;
changes already upstream are not reapplied as duplicate patches.

The recipe's configuration sets `moe_hybridep_max_num_tokens_per_rank` (#10572, an
optional allocation setting) and its uneven vision-to-language fan-in uses #10573
(a gradient-correctness fix). Both are carried here until they merge. Both originate
in NVIDIA-NeMo/nv-mistralai-megatron; their provenance is in the PRs and file headers.

## Pending changes included

| PR | Purpose | Pinned source head |
| --- | --- | --- |
| [#7322](https://github.com/NVIDIA/Megatron-LM/pull/7322) | Local optimizer parameters/gradients and DTensors at checkpoint boundaries | `9bc50d0a6ab9832bb770e6db9f19d2aebd7d2b48` |
| [#8609](https://github.com/NVIDIA/Megatron-LM/pull/8609) | MIMO wrapped-stage optimizer construction and module-local gradient statistics | `79e261599f32d1c81b7aede09c18110fbdda48f3` |
| [#9330](https://github.com/NVIDIA/Megatron-LM/pull/9330) | Stage parameter gradients as they become ready | `2eb4844db` (rebased on this main) |

Each row is carried in a separate integration commit. The #7322 port retains
main's gradient finalization modes, FP32 scaling, fused accumulation and
chained-optimizer state filtering. Local `.grad` views always have the optimizer
shard's shape, including while a larger DP-outer partial buffer accumulates.

The integration commits are `35c9d6660` (#7322) and `791a9756e` (#8609). #9330 is
carried as the PR's own commit, `6ac7c21b9` (content of head `2eb4844db`, rebased on
this main with its test moved to `context.finalize_gradients(mode=...)`). The earlier
hand port of an older #9330 head is dropped. `af8cccca7` adapts #9330's test to
#7322's local optimizer tensors; it exists only on this branch. No performance
benefit is inferred from this rebase.

Residual replay #8422 is now upstream (`b8feb3bf4`). Checkpoint compatibility
from #8605 is superseded by upstream #9334 (`8bb72c784`), which maps combined
residual keys only when checkpoint metadata requests them. The old unconditional
key remapping is omitted. External checkpoint loaders must supply that metadata.
The corrected #8312 parameter ownership implementation is also upstream.

## Optional historical recipe patches

The two patches below preserve the earlier measurements' BF16 vision RoPE
frequencies and token-ID MTP embeddings. They are optional reproduction settings,
not claims about correct pretrained semantics. The default branch retains
upstream behavior. The token-input patch was rebased onto main's `mtp_decoder_input`
refactor; its behavior is unchanged. The vision patch is unchanged.

```bash
git apply --check docs/mfsdp-integration/vision-historical-bf16.patch \
    docs/mfsdp-integration/mtp-historical-token-input.patch
git apply docs/mfsdp-integration/vision-historical-bf16.patch \
    docs/mfsdp-integration/mtp-historical-token-input.patch
```

SHA-256, in the same order:

```text
f75c6bf634787a5031fb35b4cc5cac46b953ac9a588146bfa82248c1327b7a61
7864510579edc48c261a8e64e1dc754beb211364a9a6348d0d10a74e76f087d6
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

Run on 2026-12-14 on two RTX A6000 GPUs (not GB300), using the `mcore_ci_dev:main`
image with this tree mounted. Each test file ran in its own two-rank process,
because the MFSDP v2 conftest sets the symmetric-memory backend once per process.
Results per file (same on both ranks):

| File | Result |
| --- | --- |
| `test_fully_shard`, `test_gradient_accumulation`, `test_mcore_dense`, `test_mcore_mhc`, `test_memory`, `test_muon`, `test_optimizer`, `test_optimizer_checkpoint`, `test_parameter`, `test_cuda_graph`, `test_grad_staging` | all pass |
| `test_checkpoint` | 12 passed, 4 failed |
| `test_mcore_hybrid` | 20 passed, 16 failed |
| `test_quantization` | all 32 skipped |
| `test_hybridep_reserve` (#10572) | 3 passed |
| `test_uneven_fan_in` (#10573) | 1 passed |
| `test_bridge_communicator` | 13 passed, 33 skipped (needs more GPUs) |

The failures I inspected are `ImportError: emerging-optimizers package is
required for optimizer='muon'`: the image lacks that package. I did not check
that every one of the 16 hybrid failures has this cause, and the Muon cases were
therefore not exercised here. `test_quantization` skipped entirely for a reason I
did not investigate. The two HybridEP cases added to `test_moe_kernels.py` by #10572
were skipped because HybridEP is not installed in that image.
Not run: the A2A-overlap, MIMO-lifecycle, GTP grad-norm and
determinism tests touched by the stack, and anything at four or more ranks.

No model-scale training or benchmark refresh is part of this rebase. Existing
loss/norm discrepancies remain unresolved; focused tests do not prove full-model
gradient equivalence.
