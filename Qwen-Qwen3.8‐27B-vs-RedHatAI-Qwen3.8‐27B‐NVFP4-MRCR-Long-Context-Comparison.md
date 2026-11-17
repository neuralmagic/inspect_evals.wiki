## Motivation

We need a controlled quality check of **RedHatAI/Qwen3.8-27B-NVFP4** against its BF16 parent **Qwen/Qwen3.8-27B** on long-context multi-needle retrieval (MRCR), under identical serving and eval protocol.

- **BF16** (`Qwen/Qwen3.8-27B`): full-precision checkpoint; ~1.83M KV tokens per DP replica at `max_model_len=262144` on one B200.
- **NVFP4** (`RedHatAI/Qwen3.8-27B-NVFP4`): recipe NVFP4 low-latency path; ~4.43M KV tokens per replica on the same hardware.

Prior card numbers for Context Arena / GDM-MRCRv2 include contexts up to 1M (YaRN) and are not comparable to a native-262k run. This issue records a same-protocol pass@1 comparison at the native window so quantization cost is measurable without confounding YaRN, greedy decoding, or mismatched sampling.

**Question:** Does NVFP4 preserve BF16 MRCR quality across 2/4/8-needle settings and context-length bins, or does accuracy degrade mainly at long context / high needle count?

## Experimental Design

### Shared Configuration

```
Task                 inspect_evals/mrcr (openai/mrcr @ f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d)
Needles              2 / 4 / 8 combined
max_model_len        262144   # native window; no YaRN
Epochs               1 (pass@1)
temperature          1.0
top_p                0.95
top_k                20
reasoning_effort     xhigh
Serving              TP=1 × DP=4 (vLLM recipe https://recipes.vllm.ai/Qwen/Qwen3.8-27B)
Hardware             4× NVIDIA B200
Client               neuralmagic/inspect_evals@e64c20fd
```

**Filter:** Samples whose prompt + expected answer exceed `max_model_len=262144` are dropped. Both runs score the same 1773 samples (589 / 591 / 593 after filtering 211 / 209 / 207 of 800 per needle count).

**Concurrency** sized to KV pool (not GPU count): BF16 `--max-connections 16`; NVFP4 `--max-connections 32`.

**Sources:** `Qwen_Qwen3.8-27B/long-context/mrcr/README.md`, `RedHatAI_Qwen3.8-27B-NVFP4/long-context/mrcr/README.md`. 

### Runs

| Run | Checkpoint | Precision | KV / replica @ 262k | max_connections | Eval wall time |
|-----|------------|-----------|---------------------|-----------------|----------------|
| A1 | Qwen/Qwen3.8-27B | BF16 | ~1.83M | 16 | ~65 min |
| A2 | RedHatAI/Qwen3.8-27B-NVFP4 | NVFP4 | ~4.43M | 32 | ~34 min |

### Evaluation Protocol

For each checkpoint:
1. Serve with the Qwen3.8-27B vLLM recipe flags at native `max_model_len=262144`, thinking on (`xhigh`) server- and client-side.
2. Run `inspect_evals/mrcr` once (`--epochs 1`) with `generation_config.json` sampling and `-T max_model_len=262144`.
3. Report per-needle pass@1, stderr, AUC, and pass rate by context-length bin.
4. Headline over all scored samples; sample errors count as failures (none occurred).

**Primary metric:** per-needle pass@1 (2 / 4 / 8)  
**Secondary:** AUC; per-bin pass rate; output / reasoning tokens; truncated (`stop_reason=max_tokens`) count; wall time

## Results

### Headline scores

| Category | Qwen/Qwen3.8-27B | RedHatAI/Qwen3.8-27B-NVFP4 | Δ (BF16 − NVFP4) |
|---|---:|---:|---:|
| **2-needle** pass@1 | 0.981 ± 0.005 | 0.976 ± 0.006 | **+0.005** |
| 2-needle AUC | 97.58 | 96.33 | +1.25 |
| **4-needle** pass@1 | 0.950 ± 0.009 | 0.942 ± 0.009 | **+0.008** |
| 4-needle AUC | 93.48 | 91.75 | +1.73 |
| **8-needle** pass@1 | 0.848 ± 0.014 | 0.808 ± 0.015 | **+0.040** |
| 8-needle AUC | 80.88 | 75.13 | +5.75 |

BF16 leads on every needle count. The gap is small at 2- and 4-needle and opens clearly at 8-needle (~4 pp / ~5.8 AUC).

### By context length (pass rate in bin)

#### 2-needle

| Bin | Count | Qwen/Qwen3.8-27B | NVFP4 | Δ |
|---|---:|---:|---:|---:|
| 0–8k | 100 | 0.978 | 0.999 | −0.020 |
| 8–16k | 94 | 0.988 | 0.995 | −0.007 |
| 16–32k | 101 | 0.989 | 0.987 | +0.002 |
| 32–64k | 97 | 0.986 | 0.984 | +0.002 |
| 64–128k | 100 | 0.958 | 0.963 | −0.005 |
| 128–256k | 97 | 0.987 | 0.931 | **+0.056** |

#### 4-needle

| Bin | Count | Qwen/Qwen3.8-27B | NVFP4 | Δ |
|---|---:|---:|---:|---:|
| 0–8k | 102 | 1.000 | 0.976 | +0.024 |
| 8–16k | 95 | 0.948 | 0.984 | −0.036 |
| 16–32k | 94 | 0.975 | 0.977 | −0.001 |
| 32–64k | 101 | 0.932 | 0.936 | −0.003 |
| 64–128k | 95 | 0.937 | 0.914 | +0.023 |
| 128–256k | 104 | 0.912 | 0.872 | **+0.041** |

#### 8-needle

| Bin | Count | Qwen/Qwen3.8-27B | NVFP4 | Δ |
|---|---:|---:|---:|---:|
| 0–8k | 102 | 0.942 | 0.955 | −0.013 |
| 8–16k | 94 | 0.838 | 0.884 | −0.046 |
| 16–32k | 98 | 0.951 | 0.857 | **+0.094** |
| 32–64k | 97 | 0.828 | 0.811 | +0.016 |
| 64–128k | 101 | 0.819 | 0.820 | −0.001 |
| 128–256k | 101 | 0.712 | 0.526 | **+0.186** |

### Takeaways

- Mid/short bins are mixed and often within stderr; neither model dominates below ~64k.
- The accuracy cost of NVFP4 shows up mainly at long context: **128–256k**, especially **8-needle** (+18.6 pp for BF16).
- Generation: same mean input (64,080). NVFP4 used more output/reasoning on average (1,544 / 1,152 vs 1,356 / 971) and hit `max_tokens` more often (8 vs 4). Zero sample errors for both.
- Throughput: NVFP4 finished faster (~34 min vs ~65 min) with higher concurrency from the larger KV pool.

## Open Questions for Discussion

### Q1: Acceptable quality bar for NVFP4 on MRCR

Is a ~4 pp drop at 8-needle (and ~19 pp in the 128–256k × 8-needle bin) acceptable for shipping the NVFP4 checkpoint as “quality-matched” on long-context retrieval, or should the model card / recipe call out long-context degradation explicitly?

### Q2: YaRN / 1M extension

These numbers are native-262k only. Should we repeat A1/A2 with the card’s YaRN path (up to 1M) so the gap can be compared to published Context Arena / GDM-MRCRv2 figures?

### Q3: Generation length and truncations

NVFP4 produced longer reasoning/output and twice as many `max_tokens` hits. Is that a quantization artifact worth a follow-up (e.g. fixed `max_tokens` cap, or scoring only non-truncated samples as a sensitivity check)?

## References

- BF16 task dir: `Qwen_Qwen3.8-27B/long-context/mrcr/`
- NVFP4 task dir: `RedHatAI_Qwen3.8-27B-NVFP4/long-context/mrcr/`
- vLLM recipe: https://recipes.vllm.ai/Qwen/Qwen3.8-27B
- Dataset: openai/mrcr @ `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d`
- Client pin: neuralmagic/inspect_evals@e64c20fd (`update_mrcr`)
