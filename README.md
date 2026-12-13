# LM_Dec_Attention_LocalTransformer

LocalTransformer - Attention family, decoder-only byte-level language model, standardised in the Statera Working Group Language Model library.

## Status

- Verification level: **Smoke-Tested**
- Failure class: Experiment Incomplete: benchmarks not finished

## Provenance

- Source repository: (new) lucidrains/local-attention
- Upstream / license: lucidrains/local-attention (MIT)

## Differences from the source ([Unified] protocol)

- LocalTransformer, blocked sliding window 256 (bounded KV cache)

All models share one protocol: 256-byte vocabulary, dim 512, 6 layers, 8 heads x 64, Adam 2e-4 with 200 warm-up steps, gradient clip 0.5, bf16 autocast (automatic fp32 fallback). Numbers rank structures under one budget on one GPU (RTX 3070 Ti 8 GB); they do not reproduce paper results.

## Results

- Parameters: 23.38 M
- Causality check: pass (largest change of earlier outputs 0.0e+00)
- Overfit check (4 x 256 bytes): 5.731 -> 0.001 nats, pass
- LM-02 enwik8 (200M tokens): valid 1.493 / test 1.478 bits per byte
- LM-02 enwik8 (200M tokens, seed 2): valid 1.500 / test 1.482 bits per byte
- LM-02 enwik8 (200M tokens, seed 3): valid 1.479 / test 1.461 bits per byte
- LM-02 enwik8 (1B tokens): valid 1.378 / test 1.372 bits per byte
- LM-02 (enwik9, 1B tokens): valid 1.231 / test 1.222 bits per byte
- Peak GPU memory at length 2048 (batch 1): train 1175 MB, inference 183 MB
- Peak GPU memory at length 8192 (batch 1): train 4555 MB, inference 625 MB

## Tests

- check: data counts, causality (no look-ahead, outputs use the current byte), parameters
- scaling: peak GPU memory and time vs length 512-8192
- overfit: memorise 4 x 256 bytes below 0.5 nats
- LM-02: enwik8 next-byte prediction (bits per byte)
- LM-05: long-horizon key-value recall with key-removed control (v3: distinct queries)
- LM-06: memory update - latest value vs stale value after a key is reassigned

## Run

```bash
pip install torch==2.5.1 einops numpy local-attention==1.11.2
python run.py check local_tf
python run.py lm02 local_tf      # enwik8 is downloaded to data/ on first use
```
