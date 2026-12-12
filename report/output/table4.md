Table 4. RTX 3090, Qwen3-4B, online serving (rate ratio SD / AR at 90% attainment).

| Setting | Method | KV tokens (SD / AR) | Predicted ratio (ctx 520; 450–600) | Measured ratio |
| --- | --- | ---: | ---: | ---: |
| Equal KV (9,600-token cap) | EAGLE-3 k=2 | 9,600 / 9,600 | 1.28 (1.21–1.36) | 1.31–1.41 |
| Equal KV (9,600-token cap) | Draft k=2 | 9,600 / 9,600 | 1.08 (1.01–1.14) | 1.02–1.10 |
| Equal memory (0.45 ceiling) | EAGLE-3 k=2 | 9,168 / 16,000 | 0.85 (0.82–0.90) | 0.84–0.95 |
| Equal memory (0.50 ceiling) | EAGLE-3 k=2 | 17,520 / 24,576 | 0.86 (0.79–0.88) | 0.97–0.99 |
| Equal memory (0.50 ceiling) | Draft k=2 | 8,672 / 24,576 | — | 0.57–0.60 |
