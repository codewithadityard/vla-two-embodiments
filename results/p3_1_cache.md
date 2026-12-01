# P3-1: MT10 feature cache

Generated on Kaggle by `python -m scripts.p3_1_cache` (inputs from the CPU run `vla-p3-1-data`, attached; backbone loaded offline). Every number is measured in this run.

## Checks

| Check | Result | Detail |
|---|---|---|
| input rows == MT10 frames (config, from P3-0a) | PASS | 41911 |
| 128 image tokens in the prefix (2 x 64), the same positions for every task | PASS | 128 |
| every shard exited 0 | PASS | {'shard0': 0, 'shard1': 0} |
| every row written, row i holds the frame of low-dim row i | PASS |  |
| text mask length == instruction token count of the row's task (all rows) | PASS |  |
| no NaN/Inf anywhere in the cache | PASS |  |
| cached text masks == online text masks (10 frames) | PASS |  |
| stored prefix tokens = full prefix minus the 64 wrist-image tokens | PASS | 70 of 134 |
| fp16: cached == online full output at the kept positions, prefix tokens, min cos >= 0.9999 (10 frames) | PASS | max abs 4.69e-02 (largest |feature| 22.1), min cos 0.999991 |
| fp16: cached == online, text tokens, min cos >= 0.9999 (10 frames) | PASS | max abs 4.69e-02, min cos 0.999996 |
| fp32: same frames alone vs inside the 10-frame batch, max abs <= 1e-4 (2 frames) | PASS | max abs 4.39e-05 |

## Cache

| Item | Value |
|---|---|
| Location in the version output | `/kaggle/working/outputs/mt10_cache/` |
| Rows (frames) | 41911 |
| Prefix tokens stored / full | 70 / 134 |
| Text tokens (padded) | 9 |
| Dim | 960 |
| Wrist image | black (zeros, same size as the main image); its 64 tokens computed, not stored (positions 69-132) |
| Size on disk | 6.36 GB |
| Code commit | `7aa2138f2658` |
| Build minutes (both shards) | 126.7 |
| Frames per second | 5.5 |
| Shards (one per GPU) / DataLoader workers each | 2 / 2 |
| GPU | Tesla T4 x 2 |

Text tokens per task: {4: 6, 15: 7, 18: 5, 19: 3, 30: 9, 35: 4, 40: 7, 42: 5, 47: 5, 48: 5}
