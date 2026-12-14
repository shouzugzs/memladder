# GPU smoke 失败尝试摘录（v5 / v7）

> 来自 Kaggle 内核 `shouzugzs/vmlm-prod100m-smoke` 的已失败版本日志（版本已滚动，v8/v9 排队中）。仅摘录关键行；不是完整日志。原始错误文本见 Kaggle 内核日志。

## v5：bs8 / bf16 / ACC=1 → OOM

```text
[env] device=cuda amp=bf16 seq=1024 bs=8 acc=1 lr=4.0e-04 min_lr=3.0e-05 sched=wsd warm=1735 steps=173507 layers=16 d=768 hid=2048 heads=12 pat=GGGAGGGAGGGAGGGA
[data] train=/kaggle/input/notebooks/shouzugzs/vmlm-code-ids-prep/ids/train.u16 (1421374609 tok, hi=1421373583) val=... (8 windows) tok/step=8192
[model] params=149.72M  (emb=7.22M tied)  gdn_dim=128 chunk=64
[log 1/20] lr=4.611e-07 loss=9.2489 | tok/s 1363
...
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 MiB.
GPU 0 has a total capacity of 14.56 GiB of which 26.81 MiB is free.
Including non-PyTorch memory, this process has 14.53 GiB memory in use.
Of the allocated memory 14.33 GiB is allocated by PyTorch, and 72.32 MiB is reserved by PyTorch but unallocated.
```

## v16/v7：fp16 + BS=2×ACC=4 → Half 溢出（两轮）

v6/v7 都停在 `_sink_attn`：

```text
File "/kaggle/src/script.py", line 320, in _sink_attn
    s = s.masked_fill(~mask.view(1, 1, *mask.shape), -1e9)
RuntimeError: value cannot be converted to type c10::Half without overflow
```

- v6：attention 仍用 fp16，`-1e9` 无法转 Half。
- v7：`q.float()/k.float()` 后仍报同错——外层 autocast 把 einsum 又降回 fp16；v8 起用 `torch.autocast(..., enabled=False)` 在 fp32 内层计算 attention logits/softmax，输出再转回 fp16。

## 当前（v8/v9）

- v8/v9 修复已 push；截至 2026-12-14 21:25 +08 均 `queued`，无新报错、无实测数字。见 `README.md` 与 `docs/P112_状态快照_20261214晚.md`。
