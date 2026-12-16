# token_offset_tile_flags

检查每个 token-offset tile 是否完整、首地址对齐且逐地址连续，输出每个 tile 的标志（Triton Ascend 实现）。

## 依赖

- Atlas A3（Ascend910_9382）或 A2
- CANN 9.1.0
- Python 3.12、PyTorch、torch_npu、triton-ascend（与 CANN 9.1.0 配套的版本）

## 用法

```python
import torch
from solution import prepare, run

offsets = torch.tensor([0, 1, 2, 3], dtype=torch.int32).npu()
indptr = torch.tensor([0, 4], dtype=torch.int32).npu()
lengths = torch.tensor([4], dtype=torch.int32).npu()
tileptr = torch.tensor([0, 1], dtype=torch.int32).npu()
flags = run([offsets, indptr, lengths, tileptr], {"tile_size": 4, "max_tiles_per_seq": 1})
```

`prepare` 只校验一次并固定形状，`prepared.run()` 每次读取当前输入并返回新输出。

## 测试

```bash
python -m pytest tests/test_token_offset_tile_flags.py -q
```
