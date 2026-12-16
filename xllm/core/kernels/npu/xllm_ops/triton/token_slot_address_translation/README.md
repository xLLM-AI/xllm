# token_slot_address_translation

把紧凑的 token slot 号翻译成扁平化的分页 KV Cache 物理地址（Triton Ascend 实现）。

## 依赖

- Atlas A3（Ascend910_9382）或 A2
- CANN 9.1.0
- Python 3.12、PyTorch、torch_npu、triton-ascend（与 CANN 9.1.0 配套的版本）

## 用法

```python
import torch
from solution import prepare, run

slots = torch.tensor([0, 3, -1], dtype=torch.int32).npu()
mapping = torch.arange(16, dtype=torch.int32).npu()
out = run([slots, mapping], {"block_size": 4})
```

`prepare` 只校验一次并固定形状，`prepared.run()` 每次读取当前输入并返回新输出。

## 测试

```bash
python -m pytest tests/test_token_slot_address_translation.py -q
```
