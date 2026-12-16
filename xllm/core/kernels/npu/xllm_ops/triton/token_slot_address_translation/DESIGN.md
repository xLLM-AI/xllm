# token slot 地址翻译设计文档

## 1. 接口与用途

提供 `prepare(inputs, attributes)`、`prepared.run()` 和 `run(inputs, attributes)`，入口位于 `solution.py`。

- `inputs = [slots, mapping]`，均为连续的 NPU INT32 张量；`slots` 为一维 `[N]`，`mapping` 为 `[B]` 或 `[L, B]`。
- `attributes = {"block_size": S}`，`S` 为 `[1, INT32_MAX]` 的整数。
- 输出为 INT32：单层 `[N]`，多层 `[L, N]`，每次调用独立分配。

用于分页 KV Cache 的地址元数据处理：把紧凑的 slot 号翻译成扁平化的物理页地址，供缓存迁移、前缀缓存记账与校验路径使用。验收直接构造地址元数据，不加载模型权重。

## 2. 算法与地址推导

对非负 slot `s`：逻辑页 `q = s // S`，页内偏移 `t = s % S`，输出 `Y[l, i] = M[l, q] * S + t`；负 slot 表示空页，输出 `-1`。以上偏移均以元素计，字节地址为 `data_ptr() + 4 * 偏移`；`data_ptr()` 已包含 `storage_offset`。

两条精确路径，按 `S` 是否为 2 的幂在**执行前**选择，两条路径都有独立用例覆盖：

1. `S` 为 2 的幂：`q = s >> log2(S)`、`t = s & (S-1)`。`N * L < 32768` 时使用融合 Triton 核（一次搬入 `S` 个偏移并做本地计算）；更大时先用一个 kernel 生成 INT64 逻辑页索引，再由原生 `index_select` 查表，最后乘加低位的页内偏移并屏蔽负值。
2. `S` 非 2 的幂：使用 INT64 整除与取余（`torch.div`/`%`）后再查表。910B/910C 的 Triton 后端对 INT32 有符号除法会走浮点近似，接近 `INT32_MAX` 时结果不精确，因此这条路径不使用 Triton 除法。

数值边界：`M * S + S - 1 <= INT32_MAX` 在 `prepare` 阶段校验，保证 `q * S + t` 不会溢出 INT32；`slots` 与 `mapping` 的元素数不超过 `INT32_MAX`；核内指针偏移使用 INT64。

## 3. 输入校验

`prepare` 一次性检查：输入个数与属性集合、INT32 类型、NPU 设备、**ND 存储格式**（`torch_npu.get_npu_format`，非 ND 直接拒绝并指明参数名，不静默转换）、连续性、同设备、`slots` 维数、`mapping` 维数与 `B >= 1`、`L >= 1`、元素数上限、`M * S + S - 1` 范围；随后回读一次，检查 `mapping` 非负且每个非负 slot 的逻辑页 `< B`。回读只发生在 `prepare`，不计入 `prepared.run` 计时。

`prepared.run()` 每次读取当前输入内容并新分配输出；`set_` 重绑定后无需重新 `prepare`，因为核只持有张量对象，不缓存裸指针。

## 4. 流与生命周期

`run` 在调用线程当前的 NPU stream 上启动 Triton 核；不缓存 stream，也不插入设备同步。输出每次由 PyTorch 分配器新分配，旧输出不会被后续调用覆盖。调用方负责跨流生产输入、消费输出时的 `wait_stream`/event 依赖。`prepared` 持有输入张量引用直到对象释放。

## 5. 内存设计

小形状（`N * L < 32768`）只分配输出；大形状额外分配 `N` 个 INT64 逻辑页索引，`index_select` 的内部临时区由原生算子决定并计入当次峰值。核内不使用 GM 暂存。释放输出并同步后，活跃分配回到测量前水平。

## 6. 验证

- 精度：与独立 CPU 整数标杆逐元素比较，覆盖单层/多层、`S = 1/4/16/17/32/128`、空 slots、`mapping` 取到 `INT32_MAX`、负 slot、输入不变、输出独立存储。
- 非法输入：输入个数、未知属性、`block_size` 为 0/负/bool、CPU 张量、int64/float32、非连续、`mapping` 含负值、slot 逻辑页越界，均抛出 `TypeError` 或 `ValueError`。
- 性能：完整 `prepared.run`，两侧预热 50 次、交替 6 轮、每轮 200 次，轮末同步。