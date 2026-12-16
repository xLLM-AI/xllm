# token-offset tile 标志设计文档

## 1. 接口与用途

提供 `prepare(inputs, attributes)`、`prepared.run()` 和 `run(inputs, attributes)`，入口位于 `solution.py`。

- `inputs = [offsets, indptr, lengths, tileptr]`，均为同一 NPU 上的连续 INT32 一维张量。
- `attributes = {"tile_size": T, "max_tiles_per_seq": K}`，`1 <= T <= 4096`，`K >= 1`，不接受 bool。
- 输出为 UINT8 `[R * K]`，每次调用独立分配；`R = lengths.numel()`。

用于分页 KV Cache 的地址元数据处理，适配采用 token offset 分块访问 KV Cache 的 Qwen3、Llama 等模型推理后端。验收直接构造地址元数据，不加载模型权重。

## 2. 算法与地址推导

请求 `r` 的第 `k` 个 tile 首元素位置 `a = indptr[r] + k * T`。仅当 `(k + 1) * T <= lengths[r]` 时读取完整 tile；若 `offsets[a] % T == 0` 且所有 `j` 满足 `offsets[a + j] - offsets[a + j - 1] == 1`，则 `Y[tileptr[r] + k] = 1`，否则为 0。输入字节偏移是 `4 * (a + j)`，输出字节偏移为 `tileptr[r] + k`；每个 Tensor 的 `data_ptr()` 已包含 `storage_offset`。

Triton 网格按请求和 tile 组划分。`BLOCK` 为不小于 `T` 的最小 2 次幂，每组 tile 数为 `max(1, min(16, 4096 // BLOCK))`。核内并行比较各位置并归约不匹配数；超出 `T` 的补齐 lane 不参与判定，不完整 tile 和 padding 输出 0。连续性比较使用 `data - first` 而不是 `first + lane`，避免接近 `INT32_MAX` 时溢出。`offsets` 为空时在 NPU 上直接生成全 0 输出，避免空存储指针进入设备 gather。

## 3. 输入校验

`prepare` 一次性检查：输入个数与属性集合、属性为正整数（不接受 bool）、INT32 类型、NPU 设备、连续性、同设备、一维向量、`indptr`/`tileptr` 形状、元素数上限、`T <= 4096`、`R * K` 与 `K * T` 的 INT32 上限；随后回读一次，检查 `indptr` 首末值与非递减、`lengths` 不超过段长、tileptr 为 `[0, K, 2K, ..., R*K]`、`ceil(lengths[r] / T) <= K`、`offsets` 非负。回读只发生在 `prepare`，不计入 `prepared.run` 计时。

`prepared.run()` 每次读取当前输入内容并新分配输出；实现不缓存裸指针，`set_` 重绑定后无需重新 `prepare`。核内对 `indptr`、`lengths`、`tileptr` 做 clamp，因此 `run` 内没有 host 同步，可被 graph capture。

## 4. 流与生命周期

`run` 在调用线程当前的 NPU stream 上启动 Triton 核；不缓存 stream，也不插入设备同步。输出每次由 PyTorch 分配器新分配，旧输出不会被后续调用覆盖。调用方负责跨流生产输入、消费输出时的 `wait_stream`/event 依赖。`prepared` 持有输入张量引用直至对象释放。

## 5. 内存设计

每次 `run` 只分配输出（`R * K` 字节），核内不使用 GM 暂存，也没有中间张量；空 `offsets` 路径同样只分配全零输出。释放输出并同步后，活跃分配回到测量前水平。

## 6. 验证

910C（Ascend910_9382）/ CANN 9.1.0 实测：

- 精度：14 个正向用例与独立 CPU 整数标杆逐元素一致，覆盖 T=1/3/5/128/255/257/4096、空请求、空 offsets、段内 padding、尾 tile 与接近 `INT32_MAX` 的偏移；
- 非法输入：9 项检查均在 `prepare` 抛出 `TypeError` 或 `ValueError`；
- 性能：完整 `prepared.run`，两侧预热 50 次、交替 6 轮、每轮 200 次，末轮同步。`flags_perf_small` 208.5 -> 61.7 us，`flags_perf_large` 482.0 -> 62.7 us，非 2 幂 `T=255/257` 分别 201.0 -> 63.5 us、229.2 -> 67.8 us。
