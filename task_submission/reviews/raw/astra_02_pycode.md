我会基于你贴出的实现逐段定位问题；先检查工作区是否有对应源码，以便给出可点击的真实行号。若没有，就按片段对应结构标注函数/字段和原文依据，避免假装知道仓库路径。## 结论

这份实现有几处会影响正确性和多 rank 可运行性的缺陷。最高优先级是：多 rank 配置不一致时可能挂起或产生不同策略状态；scheduler 的部分失败会留下已前进的半步状态；输入校验会静默改写时间网格和形状参数。910C 上还要重点处理设备侧内存统计缺失、逐步同步和频繁分配。

你贴出的片段没有行号，我不虚构行号；下面用文件名和函数／字段定位，需结合仓库中的实际文件补行号。

## 严重级别：高

| 文件位置 | 现象 | 为什么错 | 建议修法 |
|---|---|---|---|
| `strategy.py`：`initialize()`、`_sync_refresh()` | 没有跨 rank 校验 `enabled`、配置 fingerprint、时间网格、condition rows、target grid，也没有验证 `consensus_groups` 与 `world_size` 一致。 | 一边 `enabled=True`、另一边 `False` 时，启用方进入 collective、禁用方跳过，可能永久挂起。其他配置不同也可能让 rank 对同一请求用不同门限或网格。`AccelerationConfig.fingerprint()` 有实现，但未用于 rank 一致性检查。 | initialize 时对必要配置做 allgather 并拒绝不一致；至少校验 `enabled`、fingerprint、步数和组大小。确保各 rank 必定按相同顺序调用 collective。 |
| `strategy.py`：`scheduler_step()` | 先执行视频 scheduler，再执行音频 scheduler；若音频 scheduler 抛异常，视频 scheduler 已推进，策略 cursor 尚未推进。 | 重试会再次推进视频 scheduler，形成视频／音频错步；当前异常路径没有回滚或使 request 进入明确的失败状态。 | 把 scheduler 更新视为不可重试的事务：捕获任一侧失败后将 request 标记为不可继续，并要求重置；或先验证两侧输入与 scheduler 状态，再执行，保证调用方不会误重试。 |
| `strategy.py`：`_validate_time_grid()` | 只拒绝正负方向混合，不拒绝重复时间点；且允许全程相等。 | 对重复点，SGVE／RAIC 的时间间隔会退化，某些步骤的 `h=0` 却仍增加 reuse count。全相等网格也能通过初始化，随后始终不具备有效 solver 进展。 | 要求网格严格单调，或明确规定允许零步长并跳过该步的计数、估计和 RAIC 累积。 |
| `strategy.py`：`initialize()` 的 `condition_rows`、`target_spatial_grid` 转换 | 对序列元素直接 `int(v)`，会把 `1.9` 截断成 `1`，也会把布尔值变成整数。 | 参数错误会被静默改成另一个合法配置，可能导致 suffix 切片和谱网格错位。 | 先严格验证每个元素是非布尔整数，再转换；对浮点数和布尔值报 `ConfigError`。 |
| `strategy.py`：`before_step()`、`_decide()` | latent 行数与配置 grid 不匹配时，首步仍会跑 DiT、保存 anchor；之后每步 `spectral_probe()` 报 `gate_shape` 并强制 refresh。 | 这种输入错误被降级成“永远不加速”，还保留一份无法用于 gate 的 cache，日志也会把它表现成正常策略行为。 | 在首次 refresh 前验证 generated video rows 与 `target_spatial_grid` 一致；不一致时明确报错或禁用该 request，并记录诊断原因。 |
| `strategy.py`：`verify_step()`、`log_sink` 调用 | `log_sink(record)` 在 `next_step` 增加和清理 pending 状态之前调用；sink 抛异常时，scheduler 已经推进，但策略仍认为这一步未完成。 | 调用方重试 `verify_step()` 会重复写日志；若重跑整个 step，还可能二次推进 scheduler。 | 先完成内部状态提交，再调用外部 sink；sink 异常单独记录或吞入并报告，不应让策略停留在半提交状态。 |
| `strategy.py`：`_run_dit()`、`after_step()` | 对 NPU 张量执行 `torch.isfinite(...).all()` 并在 Python 条件中判断；`after_step()` 又重复检查 velocity。 | 这会让设备端检查结果回传主机并形成同步点。真实 H3 大张量下，每次 refresh 增加额外同步；NPU 上延迟更明显。 | 合并重复检查；把有限值检查做成可配置的诊断路径，或用支持的设备端校验／异步错误标记方式，避免每次 refresh 都强制同步。 |

## 严重级别：中

| 文件位置 | 现象 | 为什么错 | 建议修法 |
|---|---|---|---|
| `strategy.py`：`StepDecision`、`after_step()` | `StepDecision` 是可变 dataclass。`after_step()` 只确认对象 identity，没有确认调用方未改写 `branch`、`step` 以外的字段或 velocity。 | 外部改写 `branch` 可改变状态机路径；改写 velocity 可让 scheduler 使用未经检查的结果。接口把策略内部决定暴露成可变对象。 | 将 `StepDecision` 设为 `frozen=True`；或在 state 中保存不可变的内部决策副本，并在 `after_step()` 使用副本。 |
| `strategy.py`：`_invalidate_cache()` | 清空 anchors、spectrum、accumulator，但不清 `pending_probe`、`pending_anchor_state`、`pending_estimate` 等 scratch。 | 异常路径可能使大张量继续被引用，增加 cache / active tensor 统计并延长显存占用；重试前也可能保留陈旧暂存状态。 | cache 失效时一并清空所有与旧状态有关的 pending 字段；对异常出口也统一调用清理。 |
| `strategy.py`：`initialize()` | 重新初始化时没有先明确结束旧 request；新配置校验失败发生在赋值前，旧 request 仍保持 initialized。 | 调用方若把一次失败的 reinitialize 当作旧 request 已结束，后续可能继续使用旧状态；旧状态可能继续持有大张量。 | 定义并实现明确语义：要么校验成功后原子替换并说明失败保留旧 request，要么一进入 reinitialize 就先 reset。建议用测试锁定该语义。 |
| `strategy.py`：`_pad_reused_velocity()`、`scheduler_step()` | reuse velocity 在 suffix 上是 FP32，refresh velocity 保留 DiT 输出 dtype；scheduler 收到的输入 dtype 因分支不同而变化。 | 如果真实 scheduler 对 dtype 有约束，或采用不同精度路径，refresh 与 reuse 的数值行为会不一致；910C 的 BF16 路径尤其需要确认。 | 明确 scheduler 输入 dtype 契约；reuse 输出转换到 refresh velocity 的 dtype，并检查设备、dtype、shape 均一致。增加 BF16／FP16 对接覆盖。 |
| `spectral.py`：`dct_matrix()`、`spectral_probe()` | DCT 矩阵缓存只在 CPU，调用时每次 `.to(device)`；每次 probe 还构造多个 FP32 中间张量。 | refresh 时重复搬运基矩阵并创建大中间量，增加 NPU 分配和带宽开销；高分辨率 H3 生成行数下峰值显存可明显放大。 | 按设备缓存矩阵；评估低峰值实现或分块变换；测量目标 grid 下的峰值显存和算子支持情况。 |
| `strategy.py`：`_device_allocated_bytes()` | 只检查 MPS 和 CUDA，没有 Ascend / NPU 分支。 | 910C 日志中的 `device_allocated_bytes` 会是 `None`，无法用于验收或定位算法缓存与设备显存变化。 | 增加 CANN 对应的 NPU 已分配显存统计；字段不可用时在日志 schema 中写明统计来源或“不支持”，避免看起来像漏采。 |
| `strategy.py`：`verify_step()` | 日志中的 `rss_bytes` 来自 `ru_maxrss`，是进程生命周期峰值，不是当前 RSS；字段名容易被误读成当前内存。 | 不能用它判断 reset 后是否释放内存，也无法观察 request 期间实时增长。 | 改为明确标注 `max_rss_bytes`，或使用当前 RSS 采样，并分别记录算法 cache 字节数。 |
| `strategy.py`：`verify_step()`、`export_jsonl()` | 对当前代码路径而言，`score` 非有限时会转成 `None`，其他日志数值大多有前置有限性检查；但没有统一的 JSON 严格校验。 | 当前未看到稳定地产生 NaN 的路径，但 `json.dumps` 默认会写出非标准 JSON 的 `NaN`／`Infinity`，例如未来新增字段或异常数值时会悄悄污染日志。 | 导出时使用 `allow_nan=False` 并先将非有限数值转为 `None` 或明确错误；给日志 schema 做集中清洗。 |
| `strategy.py`：`cache_bytes()` | 对各个字段分别调用 `tensor_bytes()`，不同字段若共享同一 storage，会被重复计数。 | 指标可能高估算法 cache，尤其 pending 字段与其他缓存有视图或共享 storage 时。 | 对整个待统计对象做一次全局 storage 去重，而不是逐字段累加。 |
| `parallel.py`：`_Hub.allreduce_sum()` | `sum(item.clone() for item in self._slots if item is not None)` 忽略缺失 slot。 | 正常同步时 slot 应齐全；若某 rank 异常退出或 collective 调用顺序错乱，缺 slot 不会明确报错，可能产生误导性结果或卡在 barrier。 | 检查所有 rank slot 均已提交；collective 失败时设置超时和可诊断错误，避免无限等待。 |

## 测试盲区

现有 36 条通过说明基本路径覆盖不错，但没有覆盖下面这些高风险边界；测试名称清单本身无法证明这些行为已被验证：

- **多 rank 初始化一致性**：配置 fingerprint 不同、`enabled` 不同、world size 与 group size 不同、一个 rank 在 collective 前抛异常。重点位置：`strategy.py: initialize()`、`_sync_refresh()`，`parallel.py: _Hub`。
- **scheduler 部分失败**：视频 step 成功、音频 step 抛异常；scheduler 返回错误 shape；外部 scheduler 的 `step_index` 初值非零。重点位置：`scheduler_step()`、`_step_rows()`。
- **退化时间网格**：全相等、重复点、仅某一步为零、极小间隔，以及正向／反向时间网格。重点位置：`_validate_time_grid()`、`_estimate_stream()`、`_compute_raic()`。
- **910C dtype／设备组合**：BF16 latent、FP16 latent、velocity dtype 与 latent 不同、DCT 矩阵设备搬运、NPU 不支持的算子路径。重点位置：`spectral.py`、`_pad_reused_velocity()`、`scheduler_step()`。
- **shape 错配**：grid 与 suffix 行数不匹配、condition rows 超过 latent 行数、DiT 返回不同设备或不同 dtype 的 velocity。重点位置：`before_step()`、`_run_dit()`。
- **异常恢复**：`dit_fn` 抛错、`log_sink` 抛错、`apply_correction` 中第二模态失败、scheduler 失败后再次调用。重点位置：生命周期和各阶段状态提交路径。
- **日志边界**：非有限字段、sink 修改传入 record、导出严格 JSON、`log_steps=False` 时 sink 是否仍应收到数据。重点位置：`verify_step()`、`export_jsonl()`。
- **累计请求结束**：未跑满 `num_steps` 就 reset 或重新 initialize；同一实例连续处理请求时旧缓存和旧日志是否完全释放。重点位置：`reset()`、`initialize()`。

## 性能风险

- 每次 refresh 在 `_run_dit()` 和 `after_step()` 对全量 velocity 做有限性检查，产生额外 NPU 同步。
- 每个启用步骤都会检查全量 latent 的有限性；如果 `torch.isfinite(...).all()` 触发主机等待，gate 本身可能引入高频同步。
- 谱 gate 每次 probe 都执行多次 DCT 和 FP32 中间张量分配；刷新时再计算一遍 probe。应测量真实 grid 下的延迟与峰值显存。
- `spectral_distance()`、估计边界和 RAIC 安全边界中的 `.item()` 会把设备标量取回主机；每次 reuse 也可能形成同步点。
- `verify_step()` 的日志字段构造和字典操作每步执行；内存采样只在首尾执行是合理的，但逐步日志默认开启，真实长请求会产生 Python 和 I/O 压力。
- `_dct_matrix_cached()` 只缓存 CPU 基矩阵，NPU 上每次变换都可能重复搬运矩阵。

## Top 5 必改项

1. **多 rank 配置一致性和 collective 防挂起**：校验 `enabled`、config fingerprint、步数、组大小，并确保所有 rank 调用相同 collective。
2. **scheduler 异常后的状态一致性**：避免视频／音频只推进一侧后仍允许重试；明确 request 失败状态。
3. **严格验证 solver 时间网格**：拒绝不支持的重复／全相等时间点，或完整定义零步长行为。
4. **严格验证初始化形状与整数参数**：防止网格错配和浮点／布尔值被静默截断。
5. **为 910C 控制同步与显存开销**：减少全量 `.all()`／`.item()` 同步，缓存设备 DCT 基矩阵，并补上 NPU 显存统计。