我会按给出的源码逐段核对接口顺序、数值公式、状态与并行路径；下面的行号会按你贴出的实现从文件开头计数。没有仓库文件可供实测，所以性能和精度判断会明确区分代码可推导的问题与必须上机验证的结论。## 1. 结论摘要

**当前实现不建议直接提交 910C 正式验收。** 核心策略路径和任务书规定的调用顺序大体对齐，但有几项会直接影响验收可信度：阶段顺序没有被状态机强制；跨组 rank 一致性有缺口；910C 显存统计没有接入 NPU；门控与 RAIC 都依赖尚未证明的数值假设。性能和三项画质指标也没有足够依据从默认值推出能达标。

以下行号按你贴出的源码从文件开头计数；长源码用函数名和关键语句定位。

## 2. 严重问题

### 2.1 阶段顺序只是注释约定，没有被状态机保证

任务书要求固定执行：

```text
before_step → after_step → scheduler_step → apply_correction → verify_step
```

实现中 `verify_step()` 检查的是 step 编号、scheduler 计数和 cursor，没有检查 `apply_correction()` 是否已经执行；`scheduler_step()` 也没有阶段标记来确认 `after_step()` 已成功完成。`after_step()` 可以对同一个 step 重复调用，复用分支会重复累计积分误差。相关位置：`after_step()`、`scheduler_step()`、`apply_correction()`、`verify_step()`。

**验收风险：** 调用方集成顺序稍有偏差，或异常重试同一阶段，就可能重复累计、漏应用校正或在校正前通过 `verify_step()`。这些错误会改变采样结果，且日志不能证明调用顺序正确。

**修改建议：** 在请求状态中加入阶段枚举，例如 `BEFORE_DONE / AFTER_DONE / SCHEDULER_DONE / CORRECTION_DONE`。每个接口进入时校验前置阶段，成功后单向推进；异常路径明确失效或允许重试的范围。`verify_step()` 必须要求阶段已经到 `CORRECTION_DONE`，并在校验成功后清理本步状态。

### 2.2 多个通信组时，refresh 共识不一定传递一致

`_sync_refresh()` 对每个 group 都 allreduce 原始的 `local_refresh`：

```python
flag = torch.tensor([1 if local_refresh else 0], ...)
group.allreduce(flag)
```

即使前一个 group 的结果已经要求全局 refresh，后一个 group 仍然收到原始本地值，而不是已合并的 `any_refresh`。若 `consensus_groups` 是多个相互重叠或相连的通信组，可能出现一组内刷新、另一组内复用的分支不一致。位置：`_sync_refresh()`。

**验收风险：** 联合 DiT 含集合通信时，rank 分支不一致可能造成通信顺序错位、挂起或直接失败。这个问题不是单纯精度风险。

**修改建议：** 对组间共识采用明确的全局拓扑和传播机制。至少每轮把当前累计结果 `any_refresh` 传入后续组，并证明组拓扑能覆盖全部参与 rank；更稳妥的是在所有参与 DiT 的 rank 上做一次共同决策归约。还应同步配置 fingerprint，任务书要求各进程阈值和幂指数一致，但当前 fingerprint 只放在 context 中，没有参与共识。

### 2.3 910C 显存统计实际不会统计 NPU 已分配内存

`_device_allocated_bytes()` 只查询 MPS 和 `torch.cuda.memory_allocated()`，没有调用 `torch.npu`。在昇腾环境中，`device_allocated_bytes` 很可能记录为 `None`，无法满足任务书 3.4 对各 rank 峰值显存和请求结束活跃张量占用的记录要求。位置：`_device_allocated_bytes()`，以及 `verify_step()` 的边界记录。

**验收风险：** 无法区分 NPU 活跃张量与分配器预留空间，也无法提供任务书要求的有效显存证据。

**修改建议：** 接入目标版本 `torch_npu` 的 NPU 内存统计接口，并明确记录设备、rank、峰值和当前活跃值；同时单独记录策略缓存字节数。需要在 CANN 9.1.0 / torch_npu 2.10.0 上确认接口行为。

### 2.4 RAIC 公式和应用位置隐含“显式欧拉积分”假设

`_compute_raic()` 计算：

```python
err = acc.A - acc.B * prev.velocity - (acc.S / gap) * (vk - prev.velocity)
corr = -raic_gain * err
```

该式相当于把刷新点之间的真实速度视为端点线性插值，再以每个复用区间的 `h` 做矩形积分。随后 `apply_correction()` 在 scheduler 更新之后，直接把 `corr` 加到 latent 的生成 suffix。相关位置：`_IntegralAccumulator` 注释、`after_step()` 中的累计、`_compute_raic()`、`_add_correction()`。

这只有在 scheduler 更新与 `h * velocity` 的关系满足该假设时才有清楚的积分含义。任务书要求复用原生 scheduler，但实现没有核实 scheduler 的更新公式、阶数、内部历史状态或其 `timestep` 与提供的 `t_video/t_audio` 是否一致。若 scheduler 是多步法或有额外缩放，当前误差估计可能方向或幅度不对。

**验收风险：** 校正可能加重误差，造成 PSNR、LPIPS、SSIM 退化；即使 `raic_gain=1.0`，也不能据此认为校正是精确的。

**修改建议：** 针对 H3 实际 scheduler 写出其单步更新式，并据此推导校正量；用固定 latent/velocity 的小型数值实验验证“开启校正后终点误差下降”。如果 scheduler 的有效更新不是简单的 `h*v`，应累计 scheduler 实际积分权重或在其原生更新公式下计算校正。

## 3. 中等问题

### 3.1 频谱标准化和距离定义会丢弃幅度信息，batch 之间还会互相耦合

`spectral_probe()` 对每个 batch item 的整个 `(T,H,W)` 谱做标准化：

```python
mean = spec.mean(dim=(1, 2, 3), keepdim=True)
std = spec.std(dim=(1, 2, 3), unbiased=False, keepdim=True)
return (spec - mean) / (std + eps)
```

之后 `spectral_distance()` 对整个 tensor 求一次均值，因此 batch 维也被一起平均。位置：`spectral.py` 的 `spectral_probe()` 和 `spectral_distance()`。

这会带来两点：

1. 标准化会弱化整体谱能量变化；若 latent 的整体幅度发生变化但频谱形状近似不变，门控可能不刷新。
2. 当 batch size 大于 1 时，一个样本的突变可被其他稳定样本稀释；同一个 batch 的分支决策因此不再是每个样本独立的运行时判定。

**修改建议：** 先明确生产路径的 batch 语义。若每个 request 只包含单样本，应在接口中校验或记录这一前提；若 batch 内是多个请求，应逐样本算分并按最坏值或安全归约结果决策。可增加 RMS/总能量特征，避免只比较标准化形状。

### 3.2 谱探针的网格匹配失败会退化成持续刷新，但没有清楚暴露为请求级错误

`before_step()` 在刷新分支尝试计算探针；`spectral_probe()` 抛 `ValueError` 时把 probe 置为 `None`，之后仍可完成 DiT 并保存 anchor，但 `ref_spectrum=None` 会使下一步重新走 `cache_not_ready`。位置：`before_step()` 的 refresh 分支、`_decide()`。

**验收风险：** 若视频 suffix 行数与 `target_spatial_grid` 不符，代码可以表面正常生成，但实际接近每步完整前向，加速比很可能不达标。日志原因未明确保留“refresh probe 失败”，排查成本高。

**修改建议：** 区分可回退的单步无效探针与固定形状配置错误。行数/网格不匹配应在初始化或首步报清楚错误，或以明确的 `gate_shape` 记录并汇总探针失败次数。

### 3.3 scheduler timestep 没有和策略时间网格做一致性校验

`initialize()` 验证了两条时间网格长度和单调性；`scheduler_step()` 却直接接收外部的 `video_timestep`、`audio_timestep`，没有校验它们与 `t_video[step]`、`t_audio[step]` 对应。位置：`initialize()`、`scheduler_step()`。

**验收风险：** SGVE/RAIC 用策略时间网格算外推和积分，scheduler 却可能按另一套时间步更新。此时公式计算的步长与实际状态推进不一致，容易造成精度损失，而且 `verify_step()` 仍可能通过。

**修改建议：** 在集成层传入可比较的 scheduler 时间值，逐步校验与两条实际 solver 网格的一致性；至少把两者写入日志并对偏差报错。

### 3.4 形状校验不完整，尤其没有直接校验 latent suffix 与空间网格关系

开启路径检查 latent 是 3 维、存在 condition rows，并检查有限值；但没有在最早入口验证 `video_latent[:, cond_video:, :]` 的行数等于 `T*H*W`。也没有检查 velocity 与 latent 的 batch、dtype、device 一致性（速度形状在刷新后才查，复用速度只在 scheduler helper 中做完整形状检查）。位置：`before_step()`、`_run_dit()`、`_step_rows()`。

**验收风险：** 错误会延迟到探针或 scheduler 阶段暴露；多 rank 上暴露时机不同，可能导致一部分 rank 已进入后续通信。

**修改建议：** 在所有 rank 进入 DiT 前统一检查 suffix 行数、批次、设备和必要 dtype；把失败标为共同 refresh 或共同失败，避免局部异常打断通信序列。

### 3.5 RAIC 只在 `pending_state_valid` 时计算，单次刷新失败会让该段误差被丢弃

若本步 latent 状态无效，代码会清空 cache 并执行完整前向；该步之后不会用之前的累计误差做 RAIC。对无效 latent 这样处理是合理的，但它意味着“完整刷新必然校正复用段”并不成立。正常情况下，`_compute_raic()` 也可因 gap、shape 或安全界限返回 `None`，而日志只记录 `raic_valid=False`，不记录具体失败原因。

**修改建议：** 为 RAIC 失败记录具体原因，区分“无复用段”“时间间隔无效”“shape 不一致”“安全界限拒绝”。验收报告需要能说明校正覆盖率和跳过原因。

### 3.6 时间网格允许重复时间点，且没有显式验证方向/末端语义

`_validate_time_grid()` 只拒绝方向混合，不拒绝相邻相等值；`time_epsilon` 只在 SGVE/RAIC 部分检查。末端点 `t[num_steps]` 被保存但没有用于 scheduler 一致性检查。位置：`_validate_time_grid()`、`_estimate_stream()`、`_compute_raic()`。

**验收风险：** 重复时间点会导致零步长；策略仍计入 reuse 次数，但没有实际积分贡献。若真实 H3 网格有特殊 terminal time，代码也没有验证与实际 solver 约定一致。

**修改建议：** 除非 H3 明确允许零步长，否则初始化时拒绝绝对值不大于 epsilon 的步长；允许时则在日志中标记并明确其对外推、累计、计数的处理。核对 terminal time 与实际 scheduler 的约定。

### 3.7 异常退出依赖调用方执行 `reset()`

`reset()` 本身是幂等的，但实现没有把单步异常自动转换为 cache 失效状态；例如 DiT、scheduler 或 correction 过程中抛异常后，若请求对象被复用而调用方没有正确 reset，状态可能残留。`__exit__()` 只能覆盖使用 context manager 的调用方。

**修改建议：** 在 xLLM 集成入口用 `try/finally` 保证 reset；同时异常时将当前 step 标记为不可继续，要求 reset 后才允许重新初始化或继续。

## 4. 轻微问题

### 4.1 `threshold` 的距离量纲没有校准依据

`threshold=0.3`、`power=3.0` 在配置校验上合理，但标准化谱上的 L3 距离没有从任务书推导出 0.3 这一阈值。`power=3` 也会比低阶范数更强调少数较大差异点，可能让局部频谱扰动频繁触发刷新。

**修改建议：** 用任务书固定的 50 条及其实际 latent 轨迹统计 gate score 分布、refresh 比例和质量指标；不要只凭默认值认定阈值合适。

### 4.2 `max_extrapolation_ratio=4.0` 不是稳定性保证

`_estimate_stream()` 限制相对外推比例，但没有把估计误差与刷新间隔、速度曲率或 latent 变化关联起来。相邻两个真实速度给出的线性外推在快速运动、镜头切换时仍可能偏离很大；上界 4 只是防止过远外推，不代表 4 倍区间内可信。

**修改建议：** 统计不同外推比例下的速度误差、画质指标和刷新率；必要时把该上限按风险收紧，并与频谱分数共同决定是否复用。

### 4.3 `cache_bytes()` 与 `active_tensor_bytes()` 不是完整设备内存指标

这两个函数从 Python 对象可达张量统计 storage；它们不等于 NPU allocator 的活跃内存或峰值显存，也不包括不可从状态对象访问的临时工作区。`reset()` 后 `summary()` 返回 `initialized=False`，不会提供结束后的残留活跃张量证据。

**修改建议：** 保留对象级缓存统计，同时在请求开始/结束采集 NPU allocator 数据，并把请求结束后的指标写入独立日志，不要只依赖 `summary()`。

### 4.4 关闭加速仍要求传入 `dit_fn`，并创建请求状态对象

关闭路径没有创建算法 anchors 和 accum，符合“关闭时不分配算法缓存”；但 `before_step()` 仍要求 `dit_fn`，并且仍要初始化策略对象和通用状态。这不必然违反任务书，不过集成方需确保原生路径调用语义完全一致、没有重复包裹或额外 tensor 分配。

## 5. 对三部件和接口的逐项判断

1. **频谱门控：部分一致。** 只处理视频生成 suffix，刷新/复用决策来自运行时状态，符合不按 prompt 或样本编号预设分支的要求。问题在于标准化丢失整体幅度信息、batch 分数聚合，以及网格错误可静默变成连续刷新。
2. **完整前向：基本一致。** 只在刷新分支调用 `dit_fn`；真实 velocity 才进入 anchors；估计值没有写入真实历史。速度 shape 和 finite 检查存在，但不够早、也没有完整 device/dtype 检查。
3. **SGVE：实现了一个明确版本，但不是天然可靠的估计。** 使用两个真实刷新 anchor 做线性速度外推，分别用两路时间。历史不足、时间差无效、估计非有限时回退完整前向。缺少与真实 scheduler 更新公式对齐的证明。
4. **RAIC：有一套可读的积分误差公式，但其成立条件未验证。** 只修正生成 suffix，条件行保持不变；校正在 scheduler 更新后执行，且清空累计器的机制存在。关键缺陷是公式默认积分模型与 scheduler 关系未确认，此外校正跳过原因不透明。
5. **阶段接口：名义顺序符合，执行顺序未被强制。** `verify_step()` 主要核对步号，不足以证明阶段调用顺序和 correction 已执行。
6. **并行同步：单组场景有 refresh OR 归约；多组场景有共识传播缺陷。** 配置相同也未通过 fingerprint 实际校验。
7. **采样推进：复用分支仍返回估计速度并调用两个 scheduler，符合不得跳过更新区间的要求。** 但 scheduler 的 timestep 未和策略时间网格校验。
8. **资源生命周期：提供 reset 和 cache 清理。** 但异常清理依赖集成方，且 910C NPU 内存统计缺失。

## 6. 默认参数与验收目标判断

- `0.3 / 3.0`：没有可从源码证明其能达到目标的依据；阈值是否合适取决于实际 gate score 分布和 refresh 频率。
- `raic_gain=1.0`：是未经验证的全量校正。由于校正模型和 scheduler 更新式未证明一致，不能据此认为 1.0 合理。
- `max_extrapolation_ratio=4.0`：允许较长外推，可能增加估计误差；它也不能保证质量达标。
- **2.1× 加速：无法从代码推出。** 总时间包含门控 DCT、跨 rank 通信、缓存、scheduler 和校正。若门控频繁刷新或 DCT 探针耗时高，无法达标。任务书要求按请求的最大 rank 耗时计时，现有实现没有完整提供该测量闭环。
- **PSNR > 25.4、LPIPS < 0.12、SSIM > 0.84：无法从代码推出。** 指标受实际模型、scheduler、提示词、种子、初始噪声、gate 行为和 RAIC 影响。实现没有给出 50 条的逐样本结果、汇总结果或对应日志。

## 7. 提交 910C 验收前的最低修正与证据

1. 给阶段接口加严格状态机，验证重复调用、错序调用、取消和异常后重入。
2. 修复多通信组共识传播，并在请求启动时验证所有参与 rank 的配置 fingerprint 一致。
3. 加入 `torch_npu` 内存采集，形成请求级开始、峰值、结束活跃张量和缓存记录。
4. 针对 H3 实际 scheduler 推导并验证 RAIC；至少提供校正前后终点误差的数值实验。
5. 核实 `target_spatial_grid`、condition rows、