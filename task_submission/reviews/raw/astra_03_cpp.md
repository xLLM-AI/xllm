我会按你给出的 diff 做审查。任务书里的自验要求不等于本次要求我运行测试，所以以下以代码路径和可见依据判定；我会把能从代码确定的问题与需要真机/整仓验证的风险分开。我先确认工作区里是否有对应仓库文件，以便给出准确行号；若没有，我会用 diff 中可唯一定位的函数名和代码片段作引用。## 结论

**当前实现不建议直接上 910C 做正式验收。** 有一项确定的并行一致性缺陷：多组 `sp/cfg` 集合通信不能保证把刷新决策传播到所有相关 rank。另有集成构建、时间网格语义、scheduler/condition 行行为等问题需要先在完整 xLLM 环境确认。

代码片段没有带行号，下面用函数名和原文片段定位。

## P0：上机前必须修复或确认

### 1. 多组 allreduce 不会传播已同步出的刷新决策

`sync_refresh()` 对每个 group 都归约原始 `local_refresh`：

```cpp
const int64_t sum = group.allreduce_sum(local_refresh ? 1 : 0);
if (sum > 0) {
  any_refresh = true;
}
```

但下一组仍收到 `local_refresh`，而不是更新后的 `any_refresh`。因此，决策只能在各单独 group 内传播，不能沿重叠 group 的连接关系继续传播。

例如 rank A 在 `sp_group` 中触发 refresh，rank B 同组后也应 refresh；若 B 所在 `cfg_group` 与另一组 rank 相连，第二次 allreduce 仍归约 B 原始的 reuse 标志，刷新可能到不了另一侧。不同 rank 随后可能在 DiT 集合通信处走不同分支，存在死锁或通信顺序错位风险。

**修复方向：**按 rank 拓扑做真正的全局决策传播，或在任务要求的完整一致性域上执行一个能覆盖所有相关 rank 的 collective。不能只对多个 group 分别归约同一个局部标志。

### 2. 多请求并发时，collective 顺序没有保护

策略对象是 `run_diffusion_accel_loop()` 的局部变量，缓存本身按调用隔离；但 `sp_group_`、`cfg_group_` 的 allreduce 会在每个请求的每个采样步执行。代码没有请求级 collective 序列化或跨 rank 请求配对机制。若同一进程并发处理请求，不同 rank 上请求调度次序不同，collective 可能匹配到不同请求。

原文依据：pipeline 每次调用都新建局部 `DiffusionAccelerationStrategy`，而 `sync_refresh()` 每步同步；`make_diffusion_accel_consensus_group()` 捕获共享的 `ProcessGroup*`。

**上机前必须确认：**xLLM 当前 pipeline 调度是否保证这些 group 上的请求 collective 严格同序。若不能保证，应增加与运行时调度一致的串行化/请求配对机制。仅用原子 request counter 生成 ID 不能解决跨 rank 调度不同步。

### 3. pipeline 改动未整仓编译，多个接入 API 尚无证据

已知 `pipeline_minimax_h3.h` 尚未在完整 vcpkg 环境整编。当前材料不能确认以下代码与 v0.12.0 的实际接口相容：

```cpp
context.get_parallel_args().dit_sp_group_
context.get_parallel_args().dit_cfg_group_
group->device()
group->allreduce(flag)
```

也不能确认 `transformer_->forward()` 返回的 `prediction.sample` / `audio_sample` 与输入 rows 完全同形。策略的 `run_dit()` 和 `after_step()` 都要求速度是完整 `[B, rows, C]` 形状；若原生输出是 suffix-only，当前接入会抛 `InvalidVelocityError`。

**上机前必须完成完整构建，并用真实 pipeline 验证这几个 API、预测张量形状及 group 参与范围。** 目前的独立模块编译运行不能覆盖这些集成问题。

## P1：算法与集成正确性风险

### 4. terminal 时间点硬编码为 1，必须核对实际 solver 时间坐标

`diffusion_accel_time_grid()` 把 scheduler 的 `N` 个时间点拼上 `1`：

```cpp
// terminal grid point is t_N = 1 - sigma_N = 1
torch::Tensor terminal = torch::ones({1}, scheduler_timesteps.options());
return torch::cat({scheduler_timesteps, terminal}, 0);
```

这只有在 `scheduler_.timesteps()` / `audio_scheduler_.timesteps()` 本身已是任务书要求的 `t=1-σ`，且终点确实为 1 时才正确。任务书要求保留两路各自实际 solver 时间网格；这段代码没有从 scheduler 读取 terminal sigma，也没有验证方向和端点。

错误的时间坐标会进入 SGVE 的外推比、RAIC 积分跨度和日志。**必须在目标版本 scheduler 的构造路径核对 timestep 单位、顺序和终点；不能只凭注释确认。**

### 5. `verify_step()` 没有验证 `apply_correction()` 已执行

接口约定要求 `scheduler_step → apply_correction → verify_step`。当前 `verify_step()` 检查 scheduler counter、cursor 和 pending decision，但不检查 correction 是否已消费，也不检查 apply 阶段是否执行。若未来接入漏掉 `apply_correction()`，verify 仍可能通过，RAIC correction 会在下一步被清掉或延后丢失。

当前 pipeline 顺序确实调用了 `apply_correction()`，所以这是接口防错缺失；建议增加阶段状态校验，避免后续接入绕过规定顺序。

### 6. 原生路径主体看起来未改，但外围行为仍有改动

`else` 分支中的原生采样循环与给出的旧循环内容一致：仍按同一 timestep 构造 layout、调用 transformer，再分别调用两个 scheduler。就展示的循环体而言，**没有看到原生算法路径被改写**。

不过，pipeline 现在在进入循环前始终调用 `resolve_diffusion_accel_config()`，读取全局配置；只有 enabled 时才建立策略。关闭时没有算法缓存分配，符合要求。要确认“外部行为不变”，仍需整仓构建并比较关闭开关时的输出/调用路径，尤其是 `DiTConfig` 全局读取是否会影响配置初始化顺序。

### 7. 条件行处理依赖 `prediction.*` 包含完整 rows

reuse 速度通过 `pad_reused_velocity()` 给条件前缀补零；scheduler 只把 suffix 交给 scheduler，保留条件前缀：

```cpp
torch::Tensor gen = rows.slice(1, cond);
torch::Tensor pred = velocity.slice(1, cond);
...
return torch::cat({rows.slice(1, 0, cond), next_gen}, 1);
```

这个逻辑与“条件行不修改”一致，前提是 refresh 时 transformer 返回全 rows 速度，且 scheduler 原生路径对 `prediction.sample` 的含义也是完整 rows。策略明确拒绝 suffix-only 速度。需要用真实 MiniMax-H3 layout 验证两路条件行数、预测 shape 和 scheduler 语义。

### 8. `cache_bytes()` 不是完整或精确的缓存占用

它只汇总部分 tensor 的 `numel * element_size`。例如遗漏了 `pending_decision_` 中 refresh 速度 tensor 的引用，也不计时间向量、容器和 allocator 实际占用；同一 storage 被多个 Tensor handle 引用时也可能重复计数。它适合作为部分逻辑张量字节数，不能直接当作真实缓存或显存占用验收数据。

另外 `summary()` 返回当前 cache 字节数，但 pipeline 随后立即 `reset()`；当前日志是在 reset 前打印，时机是对的。

### 9. RAIC 公式与状态更新需要用独立数值用例核验

代码采用：

```cpp
err = acc.A - acc.B * prev.velocity -
      (acc.S / gap) * (vk - prev.velocity);
corr = -cfg_.raic_gain * err;
```

并在 scheduler 更新后把 correction 加到生成 suffix。代码能看出“复用区间累计估计积分”与“端点线性插值积分”作差，再反向校正的意图；但当前材料没有任务书中对应公式，也没有数值推导或参考实现，不能据此确认符号、积分方向及 correction 应施加的位置完全正确。需要用正向和反向时间网格、连续复用后刷新等独立小例子核对。

## P2：明确缺陷与维护问题

### 10. 时间网格验证不足

`to_host()` 会 flatten 任意维度输入，错误信息声称要求 1-D，但代码没有检查 `tensor.dim() == 1`。同时允许重复时间点；后续 SGVE/RAIC 会在局部判断时间间隔异常并回退，但初始化没有明确拒绝或解释这种网格。

### 11. `cache_bytes()` 与 request reset 的语义不完整

`reset_runtime_state()` 清理 anchors、pending tensor 和计数器，但没有清空 `t_video_`、`t_audio_`、`consensus_groups_`、request ID。局部策略析构会释放它们，因此 pipeline 正常退出时通常不构成长期泄漏；但显式 `reset()` 后复用同一策略对象时，仍持有请求相关向量和 group 回调，和“reset 清除状态/临时资源”的接口描述不完全一致。

### 12. 配置接入整体一致，但验证行为有边界

给出的 `global_flags.h`、`dit_config.h/.cpp` 中 flag 名、默认值及 from_flags/from_json/JSON 输出对应一致：

- enabled：`false`
- threshold：`0.3`
- power：`3.0`
- raic_gain：`1.0`
- log_steps：`false`

默认关闭，其他 pipeline 不会进入 H3 加速循环。`Config::validate()` 对 threshold、power、gain 做了有限值检查。`time_epsilon` 和 `eps` 检查正值，但未显式检查有限值；正无穷会通过。应补有限值验证。JSON 配置进入后，策略只在 H3 enabled 分支实际初始化，正常关闭路径不会因这些参数触发策略验证。

## 910C 真机必须检查

以下事项不能靠独立模块编译或普通 CPU 环境确认：

- 完整 vcpkg / xLLM v0.12.0 构建通过，确认 ProcessGroup API 和新增成员可编译。
- 实际 transformer 输出 shape、两路 condition rows、scheduler 输入输出 dtype/device 与原生路径一致。
- `scheduler.timesteps()` 的真实单位、方向和终点；确认追加 `1` 符合两路真实 solver 网格。
- 910C 上 DCT probe 的算子支持、数值、设备拷贝和每步开销；当前每步会构建多个 DCT basis 并做多次矩阵乘法。
- sp/cfg/TP rank 拓扑下的决策一致性、collective 顺序和并发请求行为。
- 关闭开关时的原生回归；开启时的音视频完整性、异常退出释放、峰值显存及完整验收指标。
- RAIC 在长复用段、不同时间方向及连续 refresh 情况下的数值稳定性。

**建议先处理 P0 的决策传播和请求 collective 顺序，再整仓编译；时间网格与速度 shape 核实后再安排 910C 验收跑数。**