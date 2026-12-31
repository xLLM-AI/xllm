# 独立盲审：diffusion_accel 代码与接口

审计人：独立盲审子任务（未阅读 reviews/ 下任何已有评审，避免锚定）。
审计时间：2026-12-31 22:10–22:35，UTC+8。
被审对象：`diffusion_accel/` 包、`tests/`、`scripts/cpp_check/`、xllm 仓库 `xllm/core/framework/diffusion_accel/diffusion_accel.h` 及 `pipeline_minimax_h3.h`、`dit_config.{h,cpp}`、`global_flags.h` 的改动。
版本基线：xllm 分支 `feat/diffusion-accel-h3`，提交 `d238a2f0abc7b1f17b60062cae97e8d3e4e677ab`（基线 `a5576fc`，v0.12.0）。审的是该提交内容，不是随时可能变动的工作树。`diffusion_accel.h` sha256 `e7fa0695ebc7e36678c3b5f7968267080ce24fb7fa7a99a2625f66e14ab48018`，`pipeline_minimax_h3.h` sha256 `7887cdb4ad3db2e3698c246863f596f9948dc8a344473d103c8511d1c9984bea`。
本机环境：macOS arm64，无 Ascend 910C、无 CANN/torch_npu、无 MiniMax-H3 权重；Python 3.14.7 + torch 2.10.0 + pytest（注意任务书环境是 Python 3.11.15 + PyTorch 2.10.0 + torch_npu 2.10.0，Python 小版本不一致）。

## 1. 复验命令与实测结果

1) `.venv/bin/python -m pytest tests -q`：39 passed in 0.33s，退出码 0。
2) 按 `docs/02_自验方案与用例清单.md` 第 1 节命令用 clang++ 重新编译 `scripts/cpp_check/check_diffusion_accel.cpp`（编译产物放 `/tmp/blind_audit_cpp`，未覆盖工程内文件）：编译退出码 0；运行输出 `dit_calls=7 refresh=7 reuse=42 raic=5 cache_bytes=41984` 与 `CPP_SYNTAX_AND_BEHAVIOR_OK`，退出码 0。另加 `-Wall -Wextra -fsyntax-only` 复核，零告警。
3) 自写数值探针（真实 MiniMaxH3FlowScheduler，video shift 12.0、audio shift 7.0，49 步，patch 网格 4×8×8、通道 8、音频 32×8，非线性耦合速度场，同一初始噪声）：
   - `enabled=false` 与 `run_native_joint_denoise` 的最终视频/音频逐位相等（`torch.equal` 为真，最大绝对差 0.0）。
   - `enabled=true, threshold=1e-12` 强制每步 refresh：49 次 DiT，四个原因计数为 cache_not_ready 1、spectral_change 48，输出仍与 native 逐位相等。
   - 默认配置（threshold 0.3、power 3.0、raic_gain 1.0）：6 次 DiT，原因分布 spectral_stable 43、sgve_time_gap 3、cache_not_ready 1、spectral_change 1、sgve_no_history 1，raic 生效 4 次；对 native 的视频/音频 latent PSNR 45.48 / 38.46 dB，最大绝对差 0.0117 / 0.0194。
   - 同一分支序列下把 raic_gain 调成 0.0：视频/音频 PSNR 26.07 / 26.95 dB，最大绝对差 0.1068 / 0.0726。
   - 把 raic_gain 临时改为 -1.0（绕过 validate 校验，仅用于验方向）：PSNR 20.47 / 19.68 dB，最大绝对差 0.2034 / 0.1678。
   - raic_gain 2.0：PSNR 24.59 / 22.95 dB，比增益 1.0 差（过校正）。
   结论：RAIC 的符号约定 `corr = -raic_gain * err` 与 scheduler 实际推进方向 `x_{next} = x + h * v`（`h = t_{next} - t = σ - σ_next > 0`，`t = 1 - σ`）匹配；默认增益 1.0 在本地探针里把误差压下约 4–9 倍，方向写反或增益翻倍都会明显变差。
4) 300 组随机模糊（步数 1–12，condition 行 0/1/2，时间网格含零步长与反向递减，阈值 1e-9/0.3/1e9，gain 0/1/2，max_extrapolation_ratio 1.0/4.0，约 10% 试验在中间步注入 NaN 速度）：284 组完整跑完，16 组按预期抛 `InvalidVelocityError`（NaN 速度），0 组出现意外异常；另有 17 处出现“refresh 闭合了复用段但 correction 为 None”（被 `_compute_raic` 的保护条件静默丢弃）。

## 2. 结论

本地可核范围内，算法三部件与 Python 参考实现未发现致命缺陷：关闭与全刷新路径逐位等于 native，RAIC 方向与增益经数值复验正确，SGVE 保护、跨 rank 共识回退、阶段状态机、条件行保护、reset 释放都成立，39 条用例与 C++ 独立检查可复跑通过。可作为 910C 验收的候选代码提交，但不能当作已验收通过：xLLM 完整工程与 910C 真机一次都没跑过，C++ 生产路径的 verify_step 对 scheduler 步号是自证检查（偏离任务书 2.3 节），尾段复用没有 RAIC 闭合且文档未披露，异常潜变量的“完整前向”回退在真实 DiT 上会以异常中止请求。补齐这几项并完成 910C 真机编译与 50 条全量实测之前，不能宣称满足第 3 节的任何指标。

## 3. 按严重级别排序的缺陷

### 致命

无。以下范围内没有发现会导致静默错误结果或关闭路径行为变化的缺陷：Python 策略状态机、SGVE/RAIC 公式与符号、频谱门控输入切分、共识回退、禁用路径、C++ 策略头的模块级编译与 49 步运行（`diffusion_accel.h` 与 Python 在关键路径上逐函数对应）。

### 严重

S1. C++ 生产路径的 `verify_step` 查不到真实 scheduler 的步号，是自证检查。
位置：`diffusion_accel.h:578-610`（`scheduler_step`）、`diffusion_accel.h:644-661`（`verify_step`）、`pipeline_minimax_h3.h:1496`（调用 `strategy.verify_step(step)` 不传 scheduler）；对照 Python `strategy.py:989-994` 在 `scheduler_step` 里读了 `sched.step_index`，而 `strategy.py:1086-1089` 的 cursor 比较同样恒真。
现象与后果：`scheduler_steps_video_/audio_` 和 `cursor_video_/audio_` 都在 `step_rows` 正常返回之后由代码自己赋 `step + 1`（`diffusion_accel.h:603-606`），`verify_step` 再拿这些自赋值互相比较。只要阶段机按序调用，这些条件永远成立，不能发现“某一路 scheduler 内部游标没推进、推进两次、或与另一路错位”的异常。C++ 的 `verify_step` 也没有接收两路 scheduler 的入口，`pipeline` 传入的 H3 `scheduler_`/`audio_scheduler_` 对验证完全不可见。任务书 2.3 节把 `verify_step` 定义为“校验音视频 scheduler 与各自轨迹的步号。确认两路采样进度一致，步号异常时报告错误”，当前 C++ 实现只是对策略自己的记账做断言，不满足该接口的实质要求。Python 侧 `scheduler_step` 会读 `step_index`（属性名不匹配或不存在时静默跳过），而 Python 的 `MiniMaxH3FlowScheduler` 确有 `step_index`，C++ 的 `MiniMaxH3Scheduler` 若有同名访问器也没有被使用。
修复建议：C++ `scheduler_step` 内取两路 scheduler 的步号计数（或 `step_index()`）并与 `step + 1` 比较，不匹配抛 `StepVerificationError`；或给 `verify_step` 增加两路 scheduler 引用做同样检查，并让 pipeline 调用处传入。补一条“故意把一路 scheduler 多推一步 / 传错 scheduler 对象时 verify 失败”的用例。

### 中等

M1. 非有限潜变量触发“完整前向回退”后，真实 DiT 几乎必然返回非有限速度，最终以异常中止请求而非继续。
位置：`strategy.py:666-669`（state_invalid → invalidate + 强制 refresh）后仍以同一份含 NaN 的 `video_latent/audio_latent` 调 `_run_dit`（`strategy.py:697-699`），`_run_dit` 在 `strategy.py:522-524` 发现非有限输出即 `_invalidate_cache()` 并抛 `InvalidVelocityError`；C++ 对应 `diffusion_accel.h` 的 `before_step` 同一路径（`run_dit` 内同样校验）。
后果：任务书 2.1 节要求“缓存未就绪、门控值无效或状态异常时，执行完整前向”。实际效果是该步真的调了一次 DiT（开销已付出），却因为输入本身是 NaN 而抛错，pipeline 捕获后 `reset` 并重抛（`pipeline_minimax_h3.h:1497-1500`），整条请求失败。测试 `test_nonfinite_latent_invalidates_cache_and_reports_state_invalid` 用了返回全零的假 DiT 绕开了这个结局，掩盖了真实路径是“报错中止”。
修复建议：在设计文档里明确该行为是“失败即中止、不静默传播”的取舍；如果希望请求继续，需要在检测到潜变量非有限时定位并清除/隔离污染区域而不是把 NaN 继续喂给 DiT。至少应补一条用真实数值型的 DiT（对 NaN 输入会吐 NaN）走通异常路径并断言 `reset` 后缓存为 0 的用例。

M2. 轨迹末段若为 reuse，这一段永远没有 RAIC 闭合，产生在最终输出上的积分误差无人校正，设计文档与日志都没有披露。
位置：`strategy_after_step` 只在 refresh 分支调用 `_compute_raic`（`strategy.py:820-829`），循环结束没有任何终点校正；`docs/01_算法设计文档.md` 第 5 节只写了“刚刷新且此前有复用段”的情形。
证据：`results/surrogate_50/per_step_log.jsonl` 里 accel 与 accel_no_raic 两组共 100 条请求的第 48 步（最后一步）全部是 `branch=reuse`，refresh 步的 `segment_reuse_count` 之和 2+3+7+11+18=41，加 5 次闭合 refresh 加首两步 refresh 共 48 步，第 49 步是长度为 1 的未闭合尾段。代理里尾段只有 1 步影响很小（最大绝对差 0.00704），但真实 H3 上门控若在尾部连续复用，误差会直接落在解码前的最终潜变量上，没有任何补偿。
修复建议：至少在设计文档与 `docs/03` 里写明“末段复用不做终点校正、误差随段长与速度曲率增长”；更好的做法是给策略加可选开关（例如最后一步强制 refresh 或沿终点做外推校正），并在 910C 上比较两种做法的精度与加速比代价。

M3. RAIC 被保护条件丢弃时没有原因字段，无法从日志区分“无需校正”与“校正被拒”。
位置：`strategy.py:923-959` 的 `_compute_raic` 有 5 个 `return None` 出口（无锚点、gap 过小、无累计、形状不符、非有限、超界）以及 `raic_gain=0` 的零校正路径，调用方 `strategy.py:820-829` 只把 `raic_applied/raic_valid` 置 False；C++ `diffusion_accel.h:1127-1160` 同构。模糊测试 300 组里出现 17 次“闭合复用段但未产生校正”，单看日志无法知道是哪一条保护触发。若在 910C 上 `raic_total` 明显偏少，排查会缺少直接证据。
修复建议：在 `AfterStepResult`/`StepDecision` 或日志里带一个 `raic_skip_reason` 字段（同类做法已有 `reason`）。

M4. 每步固定开销与显存预算只有代理数据，真实 H3 尺寸下能否守住 2.1× 未知（风险项，不是已证实的缺陷）。
位置：`strategy.py:666` 每步对整张视频+音频潜变量做两次 `torch.isfinite(...).all()`（整张量归约并同步）；`strategy.py:689-691, 758` 每次 reuse 步都做 3 轴 DCT 矩阵乘加 `log1p(abs())` 的全尺寸 `[B,T,H,W,D]` 临时张量；`strategy.py:716-719, 844-849` 每次 refresh 对生成 suffix 做 FP32 `clone` 存锚点（2 锚点 × 状态+速度 4 份）+ `pending_anchor_state` 一份 + DiT 速度。C++ 同构。
后果评估：代理在 64×64 代理解码下 4.5×，但代理 DiT 很小、探针占比被放大又缩小无从判断；真实 H3 单次 DiT 代价大得多（对加速有利），但 `isfinite` 全张量扫描、3D DCT（尤其 `T·H·W·D` 规模的 `log1p/abs` 中间张量）、每步多次 device 同步与 FP32 克隆在 NPU 上的实际耗时完全未知，也直接进入任务书 3.3 的计时范围。缓存字节数会随真实 H3 潜变量尺寸同比放大，任务书 3.4 要求分别记录开关两态的峰值显存与请求结束后的活跃张量，目前只有算法张量字节（代理 1.07 MiB）。
修复建议：在 910C 上按 `docs/03` 第 7 节先测 5 条样本的逐阶段 `phase_ms`，确认探针与 isfinite 占单步 DiT 的比例；必要时把探针降采样到子网格或改为在频域抽样、把 isfinite 检查换成抽样/统计。

### 轻微

L1. rank 被抬升为 refresh 时 `local_reason` 写成 `rank_fallback`，与设计文档不一致。
位置：`strategy.py:709` 与 `diffusion_accel.h:404` 都是 `local_branch == "refresh" ? reason : "rank_fallback"`，被强制刷新那一侧的 `local_reason` 变成了与 `reason` 相同的 `rank_fallback`；`docs/01_算法设计文档.md` 第 7 节第 4 条写的是“`local_reason` 保留自己的原因”。溯源时丢掉“这个 rank 本地原本想 reuse 的原因（spectral_stable 或具体 SGVE 原因）”。修复：`local_reason` 在 `sync_refresh` 之前就存下来，回退时不要覆盖。

L2. `runner.run_strategy_joint_denoise` 只校验了 `video_timesteps.numel()` 与 `strategy.context.num_steps`（`runner.py:77-79`），没有校验 `audio_timesteps` 的长度是否一致；两路步数不等时会在循环里以 IndexError 或错误的 timestep 报错/错位。修复：补一行等长校验。

L3. Python 默认 `log_steps=True`、C++ 默认 `false`（`config.py:34`、`dit_config.cpp` 的 `DEFINE_bool(dit_diffusion_accel_log_steps, false, ...)`），文档已注明，但验收脚本若忘了开开关，910C 逐样本日志不会是默认行为。建议在手册里把 `--dit_diffusion_accel_log_steps=true` 写成必选项。

L4. C++ `make_diffusion_accel_consensus_group` 的 lambda 每步每组都新建一个 device 上的 int64 张量并把结果 `to(CPU).item()` 读回（`pipeline_minimax_h3.h:1381-1389`），`sync_refresh` 按组循环（`diffusion_accel.h:273-290`），8 die 下每步至少两次 device 到 host 同步，落在任务书 3.3 的计时范围内。不是正确性问题，但和 M4 一起进 910C 计时核对。

L5. `pipeline` 把 `tp_group_` 的 rank/world_size 当作策略的 `rank/world_size`（`pipeline_minimax_h3.h:1424-1431`），而共识组实际来自 `sp_group_/cfg_group_`；这两个数在策略内部只进 `RequestContext` 与日志，不参与分支判断，不会导致错分支，但若 tp 与 sp/cfg 拓扑不同，日志里的 `rank/world_size` 与通信组不一致，读日志时容易误判。建议改用 sp/cfg 组的 rank 或在日志里同时打组信息。

L6. `docs/01_算法设计文档.md:227` 写“Python 36 条 pytest”，实际 `tests/` 收集 39 条，`docs/02_自验方案与用例清单.md:16,61` 写的是 39 条。文档陈旧数字。

## 4. 与任务书接口约束的逐项对照

1. initialize：接收请求标识、配置、两路时间表、condition 行数、空间网格，返回上下文与配置指纹；关闭时 `anchors/accum` 为空字典、`cache_bytes()==0`。Python 与 C++ 均满足。C++ 少了 Python 侧的时间网格“方向一致/非有限”校验细节需以 `Config::validate` 与 initialize 内实际代码为准（C++ 侧有有限性与长度校验，未逐一比对单调性检查）。
2. before_step：步号、潜变量、条件参数入参；只有 refresh 调 DiT；返回分支、真实速度或空值、原因。满足。状态异常分支会先 `_invalidate_cache()` 再强制 refresh；各 rank 在 DiT 前 `sync_refresh` 无条件执行（enabled 路径所有分支都走同一处调用），disabled 不通信。
3. after_step：refresh 后若有复用段计算校正；reuse 返回两路估计速度并推进；只有真实速度写入锚点（估计值在 `pending_estimate`，校正只在 `pending_correction`，`anchors` 只在 refresh 分支 append）。满足。偏差见 M3（丢弃无原因）与 M2（末段不闭合）。
4. scheduler_step：两路各自接收速度与 timestep，切 suffix 调原生 scheduler，条件行原样拼回，reuse 也推进。满足。C++ 未校验 scheduler 实际步号（S1）。
5. apply_correction：scheduler 完成后加到生成 suffix，清 pending 与累计量。满足；条件行不动。
6. verify_step：要求确认两路采样进度一致、步号异常报错。不满足实质（S1）；当前只是自证记账。
7. reset：幂等，清锚点/频谱/累计/pending 并置空状态；重复调用不影响其他请求（每个策略实例只服务一个请求，状态全在实例内）。Python 的 `logs` 不在 reset 清空，要等下次 initialize，日志量小，可接受。
8. step_log：Python 每步一条 dict 含 request_id、rank、step、branch、reason、local_branch、gate_score、threshold、raic_applied、raic_valid、segment_reuse_count、video/audio 时刻与跨度、refresh/reuse/raic 计数、phase_ms、step_ms，首末步附 cache/active/device/rss；C++ 输出等价 JSON 行（`diffusion_accel.h:688-712`）。满足。
9. 并行一致性：任一 rank 本地 refresh（含状态异常）经 `allreduce(SUM)` 抬升全组，多组串联把 `any_refresh` 传入下一组，重叠组能连通刷新决策；Python 用线程+Barrier 模拟 2 rank 回退通过。满足（C++ 的真实 ProcessGroup 未验证）。
10. 精度与性能验收（3.2、3.3）：无真实权重与 910C 数据，未验证。
11. 内存与资源释放（3.4）：只验证了算法张量字节与 reset 后归零，未验证 NPU 峰值显存、分配器预留与未释放张量的区分。
12. 自验（3.5）覆盖度：功能回归、分支与异常、资源释放有本地用例；性能与精度、8 die 分支对齐、取消/异常退出路径的显存回收都只在本地模拟或未做。

## 5. 测试盲区

T1. RAIC 方向没有任何数值断言。`tests/test_strategy.py` 只断言 correction 形状正确、有限、非零（`test_raic_correction_produced_when_refresh_closes_reuse_segment`）以及 gain=0 时全零（`test_raic_gain_zero_yields_zero_correction`）。把 `corr = -gain * err` 的负号写反或把 err 里符号写反，39 条用例仍然全绿（我用增益 -1 复验，方向反了 PSNR 会掉约 25 dB）。建议加一条确定性回归：同一速度场下 `accel(gain=1)` 对 native 的 latent 最大绝对差小于 `gain=0` 且至少小一个量级，阈值可放宽以免脆弱。
T2. Python 与 C++ 没有对拍。`scripts/cpp_check/check_diffusion_accel.cpp` 的 enabled 分支（99–142 行）只打印 `dit_calls/refresh/reuse/raic/cache_bytes` 计数，不与 native 输出比精度；只有 disabled 分支做了 `torch::equal`。C++ 策略头的 DCT 探针、SGVE 外推、RAIC 公式与 Python 是否给出同一分支序列、同一估计值没有任何自动化证明。
T3. C++ 的“两 rank SUM 共识”是恒等函数。`check_diffusion_accel.cpp:101-112` 的 `consensus = local_flag + flags[0]`，而 `flags[0]` 在 `before_step` 返回后立刻被置 0，每一步都是 `local + 0`，没有覆盖跨 rank 强制刷新、多组串联或 `rank_fallback` 路径。C++ 侧共识逻辑只有人工核对。
T4. 没有用例验证“门控只依赖视频 suffix”。没有构造“只改 condition 行或文本行、gate_score 必须不变”的用例，也没有用例直接检查 anchors 里从不出现估计速度或校正量（T1 同类，靠代码审读）。
T5. 三种失效原因 `state_shape_invalid`、`gate_invalid`、`gate_shape` 没有用例；`_compute_raic` 的 5 条保护性 `return None` 分支没有用例（我的模糊测试里 17 次触发，测试集一次没覆盖）。
T6. 单元测试两路时间网格相同且线性（`tests/conftest.py` 的 `LinearScheduler` 视频音频同一张 `linspace(0,1)`），H3 的 shift 12/7 非线性、两路步长不同只在 surrogate smoke 里间接跑过，没有对分支、SGVE 的数值断言；`MiniMaxH3FlowScheduler` 的 bf16/fp16 计算精度分支（`schedulers.py:76-86` 用 FP32 中间量）也未被测到。
T7. 取消与重入覆盖不足：只测了 reset 后调用报错与重新 initialize。没有“pending_correction 非空时中途 reset”“异常中途 reset 再重入”“两个策略实例并发跑不同请求互不串状态”的用例（后者只因状态全在实例内而自然成立，但没测试锁死这一性质）。
T8. C++ 侧没有异常路径测试（DiT 返回非有限速度后 reset 再重入）、没有 `Config::validate` 各分支测试、没有日志 JSON 字符串转义测试。
T9. `verify_step` 里“两路轨迹游标一致”的比较是恒真式（`strategy.py:1086-1089` 两处都在 `scheduler_step` 同时赋值），不构成有效检查；真正的两路进度一致性目前只靠 `scheduler_step` 对 `step_index` 的检查，且该检查在属性缺失时静默通过。

## 6. 已确认没有问题的关键点

1. 状态推进与 RAIC 符号：H3 scheduler 的 `step` 实际为 `x + (σ - σ_next) * v = x + h * v`（`t = 1 - σ` 时 `h = t_next - t > 0`），累计量 `A=Σh·v̂`、`B=Σh`、`S=Σh(t−t_prev)` 与 `err = A − B·v_prev − (S/gap)(v_k − v_prev)`、`corr = −gain·err` 自洽；数值探针上 gain 1.0 明显优于 0.0、2.0 与 −1.0。
2. 频谱门控输入切分：`_decide` 与 refresh 补算探针都只取 `video_latent[:, cond_video:, :]`，形状不符（`ValueError`）与非有限探针都有回退路径，阈值判定用 `>=`；`spectral_probe` 行数与网格不匹配会抛 `ValueError`，标准化用 `unbiased=False` 加 `eps` 不会除零。
3. SGVE 五项保护（锚点不足、`|Δt|<=eps`、外推比越界或非有限、v̂ 非有限、幅值超过 8 倍历史最大）齐全，任一失败整步转 refresh；anchors 用 `deque(maxlen=2)` 只留最近两个真实锚点。
4. 条件行保护：probe、estimate、correction 都只作用生成 suffix；reuse 分支补齐的零前缀在 `cond>0` 时不会被用于条件行更新（`_step_rows` 只把 suffix 送进 scheduler）；`apply_correction` 只改 suffix 再拼回。
5. 阶段状态机与 pending 复位：Python 与 C++ 的 `before_step` 都清空 `pending_decision/probe/estimate/correction/anchor_state`，`after_step` 用 identity 或 step 字段防止错配，`verify_step` 要求 `apply_correction` 已执行，重复/早到的 `apply_correction`、`after_step`、`before_step` 都被拒；`reset` 幂等且清空全部缓存张量。
6. 只有真实速度进历史：`_run_dit` 返回值 `detach()` 后存 `pending_decision`，`after_step` refresh 分支在校正算完之后才 append 锚点；reuse 估计值只在 `pending_estimate`，校正只在 `pending_correction`，不写 anchors、不写 ref_spectrum。
7. 连续刷新不重复校正：只有 `segment_len>0` 且 `pending_state_valid` 才进 `_compute_raic`，`apply_correction` 处理完后 `clear_segment()` 清 A/B/S/count；`raic_gain=0` 得到全零校正。
8. 关闭路径：Python `before_step` 直接调 DiT、`after_step` 原样返回速度、`scheduler_step` 走同一 `_step_rows`、`apply_correction` 空操作、不写日志、`cache_bytes()==0`；C++ 同构。两条路径都做了与 native 的逐位比较（Python 用例与本地探针、C++ 桩程序），结果一致。
9. 共识调用时机：`enabled` 路径在 `_decide`/形状检查之后无条件调 `sync_refresh`（包括 `state_invalid` 与 `state_shape_invalid` 分支），disabled 直接返回不通信；组 `world_size<=1` 跳过；多组串联把已确定 `any_refresh` 继续传入下一组。Python 两线程 Barrier 模拟与重叠组桩测试通过。
10. 配置校验：Python `AccelerationConfig.validate` 覆盖类型、有限性、threshold/power>0、raic_gain∈[0,2]、max_extrapolation_ratio≥1、time_epsilon/eps>0、estimate_relative_bound>1、log_steps 布尔、时间网格长度/有限/方向单调；C++ `Config::validate` 对应同一组约束。

## 7. 本机无法验证、必须在 910C 上补做的项

1. xLLM 完整工程编译与链接（本机缺 vcpkg 依赖），`pipeline_minimax_h3.h` 的成员名、`ProcessGroup::allreduce` 用法、`step_generated_rows` 切分语义与 `diffusion_accel_time_grid` 的终点假设目前只有人工核对与模块级编译，未经真实编译器和真实调度器验证。
2. 真实 MiniMax-H3 FL2VA 权重下 50 条 `vbench50_seed42.json` 的 PSNR、SSIM、LPIPS、去噪加速比（任务书 3.2、3.3），以及音频时长、采样率、完整性与音质。
3. 8 die 上 `dit_sp_group_`、`dit_cfg_group_` 的真实 allreduce 行为、各 rank 分支日志逐条对齐、计时取各 rank 最大值再求和。
4. NPU 峰值显存、分配器预留与未释放张量的区分、真实 H3 潜变量尺寸下每个锚点（2 份 FP32 suffix 状态+速度）与 `pending_anchor_state` 快照的字节量级、连续请求是否累积。
5. 真实 NPU 上探针（3 次 DCT 矩阵乘加 log1p/abs）、每步两次整张量 isfinite、锚点 FP32 克隆与共识同步的耗时占比。
6. 请求取消与异常退出时显存回收的真实路径（目前只有本地 `reset` 后 `cache_bytes()==0`）。

## 8. 交付与证据口径抽查（docs、results、manifest）

1. 证据定性正确。`results/surrogate_50/aggregate.json` 的 `evidence_type` 为 `SURROGATE_PROXY_ON_CPU_NOT_ASCEND_910C`，`manifest.json` 有同样的声明，`docs/01`、`docs/03` 开头都用醒目方式写明不是 910C 验收结果，并逐条列出不能支持的结论（解码帧指标虚高、加速比不可外推、音频未做波形检查、多 rank 只有 2 rank 模拟、显存只看算法字节）。`docs/03` 第 4 节的自曝做得比一般汇报更实，没有把代理数字包装成验收通过。
2. 数据可以复算且自洽。`per_step_log.jsonl` 7350 行 = 3 配置 × 50 条 × 49 步；按 (branch, reason) 计数为 reuse/spectral_stable 4200、refresh/spectral_change 2600、refresh/sgve_time_gap 300、refresh/cache_not_ready 150、refresh/sgve_no_history 100，与 `docs/03` 第 3.1 节一致（spectral_change 里含 accel 与 accel_no_raic 各 100 与 accel_all_refresh 的 2400）；150 个 request_id，refresh 次数每请求非 49 即 7；`segment_reuse_count` 在 refresh 步的分布 0 出现 2650 次（含全刷新组 2450）、2/3/7/11/18 各 100 次，与文档一致。`vbench50_seed42.json` 的 SHA-256 与 manifest 一致（`c37c8853…b499`），`scripts/run_surrogate_vbench50.py` 的 SHA-256 与 manifest 一致（`d04fadd6…1979`），代理脚本调用 LPIPS 时未使用 `max_frames` 抽样、PSNR/SSIM 对 124 帧逐帧均值再对 50 条等权，符合任务书 3.2 节的统计口径。
3. 有一处口径容易被误读。`aggregate.json` 里字段 `verdict_vs_task_thresholds` 对代理数据全为 true，其中 PSNR 72.37、SSIM 0.999998、LPIPS 1e-6 来自 64×64 sigmoid 饱和的代理解码帧，文档已经在正文和 4.2 节点破，但把这个字段留在机器可读汇总里，下游脚本如果只读该字段会把代理判成达标。建议改名为 `surrogate_verdict_not_acceptance` 或在 JSON 里加 `acceptance: false`。
4. 文档引用了不存在的交付件。`docs/01:11`、`docs/03:78,110,143` 反复指向 `docs/04_昇腾910C实测手册.md`，`docs/02:44` 提到 `task_submission` 的 910C 手册，但 `docs/` 下只有 01、02、03 三份，`xllm_task_submission/` 是空目录。任务书第 4 节要求交付件 4（待验收代码，含仓库、分支、提交哈希、算法目录与 README，附安装、启用、关闭和自验步骤）与交付件 5（测试附录），目前工程根目录没有 README，910C 手册与 PR 说明也不存在或为空；这是当前对外交付面最明显的缺口。
5. `docs/03` 第 3.2 节与第 5 节未提及尾段复用无 RAIC 闭合（见 M2），第 7 节“下一步”列了 910C 待办但没有列出 S1（C++ verify_step 步号校验）这一项，实测前应先改代码再上机。
6. `docs/01:227` 的“Python 36 条 pytest”与实际的 39 条不一致（见 L6），`docs/02` 写的条数与实际一致。

## 9. 是否可作为 910C 验收候选

可以作为 910C 验收候选提交，前提是先修掉 S1（C++ verify_step 校验真实 scheduler 步号）、在文档里披露 M2 的尾段无校正并决定是否加终点处理，并在 910C 环境完成真实工程编译和 50 条全量实测；在此之前不能作为“已满足验收指标”的结果使用。

## 10. 补充：C++ 策略头与 xLLM 接入的复核

主报告写入后，对 `diffusion_accel.h` 逐函数与 xllm 接入代码回溯真实源码做了补充核对，结论不变（无致命缺陷，无确定性死锁），新增与修订条目如下。

A1（中等，并入 M4 性能项）C++ 的 DCT 矩阵每个探针步都重新构造。`compute_probe` 每次调用 `dct_matrix(t/h/w)`（`diffusion_accel.h:961-970, 990-993`），从 `arange/cos` 现算三个 n×n float64 矩阵再转 float32 并 `.to(device)`；Python 侧有 `lru_cache`（`spectral.py:19-30`）。每次 refresh 与每次 reuse 步都要用，910C 上是纯重复的分配、kernel 与 H2D 拷贝，直接计入任务书 3.3 的计时范围。建议按 `(n, device)` 在策略对象内缓存，或 initialize 时按网格预生成。

A2（中等）跨 rank 配置一致性没有守门。Python `RequestContext` 带 `config_fingerprint`（`strategy.py:69, 384`）但从未在任何地方跨 rank 交换；C++ `RequestContext` 没有该字段，`initialize` 也不校验每个 `ConsensusGroup` 是否真的带可调用的 `allreduce_sum`，`sync_refresh` 对 `world_size<=1` 或空函数直接静默跳过（`diffusion_accel.h:279`）。任务书 2.4 节要求“各并行进程使用相同配置”，当前完全依赖调用方自律：一边 `enabled=true` 另一边 `false`，或 threshold、时间网格、condition 行数不一致时不会在初始化阶段被拒，可能造成集合通信步调不一致。C++ 侧建议在 `initialize` 对 `world_size>1` 的组强制要求 callable，并对 enabled、配置指纹、num_steps、组大小做一次 allgather 比对；Python 侧至少把指纹比对成一个可调用的检查函数。

A3（中等，待 910C 核实）共识 allreduce 用单元素 int64 张量。`pipeline_minimax_h3.h:1383-1390` 构造 `kInt64` 标量张量调 `group->allreduce(flag)` 再读回；仓库内现有 allreduce 都是浮点张量（例如 `xllm/models/dit/utils/dit_parallel_linear.h:610-611` 的 fp32 求和），没有 int64 标量规约先例。HCCL/c10d 后端对 int64 SUM 的支持要在 910C 上用最小例程验证；更稳妥的做法是改用 fp32 标量规约后取整。

A4（轻微）C++ `cache_bytes()` 的重复计数只影响特定时机。`pending_anchor_state_` 的张量随后被 `Anchor.state` 共享（`diffusion_accel.h:512-525` 没有二次克隆），`cache_bytes` 既算锚点又单算 pending（`244-270`）；但 `verify_step` 结束时会把 `pending_anchor_state_` 清掉（`727` 行），`summary()`/`log_summary()` 在循环结束后调用时不会多算。只有在 after_step 与 verify_step 之间外部主动调用 `cache_bytes()` 才会偏大。

A5（轻微）C++ 锚点快照缺 `detach()`（`diffusion_accel.h:418-420`），Python 是 `detach().to(torch.float32).clone()`（`strategy.py:717-719`）。推理走 no_grad 时无影响；若调用侧开了 autograd，锚点快照会把计算图钉在显存里。

A6（轻微）C++ `after_step` 只比对 `decision.step` 与分支字符串（`diffusion_accel.h:458-463`），不比对决策对象同一性；Python 用 `st.pending_decision is not decision`（`strategy.py:780`）。正常管线不可达，属于口径差。

A7（轻微）C++ `reset()` 不清 `consensus_groups_/cfg_/t_video_/t_audio_`，二次 initialize 整体覆盖，功能正常；disabled 路径 `verify_step` 对 `apply_done_` 的校验被 `cfg_.enabled &&` 豁免（`diffusion_accel.h:665`），与 Python 无条件校验（`strategy.py:1096`）口径不同。C++ 没有 Python 的 `active_tensor_bytes`、设备峰值显存与逐请求 JSONL 导出，只有 `cache_bytes()` 与 `log_summary()`；任务书 3.4 节要求的活跃张量与峰值显存记录在 910C 上要另找出口。

A8（核对通过，含一条性能备注）时间网格端点约定与原生调度器一致：`xllm/models/dit/schedulers/minimax_h3_scheduler.h:49-59, 71-99` 里 `timesteps = 1 - sigmas[:-1]`、末位 sigma 为 0，故 `diffusion_accel_time_grid` 末尾拼 1.0 正确；video 默认 shift 12.0、audio 默认 3.0（`pipeline_minimax_h3.h:1549-1550`，代理实验用的是 12/7，只是代理设定，不影响逻辑），两套时基在策略里分开保存、按模态各取各的。条件行切分与原生 `step_generated_rows` 相同，都是 `rows.slice(1, cond)`；但原生用 `generated_rows.copy_()` 就地写回（`pipeline_minimax_h3.h:603-618`），策略 `step_rows` 用 `torch::cat` 新建张量（`diffusion_accel.h:1192-1208`），数值一致，每步多一次拼接与分配，长视频下计入性能核算。加速路径 lambda 里 `transformer_->forward` 的 13 个实参与原生调用（`pipeline_minimax_h3.h:349-360`）逐项一致，`prediction.sample/audio_sample` 就是原生喂给 scheduler 的 model_output，`conditioning` 复用同一对象。

A9（疑点核对后不成立）曾怀疑复用步跳过 DiT 会让 NPU rolling-load 的层回调失步。读了 `DitRollingLoadManager`（`xllm/models/dit/utils/dit_block_weight_manager.h:138-175`）：`wait_h2d` 与 `schedule_next_h2d` 只在前向内部被调用，一个完整前向结束时占用同一 slot 的最后一层已经把下一轮权重拷好并记录了 `h2d_events_[slot]`；复用步不调用 transformer，也就完全不触碰、不消耗这些事件与 slot 状态，下一个 refresh 前向看到的 manager 状态与紧跟上一个 refresh 前向时完全相同。跳过整次前向不破坏滚动加载流水线。仍建议 910C 上先关 rolling-load 跑一轮基线再打开叠加，但这不构成缺陷。

A10（编译核对）本机缺 torch C++ 头，`pipeline_minimax_h3.h` 没法整体编译；静态核对用到的成员和接口（`dit_sp_group_`、`dit_cfg_group_`、`ProcessGroup::world_size()/rank()/device()/allreduce()`、`PackedLayout::num_condition_video_rows/num_condition_audio_rows`、`patch_h_/patch_w_`、`scheduler_.timesteps()`、`MiniMaxH3TransformerOutput::sample/audio_sample`、`step_generated_rows`）在 xllm 0.12.0 源码里都存在且签名匹配；`diffusion_accel.h` 单独配桩头用 clang++ 编译通过（主报告第 1 节）。新增 `std::atomic<uint64_t>` 成员在仓库里有同型先例（`pipeline_cola_dlm.h:625`），不破坏 `ModuleHolder` 的移动语义。

A11（配置链路）五个新开关在 `dit_config.h:58-62, 104-112`、`dit_config.cpp:73-91, 164-168, 196-200, 244-252`、`global_flags.h:413-421` 都接了线，默认关闭；非法值校验只在 `enabled=true` 且 `initialize` 时才发生，`power` 只有下限没有上限（`diffusion_accel.h:56-76`），关闭状态下给非法阈值不会报错，属可接受但值得在启动时校验。

A12（严重，已审提交 d238a2f 存在；工作树在盲审收尾时已出现未提交修复）单趟串联的 `sync_refresh` 在多通信组下传播不完整，方向不利时刷新决策到不了某些 rank。
位置：已审快照 `diffusion_accel.h:273-290`（`for (const auto& group : consensus_groups_)` 单循环，把 `any_refresh` 依次带过各组），对应 Python `strategy.py:528-543`。
触发场景：SP={0,1}、CFG={1,2} 两组，只有 rank 2 本地判断 refresh，其余 reuse。按 [SP, CFG] 顺序：rank 0 先过 SP（rank 0 记 0、rank 1 记 0，和 0），再过 CFG（rank 0 记 0、rank 2 记 1，和 1 → 不是 rank 0）；而 rank 1 过了 SP 之后在 CFG 里才被抬成 refresh，此时 rank 0 已经过完 CFG 不会再读。结果 rank 0 判 reuse、rank 1 和 rank 2 判 refresh，同一组内 rank 0 与 rank 1 分支相反，正是任务书 2.5 节要避免的集合通信顺序不一致。盲审核对主报告时对“多组串联正确”的表述过于宽松，以此条更正；§6 第 9 条应读作“组内与单组合法，多组单向传播有缺口”。
为什么测试没拦住：Python 用例 `test_overlapping_consensus_groups_chain_refresh`（`tests/test_strategy.py:344-365`）只测了 refresh 从第一个组流向第二个组的方向，没有测反方向；两个 `_OverlapGroup` 都是固定 peer 的桩，也不检查 rank 0 的最终分支。
现状：盲审结束时工作树里的 `diffusion_accel.h` 已被改为对同样的有序组列表跑 G 遍（G 为该 rank 的 `consensus_groups_` 长度，每个 rank 等量执行，collective 仍锁步），该改动未提交、不在本次审计快照内。两点提醒：其一，这个 G 遍循环在每 rank 组数相同的条件下才是锁步的，`pipeline_minimax_h3.h:1417-1422` 只把 `world_size>1` 的组放进列表，若 sp 与 cfg 的分区大小在不同 rank 上不一致（DiTMapping 均匀分区时不会），同一组的 allreduce 次数会失配而挂死，上机前应确认；其二，G 遍是否足以让刷新沿所有拓扑传遍取决于 sp/cfg 分区交叠后形成的连通图直径，8 die 上并不必然是 2 组，合并前应针对实际 sp/cfg 配置核对并补一条反方向（只由第二组触发 refresh）的用例重新跑 C++ 桩程序。sha256 变化：已审快照 `e7fa0695…`，工作树 `c3b16536…`，`pipeline_minimax_h3.h` 未变（`7887cdb4…`）。
