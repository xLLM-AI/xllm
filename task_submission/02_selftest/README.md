# 自验用例与说明（Diffusion Acceleration / MiniMax-H3）

## 1. 环境

- 目标硬件：昇腾 910C 16 die，评测使用 8 die（本自验使用 8 die，TP=8/SP=1/CFG=1）。
- CANN 9.1.0；容器镜像 `quay.nju.edu.cn/jd_xllm/xllm-ai:xllm-dev-a3-arm-cann9-20260911`。
- **PyTorch 2.10.0+cpu / torch_npu 2.10.0.post4**（wheel 及 SHA 校验见
  `../03_data_logs/environment.txt`），使用 `02_selftest/code/remote_env/env210.sh`
  固定 `PYTHONPATH`/`PYTORCH_INSTALL_PATH`/`PYTORCH_NPU_INSTALL_PATH`。
- xLLM GitHub v0.12.0（本地 `repo/xllm`，基线 commit `a5576fca9227af24f145190bf9e5adc8568b2814`）+ 本任务补丁（见 `04_code/`）。
- 模型权重：MiniMax-H3 FL2VA 组件目录（transformer/vae/audio_vae/scheduler/
  audio_scheduler/text_encoder/tokenizer/processor），挂载为 `/models/MiniMax-H3`。
- 详见 `03_data_logs/environment.txt`（运行时版本实测）。

## 2. 输入清单与文本特征生成

- 数据集：`05_appendix/vbench50_seed42.json`，50 条样本；`id`、`prompt`、`dimensions`。
- 生成配置：960×544、124 帧、24 FPS、50 steps（H3 固定 shift=12 flow schedule，
  50 个 sigma 点 / 50 步联合 DiT）、`guidance_scale=1.0`、`sampling_rate=32000`、
  `num_videos_per_prompt=1`。
- 随机种子：`seed = 42 + id`（逐样本固定；相同文本特征与初始噪声）。
- 文本特征生成：`02_selftest/code/make_h3_conditioning.py`
  - prompt 原样分词（`tokenizer(prompt, add_special_tokens=False)`）；
  - Qwen3-VL text_encoder 第 50 层 `hidden_states[50]`，BF16 `[1,L,5120]`；
  - `prompt_token_tags` 全 1（text tag）；保存 `conditioning_<id>.pt`。
  - 请求时将 `prompt_embed` 展平为 FP32、`prompt_token_tags` 作为
    `int64_tensor_param` 传入 `/v1/video/generation`。
- 逐样本请求：`02_selftest/code/h3_generate.py` / 批量 `run_vbench50.py`。

## 3. 配置文件与开关

配置项（`DiTConfig` / global flags，默认关闭）：

| 配置 | 默认 | 说明 |
|---|---:|---|
| `dit_diffusion_acceleration_enabled` | `false` | 是否启用；关闭时走原生循环，不分配缓存 |
| `dit_diffusion_acceleration_threshold` | `0.3` | 频谱门控阈值 |
| `dit_diffusion_acceleration_power` | `3.0` | 频谱门控幂指数 |

启动服务见 `02_selftest/code/remote_env/run_h3_server.sh`（8 rank，
`--dit_h3_task_type=fl2va`，`--dit_debug_print` 可开步骤日志）。
构建见 `02_selftest/code/remote_env/build210.sh`
（先 `source /work/env210.sh`，再 `python3 setup.py build --device npu`）。
补丁同时包含 torch_npu 2.10 兼容改动（`device_synchronize` / `SetDevice` /
`empty_with_format`，与社区 PR #3285 一致）。

自验用原始帧/音频落盘（默认关闭，不影响外部输出）：服务环境变量
`DA_RAW_DUMP_DIR=<目录>` 时在 `generate_video_outputs` 内保存压缩前
`<request_id>.rgb`（124×544×960×3 uint8 RGB）和
`<request_id>_audio.f32`（[2,165333] float32 stereo，32 kHz）。

## 4. 执行步骤（实测命令）

正式跑与冒烟/strict 预检请求**必须使用不同 `RUN_DIR`**：正式目录
（`h3_final_base` / `h3_final_accel`）只允许包含 50 条正式请求，否则
`analyze_logs.py` 会因同一 seed 出现多个请求窗口而报错（默认
`--dup-policy=error`）。

1. 构建（容器内）：
   ```bash
   docker exec da-xllm bash /work/build210.sh
   ```
2. 关闭加速（原生基线）服务，die 0-7、端口 18100。正式跑两种模式都设置
   `DIT_DEBUG=true`：观测日志（`[DA-MEM]` 计时同步）两侧对称开启，基线与
   加速计时口径一致；默认关闭 `DIT_DEBUG` 且不开启加速时，原生路径无任何
   设备级观测副作用：
   ```bash
   docker exec -e DA_ENABLED=false -e DA_RAW_DUMP_DIR=/logs/raw \
     -e DIT_DEBUG=true -e RUN_DIR=/logs/h3_final_base \
     da-xllm bash /work/run_h3_server.sh
   curl http://127.0.0.1:18100/health
   docker exec da-xllm bash -lc 'source /work/env210.sh; \
     cd /work && python3 /work/scripts/run_vbench50.py --mode base \
     --out-dir /logs/test_final --results /logs/eval/results_base.jsonl'
   ```
3. 开启加速（默认 threshold=0.3 / power=3.0）服务，die 8-15、端口 18200，
   使用 `run_h3_server_b.sh`（与基线服务并行，避免设备/端口冲突）：
   ```bash
   docker exec -e DA_ENABLED=true -e DA_RAW_DUMP_DIR=/logs/raw \
     -e DIT_DEBUG=true -e RUN_DIR=/logs/h3_final_accel \
     da-xllm bash /work/run_h3_server_b.sh
   curl http://127.0.0.1:18200/health
   docker exec da-xllm bash -lc 'source /work/env210.sh; \
     cd /work && python3 /work/scripts/run_vbench50.py --mode accel \
     --port 18200 \
     --out-dir /logs/test_final --results /logs/eval/results_accel.jsonl'
   ```
4. 指标与统计：
   ```bash
   # 50 条配对 PSNR/SSIM/LPIPS（压缩前原始 RGB，124 帧）
   python3 /work/scripts/metrics_full.py --out /logs/eval/metrics_full.json
   # 音频时长/完整性/配对质量；采样率用 ffprobe 从编码 mp4 音轨独立验证
   python3 /work/scripts/audio_check.py --encode-dir /logs/test_final \
     --out /logs/eval/audio_report.json
   # 去噪耗时（max over ranks）、加速比、DA 次数、阶段耗时、显存/缓存
   python3 /work/scripts/analyze_logs.py \
     --base-log-dir /logs/h3_final_base --base-results /logs/eval/results_base.jsonl \
     --accel-log-dir /logs/h3_final_accel --accel-results /logs/eval/results_accel.jsonl \
     --out /logs/eval/performance_memory.json
   ```

## 5. LPIPS 权重

`metrics_full.py` / `eval_pair.py` 需要 AlexNet v0.1 权重（不随包提供，体积
244 MB），放置在 `--weights-dir`（默认 `/work/third_party/lpips/weights`）：

| 文件 | 来源 | sha256 | 大小 |
|---|---|---|---|
| `alexnet-owt-4df8aa71.pth` | torchvision AlexNet 权重（`alexnet-owt-4df8aa71.pth`，官方 URL `https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth`） | `4df8aa717fd11ab2d34e9483c5984ef7cdbefd732366a836076020db08909c9a` | 244,418,560 B |
| `v0.1/alex.pth` | richzhang/PerceptualSimilarity 仓库 `lpips/weights/v0.1/alex.pth`（v0.1 官方权重） | `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0` | 6,009 B |

## 6. 实测结果

50 条全量结果、逐样本 CSV、显存/耗时/音频统计与复核方法见
`../03_data_logs/自验结果与复核.md`（汇总：PSNR 30.42 dB、LPIPS 0.0567、
SSIM 0.9284、去噪加速比 2.153×，全部通过）。

## 7. 计时与统计口径

- 去噪计时：pipeline 在进入联合去噪循环前 `steady_clock` 开始，最后一步 scheduler
  完成并 `aclrtSynchronizeDevice()` 后结束；包含门控探针、DiT 前向、缓存读写、
  速度估计、RAIC 校正、跨 rank 同步与 scheduler；排除文本编码、VAE 解码/编码、
  写文件与网络传输。
- 对同一请求取 8 个 rank 的 `MiniMax-H3 denoise_ms` 最大值；分别对 50 条评分相同
  请求集合求和，加速比 = baseline 去噪总耗时 ÷ accel 去噪总耗时。
- 指标：RGB 归一化 [0,1] FP32 PSNR；SSIM 11×11 高斯 σ=1.5；LPIPS AlexNet v0.1
  输入 [-1,1]；先对每条视频 124 帧取均值，再对 50 条等权平均。逐条及汇总结果见
  `03_data_logs/`。
- 资源：`[DA-MEM]` 每 rank 记录分配的 `alloc`、分配器 `reserved`、active 张量
  当前/峰值与 HBM 余量；`[DA] request` 记录策略缓存峰值 `cache_bytes_peak`。
- 步数与预热口径（对任务书描述的澄清）：
  - 步数：生成脚本按任务书 §8.2 固定 `steps=50`（`num_inference_steps=50`）。
    MiniMax-H3 scheduler 的 sigma 网格为 51 点（num_steps+1），每请求实际执行
    50 次联合 DiT；任务书 §3.2"50 个 sigma 点，通常执行 49 次联合 DiT"为描述性
    语句。基线/加速完全对称：50 请求 × 50 步 = 2500 步（基线完整前向 2500 次；
    加速完整前向 1157 次 + 复用 1343 步）。
  - 预热：模型加载在服务启动阶段完成（不计入 `denoise_ms`）；加速服务正式 50 条
    前另有 2 条冒烟请求预热。基线服务首条正式请求即计入统计，其 denoise_ms
    （90,096.8 ms）与全体均值（90,157.1 ms）同分布、无预热尖峰，对加速比影响
    <0.1%。正式跑两侧均 `DIT_DEBUG=true`，计时与观测口径对称。
- 音频：时长 = 124/24 s、采样率 32000 Hz（以 ffprobe 从编码 mp4 音轨独立验证）、
  双声道、有限值；削波判定采用显式容差 `clip_fraction ≤ 0.2%`（实测峰值
  0.15030% 基线 / 0.10585% 加速，见 `03_data_logs/audio_report.json`）；并做
  基线 vs 加速波形相关、SNR 与 log-magnitude 谱余弦相似度检查。
