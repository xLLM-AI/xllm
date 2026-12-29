<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# 在 8 个昇腾 910C die 上生成 MiniMax-H3 对照结果

以下 Bash 命令从本仓库根目录执行。使用 CANN 9.1.0、Python 3.11.15、PyTorch 和 torch_npu 2.10.0，并按主说明编译本分支的 xLLM v0.12.0 原生服务。正式运行只暴露同一组 8 个 die。下例使用逻辑设备 0 到 7，运行前通过 `npu-smi info` 核实分配。两组未压缩 RGB 和预热约占 20 GB，另需空间保存模型、特征、日志与 MP4。

## 1. 固定权重和文本特征

使用官方 MiniMax-H3 仓库的 Diffusers 根目录。v0.12.0 原生加载器会依次读取 `model_index.json` 中的组件目录。FL2VA 使用 `transformer` 权重，同时需要 `transformer_ref/config.json` 供发现组件。无需下载 Ref2VA 权重或另两份独立的 `FL2VA/` 和 `Ref2VA/` 目录。编码依赖可安装在单独的同版本 PyTorch 环境，安装时保留目标平台的 PyTorch 和 torch_npu。

[魔搭文件清单](https://www.modelscope.cn/api/v1/models/MiniMax/MiniMax-H3/repo/files?Revision=master&Recursive=true) 与 [Hugging Face 固定修订](https://huggingface.co/api/models/MiniMaxAI/MiniMax-H3/revision/42ed227ee7df40d41602854ae760620d6eb651fe?blobs=true) 在下列范围内共 61 个文件，合计 144,051,140,622 字节，约 134.16 GiB。核对时魔搭 master 指向 `824573e7e59eb2f7c69efe82081c5092a19400b0`。两处的 32 个权重分片 SHA-256 一致，`prepare.py` 在加载前校验这些分片的联合指纹，仅记录其他配置文件的指纹。先定义路径和清单，再在两个来源中选一个。已有完整权重可略过下载。

```bash
export MODEL=/workspace/models/MiniMax-H3
export FEATURES=/workspace/h3/features
export RUN=/workspace/h3/eval01
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
H3_FILES=(model_index.json 'transformer/*' 'transformer_ref/config.json'
          'vae/*' 'audio_vae/*' 'scheduler/*' 'audio_scheduler/*'
          'processor/*' 'text_encoder/*' 'tokenizer/*')
python -m pip install -r task_submission/requirements-run.txt
```

**国内优先使用[魔搭官方仓库](https://modelscope.cn/models/MiniMax/MiniMax-H3)。**

```bash
python -m pip install modelscope==1.32.0
modelscope download --model MiniMax/MiniMax-H3 --revision master \
  --local_dir "$MODEL" --max-workers 4 --include "${H3_FILES[@]}"
```

**备选 [Hugging Face 官方仓库](https://huggingface.co/MiniMaxAI/MiniMax-H3)** 使用 [xLLM 文档](https://docs.xllm-ai.com/zh/cookbook/diffusion_models/minimax/minimax_h3/) 指定的修订。

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe --local-dir "$MODEL" \
  --include "${H3_FILES[@]}"
```

中断后保留下载目录与隐藏缓存，使用原来源和相同目录重跑对应命令即可续传。换源时使用新的 `MODEL` 目录，避免混入未完成分片。下载完成后只执行一次特征准备。

```bash
python task_submission/prepare.py --model "$MODEL" --features "$FEATURES" --device npu
```

`prepare.py` 先记录模型及配置文件的 SHA-256。按 [H3 文本编码规则](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/modular_pipelines/minimax_h3/encoders.py) 逐条处理附件原文，使用 Qwen2TokenizerFast，不添加聊天模板和特殊 token。空关键帧的 FL2VA 采用纯文本条件，提取 BF16 Qwen3-VL 的 `hidden_states[50]`，文本标签全部为 1。以可无损承载 BF16 的 FP32 数组和 INT64 标签保存在 `$FEATURES/<id>.npz`。`manifest.json` 记录权重指纹、各条特征及标签的联合 SHA-256。两个推理进程共用这份目录。加载时检查模型文件清单、大小、修改时间和特征内容，运行期间保持权重只读。

编码器通过 Accelerate 在可见 NPU 间分配，编码进程退出后才启动推理服务。主机内存充足时可单独选择 `--device cpu` 编码。不要同时启动两组服务。

## 2. 启动原生服务

在终端 A 继承上面的环境变量，激活安装本次 xLLM 构建产物的 Python 环境。显式指定本次安装的可执行文件，避免加载其他分支的二进制。

```bash
bash task_submission/serve.sh off
```

启动器在 `/health` 成功后提示就绪。`--nnodes=8` 在单机启动 8 个 rank，使用 TP8、SP1、CFG1、VAE8。`XLLM_H3_EVAL_DIR` 指向服务端与客户端共享的本地绝对路径，且仅在自验时设置。

## 3. 先关闭再开启

在终端 B 进入相同工作目录，设置与终端 A 相同的 `MODEL`、`FEATURES`、`RUN`。先执行关闭组，等待全部完成。

```bash
set -o pipefail
run_h3_eval() {
  local mode="$1"
  shift
  curl -fsS http://127.0.0.1:8010/health >/dev/null || return 1
  python task_submission/run.py --mode "$mode" --model "$MODEL" \
    --features "$FEATURES" --root "$RUN" "$@" 2>&1 | tee -a "$RUN/client-$mode.log"
}
run_h3_eval off
```

关闭组完成后，在终端 A 用 Ctrl+C 停止刚启动的服务，等待各进程退出，再执行 `bash task_submission/serve.sh on`。就绪后在终端 B 运行 `run_h3_eval on`。保留全部日志。完成后停止本次服务，再按 [METRICS.md](METRICS.md) 独立执行 CPU 评分和音质复核。

每次启动客户端先在 `-1/` 用首条提示词按完整规格预热。正式请求固定 `960*544`、124 帧、24 FPS、32 kHz 双声道和 `seed = 42 + id`。`MiniMaxH3Scheduler::set_timesteps(n)` 产生 `n+1` 个 sigma 点，因此向 `/v1/video/generation` 传 `num_inference_steps=49`。`h3_eval_id` 仅用于命名和核对记录。客户端从 8 份日志核对分支、种子、真实输入特征和初始噪声指纹。每条锁定原始音视频与评分脚本的 SHA-256，写入 `input.json` 和 `preview.mp4`，评分仅用服务端在压缩前保存的 `video.rgb` 和 `audio.f32`。

- 单条联调可在独立 `RUN` 目录分别执行 `run_h3_eval off --smoke` 和 `run_h3_eval on --smoke`，同样先停旧服务再切换。只验证首条及预热，不生成 50 条正式结论。
- 中断恢复时先将未完成的 ID 目录移到本次输出目录以外，保留故障日志。使用同一二进制、参数和权重重新启动对应组，加 `--resume` 重新预热并核对已有完整样本。更换配置请新建 `RUN`。
- 在本地可用 `python -m unittest -v task_submission.test_run` 验证输入锁定、HTTP 格式、错误分支和缺帧检查。这些测试不需要模型或 NPU。
