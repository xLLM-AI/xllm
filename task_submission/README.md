<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# MiniMax-H3 FL2VA · Diffusion Acceleration

| 项目 | 位置 |
| --- | --- |
| 上游基线 | [xLLM-AI/xllm v0.12.0](https://github.com/xLLM-AI/xllm/tree/a5576fca9227af24f145190bf9e5adc8568b2814) |
| 分支 | `feat/h3-diffusion-acceleration`，用 `git rev-parse HEAD` 获取当前提交。正式实测由启动脚本记录在 `$RUN/commit.txt` |
| 策略与采集 | [xllm/models/dit/acceleration](../xllm/models/dit/acceleration) |
| 原生接入 | [pipeline_minimax_h3.h](../xllm/models/dit/pipelines/pipeline_minimax_h3.h) 与 [transformer_minimax_h3.h](../xllm/models/dit/transformers/transformer_minimax_h3.h) |
| 原始测试附录 | [vbench50_seed42.json](vbench50_seed42.json)，SHA-256 为 `c37c88539c665cfcd12737cf072121f7d84f4bb9af5ea1e2d697573b45b2b499` |

## 运行

1. 阅读[算法和回退设计](DESIGN.md)。按[编译说明](BUILD.md)准备 910C、CANN 9.1.0、Python 3.11.15、torch 和 torch_npu 2.10.0。选定 8 个 die 后两组保持一致。
2. 在仓库根目录按[推理说明](RUN.md)准备原始权重、冻结文本特征，先关闭再开启加速。两次运行共用相同版本和二进制、输入及评分脚本。
3. 按[评分说明](METRICS.md)检查每条输入的两份原始 RGB、双声道音频、各 8 份日志。缺样本不得生成 50 条结论。音质独立复核。
4. 保留 `$RUN` 下的原始记录和 `scores/`。自验交付目录为 `task_submission/`，不要将模型或原始大文件提交到 Git。设备实测未完成前不能宣称已通过验收。

## 独立开关

启动 xLLM 服务前设置以下环境变量，变更后重启进程。所有 rank 配置相同。原有 HTTP 调用、采样时间表、权重和输出格式不变。

```bash
# 开启，首块常驻，使用 --enable_rolling_load=false
export XLLM_H3_ACCEL_ENABLED=1
export XLLM_H3_ACCEL_THRESHOLD=0.3
export XLLM_H3_ACCEL_POWER=3.0
# 关闭并返回原生路径
export XLLM_H3_ACCEL_ENABLED=0
```

默认关闭。阈值为非负有限数，幂为正有限数。仅自验服务设置 `XLLM_H3_EVAL_DIR`。正常推理不需要额外参数。

## 本地功能测试

在有 C++20、glog 开发包、PyTorch 和评分依赖的环境运行

```bash
bash task_submission/test_host.sh
python -m unittest -v task_submission.test_run task_submission.test_evaluate
```

C++ 测试直接编译策略及仓库自带的 H3 调度器头文件。只为未使用的模型加载接口提供声明。覆盖 FP64 FFT 对照、非均匀及反向时间表、条件行、两步复用后的校正、连续刷新、异常值和零间隔、双线程归约、重入和异常退出。全刷新对照逐步比较两路原生调度器 49 个区间的结果。Python 测试包含原始附件和特征指纹、HTTP、输入配对、缺失和异常数据、帧指标与未舍入阈值。以上项目不替代真机联合推理。
