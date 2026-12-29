<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# HiDevLab A3 编译与安装

选择 ARM64 开发镜像 [quay.io/ascend/cann:9.1.0-a3-openeuler24.03-py3.11-devel](https://quay.io/repository/ascend/cann?tab=tags)。核对的 ARM64 镜像摘要为 `sha256:b3a5b0f0b341c1d550a7ea67494256f3368013bc8ca1bc12dce7414d7257975a`。该镜像提供 Python 3.11.15、CANN 9.1.0 和 ATB C++ ABI 1。在实例容器内运行，直接使用平台驱动与挂载的 `/workspace`，无需 Docker。

## 启动构建

从本分支的 Git 仓库根目录执行，保留 `.git` 和 [v0.12.0 基线](https://github.com/xLLM-AI/xllm/tree/a5576fca9227af24f145190bf9e5adc8568b2814)。构建器按 Git 记录拉取并核对所有子模块。先从 `npu-smi info` 核实 910C 的分配，下面选用 16 个 die 中的 0 至 7。若平台分配不同，生成和评测时也要沿用同一组 8 个 die。

```bash
npu-smi info
df -h /workspace
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export H3_BUILD_HOME=/workspace/h3/build-env
bash task_submission/build_a3.sh all
source "$H3_BUILD_HOME/activate"
sha256sum -c "$H3_BUILD_HOME/server.sha256"
```

`all` 包含以下三个阶段，支持分开执行。每次在新终端运行生成或评测命令前，先执行 `source /workspace/h3/build-env/activate`。

| 命令 | 执行内容 |
| --- | --- |
| `bash task_submission/build_a3.sh prepare` | 在专用容器内用 yum 安装 C++、Rust、RDMA 等开发依赖，创建隔离的 Python 环境和 ATB 副本，准备 vcpkg、TileLang、Triton 及 Git 子模块，最后检查环境。 |
| `bash task_submission/build_a3.sh check` | 对已准备好的环境复核工具包、开发文件、包版本及子模块，并在 8 个可见 die 上分别执行张量加法。 |
| `bash task_submission/build_a3.sh build` | 先检查环境，再执行 `python setup.py install --device npu --deps --tilelang-jobs 12`，构建并安装本分支 Release wheel，检查服务二进制中的加速开关、H3 参数及 SHA-256。 |

初次安装需要实例内 root 权限及网络访问。上游构建会按需安装 Mooncake 依赖、Go 及自定义 xllm_ops，工具包目录须可写。128 核、1024 GB 主机默认使用 `MAX_JOBS=64` 和 `TILELANG_JOBS=12`，可通过同名环境变量调整。300 GB 工作盘还要容纳约 134.2 GiB 权重和约 20 GB 原始输出，脚本将 ccache 限制在 4 GB，并让 [vcpkg](https://learn.microsoft.com/en-us/vcpkg/commands/install) 在每个依赖安装后清理构建临时目录。下载与构建都使用同一份源码，不要重复存放模型。

## 版本和证据

- [xLLM 的 A3 开发环境](https://quay.io/repository/jd_xllm/xllm-ai?tab=tags) 仅用作依赖清单。脚本采用其 [vcpkg ARM 包](https://gitcode.com/zh_-/dockerfile/releases/download/base/vcpkg-src-arm-260801.tar.gz) 和 [ATB 扩展](https://gitcode.com/xLLM-AI/xllm/releases/download/v0.10.0/ops_customize_aarch64.tar.gz)，ATB 扩展安装到工作盘副本。Triton Ascend 使用 [3.2.2 的 cp311 ARM64 包](https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/)，TileLang 使用 [v0.12.0 指定的 A3 包](https://github.com/xLLM-AI/xllm/blob/v0.12.0/xllm/compiler/tilelang/tilelang_ascend_install.py)。
- 采用 [PyTorch 2.10.0+cpu](https://download.pytorch.org/whl/cpu/torch/) 配合 [torch_npu 2.10.0](https://pypi.org/project/torch-npu/2.10.0/) 驱动 NPU。[昇腾版本表](https://github.com/Ascend/pytorch/blob/master/docs/zh/release_notes.md) 对 CANN 9.1.0 推荐 `2.10.0.post4`。任务书明确指定 `2.10.0`，脚本严格锁定该版本，实际兼容性需通过目标机编译和运行验证。
- 在 `$H3_BUILD_HOME` 保留 `environment.json`、`npu-smi.txt`、`packages.txt`、`commit.txt`、`submodules.txt`、`vcpkg-head.txt`、`build.log`、`server-help.txt` 和 `server.sha256`。这些文件记录环境及构建检查。音视频生成与验收按 [RUN.md](RUN.md) 继续。
