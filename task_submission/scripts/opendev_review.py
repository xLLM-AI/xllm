#!/usr/bin/env python3
"""Parallel OpenDev gpt-6.3-astra review lanes for the Diffusion Acceleration task."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = Path("/Users/zyfz/Desktop/比赛/25_昇腾任务广场/任务书/diffusion_accel/Diffusion Acceleration 算法开发")
TASK_MD = (TASK_DIR / "Diffusion_Acceleration_算法开发任务书.md").read_text(encoding="utf-8")

sys.path.insert(0, "/Users/zyfz/Desktop/比赛/30_Devpost2027黑客松/_tools")
import opendev  # noqa: E402

MODEL = "gpt-6.3-astra"
SYSTEM = (
    "你是资深多模态生成模型与推理系统评审专家，熟悉 xLLM、DiT/流匹配、音视频联合去噪、"
    "昇腾 910C / CANN / vLLM-Ascend。请直接、具体、按严重级别给结论，指出代码和文档中的真实缺陷，"
    "不要客套，不要编造文件内容。所有发现请给出文件位置或原文依据。"
)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def diff_text() -> str:
    import subprocess

    return subprocess.run(
        ["git", "-C", str(ROOT / "xllm"), "diff", "--", "xllm/core/common/global_flags.h",
         "xllm/core/framework/config/dit_config.h", "xllm/core/framework/config/dit_config.cpp",
         "xllm/models/dit/pipelines/pipeline_minimax_h3.h"],
        capture_output=True, text=True,
    ).stdout


def lanes() -> dict[str, tuple[str, str]]:
    """name -> (prompt, context note)."""
    out = {}
    task_header = (
        "以下是《Diffusion Acceleration 算法开发任务书》全文：\n\n<<<TASK_BOOK\n"
        + TASK_MD + "\nTASK_BOOK>>>\n\n"
    )

    # 1. Algorithm design review
    out["astra_01_design"] = (
        task_header
        + "以下是我们的 Python 参考实现 diffusion_accel/strategy.py（核心策略），以及 config.py / spectral.py：\n\n"
        + "<<<CONFIG\n" + read("diffusion_accel/config.py") + "\nCONFIG>>>\n\n"
        + "<<<SPECTRAL\n" + read("diffusion_accel/spectral.py") + "\nSPECTRAL>>>\n\n"
        + "<<<STRATEGY\n" + read("diffusion_accel/strategy.py") + "\nSTRATEGY>>>\n\n"
        + "请你做算法设计评审（不是泛泛夸奖，我要可落地的缺陷清单）：\n"
        "1) 对照任务书的接口阶段顺序、三部件定义（频谱门控、SGVE、RAIC）以及任务书里的指标与约束，"
        "逐条判断实现是否一致；有偏差的地方按【严重】【中等】【轻微】列出，说明为什么错、会怎样在 910C 验收中炸、怎么改。\n"
        "2) 检查公式细节：频谱探针 log1p(|F|).mean(D) 的归一化、batch 标准化、p 次幂距离、阈值判定、"
        "SGVE 外推比例、RAIC 误差公式与纠正项作用范围，是否有数学上站不住的地方。\n"
        "3) 检查状态机与边界：cond rows 拼接、verify_step、cache 失效与释放、NaN、跨 rank 同步、"
        "scheduler 时间步与 terminal time grid、cond=0 或 time_epsilon 等。\n"
        "4) 参数默认值 0.3 / 3.0 / 1.0 / max_extrapolation_ratio=4.0 是否合理；是否可能达不到 2.1x 加速或 PSNR>25.4 / LPIPS<0.12 / SSIM>0.84。\n"
        "5) 最后给一个结论：当前设计是否值得提交 910C 验收，还缺哪些实验或修正。\n"
        "输出用中文，带编号，不要空话，尽量引用行号或函数名。"
    )

    # 2. Python code review
    out["astra_02_pycode"] = (
        "以下是我们为昇腾任务广场 Diffusion Acceleration 算法开发写的 Python 参考实现包（用于自验和 C++ 对齐）：\n\n"
        + "<<<STRATEGY\n" + read("diffusion_accel/strategy.py") + "\nSTRATEGY>>>\n\n"
        + "<<<SPECTRAL\n" + read("diffusion_accel/spectral.py") + "\nSPECTRAL>>>\n\n"
        + "<<<CONFIG\n" + read("diffusion_accel/config.py") + "\nCONFIG>>>\n\n"
        + "<<<RUNNER\n" + read("diffusion_accel/runner.py") + "\nRUNNER>>>\n\n"
        + "<<<SCHEDULERS\n" + read("diffusion_accel/schedulers.py") + "\nSCHEDULERS>>>\n\n"
        + "<<<PARALLEL\n" + read("diffusion_accel/parallel.py") + "\nPARALLEL>>>\n\n"
        + "以下为现有测试名称清单（39 条 pytest 已通过）：\n"
        + "tests/test_config_and_spectral.py: " + " / ".join(
            line.strip().removeprefix("def ") for line in read("tests/test_config_and_spectral.py").splitlines() if line.strip().startswith("def test_")
        ) + "\n"
        + "tests/test_strategy.py: " + " / ".join(
            line.strip().removeprefix("def ") for line in read("tests/test_strategy.py").splitlines() if line.strip().startswith("def test_")
        ) + "\n"
        + "tests/test_metrics_runner.py: " + " / ".join(
            line.strip().removeprefix("def ") for line in read("tests/test_metrics_runner.py").splitlines() if line.strip().startswith("def test_")
        ) + "\n\n"
        + "请做严格代码审查，重点：\n"
        "1) 真实 bug（形状、dtype、设备、可变状态泄漏、异常路径下 cache 未清理、reset/reinitialize 语义、日志字段、JSON 序列化 NaN 等）。\n"
        "2) 与任务书验收口径可能不一致的地方（例如：accelerate 时禁用加速需与原生 bitwise 一致、condition rows 不可变、速度 shape 与 scheduler 对接、多 rank 一致性）。\n"
        "3) 测试盲区：哪些未覆盖的分支/边界会导致 910C 上出问题。\n"
        "4) 性能问题：哪些每步 Python 开销在真实 H3 大张量上可能放大。\n"
        "每条发现写：严重级别 | 文件:行号 | 现象 | 为什么错 | 建议修法。不要复述代码，直接给发现；最后按优先级给 Top 5 必改项。"
    )

    # 3. C++ and pipeline integration review
    out["astra_03_cpp"] = (
        task_header
        + "以下是我们给 xLLM v0.12.0 写的 C++ 策略模块（header-only）与 pipeline/配置接入的 git diff。\n"
        "注意：pipeline_minimax_h3.h 改动尚未在完整 vcpkg 环境整编，只做了独立模块编译链接运行验证；"
        "其余 xLLM 基线是 v0.12.0（commit a5576fca9227af24f145190bf9e5adc8568b2814）。\n\n"
        + "<<<DIFFUSION_ACCEL_H\n" + read("xllm/xllm/core/framework/diffusion_accel/diffusion_accel.h") + "\nDIFFUSION_ACCEL_H>>>\n\n"
        + "<<<XLLM_DIFF\n" + diff_text() + "\nXLLM_DIFF>>>\n\n"
        + "请做严格 C++ 与集成审查：\n"
        "1) C++ 头文件是否存在编译问题（torch API、宏/命名空间、std::function 生命周期、拷贝禁忌）、语义与 Python 版本不一致、"
        "数值/形状/设备错误、每步开销、内存泄漏或 cache_bytes 计算错误。\n"
        "2) pipeline_minimax_h3.h 接入是否正确：循环体包裹后原生路径是否真的零改动；"
        "before_step/after_step/scheduler_step/apply_correction/verify_step 的参数与顺序是否与任务书一致；"
        "scheduler 时间步传递、视频/音频速度 shape、condition rows 的 slice、多 rank（sp/cfg group）allreduce 是否线程安全、"
        "单请求状态在多请求并发下的隔离（成员/局部变量）、异常时 reset 清理、switch 关闭时行为。\n"
        "3) 配置接入：dit_config.h/.cpp、global_flags.h 的 flag 名称、默认值、JSON 输出、from_flags/from_json 是否一致，会不会影响别的 pipeline。\n"
        "4) 列出在 910C 真机上编译/运行前必须修的问题（按 P0/P1/P2），以及不能用本机验证、必须在 910C 做的检查项。\n"
        "输出中文，引用具体行号或 diff 片段。"
    )

    # 4. Acceptance contract checklist
    out["astra_04_contract"] = (
        task_header
        + "以下是我们现有交付物的结构和关键片段（任务书之外）：\n"
        + "- Python 参考实现包 diffusion_accel/，tests/ 39 条 pytest 全绿。\n"
        + "- C++ 策略头 xllm/xllm/core/framework/diffusion_accel/diffusion_accel.h；xLLM 配置与 pipeline 接入 diff 如下。\n"
        + "- 独立 C++ 编译验证输出：dit_calls=7 refresh=7 reuse=42 raic=5 cache_bytes=41984，disabled 与原路径 bitwise 一致。\n"
        + "- 代理实验（CPU surrogate，不是 910C）：50 条全部完成；默认配置每条 7 次 DiT / 49 步；CPU 时间加速 4.52x；"
        "latent 视频 PSNR 73.33 dB、音频 67.02 dB；解码 PSNR 72.37；no_raic 消融 4.83x / 57.64 dB；all_refresh 与原生 50/50 逐位一致。"
        "无 910C / 无 MiniMax-H3 权重。\n"
        + "- docs/ 已写 01 算法设计文档、02 自验方案与用例清单、03 自验数据与分析报告；04 昇腾 910C 实测手册、05 盲审记录、PR_BODY、README 待写。\n\n"
        + "<<<XLLM_DIFF\n" + diff_text() + "\nXLLM_DIFF>>>\n\n"
        + "请作为一名按任务书逐条验收的评审判定员，写出**精炼版**审核结论（控制在 4000 字以内）：\n"
        "1) 任务书明确要求的交付物清单（逐条摘出来），并标出我们已有/缺失/证据不足。\n"
        "2) 我们对外声称的数值或结论里，哪些属于无法在本机证明、必须明确标注为代理或未验证的？\n"
        "3) 有没有看起来做了但实际不符合任务书的风险点（接口、日志、算法三部件、配置开关、回退方式、性能口径、数据范围等）。\n"
        "4) 给出提交前必须补齐的清单（按优先级），以及 PR 与提交说明应该写清什么、不能吹什么。\n"
        "不要写代码，直接给审核结论，中文。"
    )

    # 5. Evidence audit (numbers and claims)
    agg = read("results/surrogate_50/aggregate.json")
    manifest = read("results/surrogate_50/manifest.json")
    out["astra_05_evidence"] = (
        task_header
        + "以下是我们的 CPU 代理实验汇总数据 aggregate.json 与 manifest.json（原始逐样本与逐步日志在本地，未贴出；"
        "任何图省事的结论都要标注需要读取原始文件确认）。\n\n"
        + "<<<AGGREGATE\n" + agg + "\nAGGREGATE>>>\n\n"
        + "<<<MANIFEST\n" + manifest + "\nMANIFEST>>>\n\n"
        + "请做一次**证据审计**（不是代码审查）：\n"
        "1) 逐项核对汇总数字的自洽性：调用数、refresh/reuse/raic 计数、CPU/wall 时间、加速比、PSNR/SSIM/LPIPS、"
        "latent PSNR、max_abs_diff、cache_bytes，哪些数字互相矛盾或口径可疑？\n"
        "2) 对照任务书第 3.2、3.3、3.4 节，代理数据能支持什么、不能支持什么？如果有人把这份报告当作 910C 验收结果交上去，哪些表述会被判违规或吹牛？\n"
        "3) 代理实验设计本身的漏洞：代理解码器 sigmoid 饱和是否导致 PSNR/SSIM/LPIPS 虚高？"
        "刷新来源几乎全是 sgve_time_gap 是否说明频谱门控在代理上没被验证？批次、负载、样本量、bootstrap 是否合理？\n"
        "4) 给出写 03 报告、PR 说明、对外汇报时必须保留的限制声明清单，以及还应该补哪个最小对照实验（如果 910C 之前还能补）。\n"
        "中文，直接、具体，控制在 3000 字以内。"
    )

    # 6. Document set review
    out["astra_06_doc_review"] = (
        task_header
        + "以下是我们已写的交付文档、README 与 PR 说明草稿，请做**文档终审**（控制在 4000 字以内）：\n\n"
        + "<<<DOC01\n" + read("docs/01_算法设计文档.md") + "\nDOC01>>>\n\n"
        + "<<<DOC02\n" + read("docs/02_自验方案与用例清单.md") + "\nDOC02>>>\n\n"
        + "<<<DOC03\n" + read("docs/03_自验数据与分析报告.md") + "\nDOC03>>>\n\n"
        + "<<<DOC04\n" + read("docs/04_昇腾910C实测手册.md") + "\nDOC04>>>\n\n"
        + "<<<README\n" + read("README.md") + "\nREADME>>>\n\n"
        + "<<<PR_BODY\n" + read("docs/PR_BODY.md") + "\nPR_BODY>>>\n\n"
        + "审核要求：\n"
        "1) 文档之间、文档与任务书之间有没有互相矛盾或过时表述（测试条数、文件名、数字、命令、分支/提交哈希、开关名）？逐条列位置。\n"
        "2) 有没有把 CPU 代理结果写成或暗示成 910C/真实 H3 验收通过的地方？有没有漏掉的限制声明？\n"
        "3) 任务书第 4 节五类交付件和第 5 节 PR 要求，哪些在文档里承诺了但实际没有对应文件？README、PR_BODY 的「已做/未做」是否诚实、准确？\n"
        "4) 910C 实测手册里的步骤有没有危险或错误的操作指引（接口用法、计时口径、指标口径、编译假设）？\n"
        "5) 列出提交前必须改的 Top 5 文档问题。直接、具体，中文。"
    )
    return out


def run_lane(name: str, prompt: str, max_tokens: int = 9000) -> dict:
    out_path = ROOT / "reviews" / "raw" / f"{name}.md"
    t0 = time.time()
    text = opendev.call(MODEL, prompt, system=SYSTEM, max_tokens=max_tokens, temperature=0.3, out=str(out_path))
    return {"lane": name, "seconds": round(time.time() - t0, 1), "chars": len(text), "error": text.startswith("[ERROR]"), "path": str(out_path)}


def main() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    wanted = sys.argv[1:] or ["astra_01_design", "astra_02_pycode", "astra_03_cpp", "astra_04_contract", "astra_05_evidence", "astra_06_doc_review"]
    all_lanes = lanes()
    unknown = [w for w in wanted if w not in all_lanes]
    if unknown:
        raise SystemExit(f"unknown lanes: {unknown}; available: {sorted(all_lanes)}")
    results = []
    with ThreadPoolExecutor(max_workers=min(4, len(wanted))) as pool:
        futs = {pool.submit(run_lane, name, all_lanes[name]): name for name in wanted}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(json.dumps(res, ensure_ascii=False), flush=True)
    (ROOT / "reviews" / "raw" / "_astra_run_log.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
