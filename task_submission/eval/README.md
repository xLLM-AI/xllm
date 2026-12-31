# Evaluation status

No Ascend 910C / MiniMax-H3 FL2VA evaluation has been run for this independent implementation.

The authoring machine is a Windows laptop without Ascend NPU, CANN, `torch_npu`, or MiniMax-H3 FL2VA weights. Therefore this directory intentionally contains no fabricated metrics, raw frames, audio, or golden outputs.

To produce official acceptance evidence on a target 8-die Ascend 910C host:

1. Build xLLM v0.12.0 with this branch and the required CANN 9.1.0 / Python 3.11.15 / PyTorch 2.10.0 / torch_npu 2.10.0 stack.
2. Prepare MiniMax-H3 FL2VA weights and pre-encoded prompt embeddings for the 50 frozen prompts in `../测试附录/vbench50_seed42.json` (seed = 42 + id).
3. Run paired baseline (`--dit_h3_da_enabled=false`) and candidate (`--dit_h3_da_enabled=true` with a single locked options set) generations at 960x544, 124 frames, 24 FPS, 50 sigma points, same prompt embeddings and initial noise, same-host same-session.
4. Score videos/audio with the task-book definitions: PSNR (FP32, RGB [0,1]), LPIPS (AlexNet v0.1, input [-1,1]), SSIM (11x11 Gaussian, sigma=1.5), audio duration/sample-rate/integrity/quality, joint denoise speedup > 2.1x, and per-rank memory release.
5. Store the resulting raw logs/reports here only after they are actually produced.
