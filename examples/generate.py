# python examples/generate.py --model /path/to/Qwen3 --model_impl python
# python examples/generate.py --model /path/to/Qwen3-VL --model_impl python --image a.jpg b.jpg

from pathlib import Path

from xllm import LLM, ArgumentParser, SamplingParams

parser = ArgumentParser()
parser.parser.add_argument("--image", type=Path, nargs="+", help="One or more images for a Qwen vision model.")
args = vars(parser.parse_args())
images = args.pop("image")

if images:
    if args["language_model_only"]:
        parser.parser.error("--image cannot be used with --language_model_only")
    # Qwen requires one image placeholder for each image, in input order.
    placeholders = "<|vision_start|><|image_pad|><|vision_end|>" * len(images)
    question = (
        "Describe this image in one short sentence."
        if len(images) == 1
        else "Compare these images in one short sentence, referring to them in order."
    )
    prompts = [
        {
            "prompt": (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{placeholders}{question}<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            "multi_modal_data": {"image": [image.read_bytes() for image in images]},
        }
    ]
    sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
else:
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=10)

llm = LLM(**args)
for output in llm.generate(prompts, sampling_params=sampling_params):
    print(f"Prompt: {output.prompt!r}, Generated text: {output.outputs[0].text!r}")

llm.finish()
