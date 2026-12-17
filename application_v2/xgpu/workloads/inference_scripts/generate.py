# Text-to-image generation with diffusers (Stable Diffusion, SDXL, Flux, ...), run in
# XGPU_INFERENCE_IMAGE by the image-generation workload as ``python -c "ARGS = {...}; <this file>"``.
# Not imported by the backend.
#
# ARGS:
#   model       directory of the pipeline (a diffusers snapshot: model_index.json, unet/, vae/, ...)
#   device      CUDA | CPU
#   prompts     the job's prompts; items refer to them by position
#   negative_prompt, width, height, steps, guidance_scale
#   items       [{"index": n, "prompt": position in prompts, "seed": s}]
#   out         output directory: images/img_<index>.png and metadata/<start>_<end>.jsonl
#
# The noise of each image comes from a CPU generator seeded with its own seed, so the same item
# starts from the same latents on any node. Prints "Item:<index>" after each image.

import json
import os
import sys

import torch
from diffusers import AutoPipelineForText2Image

args = ARGS  # noqa: F821 - defined by the backend in front of this script


def device():
    if args["device"] == "CUDA":
        if not torch.cuda.is_available():
            sys.exit("CUDA requested but no GPU is visible in the container")
        return "cuda"
    return "cpu"


def load_pipeline(target, dtype):
    mode = args.get("mode", "txt2img")
    if mode == "img2img":
        from diffusers import AutoPipelineForImage2Image

        return AutoPipelineForImage2Image.from_pretrained(args["model"], torch_dtype=dtype, local_files_only=True)
    if mode == "controlnet":
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

        controlnet = ControlNetModel.from_pretrained(args["controlnet_dir"], torch_dtype=dtype, local_files_only=True)
        return StableDiffusionControlNetPipeline.from_pretrained(
            args["model"], controlnet=controlnet, torch_dtype=dtype, local_files_only=True
        )
    return AutoPipelineForText2Image.from_pretrained(args["model"], torch_dtype=dtype, local_files_only=True)


def _select_dtype(target):
    """Choose optimal universal dtype from device capabilities (bf16 -> fp16 on CUDA, fp32 on CPU)."""
    if target != "cuda":
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def main():
    target = device()
    dtype = _select_dtype(target)
    mode = args.get("mode", "txt2img")
    pipe = load_pipeline(target, dtype)
    pipe = pipe.to(target)
    if target == "cuda" and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)

    items = args["items"]
    images_dir = os.path.join(args["out"], "images")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(os.path.join(args["out"], "metadata"), exist_ok=True)
    metadata = os.path.join(args["out"], "metadata", f"{items[0]['index']:06d}_{items[-1]['index']:06d}.jsonl")

    with open(metadata, "w", encoding="utf-8") as out:
        for item in items:
            prompt = args["prompts"][item["prompt"]]
            options = {
                "prompt": prompt,
                "num_inference_steps": args["steps"],
                "guidance_scale": args["guidance_scale"],
                "generator": torch.Generator(device="cpu").manual_seed(item["seed"]),
            }
            if mode == "txt2img":
                options["width"] = args["width"]
                options["height"] = args["height"]
            else:
                from PIL import Image

                src = Image.open(item["input_image"]).convert("RGB").resize((args["width"], args["height"]))
                options["image"] = src
                if mode == "img2img":
                    options["strength"] = args.get("strength", 0.75)
                elif mode == "controlnet":
                    options["controlnet_conditioning_scale"] = args.get("controlnet_conditioning_scale", 1.0)
            if args.get("negative_prompt"):
                options["negative_prompt"] = args["negative_prompt"]  # not every pipeline takes one
            image = pipe(**options).images[0]
            name = f"images/img_{item['index']:06d}.png"
            image.save(os.path.join(args["out"], name))
            record = {"index": item["index"], "file": name, "prompt": prompt, "seed": item["seed"], "mode": mode}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"Item:{item['index']}", flush=True)


main()
