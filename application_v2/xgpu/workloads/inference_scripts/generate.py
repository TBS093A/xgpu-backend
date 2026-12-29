# Text-to-image / img2img / ControlNet generation with diffusers (Stable Diffusion, SDXL, Flux, ...),
# run in XGPU_INFERENCE_IMAGE (or native uv venv) as ``python -c "ARGS = {...}; <this file>"``.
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

import inspect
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


def _select_dtype(target):
    """Choose optimal universal dtype from GPU compute capability (SM 8.0+ -> bf16, older CUDA -> fp16, CPU -> fp32)."""
    if target != "cuda":
        return torch.float32
    major = 0
    if hasattr(torch.cuda, "get_device_capability"):
        try:
            major = torch.cuda.get_device_capability(0)[0]
        except Exception:
            major = 0
    if major >= 8 and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _model_weight_bytes(model_dir):
    """Sum on-disk diffusers weight bytes (prefers safetensors over legacy .bin)."""
    st_bytes, bin_bytes = 0, 0
    for root, _dirs, files in os.walk(model_dir):
        for fname in files:
            path = os.path.join(root, fname)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if fname.endswith(".safetensors"):
                st_bytes += size
            elif fname.endswith((".bin", ".pt", ".ckpt")):
                bin_bytes += size
    return st_bytes or bin_bytes


def _should_use_cpu_offload(target, model_dir):
    """Enable accelerate model CPU offload when pipeline weights exceed 70% of free VRAM."""
    if target != "cuda" or not hasattr(torch.cuda, "mem_get_info"):
        return False
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
    except Exception:
        return False
    weight_bytes = _model_weight_bytes(model_dir)
    if weight_bytes <= 0:
        return False
    return weight_bytes > int(free_bytes * 0.70)


def _filter_supported_kwargs(pipe, options):
    """Drop optional keys (e.g. negative_prompt) unsupported by pipelines like Flux/SD-Turbo."""
    try:
        sig = inspect.signature(pipe.__call__)
    except (TypeError, ValueError):
        return options
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return options
    return {k: v for k, v in options.items() if k in params}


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


def _call_vae_opt(pipe, vae_method, pipe_method):
    vae = getattr(pipe, "vae", None)
    fn = getattr(vae, vae_method, None) or getattr(pipe, pipe_method, None)
    if callable(fn):
        fn()


def _configure_memory(pipe, target, dtype):
    use_offload = _should_use_cpu_offload(target, args["model"])
    if use_offload and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
        print("xgpu: diffusers enabled model CPU offload (VRAM-aware)", flush=True)
    else:
        pipe = pipe.to(target)
    if target == "cuda":
        if dtype == torch.float16 and hasattr(pipe, "upcast_vae"):
            try:
                pipe.upcast_vae()
            except Exception:
                pass
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        _call_vae_opt(pipe, "enable_slicing", "enable_vae_slicing")
        if max(int(args.get("width", 512)), int(args.get("height", 512))) >= 768:
            _call_vae_opt(pipe, "enable_tiling", "enable_vae_tiling")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _build_item_options(item, mode):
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
        options["negative_prompt"] = args["negative_prompt"]
    return prompt, options


def main():
    target = device()
    dtype = _select_dtype(target)
    mode = args.get("mode", "txt2img")
    pipe = _configure_memory(load_pipeline(target, dtype), target, dtype)

    items = args["items"]
    images_dir = os.path.join(args["out"], "images")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(os.path.join(args["out"], "metadata"), exist_ok=True)
    metadata = os.path.join(args["out"], "metadata", f"{items[0]['index']:06d}_{items[-1]['index']:06d}.jsonl")

    with open(metadata, "w", encoding="utf-8") as out:
        for item in items:
            prompt, options = _build_item_options(item, mode)
            safe_options = _filter_supported_kwargs(pipe, options)
            image = pipe(**safe_options).images[0]
            name = f"images/img_{item['index']:06d}.png"
            image.save(os.path.join(args["out"], name))
            record = {"index": item["index"], "file": name, "prompt": prompt, "seed": item["seed"], "mode": mode}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"Item:{item['index']}", flush=True)


if __name__ == "__main__":
    main()
