"""AI model taxonomy: architecture families (LLM, dLLM, LNN, SSM, Diffusion, VLM, Audio, Embedding)
and application tasks (text-generation, text-to-image, image-text-to-text, ...), plus deterministic
auto-classification from model names, Hugging Face repo IDs, and pipeline tags.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable


class AiModelArchitecture(str, enum.Enum):
    LLM = "LLM"
    DLLM = "DLLM"
    LNN = "LNN"
    SSM = "SSM"
    DIFFUSION = "DIFFUSION"
    VLM = "VLM"
    AUDIO = "AUDIO"
    EMBEDDING = "EMBEDDING"
    OTHER = "OTHER"


class AiModelTask(str, enum.Enum):
    TEXT_GENERATION = "text-generation"
    TEXT_TO_IMAGE = "text-to-image"
    IMAGE_TEXT_TO_TEXT = "image-text-to-text"
    FEATURE_EXTRACTION = "feature-extraction"
    AUTOMATIC_SPEECH_RECOGNITION = "automatic-speech-recognition"
    TEXT_TO_SPEECH = "text-to-speech"
    TEXT_CLASSIFICATION = "text-classification"
    IMAGE_CLASSIFICATION = "image-classification"
    VIDEO_GENERATION = "video-generation"
    OTHER = "other"


ARCHITECTURES_CATALOG: tuple[dict[str, str], ...] = (
    {
        "value": AiModelArchitecture.LLM.value,
        "label": "LLM",
        "description": "Autoregressive language models (Qwen, Llama, Mistral, DeepSeek, Phi, GGUF)",
    },
    {
        "value": AiModelArchitecture.DLLM.value,
        "label": "dLLM",
        "description": "Diffusion language models (LLaDA, Dream, Mercury, MDLM, SEDD)",
    },
    {
        "value": AiModelArchitecture.LNN.value,
        "label": "LNN",
        "description": "Liquid Neural Networks & Liquid Foundation Models (LFM, LTC, CfC, NCP)",
    },
    {
        "value": AiModelArchitecture.SSM.value,
        "label": "SSM / Hybrid",
        "description": "State-space & recurrent architectures (Mamba, Jamba, RWKV, Hyena, Zamba)",
    },
    {
        "value": AiModelArchitecture.VLM.value,
        "label": "VLM / Multimodal",
        "description": "Vision/audio-language multimodal models (Gemma-4, Qwen-VL, LLaVA, Pixtral)",
    },
    {
        "value": AiModelArchitecture.DIFFUSION.value,
        "label": "Diffusion",
        "description": "Image & video diffusion generators (Stable Diffusion, SDXL, SD-Turbo, Flux, ControlNet)",
    },
    {
        "value": AiModelArchitecture.AUDIO.value,
        "label": "Audio / Speech",
        "description": "ASR, TTS & audio synthesis (Whisper, Kokoro, XTTS, Bark, MusicGen)",
    },
    {
        "value": AiModelArchitecture.EMBEDDING.value,
        "label": "Embedding / Reranker",
        "description": "Dense vector encoders & rerankers for RAG (BGE, E5, Nomic, Jina, GTE)",
    },
    {
        "value": AiModelArchitecture.OTHER.value,
        "label": "Other",
        "description": "Custom architectures, classifiers & general-purpose weights",
    },
)

TASKS_CATALOG: tuple[dict[str, str], ...] = (
    {"value": AiModelTask.TEXT_GENERATION.value, "label": "Text Generation", "description": "Chat, reasoning & code"},
    {"value": AiModelTask.TEXT_TO_IMAGE.value, "label": "Image Generation", "description": "txt2img, img2img & ControlNet"},
    {"value": AiModelTask.IMAGE_TEXT_TO_TEXT.value, "label": "Multimodal / Vision", "description": "Image/audio + text understanding"},
    {"value": AiModelTask.FEATURE_EXTRACTION.value, "label": "Embeddings / RAG", "description": "Dense embeddings & retrieval"},
    {"value": AiModelTask.AUTOMATIC_SPEECH_RECOGNITION.value, "label": "Speech Recognition (ASR)", "description": "Audio to text transcription"},
    {"value": AiModelTask.TEXT_TO_SPEECH.value, "label": "Audio / TTS", "description": "Speech & music synthesis"},
    {"value": AiModelTask.TEXT_CLASSIFICATION.value, "label": "Text Classification", "description": "Classification, NLI & reranking"},
    {"value": AiModelTask.IMAGE_CLASSIFICATION.value, "label": "Image Classification", "description": "Vision classification & tagging"},
    {"value": AiModelTask.VIDEO_GENERATION.value, "label": "Video Generation", "description": "Text/image to video"},
    {"value": AiModelTask.OTHER.value, "label": "Other", "description": "General-purpose or custom task"},
)

_ARCH_VALUES = {a.value for a in AiModelArchitecture}
_TASK_VALUES = {t.value for t in AiModelTask}

_PIPELINE_TASK_MAP: dict[str, str] = {
    "text-generation": AiModelTask.TEXT_GENERATION.value,
    "text2text-generation": AiModelTask.TEXT_GENERATION.value,
    "conversational": AiModelTask.TEXT_GENERATION.value,
    "text-to-image": AiModelTask.TEXT_TO_IMAGE.value,
    "image-to-image": AiModelTask.TEXT_TO_IMAGE.value,
    "image-text-to-text": AiModelTask.IMAGE_TEXT_TO_TEXT.value,
    "any-to-any": AiModelTask.IMAGE_TEXT_TO_TEXT.value,
    "image-to-text": AiModelTask.IMAGE_TEXT_TO_TEXT.value,
    "visual-question-answering": AiModelTask.IMAGE_TEXT_TO_TEXT.value,
    "feature-extraction": AiModelTask.FEATURE_EXTRACTION.value,
    "sentence-similarity": AiModelTask.FEATURE_EXTRACTION.value,
    "automatic-speech-recognition": AiModelTask.AUTOMATIC_SPEECH_RECOGNITION.value,
    "text-to-speech": AiModelTask.TEXT_TO_SPEECH.value,
    "text-to-audio": AiModelTask.TEXT_TO_SPEECH.value,
    "text-classification": AiModelTask.TEXT_CLASSIFICATION.value,
    "zero-shot-classification": AiModelTask.TEXT_CLASSIFICATION.value,
    "token-classification": AiModelTask.TEXT_CLASSIFICATION.value,
    "image-classification": AiModelTask.IMAGE_CLASSIFICATION.value,
    "text-to-video": AiModelTask.VIDEO_GENERATION.value,
    "image-to-video": AiModelTask.VIDEO_GENERATION.value,
}

# Ordered carefully so specialized architectures (dLLM, LNN, SSM, VLM, Diffusion, Audio, Embedding)
# match before the broader LLM patterns.
_ARCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (AiModelArchitecture.DLLM.value, re.compile(r"\b(llada|dllm|diffullm|mdlm|sedd|dream[-_]?v0|dream[-_]?org|mercury[-_]?coder|diffusion[-_]?llm|masked[-_]?diffusion)\b", re.I)),
    (AiModelArchitecture.LNN.value, re.compile(r"\b(liquidai|lfm[-_]?[0-9]|lfm2|lnn|ltc[-_]?net|cfc[-_]?net|liquid[-_]?neural|liquid[-_]?foundation)\b", re.I)),
    (AiModelArchitecture.SSM.value, re.compile(r"\b(mamba|jamba|zamba|rwkv|hyena|stripedhyena|bamba|falcon[-_]?mamba)\b", re.I)),
    (AiModelArchitecture.DIFFUSION.value, re.compile(r"\b(sd[-_]?turbo|stable[-_]?diffusion|sdxl|sd3|flux(\.|[-_])?|controlnet|diffusers|kandinsky|pixart|kolors|cogvideo|wan2|hunyuan[-_]?video|ltx[-_]?video)\b", re.I)),
    (AiModelArchitecture.AUDIO.value, re.compile(r"\b(whisper|wav2vec|hubert|kokoro|xtts|bark|parler[-_]?tts|musicgen|audiocraft|seamlessm4t|chatterbox)\b", re.I)),
    (AiModelArchitecture.EMBEDDING.value, re.compile(r"\b(bge[-_]|e5[-_]|nomic[-_]?embed|jina[-_]?embed|gte[-_]|rerank(er)?|minilm|mpnet|snowflake[-_]?arctic[-_]?embed|mxbai[-_]?embed)\b", re.I)),
    (AiModelArchitecture.VLM.value, re.compile(r"\b(gemma[-_]?4|gemma[-_]?3|qwen[0-9.]*[-_]?vl|llava|pixtral|internvl|paligemma|idefics|molmo|florence|smolvlm|minicpm[-_]?v|phi[-_]?[0-9.]+[-_]?vision)\b", re.I)),
    (AiModelArchitecture.LLM.value, re.compile(r"\b(qwen|llama|mistral|mixtral|deepseek|phi[-_]?[0-9]|gemma|yi[-_]|gpt|falcon|command[-_]?r|smollm|tinyllama|olmo|granite|starcoder|codellama|glm[-_]?[0-9]|solar|vicuna|zephyr|hermes|gguf|lora)\b", re.I)),
)

_DEFAULT_TASK_BY_ARCH: dict[str, str] = {
    AiModelArchitecture.LLM.value: AiModelTask.TEXT_GENERATION.value,
    AiModelArchitecture.DLLM.value: AiModelTask.TEXT_GENERATION.value,
    AiModelArchitecture.LNN.value: AiModelTask.TEXT_GENERATION.value,
    AiModelArchitecture.SSM.value: AiModelTask.TEXT_GENERATION.value,
    AiModelArchitecture.VLM.value: AiModelTask.IMAGE_TEXT_TO_TEXT.value,
    AiModelArchitecture.DIFFUSION.value: AiModelTask.TEXT_TO_IMAGE.value,
    AiModelArchitecture.AUDIO.value: AiModelTask.AUTOMATIC_SPEECH_RECOGNITION.value,
    AiModelArchitecture.EMBEDDING.value: AiModelTask.FEATURE_EXTRACTION.value,
    AiModelArchitecture.OTHER.value: AiModelTask.OTHER.value,
}


def normalize_architecture(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().upper()
    if not cleaned or cleaned == "AUTO":
        return None
    if cleaned not in _ARCH_VALUES:
        raise ValueError(f"Unsupported architecture '{value}'. Choose one of: {', '.join(sorted(_ARCH_VALUES))}")
    return cleaned


def normalize_task(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower().replace("_", "-")
    if not cleaned or cleaned == "auto":
        return None
    mapped = _PIPELINE_TASK_MAP.get(cleaned, cleaned)
    if mapped not in _TASK_VALUES:
        raise ValueError(f"Unsupported task '{value}'. Choose one of: {', '.join(sorted(_TASK_VALUES))}")
    return mapped


def classify_ai_model(
    *,
    name: str,
    repo_id: str | None = None,
    pipeline_tag: str | None = None,
    tags: Iterable[str] | None = None,
) -> tuple[str, str]:
    """Deterministically infer ``(architecture, task)`` from name, repo ID, pipeline tag, and tags."""
    tag_list = [str(t).strip() for t in (tags or ()) if str(t).strip()]
    haystack = " ".join(part for part in (name or "", repo_id or "", pipeline_tag or "", *tag_list) if part)

    arch: str | None = None
    for candidate, pattern in _ARCH_PATTERNS:
        if pattern.search(haystack):
            arch = candidate
            break

    mapped_task = _PIPELINE_TASK_MAP.get((pipeline_tag or "").strip().lower().replace("_", "-"))
    if arch is None and mapped_task:
        arch_by_task = {
            AiModelTask.TEXT_TO_IMAGE.value: AiModelArchitecture.DIFFUSION.value,
            AiModelTask.VIDEO_GENERATION.value: AiModelArchitecture.DIFFUSION.value,
            AiModelTask.IMAGE_TEXT_TO_TEXT.value: AiModelArchitecture.VLM.value,
            AiModelTask.FEATURE_EXTRACTION.value: AiModelArchitecture.EMBEDDING.value,
            AiModelTask.AUTOMATIC_SPEECH_RECOGNITION.value: AiModelArchitecture.AUDIO.value,
            AiModelTask.TEXT_TO_SPEECH.value: AiModelArchitecture.AUDIO.value,
            AiModelTask.TEXT_GENERATION.value: AiModelArchitecture.LLM.value,
        }
        arch = arch_by_task.get(mapped_task, AiModelArchitecture.OTHER.value)

    if arch is None:
        arch = AiModelArchitecture.OTHER.value

    if mapped_task:
        task = mapped_task
    elif arch == AiModelArchitecture.DIFFUSION.value and re.search(r"\b(video|wan2|cogvideo|ltx[-_]?video)\b", haystack, re.I):
        task = AiModelTask.VIDEO_GENERATION.value
    elif arch == AiModelArchitecture.AUDIO.value and re.search(r"\b(tts|kokoro|bark|xtts|musicgen|parler|chatterbox)\b", haystack, re.I):
        task = AiModelTask.TEXT_TO_SPEECH.value
    elif re.search(r"\brerank(er)?\b", haystack, re.I):
        task = AiModelTask.TEXT_CLASSIFICATION.value
    else:
        task = _DEFAULT_TASK_BY_ARCH.get(arch, AiModelTask.OTHER.value)

    return arch, task


def resolve_model_taxonomy(
    *,
    name: str,
    architecture: str | None = None,
    task: str | None = None,
    repo_id: str | None = None,
    pipeline_tag: str | None = None,
    tags: Iterable[str] | None = None,
) -> tuple[str, str]:
    """Use explicit caller values when provided; auto-classify any omitted or ``AUTO`` field."""
    inferred_arch, inferred_task = classify_ai_model(
        name=name, repo_id=repo_id, pipeline_tag=pipeline_tag, tags=tags
    )
    resolved_arch = normalize_architecture(architecture) or inferred_arch
    resolved_task = normalize_task(task) or (
        _DEFAULT_TASK_BY_ARCH.get(resolved_arch, inferred_task) if architecture else inferred_task
    )
    return resolved_arch, resolved_task
