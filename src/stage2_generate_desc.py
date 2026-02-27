import os
import yaml
import torch
from pathlib import Path
import argparse
from tqdm import tqdm
import logging
import re
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def normalize_text(text: str) -> str:
    """Strip surrounding quotes and collapse whitespace."""
    if text is None:
        return ""
    cleaned = str(text).strip()
    for _ in range(4):
        if (cleaned.startswith("'''") and cleaned.endswith("'''")) or (
            cleaned.startswith('"""') and cleaned.endswith('"""')
        ):
            cleaned = cleaned[3:-3].strip()
            continue
        if (cleaned.startswith("'") and cleaned.endswith("'")) or (
            cleaned.startswith('"') and cleaned.endswith('"')
        ):
            cleaned = cleaned[1:-1].strip()
            continue
        break
    return " ".join(cleaned.split())


def clean_desc(text: str) -> str:
    """Clean model output into a normalized description.

    Lowercases, strips punctuation artifacts, collapses whitespace.
    Does NOT truncate word count — the model decides natural length.
    """
    cleaned = normalize_text(text)
    cleaned = cleaned.replace("\n", " ").replace("\t", " ")
    # Remove leading bullets / numbering (e.g. "1.", "-", "*")
    cleaned = re.sub(r"^\s*[\-\*\d]+[\.\)]\s*", "", cleaned)
    # Collapse whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Lowercase
    cleaned = cleaned.lower()
    # Remove trailing period / colon
    cleaned = cleaned.rstrip(".:;,")
    if not cleaned:
        return "unknown object"
    return cleaned


def load_model(model_path: str = "Qwen/Qwen2-VL-7B-Instruct"):
    """Load Qwen2-VL model and processor.

    Tries local cache first (no HTTP requests) and falls back to
    downloading from HuggingFace Hub on the very first run.
    """
    logging.info("Loading Qwen2-VL model from %s ...", model_path)
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            local_files_only=True,
        )
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    except OSError:
        logging.info("Model not found locally. Downloading from HuggingFace Hub (first time only) ...")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_path)
    logging.info("Model loaded successfully.")
    return model, processor


def generate_description(
    model,
    processor,
    image_paths: list[str],
    prompt_type: str,
    other_descs: list[str] = None,
    sam3_prompt: str = None,
    folder_name: str = None,
) -> str:
    if prompt_type == "overall":
        hint = f" The video folder is named '{folder_name}'." if folder_name else ""
        prompt_text = (
            "These are keyframes from a video."
            f"{hint}"
            " Describe the overall scene and main action in one concise English sentence."
            " Include: who or what is present, what they are doing, and the general setting."
            " Do not describe fine details like specific text on clothing or tiny patterns."
            " Output only one sentence in English, lowercase, no period at the end, no extra explanation."
        )
    elif prompt_type == "mask":
        hint = (
            f" Hint: this object was originally selected with the keyword '{sam3_prompt}'."
            if sam3_prompt
            else ""
        )
        prompt_text = (
            "These are keyframes from a video. A green bounding box highlights ONE specific object."
            f"{hint}"
            " Describe ONLY the single object inside the green box in a short English phrase (5-12 words)."
            " There is exactly ONE target — even if similar objects exist nearby, describe only the one inside the box."
            " Include: what it is, any distinctive appearance feature (e.g. clothing, mask, accessory, equipment), and its posture or action."
            " Good examples: 'a hooded person wearing a white mask, standing', 'a bear standing on hind legs', 'a man in a black shirt with arms raised', 'a cat wearing a red bow, walking'."
            " Be cautious about colors near the green box edges, but do mention clearly visible distinctive features."
            " Do NOT describe the environment, background, or other objects outside the box."
            " Output only one short phrase, lowercase, no period, no extra explanation."
        )
    elif prompt_type == "background":
        foreground_str = ", ".join(other_descs) if other_descs else "various objects"
        prompt_text = (
            "These are keyframes from a video."
            f" The main foreground subjects are: {foreground_str}."
            " Describe ONLY the background setting and environment in a short English phrase (3-8 words),"
            " EXCLUDING the foreground subjects mentioned above."
            " Output only one short phrase, lowercase, no period, no extra explanation."
        )
    else:
        raise ValueError(f"Invalid prompt_type: {prompt_type!r}")

    # overall: one concise sentence; mask: short phrase with features; background: short phrase
    max_tokens = {"overall": 60, "mask": 36, "background": 24}[prompt_type]

    content = [{"type": "image", "image": path} for path in image_paths]
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return clean_desc(output_text)


def process_video_folder(folder_path: Path, model, processor):
    keyframes_dir = folder_path / "keyframes"
    if not keyframes_dir.exists():
        logging.warning("Keyframes directory not found in %s. Skipping.", folder_path)
        return

    # Load config.yaml to get sam3_prompts
    config_path = folder_path / "config.yaml"
    sam3_prompts: dict[str, str] = {}
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config_data = yaml.safe_load(f)
                if "segments" in config_data:
                    for segment in config_data["segments"]:
                        mask_name = Path(segment.get("mask_path", "")).stem
                        prompt = segment.get("sam3_prompt", "")
                        if mask_name and prompt:
                            sam3_prompts[mask_name] = prompt
        except Exception as e:
            logging.error("Failed to read config.yaml in %s: %s", folder_path, e)

    desc_dict: dict[str, str] = {}

    # 1. Generate overall video description
    orig_dir = keyframes_dir / "original"
    if orig_dir.exists():
        image_paths = sorted(orig_dir.glob("*.jpg"))
        if image_paths:
            try:
                folder_name_clean = folder_path.name.replace("-", " ").replace("_", " ")
                desc = generate_description(
                    model,
                    processor,
                    [str(p) for p in image_paths],
                    "overall",
                    folder_name=folder_name_clean,
                )
                desc_dict["overall"] = desc
                logging.info("[%s] overall: %s", folder_path.name, desc)
            except Exception as e:
                logging.error("Failed to generate overall description for %s: %s", folder_path, e)

    # 2. Generate mask descriptions
    mask_descs: list[str] = []
    for mask_dir in sorted(keyframes_dir.iterdir()):
        if not mask_dir.is_dir() or mask_dir.name in ("original", "background"):
            continue

        mask_name = mask_dir.name
        image_paths = sorted(mask_dir.glob("*.jpg"))
        if not image_paths:
            continue

        try:
            sam3_prompt = sam3_prompts.get(mask_name)
            desc = generate_description(
                model,
                processor,
                [str(p) for p in image_paths],
                "mask",
                sam3_prompt=sam3_prompt,
            )
            desc_dict[mask_name] = desc
            mask_descs.append(desc)
            logging.info("[%s] %s: %s", folder_path.name, mask_name, desc)
        except Exception as e:
            logging.error("Failed to generate description for %s in %s: %s", mask_name, folder_path, e)

    # 3. Generate background description
    bg_dir = keyframes_dir / "background"
    if bg_dir.exists():
        image_paths = sorted(bg_dir.glob("*.jpg"))
        if image_paths:
            try:
                desc = generate_description(
                    model,
                    processor,
                    [str(p) for p in image_paths],
                    "background",
                    mask_descs,
                )
                desc_dict["background"] = desc
                logging.info("[%s] background: %s", folder_path.name, desc)
            except Exception as e:
                logging.error("Failed to generate background description for %s: %s", folder_path, e)

    # Save to desc.yaml
    if desc_dict:
        output_file = folder_path / "desc.yaml"
        with open(output_file, "w", encoding="utf-8") as f:
            yaml.safe_dump(desc_dict, f, allow_unicode=True, sort_keys=False, width=1000)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: Generate concise English descriptions for each mask target using Qwen2-VL."
    )
    parser.add_argument("--data_dir", type=str, default="data/OurBench", help="Path to the dataset directory")
    parser.add_argument("--video_dir", type=str, default=None, help="Optional single video folder path")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate desc.yaml even if it exists")
    parser.add_argument(
        "--model_path",
        type=str,
        default="Qwen/Qwen2-VL-7B-Instruct",
        help="HuggingFace model ID or local path to Qwen2-VL weights",
    )
    args = parser.parse_args()

    if args.video_dir:
        single_dir = Path(args.video_dir)
        if not single_dir.exists() or not single_dir.is_dir():
            logging.error("Video directory %s does not exist or is not a directory.", single_dir)
            return
        video_folders = [single_dir]
        logging.info("Processing 1 video folder.")
    else:
        data_dir = Path(args.data_dir)
        if not data_dir.exists():
            logging.error("Data directory %s does not exist.", data_dir)
            return
        video_folders = sorted(d for d in data_dir.iterdir() if d.is_dir())
        logging.info("Found %d video folders to process.", len(video_folders))

    model, processor = load_model(args.model_path)

    for folder in tqdm(video_folders, desc="Generating descriptions"):
        if (folder / "desc.yaml").exists() and not args.overwrite:
            logging.info("Skipping %s, desc.yaml already exists.", folder.name)
            continue
        process_video_folder(folder, model, processor)

    logging.info("Stage 2: Description generation completed successfully.")


if __name__ == "__main__":
    main()
