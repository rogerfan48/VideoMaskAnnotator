import yaml
import torch
from pathlib import Path
from collections import defaultdict
import argparse
from tqdm import tqdm
import logging
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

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


def index_to_label(index: int) -> str:
    return chr(ord("A") + index)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

def _run_inference(model, processor, image_paths: list[str] | None, prompt_text: str,
                   *, max_new_tokens: int = 320, min_new_tokens: int = 1,
                   do_sample: bool = True, temperature: float = 0.8,
                   top_p: float = 0.9, repetition_penalty: float = 1.08) -> str:
    """Build a Qwen2-VL message with optional images + text, run generation, return decoded text.

    If image_paths is empty or None, runs in text-only mode (no vision input).
    """
    content = []
    if image_paths:
        content.extend({"type": "image", "image": p} for p in image_paths)
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if image_paths:
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
    else:
        inputs = processor(
            text=[text],
            padding=True,
            return_tensors="pt",
        ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return normalize_text(output_text)


# ---------------------------------------------------------------------------
# Phase 1: Edit plan generation
# ---------------------------------------------------------------------------

def _extract_action(
    model,
    processor,
    desc: str,
) -> str:
    """Extract only the action/pose from an English individual description,
    removing all subject identity nouns (bear, man, person, etc.).

    Returns a short Chinese phrase describing ONLY the action.
    """
    prompt_text = f"""以下是一段英文個體描述："{desc}"

請只提取「動作和姿態」，用繁體中文重寫。
- 移除主體名稱（如 bear, man, person, dog 等），用「該角色」代替
- 只保留：姿態、動作、肢體狀態
- 例如："bear standing on hind legs" → "以後腿站立"
- 例如："a man in a black shirt with arms raised" → "雙臂高舉"
- 例如："a person in a white mask, standing" → "站立著"

直接輸出一個繁體中文短語，不加解釋。"""

    raw = _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=60, min_new_tokens=2,
        do_sample=False, temperature=0.1, top_p=0.9,
        repetition_penalty=1.05,
    )
    return raw.split("\n")[0].strip().strip("「」『』\"'")


def _extract_body_profile(
    model,
    processor,
    sam3_prompt: str,
    sample_desc: str,
    overall_desc: str,
) -> str:
    """Ask the model to describe the physical silhouette constraints of the original object.

    This profile is then used to constrain replacement concept generation,
    ensuring the replacement fits the same video mask shape.
    The overall scene description provides size context relative to other objects.
    """
    prompt_text = f"""原始物體類別：{sam3_prompt}
個體描述：{sample_desc}
場景描述（用於判斷相對大小）：{overall_desc}

這個物體將用於影片遮罩編輯，替換後的物體必須能夠吻合原始遮罩的輪廓。
請描述這個物體的關鍵體型特徵，讓替換物能匹配相同的遮罩形狀：
- 身體輪廓形狀（如：鳥形、四足獸形、人形、魚形等）
- 肢體結構（如：雙足、四足、有翅膀、有鰭等）
- 具體的體型大小（如：約30公分長的小型動物、約60公分高的中型鳥類）
- 移動方式（如：行走、游泳、飛行等）

直接輸出一段繁體中文體型描述（20-50字），不加解釋。"""

    raw = _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=80, min_new_tokens=5,
        do_sample=False, temperature=0.1, top_p=0.9,
        repetition_penalty=1.05,
    )
    return raw.split("\n")[0].strip().strip("「」『』\"'")


def _generate_group_concept(
    model,
    processor,
    sam3_prompt: str,
    body_profile: str,
    sample_desc: str,
    already_decided_groups: list[str],
) -> str:
    """Propose ONE replacement species/type for a group sharing the same sam3_prompt.

    The body_profile constrains the replacement to fit the original mask silhouette.
    already_decided_groups prevents collision with concepts chosen for other groups.
    """
    already_text = ""
    if already_decided_groups:
        already_text = f"\n（其他角色已選用：{', '.join(already_decided_groups)}。請選擇不同的。）"

    prompt_text = f"""原始物體：{sam3_prompt}（{sample_desc}）
體型輪廓限制：{body_profile}

請提出一個替換物種/類別，用於影片遮罩編輯。要求：
- 必須與原始物體不同（不能是同義詞或翻譯）
- 體型輪廓必須與上述描述吻合，才能匹配原始遮罩形狀
- 是真實存在的生物或角色（不可選虛構非實體）
- 人替換為不同風格/時代/文化的人，動物替換為體型輪廓相近的其他動物{already_text}

直接輸出一個繁體中文名詞（2-8字），不要加任何解釋。"""

    raw = _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=20, min_new_tokens=2,
        do_sample=True, temperature=0.7, top_p=0.9,
        repetition_penalty=1.05,
    )
    concept = raw.split("\n")[0].strip().lstrip("-•* ").strip("「」『』\"'")
    return concept if concept else None


def _generate_variations(
    model,
    processor,
    base_concept: str,
    count: int,
    sample_descs: list[str],
) -> list[str]:
    """Generate visually distinct variants of the same base species/type.

    For groups with multiple members (e.g., 4 geese → 4 swans),
    each variant differs in color, pattern, or markings but keeps the same species.

    The model outputs only distinguishing adjectives/descriptors, which are then
    programmatically combined with the base concept to guarantee the species stays
    the same (e.g., "白色" + "天鵝" → "白色的天鵝").
    """
    descs_ref = "\n".join(f"- {d}" for d in sample_descs[:count])

    prompt_text = f"""基礎物種/類別：{base_concept}
原始個體的描述（僅供參考各個體的差異性）：
{descs_ref}

請為 {count} 個「{base_concept}」生成外觀差異描述詞。
- 每個描述詞用來區分同一物種（{base_concept}）的不同個體
- 只輸出顏色、花紋、斑點、毛色等外觀修飾詞
- 例如：如果基礎物種是「天鵝」，輸出「純白色」「黑色」「灰色斑點」「金色冠羽」

請逐行輸出 {count} 個修飾詞，每行一個，不加編號、不加解釋，不要包含物種名稱。"""

    raw = _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=60, min_new_tokens=3,
        do_sample=True, temperature=0.7, top_p=0.9,
        repetition_penalty=1.05,
    )

    lines = [
        ln.strip().lstrip("-•*0123456789.） ").strip("「」『』\"'")
        for ln in raw.strip().split("\n") if ln.strip()
    ]
    # Pad if model didn't produce enough lines
    fallback_adjs = ["深色", "淺色", "花紋", "斑點"]
    while len(lines) < count:
        lines.append(fallback_adjs[len(lines) % len(fallback_adjs)])
    lines = lines[:count]

    # Combine adjective + base concept to guarantee same species
    return [f"{adj}的{base_concept}" if base_concept not in adj else adj for adj in lines]


def _generate_single_edit_concept(
    model,
    processor,
    target_desc: str,
    already_decided: list[str],
) -> str:
    """Ask the model to propose ONE creative replacement for a single target.

    Pure text (no images) — desc.yaml text has all needed shape/pose info.
    Images cause the 7B model to fixate on the original subject.
    """
    already_text = ""
    if already_decided:
        already_text = f"\n（已選的替換概念：{', '.join(already_decided)}。你必須選一個完全不同的。）"

    prompt_text = f"""原始目標：{target_desc}

請提出一個「不同於原始目標」的創意替換概念。要求：
- 必須是與原始目標不同的角色（不能是原始目標的翻譯或同義詞）
- 能自然做出相同的動作和姿態
- 體型大小相近
- 是真實存在的生物或角色（不可選幽靈、布偶等虛構非實體）
- 人替換為不同風格/時代/文化的人，動物替換為體型姿態相近的其他動物{already_text}

直接輸出一個繁體中文名詞片語（5-15字），不要加任何解釋。"""

    raw = _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=30, min_new_tokens=2,
        do_sample=True, temperature=0.7, top_p=0.9,
        repetition_penalty=1.05,
    )

    # Clean up: take only first line, strip quotes/bullets
    concept = raw.split("\n")[0].strip().lstrip("-•* ").strip("「」『』\"'")
    return concept if concept else None


def _generate_bg_concept(
    model,
    processor,
    bg_desc: str,
    fg_concepts: list[str],
) -> str:
    """Generate a background replacement concept. Pure text, no images."""
    prompt_text = f"""原始背景：{bg_desc}
場景中的角色：{', '.join(fg_concepts)}

請為背景環境提出一個創意替換概念（只描述地點/環境，不提任何角色）。
例如：冰雪覆蓋的極地荒原、古代羅馬競技場、霓虹燈閃爍的夜間城市街道。

直接輸出一個繁體中文環境描述（5-15字），不要加任何解釋。"""

    raw = _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=30, min_new_tokens=2,
        do_sample=True, temperature=0.7, top_p=0.9,
        repetition_penalty=1.05,
    )
    concept = raw.split("\n")[0].strip().lstrip("-•* ").strip("「」『』\"'")
    return concept if concept else None


def generate_edit_plan(
    model,
    processor,
    desc_dict: dict[str, str],
    sam3_prompts: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Generate body-shape-aware edit concepts using a group-based flow.

    Segments sharing the same sam3_prompt are grouped together: one replacement
    species is chosen per group (constrained by an extracted body profile), then
    visual variations are generated for each member within the group.

    Also extracts subject-free action descriptions for each target and overall.

    Returns (edit_plan, actions) where actions maps keys to Chinese action phrases
    without any original subject names.
    """
    target_keys = [k for k in desc_dict if k not in ("overall", "background")]
    bg_desc = desc_dict.get("background", "")

    plan: dict[str, str] = {}
    actions: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Step A: Extract subject-free actions (unchanged)
    # ------------------------------------------------------------------
    for target_key in target_keys:
        target_desc = desc_dict.get(target_key, "")
        action = _extract_action(model, processor, target_desc)
        actions[target_key] = action
        logging.info("  Action [%s]: %s", target_key, action)

    overall_desc = desc_dict.get("overall", "")
    # NOTE: We intentionally do NOT extract action from overall_desc.
    # The overall description contains original character names and environment
    # (e.g., "a dog chasing geese on grass") which leak into downstream prompts.
    # Instead, scene_overview and target_prompt construct interaction context
    # from per-target actions + new character names, which are clean.

    # ------------------------------------------------------------------
    # Step B: Group target_keys by sam3_prompt
    # ------------------------------------------------------------------
    groups: dict[str, list[str]] = defaultdict(list)
    for key in target_keys:
        cat = sam3_prompts.get(key, key)
        groups[cat].append(key)

    logging.info("  Groups: %s",
                 " | ".join(f"{cat}: [{', '.join(keys)}]" for cat, keys in groups.items()))

    # ------------------------------------------------------------------
    # Step C: For each group — body profile → concept → variations
    #
    # Two strategies depending on whether members have similar descriptions:
    #   Homogeneous (e.g., 4 geese all "a goose walking"):
    #     → One shared concept + visual variations (color/pattern)
    #   Diverse (e.g., 2 people with different descriptions):
    #     → Independent concept per member, body profile as constraint
    # ------------------------------------------------------------------
    decided_group_concepts: list[str] = []

    for cat, keys in groups.items():
        sample_desc = desc_dict.get(keys[0], "")

        # C1: Extract body profile (one call per unique category)
        body_profile = _extract_body_profile(model, processor, cat, sample_desc, overall_desc)
        logging.info("  Body profile [%s]: %s", cat, body_profile)

        if len(keys) == 1:
            # Single member — just generate one concept
            concept = _generate_group_concept(
                model, processor, cat, body_profile, sample_desc,
                decided_group_concepts,
            )
            if not concept:
                concept = "具有獨特辨識度的全新外觀角色"
                logging.warning("  Concept [%s]: empty — using fallback.", keys[0])
            else:
                logging.info("  Concept [%s]: %s", keys[0], concept)
            plan[keys[0]] = concept
            decided_group_concepts.append(concept)
        else:
            # Multi-member group: check if descriptions are similar or diverse
            descs_in_group = [desc_dict.get(k, "") for k in keys]
            unique_descs = set(descs_in_group)
            is_homogeneous = len(unique_descs) == 1

            if is_homogeneous:
                # Homogeneous: one shared concept + visual variations
                logging.info("  Group [%s]: homogeneous (%d members) — shared concept + variations", cat, len(keys))
                concept = _generate_group_concept(
                    model, processor, cat, body_profile, sample_desc,
                    decided_group_concepts,
                )
                if not concept:
                    concept = "具有獨特辨識度的全新外觀角色"
                    logging.warning("  Group concept [%s]: empty — using fallback.", cat)
                else:
                    logging.info("  Group concept [%s]: %s", cat, concept)
                decided_group_concepts.append(concept)

                variations = _generate_variations(
                    model, processor, concept, len(keys), descs_in_group,
                )
                for key, variant in zip(keys, variations):
                    plan[key] = variant
                    logging.info("  Variation [%s]: %s", key, variant)
            else:
                # Diverse: independent concept per member (original style)
                logging.info("  Group [%s]: diverse (%d members) — independent concepts", cat, len(keys))
                for key in keys:
                    member_desc = desc_dict.get(key, "")
                    concept = _generate_single_edit_concept(
                        model, processor, member_desc, decided_group_concepts,
                    )
                    if not concept:
                        concept = "具有獨特辨識度的全新外觀角色"
                        logging.warning("  Concept [%s]: empty — using fallback.", key)
                    else:
                        logging.info("  Concept [%s]: %s", key, concept)
                    plan[key] = concept
                    decided_group_concepts.append(concept)

    # ------------------------------------------------------------------
    # Step D: Background concept (unchanged)
    # ------------------------------------------------------------------
    all_concepts = list(dict.fromkeys(plan[k] for k in target_keys))
    bg_concept = _generate_bg_concept(model, processor, bg_desc, all_concepts)
    if bg_concept:
        plan["background"] = bg_concept
        logging.info("  Edit plan [background]: %s", bg_concept)
    else:
        plan["background"] = "風格截然不同的全新場景"
        logging.warning("  Edit plan [background]: empty — using fallback.")

    return plan, actions


# ---------------------------------------------------------------------------
# Phase 2a: Scene overview generation (for [A] tag in overall)
# ---------------------------------------------------------------------------

def generate_scene_overview(
    model,
    processor,
    target_keys: list[str],
    actions: dict[str, str],
    edit_plan: dict[str, str],
) -> str:
    """Generate the [A] section: edited scene overview.

    Only receives NEW character names + clean per-target actions to prevent
    any original scene info from leaking into the overview.
    """
    # Only pass NEW character name + clean action — no old scene info
    chars_summary = "\n".join(
        f"- {edit_plan[k]}：{actions.get(k, '')}" for k in target_keys
    )
    bg_edit = edit_plan.get("background", "")

    prompt_text = f"""請使用「繁體中文」撰寫一段影片「場景總覽」。

場景中的角色和動作：
{chars_summary}
場景環境：{bg_edit}

請撰寫一段場景總覽（30-60字）：
- 使用上面列出的角色名稱
- 描述角色之間的互動關係和動態
- 簡要帶出場景氛圍和環境

規則：
- 只寫「誰在哪裡做什麼」，不要描述角色的外觀、服裝、皮毛等細節
- 禁止自行創造新的動作或互動方式——只有角色外觀改變，行為軌跡不變
- 禁止出現以下用語：「編輯後」「替換為」「原始」「模仿」
- 必須使用繁體中文（「隻」非「只」、「牠」非「它」、「裡」非「里」、「兩」非「两」）
- 只輸出一段繁體中文文字，不加標題、不加清單符號"""

    return _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=100, min_new_tokens=20,
        do_sample=True, temperature=0.8, top_p=0.9,
        repetition_penalty=1.08,
    )


# ---------------------------------------------------------------------------
# Phase 2b: Per-target detailed prompt
# ---------------------------------------------------------------------------

def generate_target_prompt(
    model,
    processor,
    target_action: str,
    replacement_concept: str,
    other_concepts: list[str],
    other_actions: list[str],
    bg_concept: str,
) -> str:
    """Generate a detailed 繁體中文 editing prompt for ONE specific target.

    Pure text generation (no images). Uses pre-extracted Chinese action descriptions
    (with original subject names already removed) to avoid the model fixating on
    original subjects like "bear" or "man".
    """
    if other_concepts:
        others_desc = "、".join(
            f"{c}（{a}）" if a else c
            for c, a in zip(other_concepts, other_actions)
        )
        others_line = f"\n場景中的其他角色：{others_desc}"
    else:
        others_line = ""

    prompt_text = f"""請使用「繁體中文」撰寫一段角色描述。

你要描述的角色是：{replacement_concept}
這個角色必須執行的動作（不可更改）：{target_action}{others_line}
場景環境：{bg_concept}

請以「{replacement_concept}」為主體，撰寫一段詳細描述（120-200字）：

內容必須涵蓋：
- 外觀特徵：身體特徵、皮毛/服裝/材質、表面細節
- 動作描述：必須忠實描述上述指定的動作和姿態，不可自行創造新的動作
- 互動與情境：與場景中其他角色的互動關係（如對峙、合作、交談），以及在場景中的角色定位

規則：
1. 動作和姿態必須與上面指定的完全一致——角色的移動軌跡是固定的，只有外觀改變
2. 100%聚焦在這一個角色身上，你描述的是「一個」個體，全程使用單數
3. 提及互動對象時，必須使用上面列出的角色名稱，禁止自行編造新角色
4. 禁止出現以下用語：「編輯後」「替換為」「原始」「變成」「模仿」
5. 必須使用繁體中文（「隻」非「只」、「牠」非「它」、「裡」非「里」）
6. 只輸出一段繁體中文文字，不加標題、不加編號"""

    return _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=320, min_new_tokens=100,
        do_sample=True, temperature=0.8, top_p=0.9,
        repetition_penalty=1.08,
    )


# ---------------------------------------------------------------------------
# Phase 2c: Background prompt
# ---------------------------------------------------------------------------

def generate_background_prompt(
    model,
    processor,
    bg_desc: str,
    bg_replacement_concept: str,
) -> str:
    """Generate a detailed 繁體中文 editing prompt for background only.

    Pure text generation (no images) — images cause the VLM to describe
    foreground objects it sees, which defeats the purpose of background-only output.
    The original background description (from desc.yaml) provides sufficient context.
    """

    prompt_text = f"""請使用「繁體中文」撰寫一段場景背景環境描述。

背景環境設定: {bg_replacement_concept}
原始場景的環境參考（僅供空間佈局參考）: {bg_desc}

請撰寫一段詳細的背景環境描述（100-180字），像在描述一部已經存在的影片中的場景環境：

規則：
1. 只描述「背景環境」：空間佈局、地面材質、光影氛圍、遠景元素、天氣或時間感
2. 嚴禁提及任何角色、動物、人物或前景物體——完全不要出現任何生物名稱
3. 直接描述環境本身，禁止出現以下 meta 用語：「編輯後」「替換為」「原始」「在這部影片中」「在這部電影中」
4. 必須使用繁體中文（「隻」非「只」、「牠」非「它」、「裡」非「里」）
5. 只輸出一段繁體中文文字，不加標題、不加清單符號"""

    return _run_inference(
        model, processor, None, prompt_text,
        max_new_tokens=280, min_new_tokens=60,
        do_sample=True, temperature=0.8, top_p=0.9,
        repetition_penalty=1.08,
    )


# ---------------------------------------------------------------------------
# Build overall prompt
# ---------------------------------------------------------------------------

def build_overall_prompt(
    scene_overview: str,
    target_keys: list[str],
    target_prompts: dict[str, str],
    bg_prompt: str,
) -> str:
    """Concatenate: [A] scene overview + [B][C]... per target + [last] background."""
    blocks = [f"[A]{scene_overview}"]
    for idx, key in enumerate(target_keys):
        label = index_to_label(idx + 1)  # B, C, D, ...
        blocks.append(f"[{label}]{target_prompts.get(key, '')}")
    last_label = index_to_label(len(target_keys) + 1)
    blocks.append(f"[{last_label}]{bg_prompt}")
    return "".join(blocks)


# ---------------------------------------------------------------------------
# Per-video processing
# ---------------------------------------------------------------------------

def process_video_folder(folder_path: Path, model, processor):
    desc_file = folder_path / "desc.yaml"
    if not desc_file.exists():
        logging.warning("desc.yaml not found in %s. Run stage2 first. Skipping.", folder_path)
        return

    with open(desc_file, "r", encoding="utf-8") as f:
        desc_dict = yaml.safe_load(f)

    if not desc_dict:
        return

    keyframes_dir = folder_path / "keyframes"
    orig_dir = keyframes_dir / "original"
    if not orig_dir.exists():
        logging.warning("Original keyframes not found in %s. Skipping stage3.", folder_path)
        return

    original_image_paths = sorted(str(p) for p in orig_dir.glob("*.jpg"))
    if not original_image_paths:
        logging.warning("No original keyframes in %s. Skipping stage3.", folder_path)
        return

    target_keys = [k for k in desc_dict if k not in ("overall", "background")]
    if not target_keys:
        logging.warning("No target keys found in %s. Skipping stage3.", folder_path)
        return

    # ------------------------------------------------------------------
    # Load sam3_prompt per segment from config.yaml
    # ------------------------------------------------------------------
    sam3_prompts: dict[str, str] = {}
    config_path = folder_path / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        for seg in config_data.get("segments", []):
            name = seg.get("name", "")
            prompt = seg.get("sam3_prompt", "")
            if name and name != "background" and prompt:
                sam3_prompts[name] = prompt

    # ------------------------------------------------------------------
    # Phase 1: Generate edit plan + extract subject-free actions
    # ------------------------------------------------------------------
    edit_plan, actions = generate_edit_plan(model, processor, desc_dict, sam3_prompts)
    logging.info("[%s] Edit plan: %s", folder_path.name,
                 "；".join(f"{k} → {v}" for k, v in edit_plan.items()))

    # ------------------------------------------------------------------
    # Phase 2a: Generate detailed prompts per target [B][C] (pure text)
    # ------------------------------------------------------------------
    target_prompts: dict[str, str] = {}
    bg_concept = edit_plan.get("background", "")

    try:
        for target_key in target_keys:
            target_action = actions.get(target_key, "")
            replacement_concept = edit_plan.get(target_key, "具有獨特辨識度的全新外觀角色")
            other_concepts = [
                edit_plan[k] for k in target_keys if k != target_key and k in edit_plan
            ]
            other_actions = [
                actions.get(k, "") for k in target_keys if k != target_key and k in edit_plan
            ]

            generated = generate_target_prompt(
                model=model,
                processor=processor,
                target_action=target_action,
                replacement_concept=replacement_concept,
                other_concepts=other_concepts,
                other_actions=other_actions,
                bg_concept=bg_concept,
            )
            target_prompts[target_key] = generated
            logging.info("[%s] %s prompt generated (%d chars).", folder_path.name, target_key, len(generated))

        # ------------------------------------------------------------------
        # Phase 2b: Generate scene overview [A] based on [B][C] content
        # ------------------------------------------------------------------
        scene_overview = generate_scene_overview(
            model, processor,
            target_keys, actions, edit_plan,
        )
        logging.info("[%s] Scene overview generated (%d chars).", folder_path.name, len(scene_overview))

        # ------------------------------------------------------------------
        # Phase 2c: Background prompt [D]
        # ------------------------------------------------------------------
        bg_replacement = edit_plan.get("background", "風格截然不同的全新場景")
        bg_desc = normalize_text(desc_dict.get("background", ""))
        bg_prompt = generate_background_prompt(
            model=model,
            processor=processor,
            bg_desc=bg_desc,
            bg_replacement_concept=bg_replacement,
        )
        logging.info("[%s] background prompt generated (%d chars).", folder_path.name, len(bg_prompt))

        # ------------------------------------------------------------------
        # Assemble prompt.yaml
        # ------------------------------------------------------------------
        overall_combined = build_overall_prompt(
            scene_overview, target_keys, target_prompts, bg_prompt,
        )

        prompt_data: dict[str, str] = {"overall": overall_combined}
        for key in target_keys:
            prompt_data[key] = target_prompts[key]
        prompt_data["background"] = bg_prompt

        output_file = folder_path / "prompt.yaml"
        with open(output_file, "w", encoding="utf-8") as f:
            yaml.safe_dump(prompt_data, f, allow_unicode=True, sort_keys=False, width=1000)

        logging.info("[%s] Generated prompt.yaml", folder_path.name)

    except Exception as e:
        logging.error("Failed to generate prompt for %s: %s", folder_path, e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: Generate creative, mask-compatible editing prompts using Qwen2-VL."
    )
    parser.add_argument("--data_dir", type=str, default="data/OurBench", help="Path to the dataset directory")
    parser.add_argument("--video_dir", type=str, default=None, help="Optional single video folder path")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate prompt.yaml even if it exists")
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

    for folder in tqdm(video_folders, desc="Generating creative prompts"):
        if (folder / "prompt.yaml").exists() and not args.overwrite:
            logging.info("Skipping %s, prompt.yaml already exists.", folder.name)
            continue
        process_video_folder(folder, model, processor)

    logging.info("Stage 3: Creative prompt generation completed successfully.")


if __name__ == "__main__":
    main()
