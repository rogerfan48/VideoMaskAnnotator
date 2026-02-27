# Video Mask Annotator Pipeline

Automated pipeline for generating text supervision (descriptions and editing prompts) from mask-level video data, designed for video editing evaluation benchmarks.

## Initial Data Structure

Each video folder should contain the following before running the pipeline:

```
data/OurBench/<video-name>/
├── source.mp4          # Original video
├── masks/
│   ├── <target_1>.mp4  # Binary mask video for each target
│   ├── <target_2>.mp4
│   └── background.mp4  # Inverse mask for background region
└── config.yaml         # Metadata with empty desc/prompt fields
```

A minimal `config.yaml` looks like:

```yaml
video_name: bears-fighting-by-road
desc: ''
prompt: ''
sam3_prompts:
- animal
segments:
- name: animal_1
  desc: ''
  prompt: ''
  mask_path: masks/animal_1.mp4
  sam3_prompt: animal
- name: animal_2
  desc: ''
  prompt: ''
  mask_path: masks/animal_2.mp4
  sam3_prompt: animal
- name: background
  desc: ''
  prompt: ''
  mask_path: masks/background.mp4
  sam3_prompt: inverse_of_all_foreground
```

## Pipeline Overview

| Stage | Script | Input | Output | Description |
|-------|--------|-------|--------|-------------|
| 1 | `stage1_visual_prompting.py` | `source.mp4` + `masks/*.mp4` | `keyframes/` | Extract keyframes and apply green bounding boxes on mask regions |
| 2 | `stage2_generate_desc.py` | `keyframes/` + `config.yaml` | `desc.yaml` | Generate concise English descriptions for the overall scene, each target, and background |
| 3 | `stage3_generate_prompt.py` | `desc.yaml` | `prompt.yaml` | Generate creative, mask-compatible 繁體中文 editing prompts |
| Final | `merge_to_config.py` | `desc.yaml` + `prompt.yaml` + `config.yaml` | Updated `config.yaml` | Merge generated descriptions and prompts back into config |

## Stage Details

### Stage 1: Keyframes and Visual Prompting

Extracts representative keyframes from the source video and overlays green bounding boxes on each mask region for visual prompting.

Output per video folder:
- `keyframes/original/*.jpg` — unmodified keyframes
- `keyframes/<mask_name>/*.jpg` — keyframes with green bounding box highlighting the mask target
- `keyframes/background/*.jpg` — original keyframes (background meaning is controlled by stage 2 prompt)

Notes:
- Bounding boxes use padding to avoid tiny-object occlusion (e.g., balls).
- Background frames keep the original image; background meaning is controlled by stage 2 prompt.

### Stage 2: Description Generation (`desc.yaml`)

Model: Qwen2-VL-7B-Instruct

Generates concise English descriptions using the model's vision-language capability:
- Original keyframes for `overall` scene description
- Per-mask highlighted keyframes for each target description
- `sam3_prompt` from `config.yaml` as hint for each mask
- Folder name as hint for `overall` action disambiguation

Output format (`desc.yaml`):
- `overall`: concise English phrase for the global scene and action
- `<mask_name>`: concise English phrase for each mask target's appearance and pose
- `background`: concise English phrase for the environment excluding foreground targets

Design constraints:
- Keep descriptions concise but accurate — no hard word limit
- Prefer identity/state/action terms
- Avoid color dependence for mask descriptions (green bounding box may bias model)

### Stage 3: Creative Editing Prompt Generation (`prompt.yaml`)

Model: Qwen2-VL-7B-Instruct (text-only mode)

Generates creative editing prompts in 繁體中文 through a two-phase process:

#### Phase 1: Edit Plan (`generate_edit_plan`)

1. **Per-Target Action Extraction**: Extracts subject-free action descriptions from each target's `desc.yaml` entry (e.g., "bear standing on hind legs" → "以後腿站立"). Removes original subject names to prevent identity leakage. Note: overall scene description is **not** used for action extraction — it contains original character names and environment details that would leak into downstream prompts.

2. **Group-Based Concept Generation**: Reads `sam3_prompt` from `config.yaml` to group segments by original category (e.g., `goose: [goose_1, goose_2, goose_3, goose_4]`, `dog: [dog_1]`). For each group:
   - **Body Profile Extraction** (`_extract_body_profile`): Asks the model to describe the physical silhouette constraints (body shape, limb structure, size, locomotion) so replacements fit the original mask.
   - **Homogeneous groups** (all members share identical descriptions, e.g., 4 geese): Generate one shared replacement concept (`_generate_group_concept`), then produce visual variations (`_generate_variations`) — adjective-only descriptors combined with the base concept to guarantee same species (e.g., "純白色的天鵝", "黑色的天鵝").
   - **Diverse groups** (members have different descriptions, e.g., 2 different people): Generate independent concepts per member (`_generate_single_edit_concept`), using `already_decided` to force diversity.
   - **Single-member groups**: Generate one concept via `_generate_group_concept` with body profile constraints.

3. **Background Concept**: Proposes a creative replacement environment based on the foreground character concepts.

#### Phase 2: Detailed Prompt Generation

4. **Per-Target Prompts [B][C]...** (`generate_target_prompt`): Generates detailed Chinese descriptions (120–200 characters) for each replacement character, covering appearance, mandatory action/pose, and brief interaction context. Receives other characters' names and their clean per-target actions (not overall description) for cross-reference.

5. **Scene Overview [A]** (`generate_scene_overview`): Synthesized from NEW character names + clean per-target actions to produce a concise overview (30–60 characters). Does not receive the overall English description — all inputs are exclusively from the new edited scene.

6. **Background Prompt [D]** (`generate_background_prompt`): Environment-only description for the replacement background setting.

#### Key Design Decisions

- **All phases use text-only inference** (no images). The 7B VLM's visual signal overwhelms text instructions, causing it to describe original subjects regardless of text constraints.
- **Action preservation**: Mask trajectories are fixed — replacement characters must perform the exact same actions as originals. Only appearance changes.
- **No overall action extraction**: The overall scene description (from `desc.yaml`) is never fed to prompt generation functions. It contains original character names (e.g., "dog", "goose") and environment details (e.g., "grassy field") that contaminate outputs. Instead, interaction context is constructed from clean per-target actions + new character names.
- **Body-shape-aware concept generation**: Uses `sam3_prompt` from `config.yaml` to extract body profiles, preventing incompatible replacements (e.g., goose → elephant). No hardcoded mapping rules — the model reasons about physical constraints naturally.
- **Cross-character consistency**: Each target prompt receives the names and actions of other replacement characters to prevent fabrication of nonexistent characters.

Output format (`prompt.yaml`):
- `overall`: concatenated multi-section Chinese prompt using tags `[A][B][C]...[D]`
- `<mask_name>`: detailed Chinese prompt for that specific target
- `background`: detailed Chinese prompt for background edit

### Final Step: Merge to Config

Merges the generated `desc.yaml` and `prompt.yaml` back into `config.yaml`, populating the previously empty `desc` and `prompt` fields for each segment.

## How to Run

### Environment
```bash
conda create -n video_annotator python=3.10 -y
conda run -n video_annotator pip install opencv-python-headless numpy decord torch torchvision transformers accelerate qwen-vl-utils tqdm pyyaml
```

### Stage 1
```bash
conda run -n video_annotator python src/stage1_visual_prompting.py --data_dir data/OurBench --num_frames 3
```

### Stage 2
```bash
# All videos
conda run -n video_annotator python src/stage2_generate_desc.py --data_dir data/OurBench

# Single video
conda run -n video_annotator python src/stage2_generate_desc.py --video_dir data/OurBench/bears-fighting-by-road --overwrite

# With local model path
conda run -n video_annotator python src/stage2_generate_desc.py --data_dir data/OurBench --model_path /path/to/local/Qwen2-VL-7B-Instruct
```

### Stage 3
```bash
# All videos
conda run -n video_annotator python src/stage3_generate_prompt.py --data_dir data/OurBench

# Single video
conda run -n video_annotator python src/stage3_generate_prompt.py --video_dir data/OurBench/bears-fighting-by-road --overwrite

# With local model path
conda run -n video_annotator python src/stage3_generate_prompt.py --data_dir data/OurBench --model_path /path/to/local/Qwen2-VL-7B-Instruct
```

### Merge to Config
```bash
# All videos under a dataset directory
python src/merge_to_config.py --dataset data/OurBench

# Single video folder
python src/merge_to_config.py --folder data/OurBench/disc-jockey
```

## Hardware Notes
- Current machine: 1x V100 32GB
- Qwen2-VL-7B: suitable for this pipeline on the current hardware
- Qwen2-VL-72B: not practical on single V100 32GB without heavy offloading/quantization trade-offs
