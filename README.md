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

Generates creative editing prompts in 繁體中文 through a multi-phase process:

1. **Action Extraction**: Extracts subject-free action descriptions from `desc.yaml` (e.g., "bear standing on hind legs" → "以後腿站立"), removing original subject names to prevent identity leakage in later phases.

2. **Edit Planning**: Proposes a creative replacement concept for each target and the background. Replacements must be shape/posture/size-compatible with the original mask (e.g., upright bear → gorilla, not elephant). Each target receives a distinct replacement.

3. **Per-Target Prompts [B][C]...**: Generates detailed Chinese descriptions (120–200 characters) for each replacement character, covering appearance, mandatory action/pose (matching original mask trajectory), and brief interaction context with named co-characters.

4. **Scene Overview [A]**: Synthesized from character names + actions (not full [B][C] text) to produce a concise overview (30–60 characters) describing who is doing what and where, without repeating appearance details.

5. **Background Prompt [D]**: Environment-only description for the replacement background setting.

Key design decisions:
- **All phases use text-only inference** (no images). The 7B VLM's visual signal overwhelms text instructions, causing it to describe original subjects regardless of text constraints.
- **Action preservation**: Mask trajectories are fixed — replacement characters must perform the exact same actions as originals. Only appearance changes.
- **Subject name stripping**: Original English descriptions are preprocessed to remove identity nouns (bear, man, person, etc.) before being passed to prompt generation, preventing the model from fixating on original subjects.
- **Cross-character consistency**: Each target prompt receives the names of other replacement characters to prevent fabrication of nonexistent characters in interaction descriptions.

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
