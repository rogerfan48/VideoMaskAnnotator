#!/usr/bin/env python3
"""
Merge desc.yaml and prompt.yaml into config.yaml for dataset folders.

Usage:
    # Process a single folder
    python src/merge_to_config.py --folder data/OurBench/disc-jockey

    # Process all folders under a dataset directory
    python src/merge_to_config.py --dataset data/OurBench
"""

import argparse
import sys
from pathlib import Path

import yaml


def merge_config(folder: Path) -> None:
    """Merge desc.yaml and prompt.yaml into config.yaml for a single folder."""
    config_path = folder / "config.yaml"
    desc_path = folder / "desc.yaml"
    prompt_path = folder / "prompt.yaml"

    if not config_path.exists():
        print(f"  [SKIP] {folder.name}: config.yaml not found")
        return

    # Load config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Build a lookup from segment name -> index in config["segments"]
    segment_lookup = {}
    for i, seg in enumerate(config.get("segments", [])):
        segment_lookup[seg["name"]] = i

    # Merge desc.yaml
    if desc_path.exists():
        with open(desc_path, "r", encoding="utf-8") as f:
            desc_data = yaml.safe_load(f) or {}

        if "overall" in desc_data:
            config["desc"] = desc_data["overall"]

        for key, value in desc_data.items():
            if key == "overall":
                continue
            if key in segment_lookup:
                config["segments"][segment_lookup[key]]["desc"] = value
            else:
                print(f"  [WARN] {folder.name}: desc.yaml key '{key}' not found in config segments")
    else:
        print(f"  [WARN] {folder.name}: desc.yaml not found")

    # Merge prompt.yaml
    if prompt_path.exists():
        with open(prompt_path, "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f) or {}

        if "overall" in prompt_data:
            config["prompt"] = prompt_data["overall"]

        for key, value in prompt_data.items():
            if key == "overall":
                continue
            if key in segment_lookup:
                config["segments"][segment_lookup[key]]["prompt"] = value
            else:
                print(f"  [WARN] {folder.name}: prompt.yaml key '{key}' not found in config segments")
    else:
        print(f"  [WARN] {folder.name}: prompt.yaml not found")

    # Write back config
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    print(f"  [DONE] {folder.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge desc.yaml and prompt.yaml into config.yaml"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--folder",
        type=Path,
        help="Path to a single data folder (e.g. data/OurBench/disc-jockey)",
    )
    group.add_argument(
        "--dataset",
        type=Path,
        help="Path to the dataset directory containing multiple folders (e.g. data/OurBench)",
    )
    args = parser.parse_args()

    if args.folder:
        folder = args.folder.resolve()
        if not folder.is_dir():
            print(f"Error: '{folder}' is not a directory", file=sys.stderr)
            sys.exit(1)
        print(f"Processing single folder: {folder.name}")
        merge_config(folder)
    else:
        dataset_dir = args.dataset.resolve()
        if not dataset_dir.is_dir():
            print(f"Error: '{dataset_dir}' is not a directory", file=sys.stderr)
            sys.exit(1)
        folders = sorted(
            [d for d in dataset_dir.iterdir() if d.is_dir()]
        )
        print(f"Processing {len(folders)} folders under {dataset_dir.name}/")
        for folder in folders:
            merge_config(folder)


if __name__ == "__main__":
    main()
