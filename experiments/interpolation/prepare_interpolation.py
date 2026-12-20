"""Prepare paired interpolation experiments with the original W48/S4 split."""
import json
import shutil
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.pipeline import prepare, validate_artifacts

INTERPOLATION_MAX_SECONDS = [0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0]
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/interpolation_w48_s4"


def main():
    config = load_config(ROOT / "configs/preprocessing.yaml")
    if (config["sequence"]["window_size"], config["sequence"]["stride"]) != (48, 4):
        raise ValueError("The paired interpolation experiment requires W48/S4")
    source = Path(config["paths"]["output_dir"])
    windows = pd.read_parquet(source / "window_index.parquet")
    columns = ["video_name", "frame_index", "participant_id", "split", "fold",
               "segment_id", "left_present", "right_present"]
    original = pd.read_parquet(source / "features.parquet", columns=columns)
    for limit in INTERPOLATION_MAX_SECONDS:
        target = OUTPUT / f"seconds_{limit:g}"
        target.mkdir(parents=True, exist_ok=True)
        config["paths"]["output_dir"] = str(target)
        config["temporal"]["interpolation_max_seconds"] = limit
        for name in ("dataset_manifest.csv", "split_manifest.csv", "fold_manifest.csv"):
            shutil.copyfile(source / name, target / name)
        print("Preparing", limit, flush=True)
        prepare(config)
        report = validate_artifacts(config)
        if not report["valid"] or not report["prepared_data"]["prepared"]:
            raise ValueError(report)
        pd.testing.assert_frame_equal(windows, pd.read_parquet(target / "window_index.parquet"))
        data = pd.read_parquet(target / "features.parquet",
                               columns=columns + ["left_imputed", "right_imputed", "cross_valid"])
        pd.testing.assert_frame_equal(original, data[columns])
        left, right, li, ri, cross = data.iloc[:, -5:].astype(bool).to_numpy().T
        if ((li & (left | ~right)) | (ri & (right | ~left))).any() or (
            cross != ((left | li) & (right | ri))
        ).any() or (limit == 0 and (li | ri).any()):
            raise ValueError(f"Invalid masks at {limit}")
        metadata = {
            "interpolation_max_seconds": limit,
            "require_other_detected": True,
            "window_size": config["sequence"]["window_size"],
            "stride": config["sequence"]["stride"],
        }
        (target / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print("Validated", limit, flush=True)


if __name__ == "__main__":
    main()
