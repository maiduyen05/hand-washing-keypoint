"""Trainval missingness and recovery, before windowing or reaction margins."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .prepare_interpolation import INTERPOLATION_MAX_SECONDS, OUTPUT, ROOT
from src.config import load_config
from src.feature_engineering import assign_segments

REPORT = ROOT / "outputs/interpolation"
CONFIG = load_config(ROOT / "configs/preprocessing.yaml")


def trainval_manifest():
    split = pd.read_csv(OUTPUT / "seconds_0/split_manifest.csv")
    if split.groupby("participant_id").new_split.nunique().max() != 1:
        raise ValueError("Participant leakage")
    return split[split.new_split.isin(["train", "validation"])].set_index("filename")


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(REPORT / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def missingness():
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest = trainval_manifest()
    cols = ["video_name", "frame_index", "motion_label", "left_hand_detected", "right_hand_detected"]
    raw = pd.concat([pd.read_csv(CONFIG["paths"][key], usecols=cols)
                     for key in ("train_csv", "test_csv")], ignore_index=True)
    raw = raw[raw.video_name.isin(manifest.index)].sort_values(["video_name", "frame_index"])
    if set(raw.video_name) != set(manifest.index) or not raw[cols[-2:]].isin([0, 1]).all().all():
        raise ValueError("Missing videos or invalid original detections")
    counts = np.bincount(raw[cols[-2:]].sum(axis=1).to_numpy(dtype=int), minlength=3)[::-1]
    states = pd.DataFrame({"Detected Hands": [2, 1, 0], "Frames": counts,
                           "Rate (%)": 100 * counts / len(raw)})
    states.to_csv(REPORT / "detection.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Đủ hai tay", "Thiếu một tay", "Thiếu cả hai"], states["Rate (%)"],
                  color=["#167970", "#e49a2e", "#ad4454"])
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set(ylim=(0, 100), ylabel="Tỷ lệ frame (%)", title="Trạng thái phát hiện trên trainval")
    save_plot(fig, "detection")

    lengths = []
    for _, video in raw.groupby("video_name"):
        for _, segment in video.groupby(assign_segments(video)):
            for col in cols[-2:]:
                for start, stop in runs(segment[col].to_numpy() == 0):
                    lengths.append(stop - start)
    if sum(lengths) != counts[1] + 2 * counts[2]:
        raise ValueError("Missing hand-frame count mismatch")
    hist = pd.Series(lengths).value_counts().sort_index()
    hist.rename_axis("Frames").rename("Runs").to_csv(REPORT / "missing_runs.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(hist.index, hist.values, "o", color="#156184", ms=4)
    ax.set(xlabel="Độ dài đoạn thiếu (frame)", ylabel="Số đoạn",
           title="Đoạn thiếu liên tiếp theo từng tay trong cùng segment")
    ax.grid(alpha=.2, which="both")
    save_plot(fig, "missing_runs")
    print(states.to_string(index=False))
    return raw


def recovery(raw):
    rows = []
    denominator = int((raw.left_hand_detected != raw.right_hand_detected).sum())
    for seconds in INTERPOLATION_MAX_SECONDS:
        folder = OUTPUT / f"seconds_{seconds:g}"
        if not (folder / "experiment.json").exists():
            raise FileNotFoundError(folder)
        cols = ["video_name", "frame_index", "left_present", "right_present",
                "left_imputed", "right_imputed"]
        data = pd.read_parquet(folder / "features.parquet", columns=cols,
                               filters=[("split", "in", ["train", "validation"])])
        data = data.sort_values(cols[:2])
        for col, original in zip(cols[:4], ["video_name", "frame_index",
                                            "left_hand_detected", "right_hand_detected"]):
            np.testing.assert_array_equal(data[col].to_numpy(), raw[original].to_numpy())
        recovered = int(data.left_imputed.sum() + data.right_imputed.sum())
        rows.append([seconds, round(seconds * CONFIG["temporal"]["nominal_fps"]),
                     recovered, 100 * recovered / denominator if denominator else np.nan])
    table = pd.DataFrame(rows, columns=["Max Duration (s)", "Equivalent Frames",
                                         "Recovered Hand-frames", "Recovery Rate (%)"])
    table.to_csv(OUTPUT / "coverage.csv", index=False)
    table.to_csv(REPORT / "recovery.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(table.iloc[:, 0], table.iloc[:, 3], "o-", color="#167970")
    ax.set(xticks=INTERPOLATION_MAX_SECONDS, xlabel="Giới hạn nội suy (giây)",
           ylabel="Tỷ lệ khôi phục (%)", title="Khôi phục trên các frame phát hiện đúng một tay")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(alpha=.2)
    save_plot(fig, "recovery")
    print(table.to_string(index=False))


if __name__ == "__main__":
    recovery(missingness())
