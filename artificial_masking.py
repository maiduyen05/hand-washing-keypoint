"""Paired artificial masking on original trainval detections only."""
import numpy as np
import pandas as pd

from interpolation_stats import CONFIG, REPORT, runs, save_plot, trainval_manifest
import matplotlib.pyplot as plt
from src.feature_engineering import assign_segments, landmark_columns
from src.imputation import interpolate_short_gaps
from src.normalization import HAND_CONNECTIONS
from src.pipeline import _iter_videos


def mask_one(points, detected, other, times, seconds):
    """One independent copy, including both unmasked target-hand anchors."""
    if not detected.all() or not other[1:-1].all():
        raise ValueError("Masking requires two detected hands on every hidden frame")
    masked = points.copy()
    masked[1:-1] = 0
    present = detected.copy()
    present[1:-1] = False
    filled, flags = interpolate_short_gaps(masked, present, times, seconds, other)
    if flags[[0, -1]].any():
        raise ValueError("Unexpected artificial imputation mask")
    return filled[1:-1], flags[1:-1].astype(bool)


GAP_LENGTHS = [1, 2, 4, 6, 8, 12, 16]
SEED = 42
N = 200


def candidates():
    """All intact two-hand windows, including the two outer anchors."""
    manifest = trainval_manifest()
    width = max(GAP_LENGTHS) + 2
    for key in ("train_csv", "test_csv"):
        for name, frame in _iter_videos(CONFIG["paths"][key], CONFIG["processing"]["csv_chunk_size"]):
            if name not in manifest.index:
                continue
            frame = frame.sort_values("frame_index").reset_index(drop=True)
            times = frame.timestamp.to_numpy(dtype=np.float64)
            frames = frame.frame_index.to_numpy()
            sides = ("left", "right")
            visible = frame[[f"{s}_hand_detected" for s in sides]].to_numpy(dtype=bool)
            cols = landmark_columns("left") + landmark_columns("right")
            points = frame[cols].to_numpy(dtype=np.float32).reshape(-1, 2, 21, 3)
            valid = visible.all(axis=1) & np.isfinite(points).all(axis=(1, 2, 3))
            for segment, indices in frame.groupby(assign_segments(frame)).groups.items():
                first, stop = indices[0], indices[-1] + 1
                for start, end in runs(valid[first:stop]) + first:
                    for i in range(start, end - width + 1):
                        sl = slice(i, i + width)
                        yield name, segment, frames[i], points[sl].copy(), visible[sl].copy(), times[sl].copy()


def draw(ax, points, color):
    for a, b in HAND_CONNECTIONS:
        ax.plot(*points[[a, b], :2].T, color=color, linewidth=1.2)
    ax.scatter(*points[:, :2].T, color=color, s=9)


def illustrate(size, examples):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for row, (record, truth, other, pred) in enumerate(examples):
        idx = record["offset"]
        low, high = np.vstack([truth, other, pred]).min(0), np.vstack([truth, other, pred]).max(0)
        pad = max(high[:2] - low[:2]) * .12
        for col, title in enumerate(["Original", "Masked", "Interpolated", "Overlay"]):
            ax = axes[row, col]
            draw(ax, other, "#148447")
            if col in (0, 3):
                draw(ax, truth, "#148447")
            if col in (2, 3):
                draw(ax, pred, "#da2431")
            ax.set_aspect("equal")
            ax.set(xlim=(low[0]-pad, high[0]+pad), ylim=(high[1]+pad, low[1]-pad))
            ax.axis("off")
            if row == 0:
                ax.set_title(title)
        label = "Sai số thấp" if not row else "Sai số cao"
        axes[row, 0].text(0, -.08, f"{label} · mẫu {record['sample']} · frame {record['start_frame'] + idx}\n"
                          f"Mean Euclidean Error = {record['error']:.5f}", transform=axes[row, 0].transAxes)
    fig.suptitle(f"Gap {size} frame · Xanh lá = gốc · Đỏ = nội suy")
    save_plot(fig, f"masking_example_{size:02d}")


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pool = list(candidates())
    if not pool:
        raise ValueError("No complete two-hand windows")
    selected = rng.choice(len(pool), min(N, len(pool)), replace=False)
    hands = rng.integers(0, 2, len(selected))
    print("Eligible windows", len(pool), "Selected videos", len({pool[i][0] for i in selected}))
    detail, summary, examples = [], [], []
    for size in GAP_LENGTHS:
        seconds = size / CONFIG["temporal"]["nominal_fps"]
        start = (max(GAP_LENGTHS) - size) // 2
        sl = slice(start, start + size + 2)
        trials, errors = [], []
        for sample, (index, side) in enumerate(zip(selected, hands)):
            name, segment, first, points, detected, times = pool[index]
            truth = points[sl][1:-1, side]
            other = points[sl][1:-1, 1-side]
            pred, restored = mask_one(points[sl, side], detected[sl, side], detected[sl, 1-side], times[sl], seconds)
            if not restored.any():
                continue
            diff = pred[restored, :, :2].astype(np.float64) - truth[restored, :, :2]
            errors.append(diff)
            distances = np.linalg.norm(diff, axis=2)
            # Representative frame with the largest within-trial mean error.
            offset = int(np.flatnonzero(restored)[distances.mean(axis=1).argmax()])
            record = dict(sample=sample, video=name, segment=segment, window_start=first,
                          hand=("left", "right")[side], start_frame=first+start+1, frames=size,
                          offset=offset, error=distances.mean(), mae=np.abs(diff).mean(),
                          rmse=np.sqrt(np.square(diff).mean()))
            detail.append(record)
            trials.append((record, truth[offset], other[offset], pred[offset]))
        trials.sort(key=lambda item: item[0]["error"])
        pair = [trials[0], trials[-1]]
        illustrate(size, pair)
        examples.extend(t[0] for t in pair)
        diff = np.concatenate(errors)
        summary.append([size, seconds, len(selected), 100 * len(diff) / (size * len(selected)),
                        np.abs(diff).mean(), np.sqrt(np.square(diff).mean()),
                        np.linalg.norm(diff, axis=2).mean()])
    pd.DataFrame(detail).to_csv(REPORT / "masking_trials.csv", index=False)
    pd.DataFrame(examples).to_csv(REPORT / "masking_examples.csv", index=False)
    table = pd.DataFrame(summary, columns=["Gap Length (frames)", "Duration (s)", "Number of Samples",
                                           "Recovery Rate", "MAE", "RMSE", "Mean Euclidean Error"])
    table.to_csv(REPORT / "masking_error.csv", index=False)
    print(table.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4))
    for metric in table.columns[-3:]:
        ax.plot(GAP_LENGTHS, table[metric], "o-", label=metric)
    ax.set(xticks=GAP_LENGTHS, xlabel="Độ dài đoạn che (frame)", ylabel="Sai số tọa độ x, y")
    ax.legend()
    ax.grid(alpha=.2)
    save_plot(fig, "masking_error")


if __name__ == "__main__":
    main()
