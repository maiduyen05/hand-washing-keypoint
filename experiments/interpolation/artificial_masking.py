"""Paired artificial masking on original trainval detections only."""
import numpy as np
import pandas as pd

from .interpolation_stats import CONFIG, REPORT, runs, save_plot, trainval_manifest
import matplotlib.pyplot as plt
from src.feature_engineering import assign_segments, landmark_columns
from src.imputation import interpolate_short_gaps
from src.normalization import HAND_CONNECTIONS
from src.pipeline import iter_videos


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
        for name, frame in iter_videos(CONFIG["paths"][key], CONFIG["processing"]["csv_chunk_size"]):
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


GREEN, RED = "#13834a", "#d52132"


def draw(ax, points, color, style="-"):
    for a, b in HAND_CONNECTIONS:
        ax.plot(*points[[a, b], :2].T, color=color, linestyle=style, linewidth=1.4)
    ax.scatter(*points[:, :2].T, color=color, s=9 if color == GREEN else 4, zorder=3)


def illustrate(examples):
    # Lock the view within each row and use a shared scale across rows.
    bounds = []
    for row in range(2):
        xy = np.vstack([hand for item in examples[row::2] for hand in item[1:]])[:, :2]
        bounds.append((xy.min(0), xy.max(0)))
    width, height = np.max([hi - lo for lo, hi in bounds], axis=0) * 1.08
    panel_height = 2.1 * height / width
    fig, axes = plt.subplots(2, len(GAP_LENGTHS), figsize=(15.5, 2 * panel_height + 1.95))
    fig.subplots_adjust(left=.046, right=.995, top=1-.43/fig.get_figheight(),
                        bottom=.85/fig.get_figheight(), wspace=.03, hspace=.56/panel_height)
    dashed = (0, (2.4, 1.5))
    for i, (record, truth, other, pred) in enumerate(examples):
        col, row = divmod(i, 2)
        lo, hi = bounds[row]
        ax = axes[row, col]
        x, y = (lo + hi) / 2
        ax.set(xlim=(x-width/2, x+width/2), ylim=(y+height/2, y-height/2), aspect="equal")
        ax.axis("off")
        draw(ax, other, GREEN)
        draw(ax, truth, GREEN)
        draw(ax, pred, RED, dashed)
        if row == 0:
            ax.set_title(f"Gap = {record['frames']}", fontsize=17, weight="bold")
        if col == 0:
            ax.text(-.13, .5, ("Sai số thấp", "Sai số cao")[row], rotation=90,
                    va="center", ha="center", transform=ax.transAxes, fontsize=16, weight="bold")
        ax.text(.5, -.04, f"MEE = {record['error']:.5f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=14)
    handles = [plt.Line2D([], [], color=GREEN, lw=2, marker="o", label="Khung xương gốc"),
               plt.Line2D([], [], color=RED, lw=2, linestyle=dashed, label="Khung xương nội suy")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=16)
    for ext in ("png", "pdf"):
        fig.savefig(REPORT / f"artificial_masking_overlay.{ext}", dpi=300,
                    facecolor="white", bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def plot_saved_examples():
    """Compare the same target frame across all gaps for two saved samples."""
    trials = pd.read_csv(REPORT / "masking_trials.csv")
    scores = trials.pivot(index="sample", columns="frames", values="error")[GAP_LENGTHS]
    means = scores.dropna().mean(axis=1)
    if len(means) < 2:
        raise ValueError("Need two complete samples across all gaps")
    samples = [means.idxmin(), means.idxmax()]
    records = trials.set_index(["frames", "sample"]).loc[
        pd.MultiIndex.from_product([GAP_LENGTHS, samples])
    ].reset_index()
    # The one-frame gap identifies the common target in every nested window.
    targets = records[records.frames == 1].set_index("sample")
    videos = {}
    for key in ("train_csv", "test_csv"):
        for name, frame in iter_videos(CONFIG["paths"][key], CONFIG["processing"]["csv_chunk_size"]):
            if name in records.video.values:
                videos[name] = frame.set_index("frame_index")
    examples = []
    for record in records.to_dict("records"):
        start, size = record["start_frame"], record["frames"]
        target = targets.loc[record["sample"]]
        idx = int(target.start_frame - start)
        if (record["video"] != target.video or record["hand"] != target.hand
                or not 0 <= idx < size):
            raise ValueError("Inconsistent target across masking windows")
        window = videos[record["video"]].loc[range(start-1, start+size+1)]
        side = record["hand"]
        other = "right" if side == "left" else "left"
        points = window[landmark_columns(side)].to_numpy(np.float32).reshape(-1, 21, 3)
        pred, restored = mask_one(points, window[side+"_hand_detected"].to_numpy(bool),
                                  window[other+"_hand_detected"].to_numpy(bool),
                                  window.timestamp.to_numpy(), size / CONFIG["temporal"]["nominal_fps"])
        distances = np.linalg.norm(pred[:, :, :2].astype(float) - points[1:-1, :, :2], axis=2)
        if not restored.all() or not np.isclose(distances.mean(), record["error"], atol=1e-9, rtol=0):
            raise ValueError(f"Cannot reproduce saved example {record['sample']} for gap {size}")
        record["error"] = distances[idx].mean()
        context = window[landmark_columns(other)].iloc[idx+1].to_numpy(np.float32).reshape(21, 3)
        examples.append((record, points[idx+1], context, pred[idx]))
    illustrate(examples)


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
        examples.extend(pair)
        diff = np.concatenate(errors)
        summary.append([size, seconds, len(selected), 100 * len(diff) / (size * len(selected)),
                        np.abs(diff).mean(), np.sqrt(np.square(diff).mean()),
                        np.linalg.norm(diff, axis=2).mean()])
    pd.DataFrame(detail).to_csv(REPORT / "masking_trials.csv", index=False)
    pd.DataFrame([t[0] for t in examples]).to_csv(REPORT / "masking_examples.csv", index=False)
    plot_saved_examples()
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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay-only", action="store_true", help="Plot the saved masking examples")
    if parser.parse_args().overlay_only:
        plot_saved_examples()
    else:
        main()
