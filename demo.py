"""Offline hand-washing demo. Run with .venv\Scripts\python.exe demo.py"""
import argparse
from functools import lru_cache
from tempfile import NamedTemporaryFile
from PIL import Image, ImageDraw, ImageFont
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.feature_engineering import landmark_columns, process_video
from src.normalization import HAND_CONNECTIONS
from src.sequence_builder import build_window_index
from src.training import GRUClassifier
from src.training_data import FeatureStandardizer

COLORS = {"left": (255, 220, 45), "right": (35, 155, 255)}


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    params = checkpoint["model_config"].copy()
    if params.pop("architecture", "gru") != "gru":
        raise ValueError("Expected a GRU checkpoint")
    names = checkpoint["feature_names"]
    model = GRUClassifier(input_size=len(names), **params)
    model.load_state_dict(checkpoint["model_state_dict"])
    with np.load(path.with_name("scaler.npz")) as data:
        if data["feature_names"].tolist() != names:
            raise ValueError("Model and scaler feature order mismatch")
        scaler = FeatureStandardizer(names, data["means"], data["scales"], data["scaled"])
    return model.eval(), scaler


def extract(path, detector, fps):
    cap = cv2.VideoCapture(str(path))
    rows, drawings = [], []
    try:
        size = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), fps):
            raise ValueError(f"Expected readable {fps} FPS video: {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i = len(rows)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            # Match separate-frames.py, including the last detection per side.
            hands = {}
            drawing = []
            for points, categories in zip(result.hand_landmarks, result.handedness):
                side = categories[0].category_name.lower()
                xyz = np.array([(p.x, p.y, p.z) for p in points], dtype=np.float32)
                hands[side] = (round(categories[0].score, 4), xyz)
                drawing.append((side, (xyz[:, :2] * size).astype(int)))
            drawings.append(drawing)
            # Constant sentinel keeps one contiguous segment without using true labels.
            row = dict(video_name=path.name, frame_index=i, timestamp=round(i / fps, 4), motion_label=-1)
            for side in COLORS:
                score, xyz = hands.get(side, (0., np.zeros(63)))
                row[side + "_hand_detected"] = int(side in hands)
                row[side + "_hand_confidence"] = score
                row.update(zip(landmark_columns(side), xyz.ravel()))
            rows.append(row)
    finally:
        cap.release()
    if not rows or len(rows) != count:
        raise IOError(f"Incomplete decode: {len(rows)}/{count}")
    return pd.DataFrame(rows), drawings, size


@torch.inference_mode()
def predict(raw, model, scaler, cfg, stats):
    start = perf_counter()
    metadata = dict(participant_id=-1, interface_id=-1, new_split="demo", fold=-1)
    features = process_video(raw, metadata, cfg["features"], cfg["temporal"]["interpolation_max_seconds"])
    matrix = torch.from_numpy(scaler.transform(features))
    windows = build_window_index(features, 0, **cfg["sequence"])
    stats["preprocessing_s"] = perf_counter() - start
    stats["windows"] = len(windows)
    stats["gru_s"] = 0.
    predictions = {}
    for batch in range(0, len(windows), 64):
        chunk = windows.iloc[batch:batch + 64]
        x = torch.stack([matrix[w.start_row:w.end_row_exclusive] for w in chunk.itertuples()])
        start = perf_counter()
        scores, labels = model(x).softmax(dim=1).max(dim=1)
        stats["gru_s"] += perf_counter() - start
        for end, label, score in zip(chunk.end_frame, labels.tolist(), scores.tolist()):
            predictions[end] = (label, score)
    return predictions


@lru_cache
def font(size):
    return ImageFont.truetype("arialbd.ttf", size)


def read_labels(csv, path, count, fps):
    if not csv.is_file():
        return {}
    data = pd.read_csv(csv, usecols=["video_name", "frame_index", "timestamp", "motion_label"])
    rows = data[data.video_name == path.name].set_index("frame_index")
    if (not rows.index.is_unique or not rows.index.isin(range(count)).all()
            or not np.allclose(rows.timestamp, rows.index / fps, atol=.0001)
            or not rows.motion_label.isin(range(7)).all()):
        raise ValueError(f"Invalid annotations for {path.name}")
    return rows.motion_label.to_dict()


def overlay(frame, drawing, i, fps, prediction, truth):
    for side, points in drawing:
        color = COLORS[side]
        for a, b in HAND_CONNECTIONS + [(0, 17)]:
            cv2.line(frame, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, tuple(point), 4, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(point), 3, color, -1, cv2.LINE_AA)
    h, w = frame.shape[:2]
    # Draw only the two text strips with a Unicode font.
    strips = np.vstack((frame[:70], frame[-34:]))
    panel = Image.fromarray(cv2.cvtColor(strips, cv2.COLOR_BGR2RGB))
    panel = Image.blend(panel, Image.new("RGB", panel.size, "#091321"), .86)
    draw = ImageDraw.Draw(panel)
    def write(x, y, value, color="white", size=17):
        draw.text((x, y), value, fill=color, font=font(size), anchor="lm")

    write(15, 20, "Dự đoán:", "#c3cfde")
    write(15, 49, "Nhãn thật:", "#c3cfde")
    write(123, 49, f"Động tác {truth}" if truth is not None else "Không có nhãn")
    if prediction is None:
        write(123, 20, "Đang chờ đủ khung hình", "#ffda68")
    else:
        label, score = prediction
        color = "white"
        if truth is not None:
            correct = label == truth
            color = "#62f5ac" if correct else "#ff7878"
            draw.rounded_rectangle((w-122, 15, w-16, 54), radius=9, fill=color)
            draw.text((w-69, 34), "ĐÚNG" if correct else "SAI", font=font(18),
                      fill="#091321", anchor="mm")
        write(123, 20, f"Động tác {label}   ({score:.1%})", color, 19)
    write(15, 87, f"Frame {i}", size=16)
    write(150, 87, f"{int(i / fps // 60):02d}:{i / fps % 60:06.3f}", size=16)
    write(w-192, 87, "Tay trái", COLORS["left"][::-1], 16)
    write(w-98, 87, "Tay phải", COLORS["right"][::-1], 16)
    strips = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
    frame[:70], frame[-34:] = strips[:70], strips[70:]


def render(path, output, drawings, predictions, fps, size, labels):
    cap = cv2.VideoCapture(str(path))
    writer = imageio_ffmpeg.write_frames(
        str(output), size, fps=fps, pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
        codec="libx264", macro_block_size=1, quality=None,
        output_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
    )
    with ExitStack() as stack:
        stack.callback(cap.release)
        stack.callback(writer.close)
        writer.send(None)
        current = None
        for i, drawing in enumerate(drawings):
            ok, frame = cap.read()
            if not ok:
                raise IOError(f"Decode failed at frame {i}")
            # Update at inclusive window end, hold until the next stride.
            current = predictions.get(i, current)
            overlay(frame, drawing, i, fps, current, labels.get(i))
            writer.send(frame)
    check = cv2.VideoCapture(str(output))
    try:
        actual = [check.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                        cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)]
        if not np.allclose(actual, [*size, fps, len(drawings)]):
            raise IOError(f"Output metadata mismatch: {actual}")
        if sum(1 for _ in drawings if check.read()[0]) != len(drawings):
            raise IOError(f"Incomplete output: {output}")
    finally:
        check.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/gru_model/best_model.pt"))
    parser.add_argument("--input", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--output", type=Path, default=Path("outputs/visualized"))
    parser.add_argument("--landmarker", type=Path, default=Path("outputs/hand_landmarker.task"))
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.yaml"))
    parser.add_argument("--labels", type=Path, default=Path("data/test_hand_keypoints.csv"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    videos = sorted(args.input.glob("*.mp4")) if args.input.is_dir() else [args.input]
    if not videos or not all(p.is_file() for p in videos):
        parser.error("No input videos")
    if args.output.suffix.lower() == ".mp4":
        if len(videos) != 1:
            parser.error("Use an output directory for multiple videos")
        targets = [args.output]
    else:
        targets = [args.output / (p.stem + "_predicted.mp4") for p in videos]
    if any(t.resolve() in {p.resolve() for p in videos} or (t.exists() and not args.overwrite) for t in targets):
        parser.error("Output already exists or overlaps source. Choose a new --output")
    folder = targets[0].parent
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / ("runtime.json" if args.output == folder else args.output.stem + "_runtime.json")
    cfg = load_config(args.config)
    fps = cfg["temporal"]["nominal_fps"]
    torch.set_num_threads(2)
    model, scaler = load_model(args.model)
    summary = dict(model=str(args.model), device="cpu", torch=str(torch.__version__),
                   mediapipe=mp.__version__, opencv=cv2.__version__, batch_size=64,
                   features=len(scaler.feature_names), **cfg["sequence"], videos=[])
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=args.landmarker.read_bytes()),
        running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=.5,
        min_hand_presence_confidence=.5, min_tracking_confidence=.5)
    with vision.HandLandmarker.create_from_options(options) as detector:
        for path, target in zip(videos, targets):
            print("Processing", path)
            start = perf_counter()
            raw, drawings, size = extract(path, detector, fps)
            stats = dict(input=str(path), output=str(target), frames=len(raw), fps=fps,
                         size=size, decode_landmarks_s=perf_counter() - start)
            predictions = predict(raw, model, scaler, cfg, stats)
            stats["inference_s"] = perf_counter() - start
            stats["inference_fps"] = len(raw) / stats["inference_s"]
            stats["gru_ms_per_window"] = 1000 * stats["gru_s"] / len(predictions) if predictions else None
            labels = read_labels(args.labels, path, len(raw), fps)
            stats["labeled_frames"] = len(labels)
            with NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                render(path, staged, drawings, predictions, fps, size, labels)
                staged.replace(target)
            finally:
                staged.unlink(missing_ok=True)
            stats["total_s"] = perf_counter() - start
            summary["videos"].append(stats)
            print(stats)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
