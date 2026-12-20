"""Extract METC frames and landmark CSVs without replacing existing data."""
import argparse
import csv
import json
import os
import random
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp

TEST_PROPORTION = 0.25
TOTAL_MOVEMENTS = 7
TOTAL_ANNOTATORS = 1
FPS = 16
REACTION_TIME_FRAMES = FPS // 2
subdirs = ["Interface_number_1", "Interface_number_2", "Interface_number_3"]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

columns = ['video_name', 'frame_index', 'timestamp', 'motion_label',
           'left_hand_detected', 'right_hand_detected',
           'left_hand_confidence', 'right_hand_confidence']
for i in range(21):
    columns.extend([f'left_p{i}_x', f'left_p{i}_y', f'left_p{i}_z'])
for i in range(21):
    columns.extend([f'right_p{i}_x', f'right_p{i}_y', f'right_p{i}_z'])


def majority_vote(lst):
    """Returns the element present in majority of the list, or -1 otherwise
    """
    counts = [0] * TOTAL_MOVEMENTS
    for el in lst:
        counts[int(el)] += 1
    best = 0
    for i in range(1, TOTAL_MOVEMENTS):
        if counts[best] < counts[i]:
            best = i
    majority = (len(lst) + 2) // 2
    if counts[best] < majority:
        return -1
    return best

def discount_reaction_indeterminacy(labels):
    new_labels = [u for u in labels]
    n = len(labels) - 1
    for i in range(n):
        if i == 0 or labels[i] != labels[i+1] or i == n - 1:
            start = max(0, i - REACTION_TIME_FRAMES)
            end = i
            for j in range(start, end):
                new_labels[j] = -1
            start = i
            end = min(n + 1, i + REACTION_TIME_FRAMES)
            for j in range(start, end):
                new_labels[j] = -1
    return new_labels


def find_frame_labels(fullpath):
    """Returns `is_washing` status and movement codes for each frame
    """
    filename = os.path.basename(fullpath)
    annotators_dir = os.path.join(os.path.dirname(os.path.dirname(fullpath)), "Annotations")

    annotations = []

    # Load the supplementary info, if present.
    # This info is not part of the public dataset;
    # it is hand presence information, generated using the Mediapipe hand tracking neural network
    supplementary_dir = os.path.join(os.path.dirname(os.path.dirname(fullpath)), "Supplementary")
    supplementary_filename = os.path.join(supplementary_dir, "hands-" + filename + ".txt")
    frames_with_hands = []
    if os.access(supplementary_filename, os.R_OK):
        with open(supplementary_filename, "r") as f:
            for line in f.readlines():
                try:
                    i = int(line)
                except ValueError:
                    break
                frames_with_hands.append(i)

    for a in range(1, TOTAL_ANNOTATORS + 1):
        annotator_dir = os.path.join(annotators_dir, "Annotator_" + str(a))
        json_filename = os.path.join(annotator_dir, filename.split(".")[0] + ".json")

        if os.access(json_filename, os.R_OK):
            with open(json_filename, "r") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid annotations: {json_filename}") from exc
                a_annotations = [(data['labels'][i]['is_washing'], data['labels'][i]['code']) for i in range(len(data['labels']))]
                annotations.append(a_annotations)

    num_annotators = len(annotations)
    if not annotations:
        raise FileNotFoundError(f"No annotations for {filename}")
    num_frames = len(annotations[0])
    is_washing = []
    codes = []
    for frame_num in range(num_frames):
        frame_annotations = [annotations[a][frame_num] for a in range(num_annotators)]
        frame_is_washing_any = any([frame_annotations[a][0] for a in range(num_annotators)])
        frame_is_washing_all = all([frame_annotations[a][0] for a in range(num_annotators)])
        frame_codes = [frame_annotations[a][1] for a in range(num_annotators)]
        # treat movement 7 as movement 0
        frame_codes = [0 if code == 7 else code for code in frame_codes]

        if frame_is_washing_all:
            frame_is_washing = 2
        elif frame_is_washing_any:
            frame_is_washing = 1
        else:
            frame_is_washing = 0

        is_washing.append(frame_is_washing)
        if frame_is_washing:
            codes.append(majority_vote(frame_codes))
        else:
            codes.append(-1)

    if len(frames_with_hands):
        if len(frames_with_hands) != len(is_washing):
            if len(frames_with_hands) > len(is_washing):
                print("Incorrect dimensions of the supplementary information: {} vs {}".format(len(frames_with_hands), len(is_washing)))
                frames_with_hands = []
            else:
                # pad with zeroes (no hands detected)
                pad_len = len(is_washing) - len(frames_with_hands)
                frames_with_hands += [0] * pad_len

    is_washing = discount_reaction_indeterminacy(is_washing)
    codes = discount_reaction_indeterminacy(codes)

    return is_washing, codes, frames_with_hands, num_annotators


def select_frames_to_save(is_washing, codes):
    old_saved = False
    num_snippets = 0
    mapping = {}
    current_snippet = {}
    for i in range(len(is_washing)):
        new_code = codes[i]
        new_saved = (is_washing[i] == 2 and new_code != -1)
        if new_saved != old_saved:
            if new_saved:
                num_snippets += 1
                current_snippet = {}
            else:
                # save current snippet
                for key in current_snippet:
                    mapping[key] = current_snippet[key]

        if new_saved:
            current_snippet_frame = len(current_snippet)
            current_snippet[i] = (current_snippet_frame, num_snippets, new_code)
        old_saved = new_saved

    if old_saved:
        # save current snippet
        for key in current_snippet:
            mapping[key] = current_snippet[key]

    return mapping

def extract_landmark_row(image_bgr, video_name, frame_index, timestamp, label, landmarker):
    """
    Trích xuất một dòng CSV từ ảnh BGR.
    """
    row_data = [video_name, frame_index, timestamp, label, 0, 0, 0.0, 0.0] + [0.0] * 126

    # Đổi BGR (OpenCV) sang RGB (MediaPipe) và bọc thành định dạng mp.Image
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    # Chạy nhận diện
    results = landmarker.detect(mp_image)

    if results.hand_landmarks:
        for idx, hand_landmarks in enumerate(results.hand_landmarks):
            handedness = results.handedness[idx][0]
            hand_label = str(handedness.category_name).lower()
            confidence = round(float(handedness.score), 4)

            if hand_label == 'left':
                row_data[4] = 1
                row_data[6] = confidence
                for i, lm in enumerate(hand_landmarks):
                    row_data[8 + i*3] = lm.x
                    row_data[8 + i*3 + 1] = lm.y
                    row_data[8 + i*3 + 2] = lm.z
            elif hand_label == 'right':
                row_data[5] = 1
                row_data[7] = confidence
                for i, lm in enumerate(hand_landmarks):
                    row_data[71 + i*3] = lm.x
                    row_data[71 + i*3 + 1] = lm.y
                    row_data[71 + i*3 + 2] = lm.z

    return row_data


def extract_video(path, frames_dir, writer, landmarker):
    is_washing, codes, _, _ = find_frame_labels(str(path))
    selected = select_frames_to_save(is_washing, codes)
    video = cv2.VideoCapture(str(path))
    try:
        index = 0
        while True:
            ok, image = video.read()
            if not ok:
                if not index:
                    raise ValueError(f"Cannot read video: {path}")
                break
            if index in selected:
                number, snippet, code = selected[index]
                assert code == codes[index]
                folder = frames_dir / str(code)
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"frame_{number}_snippet_{snippet}_{path.stem}.jpg"
                if target.exists():
                    raise FileExistsError(target)
                if not cv2.imwrite(str(target), image):
                    raise OSError(f"Cannot save {target}")
                writer.writerow(extract_landmark_row(
                    image, path.name, index, round(index / FPS, 4), code, landmarker
                ))
            index += 1
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--landmarker", type=Path, default=Path("outputs/hand_landmarker.task"))
    args = parser.parse_args()
    paths = {"trainval": args.output / "train_hand_keypoints.csv",
             "test": args.output / "test_hand_keypoints.csv"}
    for path in paths.values():
        if path.exists():
            parser.error(f"Refusing to overwrite {path}. Select a new --output directory.")
    if not args.landmarker.is_file():
        parser.error(f"Missing model: {args.landmarker}")
    videos = [Path(root) / name for subdir in subdirs
              for root, _, files in os.walk(args.input / subdir)
              for name in files if name.endswith(".mp4")]
    if not videos:
        parser.error(f"No METC videos found in {args.input}")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.landmarker)),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rng = random.Random(0)
    with ExitStack() as stack:
        landmarker = stack.enter_context(HandLandmarker.create_from_options(options))
        args.output.mkdir(parents=True, exist_ok=True)
        writers = {}
        for split, path in paths.items():
            stream = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
            writers[split] = csv.writer(stream)
            writers[split].writerow(columns)
        for path in videos:
            split = "test" if rng.random() < TEST_PROPORTION else "trainval"
            extract_video(path, args.output / "frames" / split, writers[split], landmarker)


if __name__ == "__main__":
    main()
