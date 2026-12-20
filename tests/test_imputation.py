"""Imputation tests."""

import numpy as np

from src.imputation import interpolate_short_gaps


def _series(missing: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    length = missing + 2
    points = np.zeros((length, 21, 3), dtype=np.float32)
    points[-1] = 1.0
    present = np.zeros(length, dtype=bool)
    present[[0, -1]] = True
    timestamps = np.arange(length, dtype=np.float64) / 16.0
    return points, present, timestamps


def test_interpolates_four_missing_frames_at_quarter_second() -> None:
    points, present, timestamps = _series(4)
    filled, flags = interpolate_short_gaps(points, present, timestamps, 0.25, np.ones_like(present))
    assert flags.tolist() == [0, 1, 1, 1, 1, 0]
    assert np.allclose(filled[1, 0], 0.2)


def test_does_not_interpolate_long_gap() -> None:
    points, present, timestamps = _series(5)
    filled, flags = interpolate_short_gaps(points, present, timestamps, 0.25, np.ones_like(present))
    assert not flags.any()
    assert np.allclose(filled[1:-1], 0.0)


def test_gap_requires_original_opposite_hand_throughout():
    points, present, times = _series(3)
    other = np.array([True, True, False, True, True])
    _, flags = interpolate_short_gaps(points, present, times, 0.25, other)
    assert not flags.any()
    assert present.tolist() == [True, False, False, False, True]
    assert other.tolist() == [True, True, False, True, True]


def test_zero_limit_and_unbounded_gaps():
    points, present, times = _series(1)
    other = np.ones_like(present)
    for mask, limit in [(present, 0), (~present, 0.25)]:
        _, flags = interpolate_short_gaps(points, mask, times, limit, other)
        assert not flags.any()


def test_process_video_uses_original_masks_and_preserves_segments():
    import pandas as pd
    from src.feature_engineering import landmark_columns, process_video

    raw = pd.DataFrame({
        "video_name": "sample.mp4", "frame_index": np.arange(7),
        "timestamp": np.arange(7) / 16, "motion_label": [1, 1, 1, 1, 1, 1, 2],
        "left_hand_detected": [1, 0, 1, 0, 1, 0, 1],
        "right_hand_detected": [1, 1, 1, 0, 1, 1, 1],
        "left_hand_confidence": 0.9, "right_hand_confidence": 0.9,
    })
    columns = landmark_columns("left") + landmark_columns("right")
    points = pd.DataFrame(0.0, index=raw.index, columns=columns, dtype=np.float32)
    meta = dict(participant_id=1, interface_id=1, new_split="train", fold=0)
    result = process_video(pd.concat([raw, points], axis=1), meta, {}, 0.25)
    for side in ("left", "right"):
        assert result[f"{side}_present"].tolist() == raw[f"{side}_hand_detected"].tolist()
    assert result.left_imputed.tolist() == [0, 1, 0, 0, 0, 0, 0]
    assert not result.right_imputed.any()
    assert result.cross_valid.tolist() == [1, 1, 1, 0, 1, 0, 1]
    assert result.cross_valid.dtype == np.float32
    assert np.isfinite(result.select_dtypes("number")).all().all()
