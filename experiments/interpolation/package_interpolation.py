"""Package only training inputs and a local snapshot of the training code."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from .prepare_interpolation import INTERPOLATION_MAX_SECONDS, OUTPUT, ROOT

ARCHIVE = OUTPUT.parent / "kaggle_interpolation_w48_s4.zip"


def digest(path: Path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def main():
    files = {name: ROOT / name for name in (
        "train.py", "src/__init__.py", "src/training.py", "src/training_data.py",
        "configs/training_regularized.yaml",
    )}
    for seconds in INTERPOLATION_MAX_SECONDS:
        folder = OUTPUT / f"seconds_{seconds:g}"
        for name in ("experiment.json", "window_index.parquet", "features.parquet",
                     "feature_manifest.json", "validation_report.json"):
            files[f"{folder.name}/{name}"] = folder / name
    for name in ("recovery.csv", "detection.csv", "missing_runs.csv", "masking_error.csv"):
        files[name] = ROOT / "outputs/interpolation" / name
    hashes = "".join(f"{digest(path)}  {name}\n" for name, path in files.items())
    with ZipFile(ARCHIVE, "w", ZIP_STORED) as archive:
        archive.writestr("interpolation.sha256", hashes)
        for name, path in files.items():
            archive.write(path, name)
    print(ARCHIVE, ARCHIVE.stat().st_size)


if __name__ == "__main__":
    main()
