# Nhận dạng động tác rửa tay từ keypoint

Project xử lý video METC, tạo đặc trưng hai bàn tay và huấn luyện mô hình phân loại
7 nhãn. Cấu hình mặc định dùng cửa sổ 48 frame, stride 4 (W48/S4), 16 FPS.

## Nguồn dữ liệu

- Zenodo: <https://zenodo.org/records/5808789>
- DOI: `10.5281/zenodo.5808789`
- Bộ metadata local dùng cho audit có 211 dòng, cấu hình yêu cầu 72 participant.
  MD5 của bản local là `c6072004ac085e49083404651210a7a0`.
  Bản Zenodo 212 video được mô tả trước đây khác bản local.
  Theo đối chiếu trước đây, video thiếu là `2021-08-12_08-50-43-59-3.mp4`.

### Mapping nhãn chính thức

| Nhãn | Ý nghĩa |
|---:|---|
| 0 | Other/incorrect hand-washing movement |
| 1 | Palm to palm |
| 2 | Palm over dorsum, fingers interlaced |
| 3 | Palm to palm, fingers interlaced |
| 4 | Backs of fingers to opposing palm |
| 5 | Rotational rubbing of thumb |
| 6 | Fingertips to palm |

Script trích xuất giữ quy tắc cũ đổi mã annotation `7` thành `0` trước khi bỏ phiếu.
Ở bước preprocessing, nhãn CSV phải thuộc khoảng `0–6`.

## Vấn đề của dữ liệu cũ

- Split cũ được tạo ngẫu nhiên theo video. Do mỗi participant có nhiều video,
  32 trong 34 participant của test cũ cũng xuất hiện trong train.
- Presence mask từng tồn tại trong CSV nhưng notebook cũ không đưa mask vào model.
- Nội suy cũ có thể kéo dài qua nhiều frame và qua đoạn không liên tục.
- Một số cross-hand pair trùng tên làm schema Parquet không khớp số feature dự kiến.

Pipeline mới giữ CSV gốc bất biến, chia lại theo participant và không tạo window
bắc qua video, frame gap hoặc ranh giới nhãn.

## Chạy từ thư mục gốc

- `src/` chứa các module dùng chung. `configs/` chứa cấu hình W48 và `configs/w16/` giữ ba cấu hình W16 cũ.
- `scripts/separate_frames.py` trích xuất keypoint và ảnh JPG từ video.
- `experiments/interpolation/` chứa các module thí nghiệm nội suy.
- `notebooks/` chứa hai notebook Kaggle. `tests/` chứa các test chạy bằng `python -m pytest`.

Nếu đã có `data/train_hand_keypoints.csv` và `data/test_hand_keypoints.csv`, bỏ qua bước
trích xuất. Nếu cần tạo mới, thư mục đầu vào chứa các thư mục `Interface_number_1`
đến `Interface_number_3` cùng video và annotation tương ứng.

```bash
python -m scripts.separate_frames --input path/to/metc --landmarker outputs/hand_landmarker.task
```

Mặc định CSV ghi vào `data/` và ảnh vào `data/frames/`. Script từ chối ghi đè.
Dùng `--output` để chọn thư mục mới và cập nhật đường dẫn CSV trong YAML nếu cần.
Nếu trích xuất bị ngắt, các file trong thư mục đó có thể chưa đầy đủ.

## Preprocessing

Đặt bản metadata local đã đối chiếu tại `artifacts/preprocessing_w48_s4/zenodo_statistics.csv`
trước khi chạy audit. Cài dependencies trong môi trường Python của project trước khi chạy các lệnh.

```bash
python -m pip install -r requirements.txt
python run_pipeline.py audit --config configs/preprocessing.yaml
python run_pipeline.py split --config configs/preprocessing.yaml
python run_pipeline.py prepare --config configs/preprocessing.yaml
python run_pipeline.py validate --config configs/preprocessing.yaml
```

`audit` kiểm tra MD5, đọc metadata local và đối chiếu 2 CSV. `split` tạo split participant
50/11/11 và manifest 5-fold. `prepare` tạo feature Parquet theo từng video để giữ
RAM ổn định. `validate` kiểm tra leakage, schema, NaN/Inf và sequence continuity.

## Feature và missing

- `shape`: landmark chuẩn hóa riêng từng tay, bone vector và intra-hand distance.
- `relation`: hệ tọa độ chung hai tay, palm/tip/cross-hand relation và palm normal.
- `motion`: velocity, speed, direction và tốc độ thay đổi relation.
- Landmark chỉ được nội suy trong cùng segment khi gap không quá 0,25 giây,
  có hai mốc quan sát ở hai đầu và tay đối diện được phát hiện trên mọi frame thiếu.
- `left_present`, `right_present`, `left_imputed`, `right_imputed` và
  `cross_valid` luôn được giữ làm feature.

Các nhóm feature, window và đường dẫn đều chỉnh được trong
`configs/preprocessing.yaml`.

## Artifacts

```text
artifacts/preprocessing_w48_s4/
├── zenodo_statistics.csv
├── dataset_manifest.csv
├── split_manifest.csv
├── fold_manifest.csv
├── audit_report.json
├── features.parquet
├── window_index.parquet
├── feature_manifest.json
└── validation_report.json
```

`window_index.parquet` chỉ lưu vị trí window trong `features.parquet`, không tạo
mảng `(samples, frames, features)` nặng.

Hai file `train_hand_keypoints.csv` và `test_hand_keypoints.csv` là đầu vào gốc
của preprocessing. Model không đọc trực tiếp hai file này; model đọc
`features.parquet` và `window_index.parquet` đã có split participant-safe.

## Train GRU trên Kaggle

Dùng `notebooks/kaggle_train.ipynb` với dataset riêng tư. Ví dụ chạy CLI từ thư mục gốc
trên máy có CUDA với dữ liệu W48/S4 đã validate.

```bash
python train.py \
  --config configs/training.yaml \
  --data-dir artifacts/preprocessing_w48_s4 \
  --output-dir outputs/gru_model \
  --groups shape relation motion \
  --resume auto
```

Reaction margin 0,5 giây được áp dụng khi đọc window. Model chọn checkpoint theo
validation macro-F1 và chỉ đánh giá test sau khi model selection kết thúc.
`last_checkpoint.pt` và `history.csv` được cập nhật sau mỗi epoch để tiếp tục khi
runtime Kaggle bị ngắt.

Chỉ dùng `--evaluate-test` sau khi đã chốt mô hình. Khi dùng artifact W16,
truyền `--config configs/w16/training.yaml` và đường dẫn dữ liệu tương ứng.

## Thí nghiệm nội suy

Sau khi có bộ W48/S4 gốc, chạy lần lượt từ thư mục gốc. Các lệnh này tạo lại
artifact và báo cáo trong `artifacts/interpolation_w48_s4/` và `outputs/interpolation/`.

```bash
python -m experiments.interpolation.prepare_interpolation
python -m experiments.interpolation.interpolation_stats
python -m experiments.interpolation.artificial_masking
python -m experiments.interpolation.package_interpolation
```

Tám ngưỡng tính theo giây là 0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75 và 1.
Artificial masking dùng train và validation. Thêm `--overlay-only` vào lệnh masking
để vẽ lại cùng frame từ các mẫu đã lưu. Dùng `artifacts/kaggle_interpolation_w48_s4.zip`
với `notebooks/kaggle_interpolation.ipynb` cho thí nghiệm LSTM.

## Demo GRU

Đặt `scaler.npz` cạnh checkpoint GRU. Dùng cấu hình preprocessing khớp với lúc train.

```bash
python demo.py --input outputs/demo --model outputs/gru_model/best_model.pt --landmarker outputs/hand_landmarker.task
```
