# S1 · Nhật ký tối ưu pipeline

## Baseline & Profile

- **Tag:** `baseline` (`commit: 1ceee1a`, `pipeline_sha: 39106c29a962b173`, cấu hình `IMAGE_SIZE=64`, `BATCH_SIZE=16`, `INFER_BATCH=16`, `NUM_WORKERS=0` trên Tesla T4)
- **Profile (`waiting for data` vs `move+compute`):** Theo [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), `data_wait_ms = 6.44 ms` (`6.443754 ms`, ~26.8%) và `compute_ms = 17.61 ms` (`17.613587 ms`, ~73.2%), tổng ~24.06 ms/step trên `cuda`.
- **Số đo baseline** (theo [bench_baseline.json](../../results/s1/bench_baseline.json)):
  - Train: `745.45 img/s` | `epoch: 13.41 s` (`625` steps, `10000` ảnh) | `loss_tail_mean: 1.8993` | `valid_device: true`
  - Infer: `1766.31 img/s` (`batch=16`) | `p50: 3.60 ms` | `p95: 3.92 ms` | `cold: 0.303 s` | `agreement: 1.0000`

## Tag 1: `batch`

- **Commit:** `3608dfa` · **Raw benchmark:** [bench_batch.json](../../results/s1/bench_batch.json)
- **Nút thắt thấy trước khi sửa:** `BATCH_SIZE = 16` và `INFER_BATCH = 16` quá nhỏ so với 15360 MiB VRAM của Tesla T4; GPU bị under-utilized và chi phí kernel launch/Python loop lặp lại tới `625` steps mỗi epoch.
- **Thay đổi đã thực hiện (1 thứ):** Tăng `BATCH_SIZE` và `INFER_BATCH` từ `16` lên `128` trong `lab/s1/pipeline.py` (giữ nguyên `NUM_WORKERS=0` và tiền xử lý CPU).
- **Số đo trước / sau (so với `baseline`):**
  - Train: `745.45 → 1429.42 img/s` (`1.92×`) | `epoch: 13.41 → 7.00 s` (`79` steps) | `loss_tail_mean: 1.8993 → 1.7112`
  - Infer: `1766.31 → 2727.25 img/s` (`1.54×`) | `p50: 3.60 → 7.92 ms` | `p95: 3.92 → 8.69 ms` | `cold: 0.303 → 0.218 s` | `agreement: 1.0000`
- **Giải thích vì sao:** Batch lớn hơn giúp giảm số lần launch kernel và số bước đồng bộ `loss.item()` từ 625 xuống 79 steps/epoch, đồng thời tăng mức sử dụng các SM trên GPU. Khi mỗi batch inference tăng từ 16 lên 128 ảnh, `p95` theo batch tăng (`3.92 → 8.69 ms`), nhưng throughput tổng thể tăng rõ rệt (`1.54×` infer, `1.92×` train).

## Tag 2: `gpu_prepoc`

- **Commit:** `de0b1a7` · **Raw benchmark:** [bench_gpu_prepoc.json](../../results/s1/bench_gpu_prepoc.json)
- **Nút thắt thấy trước khi sửa:** Profile baseline ghi nhận `data_wait_ms = 6.44 ms/step` (~26.8% thời gian). Ở mỗi sample, CPU (`NUM_WORKERS=0` trên 2 vCPU) phải chạy `Image.fromarray(...).resize((64, 64), Image.BILINEAR)`, `ToTensor()` và `Normalize()`, rồi truyền tensor `float32` kích thước `64×64` qua PCIe.
- **Thay đổi đã thực hiện (1 thứ):** Chuyển tiền xử lý sang GPU: `ParcelImages.__getitem__` chỉ trả về tensor `uint8` CHW kích thước gốc (`32×32`); hàm `_preproc(x)` trên GPU thực hiện cast `float().div_(255.0)`, `F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False, antialias=True)` và chuẩn hóa `(x - _MEAN_T) / _STD_T` cho cả `train_one_epoch` và `infer_step`.
- **Số đo trước / sau (so với `batch`):**
  - Train: `1429.42 → 1463.57 img/s` (`1.02×` vs `batch`, `1.96×` vs `baseline`) | `epoch: 7.00 → 6.83 s` | `loss_tail_mean: 1.7112 → 1.7508`
  - Infer: `2727.25 → 10517.10 img/s` (`3.86×` vs `batch`, `5.95×` vs `baseline`) | `p50: 7.92 → 8.92 ms` | `p95: 8.69 → 9.66 ms` | `cold: 0.218 → 0.218 s` | `agreement: 0.9975`
- **Giải thích vì sao:** Dữ liệu truyền từ CPU sang GPU giảm từ `float32 64×64` xuống `uint8 32×32` (nhỏ hơn 16 lần về số byte) và loại bỏ hoàn toàn nút thắt PIL resize trên 2 vCPU. Inference hưởng lợi cực lớn (`2727.25 → 10517.10 img/s`, `3.86×`) vì không còn backward/optimizer nên DataLoader CPU trước đó chiếm phần lớn thời gian chờ. Trong khi đó ở train, lúc này compute fp32 + sync `loss.item()` vẫn chiếm ưu thế nên `img/s` mới tăng nhẹ (`1.02×`).

## Tag 3: `amp`

- **Commit:** `af167c5` · **Raw benchmark:** [bench_amp.json](../../results/s1/bench_amp.json)
- **Nút thắt thấy trước khi sửa:** Sau khi giải phóng CPU/data bằng `gpu_prepoc`, phần tính toán trên GPU vẫn chạy hoàn toàn ở `fp32` (chưa dùng Tensor Core `fp16` trên Tesla T4 `sm_75`) và vẫn còn đồng bộ CPU–GPU mỗi step do `loss.item()`, `H2D` blocking và `opt.zero_grad()`.
- **Thay đổi đã thực hiện (1 nhóm tối ưu compute/precision):** Bật Mixed Precision (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`) cho train, kết hợp `non_blocking=True`, `opt.zero_grad(set_to_none=True)`, gom `loss.detach()` để sync một lần cuối epoch; ở inference chuyển model và input sang FP16 (`model.half()`, `x.half()`).
- **Số đo trước / sau (so với `gpu_prepoc`):**
  - Train: `1463.57 → 3495.97 img/s` (`2.39×` vs `gpu_prepoc`, `4.69×` vs `baseline`) | `epoch: 6.83 → 2.86 s` | `loss_tail_mean: 1.7508 → 1.7606`
  - Infer: `10517.10 → 18675.89 img/s` (`1.78×` vs `gpu_prepoc`, `10.57×` vs `baseline`) | `p50: 8.92 → 5.16 ms` | `p95: 9.66 → 5.59 ms` | `cold: 0.218 → 0.245 s` | `agreement: 0.9960`
- **Giải thích vì sao:** Tesla T4 (`sm_75`) có Tensor Core tối ưu cho phép nhân ma trận/convolution FP16, đồng thời giảm một nửa băng thông bộ nhớ activation/weights. Việc bỏ `loss.item()` mỗi step và dùng `set_to_none=True` loại bỏ đồng bộ CPU–GPU giữa vòng lặp. Kết quả là train tăng `2.39×`, infer tăng thêm `1.78×` (đạt `18675.89 img/s`, `p95` giảm từ `9.66 ms` xuống `5.59 ms`) mà `agreement` vẫn đạt `0.9960` (≥ 0.98) và `loss_tail_mean` (`1.7606`) tốt hơn baseline (`1.8993`).

## Thay đổi không giúp ích: `workers8`

- **Raw benchmark:** [bench_workers8.json](../../results/s1/bench_workers8.json) *(đã thử nghiệm trên nền `amp` và revert về `NUM_WORKERS = 0` trong `lab/s1/pipeline.py`)*
- **Nút thắt thấy trước khi sửa:** Kỳ vọng tăng số worker DataLoader giúp nạp batch song song để giảm thêm thời gian chờ dữ liệu khi train.
- **Thay đổi đã thực hiện (1 thứ):** Đổi `NUM_WORKERS` từ `0` lên `8` trên nền code của tag `amp`.
- **Số đo trước / sau (so với `amp`):**
  - Train: `3495.97 → 4050.22 img/s` (`1.16×` vs `amp`, `5.43×` vs `baseline`) | `epoch: 2.86 → 2.47 s` | `loss_tail_mean: 1.7606`
  - Infer: `18675.89 → 5152.87 img/s` (`0.28×` vs `amp`, **chậm hơn 3.62×**) | `p50: 5.16 → 5.09 ms` | `p95: 5.59 → 24.66 ms` (**tăng 4.41×**) | `cold: 0.245 → 0.409 s` (**tăng 1.67×**) | `agreement: 0.9960`
- **Giải thích vì sao không giúp ích:** Máy Colab chỉ có **2 vCPU** ([env.json](../../results/env.json)) và phần tiền xử lý nặng đã được chuyển lên GPU từ tag `gpu_prepoc`, nên mỗi sample ở CPU chỉ còn thao tác nhẹ `torch.from_numpy(...).permute(2, 0, 1)`. Khi ép `NUM_WORKERS = 8` trên 2 vCPU, chi phí spawn 8 process, đọc `cifar10k.npz` lặp lại trong từng worker, IPC/serialization qua queue và context-switch vượt xa lợi ích song song: đặc biệt ở inference (mỗi batch chỉ mất ~5 ms trên GPU), GPU liên tục bị nghẽn chờ worker IPC khiến `p95` vọt từ `5.59 ms` lên `24.66 ms`, `cold_start` tăng từ `0.245 s` lên `0.409 s`, và throughput infer tụt từ `18675.89` xuống còn `5152.87 img/s`. Vì vậy cấu hình cuối giữ `NUM_WORKERS = 0`.

## Tổng kết & Tag export

| Tag | Thay đổi | Train (img/s) | Infer (img/s) | p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | Pipeline gốc (`BATCH=16`, fp32, `NUM_WORKERS=0`) | 745.45 | 1766.31 | 3.92 | 0.303 | 1.0000 |
| `batch` | Tăng `BATCH_SIZE` & `INFER_BATCH` `16 → 128` | 1429.42 | 2727.25 | 8.69 | 0.218 | 1.0000 |
| `gpu_prepoc` | Chuyển resize/normalize sang GPU (`uint8` CHW) | 1463.57 | 10517.10 | 9.66 | 0.218 | 0.9975 |
| `amp` | FP16 autocast/half + `non_blocking` + bỏ sync mỗi step | 3495.97 | 18675.89 | 5.59 | 0.245 | 0.9960 |
| `workers8` | `NUM_WORKERS = 8` trên 2 vCPU *(không giúp ích cho infer)* | 4050.22 | 5152.87 | 24.66 | 0.409 | 0.9960 |

- **Tag được export ([results/s1.json](../../results/s1.json)):** `amp` (nguồn [bench_amp.json](../../results/s1/bench_amp.json), `X_gpu_img_s = 18675.89 img/s`, `batch = 128`, `p50_ms = 5.16 ms`, `p95_ms = 5.59 ms`, `T_cold_s = 0.245 s`).
- **Lý do chọn:** `amp` đạt throughput inference cao nhất (`18675.89 img/s`, gấp `10.57×` baseline), `p95` thấp ổn định (`5.59 ms` với batch 128), `cold_start` nhỏ (`0.245 s`), train đạt `3495.97 img/s` (`4.69×` baseline), giữ `agreement = 0.9960` (≥ 0.98) và `loss_tail_mean = 1.7606` (tốt hơn baseline `1.8993`).
