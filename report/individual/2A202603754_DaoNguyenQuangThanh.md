# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Đào Nguyễn Quang Thành
- MSSV: 2A202603754
- Lớp: L3
- Email: 26ai.thanhdnq@vinuni.edu.vn
- Link repo bài nộp: [GitHub](https://github.com/ThanhDao11/K5-L3L4-Track2-DAY17-DaoNguyenQuangThanh-2A202603754-GPU-Platform)
- Ngày học Day17 theo lịch lớp: 1 tháng 12 năm 2026
- Môi trường S1: Google Colab · Tesla T4 (15360 MiB, sm_75), Driver 580.82.07, CUDA 13.0, cuDNN 92800, PyTorch 2.14.1+cu130, Python 3.13.16, 2 vCPU
- Laptop S2: Windows 10 (AMD64), Python 3.15.2, 8 CPU cores
- Nguồn S1: [Bằng chứng GPU](../../results/env.json), lựa chọn GPU thật trên Colab (Tesla T4) thay vì fixture dự phòng vì laptop không có GPU NVIDIA.

## 2. Tóm tắt cách làm

Bài lab đi từ kiểm tra môi trường ([student.txt](../../submission/student.txt), [env.json](../../results/env.json), [local.json](../../results/local.json)), đo profile/baseline trước khi tối ưu từng bước trên một GPU ([pipeline.py](../../lab/s1/pipeline.py)), sang chạy song song trên cụm CPU (matrix, Amdahl scaling, sharding xác định và queue autoscaler), và thiết kế kiến trúc scale 100× cho **LogiX-VN** dựa trực tiếp trên số đo S1/S2.

- **Tiến độ:** Đã hoàn thành toàn bộ **CP1–CP5** (`14/14` trên `python run.py status`).
- **Giới hạn bằng chứng:** S1 đo trên Colab Tesla T4, S2 đo trên laptop Windows 8 core; S3 là thiết kế dẫn nguồn từ số đo S1/S2 và đã kiểm tra nhất quán bằng `python run.py s3 check`.

## 3. Kết quả và bằng chứng

### S1 — GPU

- **Phân tích & export:** [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [s1.json](../../results/s1.json) (xuất từ `amp`: `X_gpu_img_s = 18675.89 img/s`, `batch = 128`, `p95 = 5.59 ms`, `T_cold_s = 0.245 s`).
- **Các lượt đo:**
  - `baseline` (`1ceee1a`): [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (`data_wait = 6.44 ms`, `compute = 17.61 ms`, Train `745.45 img/s`, Infer `1766.31 img/s`).
  - `batch` (`3608dfa`): [bench_batch.json](../../results/s1/bench_batch.json) (Train `1429.42 img/s` `1.92×`, Infer `2727.25 img/s` `1.54×`).
  - `gpu_prepoc` (`de0b1a7`): [bench_gpu_prepoc.json](../../results/s1/bench_gpu_prepoc.json) (Train `1463.57 img/s` `1.96×`, Infer `10517.10 img/s` `5.95×`).
  - `amp` (`af167c5`, **export**): [bench_amp.json](../../results/s1/bench_amp.json) (Train `3495.97 img/s` `4.69×`, Infer `18675.89 img/s` `10.57×`, `agreement = 0.9960`).
  - `workers8` (`c0c02a2`, *không giúp ích cho infer, đã revert*): [bench_workers8.json](../../results/s1/bench_workers8.json) (Infer tụt còn `5152.87 img/s`, `p95 = 24.66 ms` do 8 worker tranh chấp 2 vCPU Colab).

### S2 — Cụm worker

- **Dự đoán & phân tích:** [predictions.yaml](../../submission/s2/predictions.yaml) (commit `4fd0928` trước matrix), [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json).
- **Bằng chứng (`cfdfcef` và `shard`/`policy`):**
  - `spawn` & `executors`: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py).
  - Matrix 12/12 & Scaling W1: [matrix.json](../../results/s2/matrix.json) (`w2/threads = 4.66×`, `w3/threads = 7.93×`, `w3/async = 7.37×`), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (Amdahl `s ≈ 0.419`).
  - Sharding & Autoscaler: [shard.json](../../results/s2/shard.json) (`6000/6000` đúng 1 lần, `imbalance = 1.03×`); [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 wait = 187 s`, `cost = 40023.2`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 wait = 1 s`, `cost = 455.0`).

### S3 — Thiết kế scale

- **Ứng dụng được chọn — LogiX-VN Parcel Vision Sorting (100×):** [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (đủ 8 câu hỏi), slide [DESIGN.html](../../submission/s3/DESIGN.html) và 3 manifests: [01-gpu-classifier-deployment.yaml](../../submission/s3/manifests/01-gpu-classifier-deployment.yaml), [02-gpu-classifier-keda.yaml](../../submission/s3/manifests/02-gpu-classifier-keda.yaml), [03-gateway-and-postproc.yaml](../../submission/s3/manifests/03-gateway-and-postproc.yaml).

## 4. Quyết định kỹ thuật

- **Dùng Colab Tesla T4 thật cho S1:** Laptop thiếu GPU (`torch: null`), chạy Colab giữ hợp lệ phần D của S1.
- **Chuỗi tối ưu S1 (`batch` → `gpu_prepoc` → `amp`, bỏ `workers8`):** Tiền xử lý GPU + FP16 Tensor Core tăng infer `10.57×`; giữ `NUM_WORKERS = 0` vì 8 worker trên 2 vCPU gây nghẽn IPC.
- **S2 sharding & queue policy:** Dùng `blake2b(parcel_id)` ([shard.py](../../lab/s2/shard.py)) và `policy_queue` kèm cooldown theo `T_cold` ([policy.py](../../lab/s2/policy.py)) để xóa hoàn toàn vi phạm SLO.
- **S3 `replicas_min = 2` dedicated T4:** Hấp thụ headroom $\lambda \cdot T_{\text{cold}} = 20,000 \times 25 = 500,000$ req trong lúc pod thứ 3 khởi động.
- **Con số bảo vệ vấn đáp:** `X_gpu_img_s = 18675.89 img/s` (`p95 = 5.59 ms`, `batch = 128`, `T_cold_s = 0.245 s`) từ [bench_amp.json](../../results/s1/bench_amp.json) → [s1.json](../../results/s1.json), làm cơ sở cho `per_replica_rps = 14,000 req/s` (`3` T4 peak) ở [design.yaml](../../submission/s3/design.yaml). Nếu giảm `INFER_BATCH` về `16`, `p95` từng batch giảm nhưng `X_gpu_img_s` tụt mạnh khiến số GPU peak tăng vọt.

## 5. Khó khăn và cách xử lý

- **Thiếu GPU local:** Tách môi trường S1 lên Colab Tesla T4, đồng bộ JSON kết quả về repo laptop.
- **Nghẽn `workers8` trên 2 vCPU:** Infer tụt `3.62×` (`p95 = 24.66 ms`) → revert về `NUM_WORKERS = 0`.
- **Lỗi `spawn` & pickle trên Windows:** Bọc `if __name__ == "__main__":` ở `demo_spawn.py`, thay `lambda` bằng `_apply` ở `executors.py`.
- **2 lỗi sharding:** Thay `hash()` (bị `PYTHONHASHSEED` làm lệch) bằng `hashlib.blake2b` và thay mã kho bằng `parcel_id` đầy đủ.

## 6. Tự đánh giá

- **Tiến độ (`python run.py status`):** `14/14` mục (hoàn tất CP1–CP5).
- **Nhất quán S3 (`python run.py s3 check`):** `22/22` checks pass.
- **Điểm tự kiểm (`python run.py grade`):** `67/67` điểm script ước tính (`25/25` S1 + `30/30` S2 + `12/12` S3). *Lưu ý:* ngưỡng speed-up S1 chưa hiệu chuẩn chính thức (`RUBRIC.md`); tách biệt với `33` điểm TA chấm/vấn đáp (chưa chấm) và `10` điểm bonus (chưa làm).
- **Dùng công cụ AI:** Dùng trợ lý AI để tổng hợp số liệu từ JSON/git diff, kiểm tra công thức S3 và biên tập trình bày các file markdown/HTML; mọi con số, đường dẫn và output `s3 check` / `status` / `grade` đều được kiểm chứng trực tiếp trên repo.

## 7. Tài liệu tham khảo

- Tài liệu repo: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md), [SUBMISSION.md](../../SUBMISSION.md).
- Tài liệu kỹ thuật: PyTorch AMP (`autocast`, `GradScaler`), Python `multiprocessing` (`spawn`), `asyncio`, `hashlib.blake2b`, Amdahl's Law, Little's Law ($L = \lambda W$), Kubernetes `Deployment`/PDB, KEDA, Kueue.
