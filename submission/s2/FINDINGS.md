# S2 · Phân tích cụm worker & autoscaler

## 1. Dự đoán vs Số đo thực tế (Matrix)

- **Số worker (`n_workers`):** `8` (theo gợi ý trong [local.json](../../results/local.json), Windows 10, 8 CPU cores)
- **Commit lưu `predictions.yaml` trước khi đo:** `4fd0928` (`predictions_sha: 76c6d5f0e5ba10b5`, [predictions.yaml](predictions.yaml))
- **Thời gian tuần tự (`sequential`, mốc `1.00×` trong [matrix.json](../../results/s2/matrix.json)):** `w1 = 1.875 s`, `w2 = 1.732 s`, `w3 = 6.899 s`.

| Workload | Chế độ | Dự đoán (×) | Thực tế (×) | Thời gian (s) | Ghi chú |
|---|---|---:|---:|---:|---|
| `w1_route_cost` | `threads` | 1.0 | 0.97 | 1.936 | Khớp gần đúng: bị khóa bởi GIL |
| `w1_route_cost` | `processes` | 4.0 | 1.44 | 1.305 | Đánh giá thấp chi phí `spawn`/IPC trên Windows |
| `w1_route_cost` | `async` | 1.0 | 0.95 | 1.981 | Khớp gần đúng: CPU-bound không có `await` nhường CPU |
| `w2_checksum` | `threads` | 4.0 | 4.66 | 0.372 | `hashlib.sha256` (thư viện C) nhả GIL tốt hơn dự đoán |
| `w2_checksum` | `processes` | 3.0 | 1.88 | 0.922 | Thấp hơn dự đoán do overhead `spawn` + pickle dữ liệu |
| `w2_checksum` | `async` | 1.0 | 1.01 | 1.714 | Khớp: thực thi tuần tự trong event loop |
| `w3_remote_call` | `threads` | 7.0 | 7.93 | 0.870 | Khớp hướng, nhanh hơn nhẹ gần sát lý thuyết `8×` |
| `w3_remote_call` | `processes` | 6.0 | 4.55 | 1.516 | Chậm hơn dự đoán vì chi phí tạo 8 process `spawn` (~0.6–0.7 s) |
| `w3_remote_call` | `async` | 7.0 | 7.37 | 0.936 | Khớp tốt: `asyncio.Semaphore(8)` giữ 8 request song song |

### Giải thích các ô đoán sai:

- **`w1_route_cost / processes` (dự đoán `4.0×` vs thực tế `1.44×`):** `w1` có thời gian chạy tuần tự chỉ `1.875 s`. Trên Windows bắt buộc dùng `spawn`, việc khởi tạo 8 process Python mới, import lại module và pickle/truyền task qua pipe mất khoảng ~0.8–1.0 s overhead cố định, nên thời gian tổng chỉ giảm xuống `1.305 s` thay vì `~0.47 s`.
- **`w2_checksum / threads` (dự đoán `4.0×` vs thực tế `4.66×`) và `processes` (`3.0×` vs `1.88×`):** `hashlib.sha256` viết bằng C và **nhả GIL** khi băm buffer lớn (`160 MB`), nên `threads` dùng chung bộ nhớ, gần như không có chi phí `spawn`/IPC và đạt `4.66×` (`0.372 s`) — nhanh nhất trong cả 3 chế độ. Ngược lại, `processes` tốn thêm chi phí khởi tạo process và truyền dữ liệu nên chỉ đạt `1.88×` (`0.922 s`).
- **`w3_remote_call / processes` (dự đoán `6.0×` vs thực tế `4.55×`):** Mặc dù IO-bound song song hóa hoàn toàn, việc spawn 8 process mới mất thêm ~0.65 s so với `threads` (`0.870 s`) và `async` (`0.936 s`), kéo speed-up xuống `4.55×`. Với IO-bound, `threads` và `async` (dùng `asyncio.Semaphore(8)`) đều nhẹ hơn `processes` rất nhiều.

## 2. Đường cong Scaling & Định luật Amdahl (W1 · processes)

Số đo từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`T(1) = 2.1086 s`):

| Số process (`n`) | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| `1` | 2.109 | 1.00× | 100.0% |
| `2` | 1.391 | 1.52× | 75.8% |
| `4` | 1.170 | 1.80× | 45.1% |
| `8` | 1.114 | 1.89× | 23.7% |

- **Hệ số tuần tự `s` (theo `S(n) = 1 / (s + (1 - s) / n)`):**
  - Fit bình phương tối thiểu qua các điểm `n = 2, 4, 8`: **`s ≈ 0.419`** (~`41.9%`, dao động theo từng điểm từ `0.32` tại `n=2` đến `0.46` tại `n=8`).
  - Giới hạn speed-up lý thuyết khi `n → ∞`: `1 / s ≈ 2.39×`.
- **Nhận xét về phần không song song được:** Với `s ≈ 0.419`, hơn 40% thời gian thực thi của bài toán `w1` ngắn (~2.1 s) rơi vào phần không song song được: khởi tạo `ProcessPoolExecutor` theo chế độ `spawn` trên Windows, import lại module ở mỗi process con, pickle/unpickle task và thu gom kết quả ở process chính. Vì vậy từ `n = 4` lên `n = 8`, hiệu suất giảm từ `45.1%` xuống `23.7%` và thời gian chỉ rút thêm `0.056 s` (`1.170 → 1.114 s`).

## 3. Chia dữ liệu (Sharding)

Số đo từ [shard.json](../../results/s2/shard.json) (`n = 4` worker, `total = 6000` kiện hàng):

- **Trước khi sửa (`missing`, `duplicates`, `imbalance`):** Có mất và trùng kiện khi chạy đa process, và độ lệch tải `imbalance` lên tới `2.03×–3.02×` (ghi nhận qua các lần `python run.py grade` trước khi sửa `lab/s2/shard.py`).
- **Sau khi sửa (`missing`, `duplicates`, `imbalance`):** `processed_once = 6000`, **`missing = 0`**, **`duplicates = 0`**, phân bố `per_worker = {0: 1525, 1: 1447, 2: 1481, 3: 1547}`, **`imbalance = 1.03×`** (`1.0313 ≤ 1.25`), `wall_s = 1.83 s`.
- **Giải thích 2 lỗi đã gặp và cách khắc phục trong [shard.py](../../lab/s2/shard.py):**
  1. **Hash không ổn định giữa các process (`hash(key) % n`):** Python bật `PYTHONHASHSEED` ngẫu nhiên cho mỗi process mới khi `spawn`. Kết quả là cùng một `key` nhưng worker 0 và worker 1 tính ra số dư khác nhau, dẫn tới kiện bị xử lý trùng hoặc bị bỏ sót (`missing > 0`, `duplicates > 0`). **Khắc phục:** thay bằng hàm băm xác định `hashlib.blake2b(key.encode("utf-8"), digest_size=8)` để mọi process luôn ánh xạ giống hệt nhau.
  2. **Khóa chia bị lệch tải (`parcel_id.split("-")[0]`):** Chỉ lấy mã kho đầu (như `HCM`) khiến tất cả kiện hàng của kho lớn nhất dồn vào cùng một worker (`imbalance` ~`2.03×–3.02×`). **Khắc phục:** dùng toàn bộ `parcel_id` (ví dụ `HCM-0042-0000137`) làm `shard_key` để phân tán đều về `1.03×`.

## 4. So sánh Autoscaler: Policy CPU (A) vs Policy Queue (B)

Số đo trên cùng điều kiện tải (`seed = 1940`, `cold_s = 0.245 s`, `served = 2153` request, từ [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) và [s2.json](../../results/s2.json)):

| Chỉ số | Policy CPU (A) | Policy Queue (B) |
|---|---:|---:|
| `worker-seconds` | 271.0 | 455.0 |
| `p95 wait (s)` | 187 | 1 |
| `SLO violations` | 95.77% (`late = 198761.0 s`) | 0.00% (`late = 0.0 s`) |
| `cost` | 40023.2 | 455.0 |

*(Ngoài ra, trên 6 seed công khai khi chạy `python run.py grade`, `policy_queue` đạt chi phí bằng `0.56×–0.76×` so với policy tham chiếu, đạt trọn `8/8` điểm).*

- **Giải thích sự khác biệt (tác động của `T_cold`, hàng đợi IO và đánh đổi chi phí):**
  - **Vì sao Policy CPU (A) thất bại (`scale_changes = 0`):** Công việc của worker là **IO-bound**, nên dù hàng đợi ùn tắc rất dài, mức sử dụng CPU của worker vẫn thấp và không vượt ngưỡng scale-up. Policy A giữ nguyên số worker tối thiểu suốt phiên (`271.0 worker-seconds`), khiến `95.77%` request vi phạm SLO (`p95 wait = 187 s`) và tổng chi phí phạt vọt lên `40023.2`.
  - **Cơ chế của Policy Queue (B) trong [policy.py](../../lab/s2/policy.py):** Policy B ước lượng tốc độ đến `est_arrival` từ độ biến thiên `obs.waiting` cộng với tồn đọng hiện tại (`obs.waiting / 2.5`) chia cho `obs.capacity` (kèm biên an toàn `1.10×`), nên phản ứng ngay khi hàng đợi tăng (`scale_changes = 8`). Đồng thời, khi scale-down, policy giữ cửa sổ trễ `window = max(15.0, min(30.0, obs.cold_s))` (lấy `max` nhu cầu gần nhất) để tránh hạ worker quá sớm rồi phải trả lại `T_cold` khi burst kế tiếp tới.
  - **Đánh đổi:** Policy B tăng tài nguyên từ `271.0` lên `455.0 worker-seconds` (tăng `1.68×` chi phí compute thuần), nhưng xóa sạch vi phạm SLO (`95.77% → 0.00%`), kéo `p95 wait` từ `187 s` xuống `1 s` và giảm tổng chi phí (`worker_seconds + 0.2 * late_task_seconds`) tới **88×** (`40023.2 → 455.0`).
