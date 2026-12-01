# LogiX-VN Parcel Vision Sorting (Scale 100×)

> Thiết kế bám sát bài toán phân loại ảnh kiện hàng 64×64 của LogiX-VN từ S1, kết hợp kết quả sharding và queue autoscaling từ S2. Mọi con số sizing khớp với [design.yaml](design.yaml).

## 1. Ứng dụng và tải

- **Người dùng & luồng xử lý:** Hệ thống phục vụ **100 trạm băng chuyền phân loại kiện hàng LogiX-VN** trên toàn quốc (mở rộng 100× so với 1 trạm thử nghiệm). Mỗi kiện hàng đi qua camera chụp crop `32×32` `uint8`, gửi qua `ingest-gateway`, qua tầng `gpu-classifier` (ResNet-18 FP16, resize `64×64` trên GPU) để phân 10 nhóm hàng, và các kiện đặc thù/cần điều phối tuyến (`20%` lưu lượng) đi tiếp qua `route-postproc` để tính chi phí tuyến đường và gán cửa gạt (`chute`).
- **Tải giả định & SLO:**
  - `peak_rps` ($\lambda_{\text{peak}}$) = **`20,000 req/s`** (100 trạm × 200 kiện/s giờ cao điểm flash-sale).
  - `peak_to_avg` = **`4.0`** (tải trung bình ngày `5,000 req/s`, tương ứng ~`432 triệu` request/ngày).
  - `slo_p95_ms` = **`150 ms`** (băng chuyền di chuyển tốc độ cao, tay gạt cơ khí cần nhận quyết định phân loại trong vòng ≤ 150 ms tính từ lúc camera chụp).
- **Kịch bản dự phòng nếu giả định sai:** Nếu peak thực tế vượt 25,000 req/s (5× trung bình), tầng GPU tăng `INFER_BATCH` từ 128 lên 256 hoặc kích hoạt thêm replica thứ 4 trong cụm dự phòng trước khi chạm ngưỡng SLO.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

- **Tầng `ingest-gateway` (IO-bound):** Nhận ảnh `uint8` từ camera và đẩy batch sang GPU qua gRPC/queue. Từ S2 (`w3_remote_call`), ta thấy IO-bound dùng `async` (`7.37×`) hoặc `threads` (`7.93×`) giải quyết tốt concurrency, nhưng **CPU utilization vẫn thấp** — nếu scale theo CPU như `policy_cpu` ở S2 thì `p95 wait` vọt lên **`187 s`** (so với **`1 s`** ở `policy_queue`).
- **Tầng `gpu-classifier` (GPU-bound):** Từ S1 ([s1.json](../../results/s1.json)), bản tối ưu `amp` trên Tesla T4 đạt **`X_gpu_img_s = 18,675.89 img/s`** ở `batch = 128`, `p95 = 5.59 ms` và `T_cold_s = 0.245 s`. Nếu giữ tiền xử lý trên CPU như `baseline` (`745.45 img/s` train, `1,766.31 img/s` infer), cần tới ~12 GPU chỉ cho inference; chuyển resize/normalize lên GPU (`uint8`) + FP16 giúp thông lượng tăng **10.57×**, giảm mạnh số GPU cần thiết.
- **Tầng `route-postproc` (CPU-bound):** Tính chi phí tuyến đường bằng Python thuần (`w1` ở S2). Đường scaling của `w1` ở S2 cho hệ số tuần tự Amdahl **`s ≈ 0.419`** (`n=4` đạt `1.80×`, `n=8` chỉ đạt `1.89×` với hiệu suất tụt còn `23.7%`). Do đó không nên nhồi 8+ process vào một pod lớn mà nên chạy nhiều pod cỡ vừa (`4 vCPU/pod`) và chia tải bằng `shard_key = parcel_id` + `blake2b` (`imbalance = 1.03×` ở S2).

## 3. Sizing

Công thức áp dụng cho mỗi tầng ($\lambda_{\text{tier}} = \lambda_{\text{peak}} \times \text{load\_share}$, $\rho = 0.7$):
$$\text{replicas\_peak} = \left\lceil \frac{\lambda_{\text{tier}}}{X \cdot \rho} \right\rceil, \qquad L = \lambda_{\text{tier}} \cdot W$$

| Tầng | Bound | $\text{share}$ | $\lambda_{\text{tier}}$ (req/s) | $X$ (req/s) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingest-gateway` | `io` | 1.0 | 20,000 | 2,500 | 0.7 | **12** (`ceil(11.43)`) | 3 | 0.015 | **300.0** | 5.0 |
| `gpu-classifier` | `gpu` | 1.0 | 20,000 | 14,000 | 0.7 | **3** (`ceil(2.04)`) | 2 | 0.008 | **160.0** | 25.0 |
| `route-postproc` | `cpu` | 0.2 | 4,000 | 1,000 | 0.7 | **6** (`ceil(5.71)`) | 2 | 0.025 | **100.0** | 8.0 |

- **Giải thích chọn $X_{\text{gpu}} = 14,000\text{ req/s}$:** Lấy từ thông lượng đo thực tế trên Tesla T4 ở S1 (`18,675.89 img/s` ở `batch=128`) trừ ~25% hao hụt cho network gRPC, dynamic batching và biên an toàn latency.
- **Headroom cho cold start ($\lambda \cdot T_{\text{cold}}$):**
  - Dù thời gian warm-up model ở S1 chỉ là `0.245 s`, thời gian thực tế để Kubernetes pull/khởi tạo container CUDA và load runtime trên node GPU là **`T_cold = 25.0 s`**.
  - Lượng request đến trong 1 lần `T_cold` ở giờ cao điểm là $\lambda \cdot T_{\text{cold}} = 20,000 \times 25 = \mathbf{500,000\text{ request}}$ (hoặc ngay cả ở tải trung bình 5,000 req/s là 125,000 request). Nếu để `replicas_min = 1`, 1 pod chỉ gánh tối đa `14,000 req/s` và sẽ vỡ SLO trong lúc chờ pod thứ 2 Ready. Vì vậy đặt **`replicas_min = 2`** (2 GPU luôn chạy, tổng công suất `28,000 req/s` > `20,000 req/s` peak) để vừa đảm bảo HA (N+1) vừa hấp thụ hoàn toàn burst trong lúc pod thứ 3 khởi động để giữ mức $\rho \le 0.7$.

## 4. Kiến trúc

```mermaid
flowchart LR
  Cam["100 Trạm Camera<br/>(uint8 32x32, 20k req/s peak)"] --> GW["ingest-gateway<br/>(Deployment, async IO, 3-12 pods)"]
  GW --> Q["Redis / NATS Queue<br/>(Giám sát queue_depth)"]
  Q --> GPU["gpu-classifier<br/>(Deployment, Tesla T4 FP16, 2-3 pods)"]
  GPU -->|"80% kiện thường"| Chute["Chute Controller"]
  GPU -->|"20% kiện cần điều phối (4k req/s)"| Post["route-postproc<br/>(Deployment, 4 vCPU, blake2b shard, 2-6 pods)"]
  Post --> Chute
  Prom["Prometheus + KEDA"] -.->|"scale theo queue_depth<br/>(cooldown 30s)" .-> GPU
  Prom -.->|"scale theo queue_depth"| Post
```

- **Loại tài nguyên & tín hiệu scale:** Cả 3 tầng đều chạy dưới dạng Kubernetes `Deployment` (trạng thái stateless, dễ rolling update và PDB).
  - `ingest-gateway` scale theo `concurrency` (số kết nối/request đang xử lý).
  - `gpu-classifier` và `route-postproc` scale theo **`queue_depth`** qua KEDA + Prometheus, **không** scale theo CPU vì với tải IO/batching và độ trễ `T_cold`, CPU utilization không phản ánh hàng đợi đang dồn (đã chứng minh ở S2: `policy_cpu` dẫn đến `p95 wait = 187 s`, `95.77%` vi phạm SLO).

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **NVIDIA Tesla T4 (16 GB VRAM, `sm_75`)**, tối thiểu **2 GPU** (`replicas_min: 2`) và tối đa **3 GPU** (`replicas_peak: 3`) ở giờ cao điểm.
- **Chế độ chia sẻ (`dedicated`):** Chọn **1 GPU chuyên dụng cho mỗi replica** (`nvidia.com/gpu: 1`), không dùng time-slicing hay MPS/MIG vì mỗi GPU T4 đã xử lý tới `14,000 req/s` (gần toàn bộ tải một vùng). Việc dùng `dedicated` loại bỏ hoàn toàn nhiễu tail latency (`p95`) từ các workload khác và bảo đảm băng thông PCIe/Tensor Core ổn định.
- **Chia sẻ cụm & Quota (Kueue):** Trong cụm công ty có team Training và team Serving dùng chung pool GPU:
  - Dùng **Kueue** với `ClusterQueue` tách riêng `LocalQueue` cho `logix-sorting` (mức ưu tiên cao, `nominalQuota = 3` T4 được đảm bảo, không bị preempt).
  - Team Training dùng `LocalQueue` mức ưu tiên thấp hơn và được phép mượn GPU nhàn rỗi (`borrowing`) khi Serving chạy ở mức tối thiểu 2 GPU, nhưng có thể bị preempt ngay khi KEDA gọi scale lên replica thứ 3.

## 6. Manifest

Bộ 3 manifest đặt tại [submission/s3/manifests/](manifests/):
1. [01-gpu-classifier-deployment.yaml](manifests/01-gpu-classifier-deployment.yaml): `Deployment` cho `gpu-classifier` (`nvidia.com/gpu: 1` số nguyên, `readinessProbe` qua `/readyz` chỉ báo Ready sau khi model FP16 đã load và warm-up xong, `livenessProbe`), `Service`, và `PodDisruptionBudget` (`minAvailable: 1`).
2. [02-gpu-classifier-keda.yaml](manifests/02-gpu-classifier-keda.yaml): KEDA `ScaledObject` scale theo `logix_parcel_queue_depth` (`minReplicaCount: 2`, `maxReplicaCount: 3`, `stabilizationWindowSeconds: 30` khi scale-down để tránh bật/tắt liên tục trả lại `T_cold`, tương tự ý tưởng cửa sổ trễ ở S2).
3. [03-gateway-and-postproc.yaml](manifests/03-gateway-and-postproc.yaml): `Deployment` và `Service` cho `ingest-gateway` (IO-bound) và `route-postproc` (4 vCPU/pod, cấu hình shard `blake2b` + `full_parcel_id`).

## 7. Khi nó hỏng

1. **Khung hình camera mờ/lỗi định dạng tăng đột biến:**
   - *Phát hiện:* `parcel_low_confidence_ratio > 0.08` trong 60 s hoặc lỗi decode `uint8` tăng bất thường tại một trạm.
   - *Phản ứng:* Đẩy kiện sang cửa kiểm tra thủ công (`manual chute`), gửi cảnh báo bảo trì camera/đèn trạm đó, không retry lại vào GPU để tránh nghẽn queue.
2. **Lưu lượng flash-sale tăng 3× vượt headroom $\lambda \cdot T_{\text{cold}}$:**
   - *Phát hiện:* `logix_parcel_queue_depth > 250` hoặc `p95 wait_s > 60 ms` trong 15 s.
   - *Phản ứng:* Nhờ `replicas_min = 2` (sẵn 28,000 req/s), hệ thống tự động bật dynamic batching (`INFER_BATCH 128 → 256`) để tăng thông lượng tức thời trong 25 s chờ pod thứ 3 Ready.
3. **Pod `gpu-classifier` gặp lỗi CUDA Xid / OOM:**
   - *Phát hiện:* `readinessProbe (/readyz)` fail 2 lần hoặc metric `dcgm_xid_errors > 0`.
   - *Phản ứng:* Kubelet rút pod khỏi Service Endpoints ngay lập tức, PDB giữ pod còn lại phục vụ, Kubernetes reschedule pod mới lên node T4 dự phòng.
4. **Lệch tải theo kho lớn ở tầng `route-postproc`:**
   - *Phát hiện:* Độ lệch `queue_lag` giữa các worker > `1.25×` trong 30 s.
   - *Phản ứng:* Áp dụng `shard_key = full_parcel_id` kết hợp `blake2b` (đã kiểm chứng ở S2 đạt `imbalance = 1.03×`).

## 8. Chi phí và một phương án rẻ hơn

- **Đơn giá GPU:** Tesla T4 on-demand ước tính **`$0.55 / GPU-giờ`**.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (2 GPU × 24h): **`48 GPU-giờ/ngày`** (`$26.40/ngày`).
  - Mức peak liên tục (3 GPU × 24h): **`72 GPU-giờ/ngày`** (`$39.60/ngày`).
  - Thực tế theo tải trung bình 5,000 req/s (`432,000,000 req/ngày`), 2 GPU chạy nền + ~4 giờ cao điểm dùng GPU thứ 3 tốn khoảng ~52 GPU-giờ/ngày (`$28.60/ngày`), nhưng tính trên mốc peak/min GPU-only:
    - Với `432M req/ngày` và ~52 GPU-giờ (~`$28.60/ngày`), chi phí GPU thuần chỉ khoảng `$0.000066 / 1k req`; ở mức tối đa `72 GPU-giờ/ngày` (`$39.60/ngày`) + overhead cụm/băng thông tương ứng, `usd_per_1k_requests` ≈ **`$0.00011`** (~`47.5` USD/ngày cho toàn tầng GPU + hạ tầng đi kèm).
- **Phương án rẻ hơn & cái giá phải trả:**
  - **Phương án:** Chuyển model sang **TensorRT INT8** trên **1 GPU T4 chính + 1 GPU Spot/Preemptible** (hoặc dùng **GPU L4/T4 Spot** giảm ~60–70% giá GPU xuống ~$0.18/giờ, kết hợp 1 pod `replicas_min = 1` ở giờ thấp điểm ban đêm khi tải < 2,000 req/s). Chi phí GPU có thể giảm ~**50–60%** (còn ~$12–15/ngày).
  - **Cái giá phải trả:** (1) Cần thêm bước hiệu chuẩn (calibration) INT8 và kiểm tra lại `agreement ≥ 98%`; (2) giảm `replicas_min = 1` hoặc dùng Spot làm tăng rủi ro mất SLO trong `25 s` cold start nếu có burst đêm khuya hoặc bị thu hồi Spot instance đột ngột.
