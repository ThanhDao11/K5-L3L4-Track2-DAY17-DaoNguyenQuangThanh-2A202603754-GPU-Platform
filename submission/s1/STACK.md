# S1 · GPU Stack

## 1. Chuỗi stack phần cứng → framework

```text
[Hardware: NVIDIA Tesla T4 (15360 MiB, sm_75 / Turing), 2 vCPU x86_64]
   ↓
[OS: Linux 6.6.159+ (Google Colab, node_hash: 9b8d1d1d4362)]
   ↓
[NVIDIA Driver: 580.82.07]
   ↓
[CUDA Runtime 13.0 · cuDNN 92800]
   ↓
[Framework & Python: PyTorch 2.14.1+cu130 · Python 3.13.16]
```

- **Phần cứng (Hardware):** NVIDIA Tesla T4 (15360 MiB VRAM, compute capability `[7, 5]` / `sm_75`, kiến trúc Turing), 2 vCPU `x86_64` (`uuid_hash: c16e2ad7c723`, theo [results/env.json](../../results/env.json)).
- **Hệ điều hành (OS):** Linux `6.6.159+` (`x86_64`) trên môi trường Google Colab (`node_hash: 9b8d1d1d4362`).
- **Driver:** NVIDIA Driver `580.82.07`.
- **CUDA / cuDNN:** CUDA Runtime `13.0` (`torch_cuda: "13.0"`), cuDNN `92800`.
- **Framework & Python:** PyTorch `2.14.1+cu130` (`cuda_available: true`), Python `3.13.16`.

## 2. Câu hỏi kiểm tra hiểu biết

1. Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
   - **Trả lời:** Khi gọi khởi tạo CUDA (như `torch.cuda.is_available()` hoặc `.to("cuda")`), hệ thống sẽ báo lỗi `cudaErrorInsufficientDriver` — trong PyTorch thường hiện `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` (hoặc `torch.cuda.is_available()` trả về `False` kèm cảnh báo driver quá cũ). Lỗi này xảy ra ở **giao diện giữa tầng CUDA Runtime** (thư viện user-space đóng gói trong wheel PyTorch) và **tầng NVIDIA GPU Driver** (CUDA Driver API / kernel module của hệ điều hành), vì driver cài sẵn không hỗ trợ phiên bản CUDA Runtime mới hơn mà wheel yêu cầu.

2. Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?
   - **Trả lời:** GPU đo S1 là NVIDIA Tesla T4 có compute capability `7.5` (`sm_75`), cũ hơn kiến trúc Hopper (`sm_90`). Nếu một wheel/image chỉ biên dịch mã máy SASS cho `sm_90` mà không kèm SASS cho `sm_75` hoặc mã trung gian PTX tương thích ngược để JIT, PyTorch sẽ phát cảnh báo không tương thích compute capability khi khởi tạo và **lỗi ngay tại thời điểm dispatch kernel CUDA lên GPU** với `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
