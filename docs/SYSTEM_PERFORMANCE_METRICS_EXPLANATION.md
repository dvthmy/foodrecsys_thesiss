# Giải Thích Cách Đo System Performance và Peak RAM

## Tổng Quan

File `system_performance_results.json` chứa kết quả đánh giá hiệu năng của các components trong hệ thống:
- **CLIP Image Encoding**: Mã hóa ảnh thành embedding vectors
- **Gemma 3 1B Ingredient Extraction**: Trích xuất nguyên liệu từ mô tả món ăn
- **Neo4j Safety Gate Query**: Truy vấn cơ sở dữ liệu với dietary restrictions

## Cách Đo Performance

### 1. Single-Sample Mode

Hệ thống sử dụng **Single-Sample Mode**:
- Test **1 sample đại diện** cho mỗi component
- Chạy **nhiều lần (10 runs)** để có statistics đáng tin cậy
- Tính toán các metrics: mean, median, min, max, std dev, P95, P99

**Ví dụ**:
- CLIP: Test 1 ảnh với 10 runs
- Gemma: Test 1 description với 10 runs
- Neo4j: Test 1 restriction combination với 10 runs

### 2. Latency Measurement (Thời gian xử lý)

Mỗi component được đo latency như sau:

```python
# Đo thời gian cho mỗi run
start_time = time.perf_counter()
result = component.process(input)
end_time = time.perf_counter()

latency_ms = (end_time - start_time) * 1000
```

**Các metrics được tính**:
- `mean_ms`: Trung bình thời gian xử lý (avg processing time)
- `median_ms`: Thời gian trung vị
- `min_ms`: Thời gian nhanh nhất
- `max_ms`: Thời gian chậm nhất
- `std_ms`: Độ lệch chuẩn
- `p95_ms`: Percentile 95 (95% requests nhanh hơn giá trị này)
- `p99_ms`: Percentile 99 (99% requests nhanh hơn giá trị này)

### 3. Warmup Runs

Trước khi đo chính thức, hệ thống chạy **warmup runs** để:
- Load model vào memory (nếu chưa load)
- Warm up GPU/CPU cache
- Loại bỏ overhead của lần chạy đầu tiên

**Số lượng warmup runs**:
- CLIP: 3 warmup runs
- Gemma: 2 warmup runs
- Neo4j: Không có warmup (query nhanh)

## Peak RAM là gì?

### Định Nghĩa

**Peak RAM** (Peak Memory) là **lượng RAM cao nhất** mà process sử dụng trong quá trình benchmark một component.

### Cách Đo Peak RAM

Trong code hiện tại, Peak RAM được đo như sau:

```python
class ResourceMonitor:
    def get_memory_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / (1024 * 1024)
```

**RSS (Resident Set Size)**: Lượng RAM vật lý mà process đang sử dụng.

### Quy Trình Đo Memory

1. **Baseline Memory** (dòng 113, 233, 350):
   - Đo memory **sau khi model đã được load**
   - Đây là memory cơ bản trước khi chạy benchmark

2. **Peak Memory** (dòng 184, 303, 404):
   - Đo memory **sau khi chạy xong tất cả runs**
   - Đây là memory tại thời điểm đo cuối cùng

**Ví dụ từ kết quả**:

```json
"clip_encoding": {
  "memory_usage": {
    "baseline_mb": 431.14,    // Memory sau khi load CLIP model
    "peak_mb": 819.80         // Memory sau khi encode ảnh 10 lần
  }
}
```

### Lưu Ý Quan Trọng

⚠️ **Hạn chế của cách đo hiện tại**:

Code hiện tại **KHÔNG đo memory liên tục** trong quá trình chạy. Nó chỉ đo:
- Baseline: Trước khi chạy
- Peak: Sau khi chạy xong

**Peak RAM thực tế có thể cao hơn** nếu:
- Memory tăng trong quá trình xử lý nhưng giảm xuống trước khi đo
- Có memory spikes ngắn hạn không được capture

### Cách Đo Peak RAM Chính Xác Hơn

Để đo peak RAM chính xác, nên:

```python
# Đo memory liên tục trong quá trình chạy
peak_memory = baseline_memory
for run in range(num_runs):
    start_time = time.perf_counter()
    result = component.process(input)
    end_time = time.perf_counter()
    
    # Đo memory sau mỗi run
    current_memory = monitor.get_memory_usage_mb()
    peak_memory = max(peak_memory, current_memory)
```

## Ví Dụ Cụ Thể

### CLIP Image Encoding

**Kết quả**:
```json
"clip_encoding": {
  "memory_usage": {
    "baseline_mb": 431.14,   // Sau khi load CLIP model
    "peak_mb": 819.80         // Sau khi encode ảnh 10 lần
  }
}
```

**Giải thích**:
- Baseline: CLIP model đã được load vào memory (431 MB)
- Peak: Sau khi encode ảnh, memory tăng lên ~820 MB
- **Memory tăng thêm**: 819.80 - 431.14 = **388.66 MB** cho quá trình encoding

### Gemma Extraction

**Kết quả**:
```json
"gemma_extraction": {
  "memory_usage": {
    "baseline_mb": 820.02,    // Sau khi load Gemma model
    "peak_mb": 820.14         // Sau khi extract 10 lần
  }
}
```

**Giải thích**:
- Baseline: Gemma model đã được load (820 MB)
- Peak: Gần như không đổi (820.14 MB)
- **Memory tăng thêm**: Rất nhỏ (~0.12 MB) vì model đã load sẵn, chỉ xử lý text

### Neo4j Safety Gate

**Kết quả**:
```json
"neo4j_safety_gate": {
  "memory_usage": {
    "baseline_mb": 820.14,   // Memory hiện tại (sau Gemma)
    "peak_mb": 820.85         // Sau khi query 10 lần
  }
}
```

**Giải thích**:
- Baseline: Memory từ component trước (820 MB)
- Peak: Tăng nhẹ (~0.71 MB) do query Neo4j
- **Memory tăng thêm**: Rất nhỏ vì chỉ là database query

## System-Wide Memory Info

Ngoài process memory, hệ thống cũng đo **system-wide memory**:

```json
"system_info": {
  "total_gb": 31.29,        // Tổng RAM của hệ thống
  "available_gb": 8.63,     // RAM còn trống
  "used_gb": 22.66,         // RAM đang dùng
  "percent": 72.4           // % RAM đã dùng
}
```

**Công thức**:
- `used_gb = total_gb - available_gb`
- `percent = (used_gb / total_gb) * 100`

## Kết Luận

1. **Peak RAM** là lượng RAM cao nhất mà process sử dụng trong quá trình benchmark
2. Code hiện tại đo peak RAM **sau khi chạy xong**, không phải peak thực sự trong quá trình
3. **Baseline RAM** là memory sau khi load model, trước khi chạy benchmark
4. **Memory increase** = Peak - Baseline cho biết component tiêu tốn bao nhiêu RAM
5. Để đo chính xác hơn, nên đo memory **liên tục** trong quá trình chạy và lấy max

## Cải Thiện Đề Xuất

Để đo peak RAM chính xác hơn, có thể:

1. **Đo memory liên tục**: Đo sau mỗi run và lấy max
2. **Sử dụng memory profiler**: Dùng tools như `memory_profiler` để track memory usage
3. **Đo memory tại nhiều điểm**: Trước/during/sau mỗi operation
4. **Track memory allocation**: Sử dụng `tracemalloc` để track memory allocations
