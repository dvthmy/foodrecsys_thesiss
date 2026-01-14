# Setup: Gemma 3 1B với Ollama

Hướng dẫn cài đặt và sử dụng Gemma 3 1B model với Ollama thay vì llama-cpp-python.

## Tổng quan

Ollama là một giải pháp đơn giản hơn để chạy LLM models locally:
- Không cần quản lý GGUF files trực tiếp
- Tự động quản lý GPU/CPU
- API đơn giản và dễ sử dụng
- Hỗ trợ nhiều models khác nhau

## Bước 1: Cài đặt Ollama Server

### Windows
1. Download từ: https://ollama.ai/download
2. Chạy installer và cài đặt
3. Ollama sẽ tự động chạy như một service

**Lưu ý**: Sau khi cài đặt, bạn có thể cần:
- **Restart PowerShell/CMD** để PATH được cập nhật
- Hoặc reload PATH trong PowerShell hiện tại:
  ```powershell
  $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
  ```

### Linux/Mac
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Kiểm tra Ollama đang chạy
```bash
ollama list
```

Nếu Ollama chưa chạy, start nó:
```bash
ollama serve
```

## Bước 2: Pull Gemma 3 1B Model

```bash
ollama pull gemma3:1b
```

Model sẽ được download và lưu tự động. Quá trình này có thể mất vài phút tùy vào tốc độ internet.

### Kiểm tra model đã được pull
```bash
ollama list
```

Bạn sẽ thấy `gemma3:1b` trong danh sách.

## Bước 3: Cài đặt Python Package

```bash
pip install ollama
```

Hoặc nếu dùng optional dependencies:
```bash
pip install -e ".[ollama]"
```

## Bước 4: Sử dụng trong Code

### Basic Usage

```python
from src.services.gemma_extractor_ollama import GemmaExtractorOllama, get_gemma_extractor_ollama

# Sử dụng singleton (recommended)
extractor = get_gemma_extractor_ollama(preload=True)

# Hoặc tạo instance mới
extractor = GemmaExtractorOllama(
    model="gemma3:1b",
    base_url="http://localhost:11434",  # Default
    preload=True  # Check model availability ngay
)

# Extract ingredients
result = extractor.extract_from_description(
    "Vietnamese phở bò with beef, rice noodles, star anise..."
)

print(result)
# {
#     "dish_name": "phở bò",
#     "ingredients": ["beef", "rice noodles", "star anise", ...],
#     "cuisine": "vietnamese",
#     "confidence": "high",
#     "source": "description",
#     "backend": "ollama"
# }
```

### Custom Ollama Server

Nếu Ollama chạy trên server khác:

```python
extractor = GemmaExtractorOllama(
    model="gemma3:1b",
    base_url="http://your-server:11434"
)
```

## Bước 5: Test Performance

Chạy test script để benchmark:

```bash
python test_gemma_ollama_performance.py
```

Với debug mode:
```bash
python test_gemma_ollama_performance.py --debug
```

## So sánh với llama-cpp-python

### Ưu điểm của Ollama:
- ✅ Setup đơn giản hơn (không cần build từ source)
- ✅ Tự động quản lý models (không cần download GGUF files thủ công)
- ✅ Tự động sử dụng GPU nếu có
- ✅ API đơn giản và dễ sử dụng
- ✅ Hỗ trợ nhiều models khác nhau dễ dàng

### Nhược điểm:
- ⚠️ Cần Ollama server chạy riêng (nhưng thường tự động)
- ⚠️ Model được quản lý bởi Ollama (không control trực tiếp file location)

## Troubleshooting

### Lỗi: "ollama is not recognized" trong PowerShell
**Triệu chứng**: `ollama` command không hoạt động trong PowerShell, nhưng hoạt động trong CMD hoặc terminal khác.

**Nguyên nhân**: PATH chưa được load trong PowerShell session hiện tại.

**Giải pháp**:
1. **Restart PowerShell** (đóng và mở lại terminal) - cách đơn giản nhất
2. **Reload PATH trong PowerShell hiện tại**:
   ```powershell
   $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
   ```
3. **Hoặc dùng full path** (tạm thời):
   ```powershell
   & "C:\Users\<YourUsername>\AppData\Local\Programs\Ollama\ollama.exe" pull gemma3:1b
   ```
   (Thay `<YourUsername>` bằng username của bạn)

**Kiểm tra Ollama đã cài đặt**:
```powershell
# Kiểm tra trong CMD hoặc terminal khác
ollama list
```

### Lỗi: "Cannot connect to Ollama server"
- Kiểm tra Ollama đang chạy: `ollama list`
- Nếu không chạy, start: `ollama serve`
- Kiểm tra base_url có đúng không

### Lỗi: "Model not found locally"
- Pull model: `ollama pull gemma3:1b`
- Kiểm tra model đã có: `ollama list`

### Lỗi: "ollama not installed"
- Cài đặt: `pip install ollama`
- Hoặc: `pip install -e ".[ollama]"`

### Performance Issues
- Ollama tự động sử dụng GPU nếu có
- Kiểm tra GPU usage: `nvidia-smi` (nếu có NVIDIA GPU)
- Có thể điều chỉnh số threads trong Ollama config

## Migration từ llama-cpp-python

Nếu bạn đang dùng `GemmaExtractorLlamaCpp`:

1. **Cài đặt Ollama** (xem Bước 1)
2. **Pull model**: `ollama pull gemma3:1b`
3. **Cài đặt package**: `pip install ollama`
4. **Thay đổi imports**:
   ```python
   # Cũ
   from src.services.gemma_extractor_llamacpp import get_gemma_extractor_llamacpp
   extractor = get_gemma_extractor_llamacpp()
   
   # Mới
   from src.services.gemma_extractor_ollama import get_gemma_extractor_ollama
   extractor = get_gemma_extractor_ollama()
   ```
5. **API giống nhau**: `extract_from_description()` hoạt động tương tự

## Tài liệu tham khảo

- Ollama Official: https://ollama.ai
- Ollama Python Package: https://github.com/ollama/ollama-python
- Gemma Models: https://ai.google.dev/gemma
