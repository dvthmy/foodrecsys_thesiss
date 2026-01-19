# Giải Thích Cách Tính Precision, Recall và F1-Score

## Tổng Quan

Trong hệ thống đánh giá ingredient extraction, chúng ta sử dụng 3 metrics chính:
- **Precision**: Độ chính xác của predictions
- **Recall**: Độ bao phủ của predictions
- **F1-Score**: Harmonic mean của Precision và Recall

## Công Thức Toán Học

### 1. Precision (Độ Chính Xác)

```
Precision = Số lượng predictions đúng / Tổng số predictions
```

**Ý nghĩa**: Trong số các nguyên liệu được dự đoán, có bao nhiêu phần trăm là đúng?

### 2. Recall (Độ Bao Phủ)

```
Recall = Số lượng predictions đúng / Tổng số ground truth
```

**Ý nghĩa**: Trong số các nguyên liệu thực tế, hệ thống tìm được bao nhiêu phần trăm?

### 3. F1-Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**Ý nghĩa**: Điểm số cân bằng giữa Precision và Recall. F1 cao khi cả hai đều cao.

## Cách Tính Trong Code

### Bước 1: Normalize Ingredients

Trước khi so sánh, tất cả ingredients được normalize:
- Chuyển thành lowercase
- Loại bỏ ký tự đặc biệt
- Chuẩn hóa khoảng trắng

```python
def normalize_ingredient(ingredient: str) -> str:
    ing = ingredient.lower().strip()
    ing = re.sub(r'[^\w\s-]', '', ing)  # Remove special chars
    ing = re.sub(r'\s+', ' ', ing).strip()  # Normalize spaces
    return ing
```

**Ví dụ**:
- `"Soy Sauce"` → `"soy sauce"`
- `"Low-Sodium Soy Sauce"` → `"low sodium soy sauce"`
- `"  Garlic,  minced  "` → `"garlic minced"`

### Bước 2: Tính Intersection (Số lượng match)

Có 2 cách tính intersection:

#### A. Exact Matching (`fuzzy_match=False`)

Chỉ match khi tên giống hệt nhau sau khi normalize:

```python
intersection = len(pred_set.intersection(gt_set))
```

#### B. Fuzzy Matching (`fuzzy_match=True`)

Match khi:
- Exact match: `pred == gt`
- Substring match: `pred in gt` hoặc `gt in pred` (nếu cả hai > 3 ký tự)

```python
matched_pred = set()
matched_gt = set()

for pred in pred_set:
    for gt in gt_set:
        if gt in matched_gt:
            continue
        if pred == gt:  # Exact match
            matched_pred.add(pred)
            matched_gt.add(gt)
            break
        elif pred in gt or gt in pred:  # Substring match
            if len(pred) > 3 and len(gt) > 3:
                matched_pred.add(pred)
                matched_gt.add(gt)
                break

intersection = len(matched_gt)
```

### Bước 3: Tính Metrics

```python
precision = intersection / len(pred_set) if pred_set else 0.0
recall = intersection / len(gt_set) if gt_set else 0.0

if precision + recall == 0:
    f1 = 0.0
else:
    f1 = 2 * (precision * recall) / (precision + recall)
```

## Ví Dụ Cụ Thể

### Ví Dụ 1: Exact Matching

**Ground Truth**: `["soy sauce", "garlic", "onion", "chicken"]`  
**Predicted**: `["soy sauce", "garlic", "salt", "pepper"]`

**Sau khi normalize**:
- GT: `{"soy sauce", "garlic", "onion", "chicken"}`
- Pred: `{"soy sauce", "garlic", "salt", "pepper"}`

**Tính intersection**:
- `"soy sauce"` ∈ GT và Pred → Match ✓
- `"garlic"` ∈ GT và Pred → Match ✓
- `"onion"` ∈ GT nhưng không có trong Pred → Không match
- `"chicken"` ∈ GT nhưng không có trong Pred → Không match
- `"salt"` ∈ Pred nhưng không có trong GT → Không match
- `"pepper"` ∈ Pred nhưng không có trong GT → Không match

**Kết quả**:
- `intersection = 2`
- `precision = 2 / 4 = 0.5` (50% predictions đúng)
- `recall = 2 / 4 = 0.5` (50% ground truth được tìm thấy)
- `f1 = 2 × (0.5 × 0.5) / (0.5 + 0.5) = 0.5`

### Ví Dụ 2: Fuzzy Matching

**Ground Truth**: `["low-sodium soy sauce", "minced garlic", "kosher salt", "chicken breast"]`  
**Predicted**: `["soy sauce", "garlic", "salt", "pepper"]`

**Sau khi normalize**:
- GT: `{"low sodium soy sauce", "minced garlic", "kosher salt", "chicken breast"}`
- Pred: `{"soy sauce", "garlic", "salt", "pepper"}`

**Tính intersection với fuzzy matching**:
- `"soy sauce"` in `"low sodium soy sauce"` → Match ✓ (cả hai > 3 ký tự)
- `"garlic"` in `"minced garlic"` → Match ✓ (cả hai > 3 ký tự)
- `"salt"` in `"kosher salt"` → Match ✓ (cả hai > 3 ký tự)
- `"chicken breast"` không match với bất kỳ prediction nào
- `"pepper"` không match với bất kỳ ground truth nào

**Kết quả**:
- `intersection = 3`
- `precision = 3 / 4 = 0.75` (75% predictions đúng)
- `recall = 3 / 4 = 0.75` (75% ground truth được tìm thấy)
- `f1 = 2 × (0.75 × 0.75) / (0.75 + 0.75) = 0.75`

**So sánh với Exact Matching**:
- Nếu dùng exact matching: `intersection = 0` → `precision = 0`, `recall = 0`, `f1 = 0`
- Fuzzy matching cho kết quả tốt hơn vì nhận diện được biến thể của tên nguyên liệu

### Ví Dụ 3: Trường Hợp Đặc Biệt

#### Case 1: Perfect Match

**Ground Truth**: `["soy sauce", "garlic"]`  
**Predicted**: `["soy sauce", "garlic"]`

**Kết quả**:
- `intersection = 2`
- `precision = 2 / 2 = 1.0` (100%)
- `recall = 2 / 2 = 1.0` (100%)
- `f1 = 1.0`

#### Case 2: No Match

**Ground Truth**: `["soy sauce", "garlic"]`  
**Predicted**: `["salt", "pepper"]`

**Kết quả**:
- `intersection = 0`
- `precision = 0 / 2 = 0.0`
- `recall = 0 / 2 = 0.0`
- `f1 = 0.0`

#### Case 3: Empty Predictions

**Ground Truth**: `["soy sauce", "garlic"]`  
**Predicted**: `[]`

**Kết quả**:
- `intersection = 0`
- `precision = 0.0` (không có predictions)
- `recall = 0 / 2 = 0.0`
- `f1 = 0.0`

#### Case 4: Empty Ground Truth

**Ground Truth**: `[]`  
**Predicted**: `["soy sauce", "garlic"]`

**Kết quả**:
- `intersection = 0`
- `precision = 0 / 2 = 0.0`
- `recall = 0.0` (không có ground truth)
- `f1 = 0.0`

#### Case 5: Both Empty

**Ground Truth**: `[]`  
**Predicted**: `[]`

**Kết quả**:
- Trả về `(1.0, 1.0, 1.0)` (perfect match vì cả hai đều rỗng)

## Macro Averaging

Sau khi tính precision, recall, F1 cho từng sample, chúng ta tính **macro average**:

```python
precision_macro = np.mean([precision_1, precision_2, ..., precision_n])
recall_macro = np.mean([recall_1, recall_2, ..., recall_n])
f1_macro = np.mean([f1_1, f1_2, ..., f1_n])
```

**Ví dụ**:

| Sample | Precision | Recall | F1 |
|--------|-----------|--------|-----|
| 1      | 0.75      | 0.50   | 0.60 |
| 2      | 0.50      | 0.75   | 0.60 |
| 3      | 1.00      | 1.00   | 1.00 |
| **Macro Average** | **0.75** | **0.75** | **0.73** |

## So Sánh Fuzzy Matching vs Exact Matching

### Ưu điểm của Fuzzy Matching:
- ✅ Nhận diện được biến thể tên nguyên liệu
- ✅ Metrics thực tế hơn (ví dụ: "soy sauce" vs "low-sodium soy sauce")
- ✅ Phù hợp với thực tế khi tên nguyên liệu có nhiều cách viết

### Nhược điểm của Fuzzy Matching:
- ⚠️ Có thể gây false positives nếu không cẩn thận
- ⚠️ Cần điều kiện `len > 3` để tránh match quá rộng

### Ưu điểm của Exact Matching:
- ✅ Nghiêm ngặt, chính xác tuyệt đối
- ✅ Không có false positives do substring matching

### Nhược điểm của Exact Matching:
- ⚠️ Quá nghiêm ngặt, có thể bỏ sót các match hợp lý
- ⚠️ Metrics thấp hơn ngay cả khi predictions gần đúng

## Các Metrics Khác

### Exact Match Ratio (EMR)

**Exact Match Ratio** đo tỷ lệ samples mà predicted set **giống hệt** ground truth set.

```python
def calculate_exact_match_ratio(predicted: list[str], ground_truth: list[str]) -> float:
    pred_set = set(normalize_ingredient(ing) for ing in predicted)
    gt_set = set(normalize_ingredient(ing) for ing in ground_truth)
    return 1.0 if pred_set == gt_set else 0.0
```

**Ý nghĩa**:
- `EMR = 1.0`: Predicted set giống hệt ground truth (perfect match)
- `EMR = 0.0`: Predicted set khác ground truth (có ít nhất 1 ingredient khác)

**Ví dụ**:
- GT: `["soy sauce", "garlic"]`, Pred: `["soy sauce", "garlic"]` → EMR = 1.0 ✅
- GT: `["soy sauce", "garlic"]`, Pred: `["soy sauce", "garlic", "salt"]` → EMR = 0.0 ❌
- GT: `["soy sauce", "garlic"]`, Pred: `["soy sauce"]` → EMR = 0.0 ❌

**Macro Average EMR**:
```python
emr_macro = np.mean([emr_1, emr_2, ..., emr_n])
```

### Mean Average Precision (mAP)

**Mean Average Precision (mAP)** là metric phổ biến trong multi-label classification.

**Cách tính**:
1. Tạo binary matrices cho tất cả samples và ingredients
2. Với mỗi ingredient (class), tính Average Precision (AP):
   - Sort samples theo confidence (trong trường hợp này là binary: có/không)
   - Tính precision-recall curve
   - Tính diện tích dưới curve (trapezoidal rule)
3. mAP = mean của tất cả APs

**Ý nghĩa**:
- mAP cao → Hệ thống tốt ở việc nhận diện đúng các ingredients
- mAP thấp → Hệ thống có nhiều false positives/negatives

**Ví dụ từ kết quả**:
```json
"baseline": {
  "map": 0.2443  // 24.43% mAP
},
"gemma_3_1b_ollama": {
  "map": 0.6518  // 65.18% mAP - tốt hơn nhiều!
}
```

## Kết Luận

Trong hệ thống ingredient extraction:
- **Fuzzy matching** phù hợp hơn vì tên nguyên liệu có nhiều biến thể
- **Exact matching** phù hợp khi cần đánh giá nghiêm ngặt
- **Macro averaging** cho phép đánh giá tổng thể trên nhiều samples
- **Exact Match Ratio (EMR)** đo tỷ lệ perfect matches
- **Mean Average Precision (mAP)** đo hiệu năng tổng thể trong multi-label classification
