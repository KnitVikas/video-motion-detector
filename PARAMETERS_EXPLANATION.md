# Optical Flow Parameters Explanation

This document explains all parameters used in the optical flow motion detection script, their importance, valid ranges, and impact on detection quality.

---

## 1. Gaussian Blur Parameters (Preprocessing)

### `GaussianBlur(ksize=(5, 5), sigmaX=0)`

**Location:** Lines 117, 143

**Purpose:** Reduces noise and lighting sensitivity before optical flow calculation.

**Parameters:**
- **`ksize`**: Kernel size `(width, height)`
  - **Range:** Must be odd numbers: `(3,3)`, `(5,5)`, `(7,7)`, `(9,9)`, etc.
  - **Current:** `(5, 5)`
  - **Impact:**
    - **Smaller (3x3)**: Less smoothing, more sensitive to noise, faster processing
    - **Larger (9x9)**: More smoothing, less noise sensitivity, slower processing, may blur motion details
    - **Optimal (5x5)**: Good balance between noise reduction and detail preservation

- **`sigmaX`**: Standard deviation in X direction (0 = auto-calculated from ksize)
  - **Range:** `0.0` to `10.0+`
  - **Current:** `0` (auto)
  - **Impact:**
    - **Lower (0-1)**: Less blur, preserves more detail
    - **Higher (2-5)**: More blur, better noise reduction but may lose motion details

**Why Important:** 
- Reduces false positives from lighting changes
- Smooths out sensor noise
- Makes optical flow calculation more stable

---

## 2. Farneback Optical Flow Parameters

### `calcOpticalFlowFarneback()` Parameters

**Location:** Lines 122-130

These parameters control the core optical flow algorithm that detects motion between frames.

#### 2.1 `pyr_scale=0.5`

**Purpose:** Image pyramid scale factor for multi-scale processing.

**Range:** `0.1` to `0.9` (typically `0.5`)

**Impact:**
- **Lower (0.3-0.4)**: More pyramid levels, better for large motions, slower
- **Higher (0.6-0.8)**: Fewer levels, faster, but may miss large motions
- **Optimal (0.5)**: Standard value, good balance

**Why Important:** Determines how much the image is scaled down at each pyramid level. Lower values create more levels, allowing detection of larger motions.

---

#### 2.2 `levels=3`

**Purpose:** Number of pyramid levels (scales) to use.

**Range:** `1` to `10+` (typically `1-5`)

**Impact:**
- **Lower (1-2)**: Faster, but misses large motions, less accurate
- **Higher (4-5)**: More accurate for large motions, slower processing
- **Optimal (3)**: Good balance for most videos

**Why Important:** More levels allow detection of motion at different scales. Too few levels miss large motions; too many slow processing without much benefit.

---

#### 2.3 `winsize=15`

**Purpose:** Averaging window size for polynomial expansion.

**Range:** Must be odd: `5, 7, 9, 11, 13, 15, 17, 19, 21...`

**Impact:**
- **Smaller (5-9)**: More sensitive to noise, faster, less accurate
- **Larger (21-31)**: More stable, smoother flow, slower, may miss small motions
- **Optimal (15)**: Good balance for most scenarios

**Why Important:** Larger windows provide more stable flow but may blur small motion details. Smaller windows are more sensitive but noisier.

---

#### 2.4 `iterations=3`

**Purpose:** Number of iterations for polynomial expansion at each pyramid level.

**Range:** `1` to `10+` (typically `1-5`)

**Impact:**
- **Lower (1-2)**: Faster, less accurate flow
- **Higher (4-5)**: More accurate, slower processing
- **Optimal (3)**: Standard value, good accuracy/speed tradeoff

**Why Important:** More iterations refine the flow calculation but increase computation time. Diminishing returns after 3-4 iterations.

---

#### 2.5 `poly_n=7`

**Purpose:** Size of pixel neighborhood for polynomial expansion.

**Range:** Typically `5` or `7` (must be odd)

**Impact:**
- **`poly_n=5`**: Faster, less accurate, more sensitive to noise
- **`poly_n=7`**: More accurate, smoother flow, slower (current setting)
- **Higher (9)**: Even more accurate but significantly slower

**Why Important:** Larger neighborhoods provide more stable polynomial fitting, reducing noise sensitivity. Tradeoff between accuracy and speed.

---

#### 2.6 `poly_sigma=1.5`

**Purpose:** Standard deviation of Gaussian for polynomial expansion.

**Range:** `0.5` to `3.0` (typically `1.1` to `1.5`)

**Impact:**
- **Lower (1.0-1.2)**: Less smoothing, more sensitive to noise
- **Higher (1.5-2.0)**: More smoothing, more stable flow, may blur motion boundaries
- **Optimal (1.5)**: Good balance (current setting)

**Why Important:** Controls smoothing in polynomial expansion. Higher values reduce noise but may blur motion edges.

---

#### 2.7 `flags=0`

**Purpose:** Calculation flags (optional optimizations).

**Range:** `0` (no flags) or `cv.OPTFLOW_USE_INITIAL_FLOW` (use previous flow)

**Impact:**
- **`0`**: Standard calculation
- **`cv.OPTFLOW_USE_INITIAL_FLOW`**: Uses previous frame's flow as initialization (faster, smoother)

**Why Important:** Can improve temporal consistency but adds complexity.

---

## 3. Motion Detection Parameters

### 3.1 `magnitude_threshold=6.0`

**Location:** Line 133

**Purpose:** Minimum optical flow magnitude to consider as motion.

**Range:** `0.5` to `20.0+` (depends on video content)

**Impact:**
- **Very Low (1.0-2.0)**: Detects subtle motions, many false positives from noise/lighting
- **Low (3.0-4.0)**: Detects small motions, some false positives
- **Medium (5.0-7.0)**: Good balance (current: 6.0), filters noise while detecting real motion
- **High (8.0-12.0)**: Only strong motions, fewer false positives, may miss subtle motion
- **Very High (15.0+)**: Only very strong motions, may miss important motion

**Why Important:** Primary filter for motion detection. Too low = noise; too high = misses motion. Should be tuned based on:
- Video resolution (higher res = can use higher threshold)
- Expected motion speed
- Noise level in video

**Adaptive Thresholding:** When `use_adaptive_threshold=True`, actual threshold becomes:
```
adaptive_threshold = max(magnitude_threshold, mean_mag + 2.0 * std_mag)
```
This adapts to each frame's flow statistics, reducing false positives from lighting changes.

---

### 3.2 `min_area=500`

**Location:** Line 134

**Purpose:** Minimum pixel area of motion region to draw bounding box.

**Range:** `50` to `10000+` (depends on video resolution)

**Impact:**
- **Very Small (50-100)**: Detects tiny motions, many small boxes, noisy
- **Small (200-300)**: Detects small objects, some noise
- **Medium (400-600)**: Good balance (current: 500), filters noise
- **Large (1000-2000)**: Only large motions, cleaner output, may miss small objects
- **Very Large (5000+)**: Only very large motions, may miss important small objects

**Why Important:** Filters out small noise regions. Should be proportional to video resolution:
- **720p (1280x720)**: `300-800` pixels
- **1080p (1920x1080)**: `500-1500` pixels
- **4K (3840x2160)**: `2000-5000` pixels

**Formula:** `min_area ≈ (width × height) / 2000` to `(width × height) / 500`

---

### 3.3 `use_adaptive_threshold=True`

**Location:** Line 152

**Purpose:** Enable adaptive thresholding based on flow statistics.

**Range:** `True` or `False`

**Impact:**
- **`True`**: Adapts to each frame, better handling of lighting changes, fewer false positives
- **`False`**: Fixed threshold, faster, but more sensitive to lighting variations

**Why Important:** Adaptive thresholding calculates per-frame statistics and adjusts threshold dynamically:
```
adaptive_threshold = max(fixed_threshold, mean + 2.0 * std)
```
This makes detection robust to:
- Lighting changes
- Camera gain adjustments
- Different scene brightness levels

---

## 4. Morphological Operations Parameters

### 4.1 `kernel_close=(9, 9)`

**Location:** Line 40

**Purpose:** Kernel size for morphological closing (fills gaps in motion regions).

**Range:** Odd numbers: `(3,3)` to `(15,15)+`

**Impact:**
- **Smaller (3x3, 5x5)**: Less gap filling, may split motion regions
- **Larger (9x9, 11x11)**: More gap filling, connects nearby regions (current: 9x9)
- **Very Large (15x15+)**: May merge separate objects

**Why Important:** Closes small gaps within motion regions, creating more coherent bounding boxes.

---

### 4.2 `kernel_open=(7, 7)`

**Location:** Line 41

**Purpose:** Kernel size for morphological opening (removes small noise regions).

**Range:** Odd numbers: `(3,3)` to `(15,15)+`

**Impact:**
- **Smaller (3x3, 5x5)**: Less noise removal, more false positives
- **Larger (7x7, 9x9)**: More noise removal (current: 7x7), cleaner output
- **Very Large (11x11+)**: May remove small real motions

**Why Important:** Removes small isolated noise regions before contour detection.

---

## 5. Connected Components Filtering

### 5.1 `min_area // 2` (Line 53)

**Purpose:** Minimum area for connected components filtering (intermediate step).

**Range:** Typically `min_area / 2` to `min_area`

**Impact:**
- **Lower**: Keeps more regions, more noise passes through
- **Higher**: Removes more regions, cleaner but may remove valid small motions

**Why Important:** Pre-filters regions before final contour-based filtering, improving performance.

---

### 5.2 `aspect_ratio < 10` (Line 68)

**Purpose:** Maximum aspect ratio to filter out elongated noise regions.

**Range:** `3` to `20+`

**Impact:**
- **Lower (3-5)**: Very strict, removes thin regions, may remove valid elongated objects
- **Medium (8-12)**: Good balance (current: 10), filters noise while keeping objects
- **Higher (15-20)**: Less filtering, more noise passes through

**Why Important:** Filters out thin line-like noise artifacts that are unlikely to be real motion objects.

**Formula:** `aspect_ratio = max(width, height) / min(width, height)`

---

## 6. Adaptive Thresholding Parameters

### `mean_mag + 2.0 * std_mag` (Line 29)

**Purpose:** Standard deviation multiplier for adaptive threshold calculation.

**Range:** `1.0` to `3.0+`

**Impact:**
- **Lower (1.0-1.5)**: More sensitive, detects more motion, more false positives
- **Medium (1.5-2.5)**: Good balance (current: 2.0)
- **Higher (2.5-3.0)**: Stricter, fewer false positives, may miss subtle motion

**Why Important:** Controls how many standard deviations above the mean to set threshold. Higher values = stricter detection.

---

## Parameter Tuning Guidelines

### For Less Sensitive Detection (Fewer False Positives):
1. **Increase** `magnitude_threshold` (6.0 → 8.0-10.0)
2. **Increase** `min_area` (500 → 800-1000)
3. **Increase** Gaussian blur kernel (5x5 → 7x7)
4. **Increase** `poly_sigma` (1.5 → 2.0)
5. **Increase** adaptive threshold multiplier (2.0 → 2.5)

### For More Sensitive Detection (Catch Subtle Motions):
1. **Decrease** `magnitude_threshold` (6.0 → 3.0-4.0)
2. **Decrease** `min_area` (500 → 200-300)
3. **Decrease** Gaussian blur kernel (5x5 → 3x3)
4. **Decrease** `poly_sigma` (1.5 → 1.2)
5. **Decrease** adaptive threshold multiplier (2.0 → 1.5)

### For Faster Processing:
1. **Decrease** `levels` (3 → 2)
2. **Decrease** `iterations` (3 → 2)
3. **Decrease** `poly_n` (7 → 5)
4. **Decrease** `winsize` (15 → 11)

### For Better Accuracy:
1. **Increase** `levels` (3 → 4)
2. **Increase** `iterations` (3 → 4)
3. **Increase** `poly_n` (7 → 9)
4. **Increase** `winsize` (15 → 21)

---

## Summary Table

| Parameter | Current | Typical Range | Primary Impact |
|-----------|---------|---------------|----------------|
| Gaussian Blur ksize | (5,5) | (3,3) - (9,9) | Noise reduction |
| pyr_scale | 0.5 | 0.3 - 0.7 | Multi-scale detection |
| levels | 3 | 1 - 5 | Motion scale range |
| winsize | 15 | 5 - 31 | Flow stability |
| iterations | 3 | 1 - 5 | Accuracy vs speed |
| poly_n | 7 | 5 - 9 | Flow smoothness |
| poly_sigma | 1.5 | 1.0 - 2.0 | Noise filtering |
| magnitude_threshold | 6.0 | 2.0 - 15.0 | Motion sensitivity |
| min_area | 500 | 100 - 2000 | Region size filter |
| kernel_close | (9,9) | (5,5) - (15,15) | Gap filling |
| kernel_open | (7,7) | (5,5) - (11,11) | Noise removal |
| aspect_ratio | < 10 | 3 - 20 | Shape filtering |

