# Detailed Code Flow Explanation: detect_motion.py

This document provides a comprehensive, step-by-step explanation of how the motion detection code works.

---

## 📋 Table of Contents

1. [Program Entry Point](#1-program-entry-point)
2. [Configuration Loading](#2-configuration-loading)
3. [Video Processing Initialization](#3-video-processing-initialization)
4. [Main Processing Loop](#4-main-processing-loop)
5. [Motion Detection Pipeline](#5-motion-detection-pipeline)
6. [Temporal Tracking System](#6-temporal-tracking-system)
7. [Output Generation](#7-output-generation)
8. [Helper Functions](#8-helper-functions)

---

## 1. Program Entry Point

### 1.1 Script Execution (`if __name__ == "__main__"`)

**Location**: Line 722-723

```python
if __name__ == "__main__":
    main()
```

**What happens:**
- When the script is run directly (not imported), Python executes `main()`
- This is the entry point for the entire application

---

## 2. Configuration Loading

### 2.1 Main Function (`main()`)

**Location**: Line 659-720

#### Step 2.1.1: Load Configuration File
```python
config = load_config('frame_differencing_config.yaml')
```
- Calls `load_config()` to read YAML configuration
- If file doesn't exist, uses default configuration

#### Step 2.1.2: Extract Video Settings
```python
video_settings = config.get('video_settings', {})
videos_dir = video_settings.get('videos_dir', 'videos')
output_dir = video_settings.get('output_dir', 'output')
frame_skip = video_settings.get('frame_skip', 2)
resize_width = video_settings.get('resize_width', None)
```
- Extracts directory paths, frame skip rate, and resize settings
- These control which videos to process and how

#### Step 2.1.3: Extract Motion Detection Settings
```python
motion_detection = config.get('motion_detection', {})
threshold = motion_detection.get('threshold', 30)
min_frames = motion_detection.get('min_frames', 4)
use_adaptive_threshold = config.get('advanced', {}).get('use_adaptive_threshold', True)
```
- Gets detection sensitivity parameters
- `threshold`: Frame difference threshold (0-255)
- `min_frames`: Minimum consecutive detections required
- `use_adaptive_threshold`: Enable/disable adaptive thresholding

#### Step 2.1.4: Find Video Files
```python
video_files = []
for ext in video_extensions:
    video_files.extend(glob.glob(os.path.join(videos_dir, ext)))
    video_files.extend(glob.glob(os.path.join(videos_dir, ext.upper())))
```
- Searches for video files matching configured extensions
- Checks both lowercase and uppercase extensions
- Creates list of all video file paths

#### Step 2.1.5: Process Each Video
```python
for i, video_path in enumerate(video_files, 1):
    process_video(video_path, output_dir, ...)
```
- Iterates through each found video file
- Calls `process_video()` for each video
- Handles errors gracefully with try-except

---

### 2.2 Configuration Loading Function (`load_config()`)

**Location**: Line 9-26

#### Step 2.2.1: Check File Existence
```python
if not os.path.exists(config_path):
    return get_default_config()
```
- Checks if config file exists
- If not found, returns default configuration dictionary

#### Step 2.2.2: Load YAML File
```python
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)
```
- Opens and reads YAML configuration file
- Parses YAML into Python dictionary
- Returns configuration dictionary

---

## 3. Video Processing Initialization

### 3.1 Process Video Function (`process_video()`)

**Location**: Line 301-657

#### Step 3.1.1: Start Timing and Logging
```python
start_time = time.time()
print(f"Processing video: {video_path}")
print(f"  Method: Frame Differencing")
```
- Records start time for performance measurement
- Prints processing information

#### Step 3.1.2: Open Video File
```python
cap = cv.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Error: Could not open video {video_path}")
    return
```
- Opens video file using OpenCV
- Checks if video opened successfully
- Exits if video cannot be opened

#### Step 3.1.3: Get Video Properties
```python
fps = int(cap.get(cv.CAP_PROP_FPS))
width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
```
- Extracts video metadata:
  - **FPS**: Frames per second
  - **Width/Height**: Video resolution
  - **Total Frames**: Number of frames in video

#### Step 3.1.4: Calculate Resize Dimensions
```python
if resize_width and resize_width > 0:
    aspect_ratio = height / width
    flow_width = resize_width
    flow_height = int(resize_width * aspect_ratio)
    scale_factor = width / flow_width
```
- If resizing is enabled:
  - Calculates aspect ratio to maintain proportions
  - Determines new height based on resize width
  - Calculates scale factor for later bounding box scaling
- If not resizing: uses original dimensions, scale_factor = 1.0

**Why resize?** Processing at lower resolution is faster while maintaining reasonable accuracy.

#### Step 3.1.5: Create Output Directory
```python
os.makedirs(output_dir, exist_ok=True)
```
- Creates output directory if it doesn't exist
- `exist_ok=True` prevents error if directory already exists

#### Step 3.1.6: Create Output Video Writer
```python
video_name = Path(video_path).stem
output_path = os.path.join(output_dir, f"{video_name}_motion_bboxes_framediff.mp4")
fourcc = cv.VideoWriter_fourcc(*'mp4v')
out = cv.VideoWriter(output_path, fourcc, fps, (width, height))
```
- Extracts video filename (without extension)
- Creates output file path with suffix
- Sets up MP4 video codec
- Creates VideoWriter object for saving output frames

#### Step 3.1.7: Read First Frame
```python
ret, old_frame = cap.read()
if not ret:
    print(f"Error: Could not read first frame")
    return
```
- Reads first frame from video
- Checks if frame was read successfully
- Exits if frame cannot be read

#### Step 3.1.8: Preprocess First Frame
```python
if resize_width and resize_width > 0:
    old_frame_small = cv.resize(old_frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
    old_gray = cv.cvtColor(old_frame_small, cv.COLOR_BGR2GRAY)
else:
    old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)
```
- Resizes frame if needed (for faster processing)
- Converts BGR color frame to grayscale
- Stores as `old_gray` for frame differencing

#### Step 3.1.9: Apply Gaussian Blur to First Frame
```python
blur_size = blur_size_resized if resize_width and resize_width > 0 else blur_size_full
old_gray = cv.GaussianBlur(old_gray, (blur_size, blur_size), 0)
```
- Applies Gaussian blur to reduce noise
- Uses smaller kernel if frame is resized
- Blur helps reduce false positives from sensor noise

#### Step 3.1.10: Load Configuration Parameters
```python
if config:
    motion_cfg = config.get('motion_detection', {})
    advanced_cfg = config.get('advanced', {})
    # ... extract all parameters
```
- Extracts all parameters from configuration
- Overrides function arguments with config values
- Sets up detection, tracking, output parameters

**Key parameters loaded:**
- Detection: `threshold`, `min_area`, `min_frames`
- Advanced: `use_adaptive_threshold`, `adaptive_factor`, `use_convex_hull`
- Morphological: `kernel_small`, `kernel_medium`, `kernel_large`
- Tracking: `iou_threshold`, `track_removal_frames`
- Output: `draw_boxes`, `box_color`, `show_statistics`

#### Step 3.1.11: Initialize Tracking System
```python
motion_tracks = {}          # Dictionary: track_id -> track_info
next_track_id = 0           # Counter for new track IDs
prev_box_to_track = {}      # Map: box_index -> track_id
last_valid_bboxes = []      # Last valid bounding boxes for skipped frames
```
- **motion_tracks**: Stores all active tracks
  - Each track contains: `bbox`, `frame_count`, `last_seen`
- **next_track_id**: Auto-incrementing ID for new tracks
- **prev_box_to_track**: Maps previous frame box indices to track IDs
- **last_valid_bboxes**: Caches valid boxes for frames that are skipped

#### Step 3.1.12: Initialize Timing Variables
```python
io_time = 0.0              # Time for reading/writing frames
processing_time = 0.0      # Time for motion detection and tracking
```
- Tracks time spent on I/O vs processing
- Used for performance statistics

#### Step 3.1.13: Scale Minimum Area
```python
if resize_width and resize_width > 0:
    min_area = int(base_min_area * (flow_width / width) * (flow_height / height))
else:
    min_area = base_min_area
```
- Adjusts `min_area` based on resize factor
- Ensures minimum area scales proportionally with resolution
- Example: If resized to 50% of original, min_area becomes 25% of original

---

## 4. Main Processing Loop

### 4.1 Frame Reading Loop

**Location**: Line 465-630

```python
while True:
    ret, frame = cap.read()
    if not ret:
        break
```

**What happens:**
- Continuously reads frames from video
- `ret` indicates if frame was read successfully
- Breaks loop when video ends (no more frames)

### 4.2 Frame Skip Logic

```python
should_process = (frame_count % frame_skip == 0) or (frame_count == 0)
```

**What happens:**
- Checks if current frame should be processed
- Always processes first frame (frame_count == 0)
- Processes every Nth frame based on `frame_skip`
- Example: `frame_skip=2` processes frames 0, 2, 4, 6, ...

**Why skip frames?** Faster processing while maintaining reasonable accuracy.

### 4.3 Frame Processing (When `should_process == True`)

#### Step 4.3.1: Increment Processed Frame Counter
```python
processed_frame_count += 1
proc_start = time.time()
```
- Tracks number of frames actually processed
- Starts processing timer

#### Step 4.3.2: Resize Current Frame
```python
if resize_width and resize_width > 0:
    frame_small = cv.resize(frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
    frame_gray = cv.cvtColor(frame_small, cv.COLOR_BGR2GRAY)
else:
    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
```
- Resizes frame if configured (for faster processing)
- Converts to grayscale (motion detection works on grayscale)

#### Step 4.3.3: Apply Gaussian Blur
```python
frame_gray = cv.GaussianBlur(frame_gray, (blur_size, blur_size), 0)
```
- Reduces noise in current frame
- Matches blur applied to previous frame
- Helps reduce false positives from sensor noise

#### Step 4.3.4: Calculate Frame Difference
```python
diff_frame = cv.absdiff(old_gray, frame_gray)
```
- **Key step**: Calculates absolute difference between consecutive frames
- `diff_frame` contains pixel-wise differences
- High values indicate motion, low values indicate no change
- This is the core of frame differencing algorithm

**Visual explanation:**
- Frame 1: Person at position A
- Frame 2: Person at position B
- `diff_frame`: Shows difference (person's old and new positions)

#### Step 4.3.5: Detect Motion Bounding Boxes
```python
current_bboxes = detect_motion_bboxes_frame_diff(diff_frame, ...)
```
- Calls main detection function (detailed in Section 5)
- Returns list of bounding boxes: `[(x, y, w, h), ...]`
- Each box represents a detected motion region

#### Step 4.3.6: Scale Bounding Boxes to Original Resolution
```python
if resize_width and resize_width > 0:
    scaled_bboxes = []
    for (x, y, w, h) in current_bboxes:
        x_scaled = int(x * scale_factor)
        y_scaled = int(y * scale_factor)
        w_scaled = int(w * scale_factor)
        h_scaled = int(h * scale_factor)
        scaled_bboxes.append((x_scaled, y_scaled, w_scaled, h_scaled))
    current_bboxes = scaled_bboxes
```
- If processing at lower resolution, scales boxes back to original size
- Uses `scale_factor` calculated during initialization
- Ensures boxes are drawn at correct positions in output video

#### Step 4.3.7: Temporal Tracking (Detailed in Section 6)
```python
current_box_to_track = {}
matches = match_bboxes(current_bboxes, previous_bboxes, iou_threshold)
# ... update tracks, create new tracks, remove old tracks
```
- Matches current boxes with previous boxes
- Updates existing tracks or creates new ones
- Removes tracks that haven't been seen recently

#### Step 4.3.8: Filter by Minimum Frames
```python
valid_bboxes = []
for track_id, track_info in motion_tracks.items():
    if track_info['frame_count'] >= min_frames and track_info['last_seen'] == processed_frame_count:
        valid_bboxes.append(track_info['bbox'])
```
- Only includes boxes that have been detected for at least `min_frames`
- Filters out brief false positives
- Only includes tracks seen in current frame

**Example:** If `min_frames=3`, a motion must be detected in 3 consecutive processed frames to be shown.

#### Step 4.3.9: Update Previous Frame
```python
old_gray = frame_gray.copy()
prev_box_to_track = current_box_to_track
last_valid_bboxes = valid_bboxes.copy()
```
- Stores current frame as "old" for next iteration
- Updates tracking mappings
- Caches valid boxes for skipped frames

#### Step 4.3.10: End Processing Timer
```python
processing_time += time.time() - proc_start
```

### 4.4 Frame Processing (When `should_process == False`)

```python
else:
    valid_bboxes = last_valid_bboxes.copy()
```
- For skipped frames, uses last valid bounding boxes
- Ensures output video has boxes on all frames (not just processed ones)
- Maintains visual continuity

---

## 5. Motion Detection Pipeline

### 5.1 Detect Motion Bounding Boxes Function (`detect_motion_bboxes_frame_diff()`)

**Location**: Line 82-171

This is the core detection function. Let's break it down step by step:

#### Step 5.1.1: Thresholding

**Fixed Threshold:**
```python
if not use_adaptive_threshold:
    motion_mask = diff_frame > threshold
```
- Simple comparison: pixel value > threshold = motion
- Fast but sensitive to lighting changes

**Adaptive Threshold:**
```python
if use_adaptive_threshold:
    mean_diff = np.mean(diff_frame)
    std_diff = np.std(diff_frame)
    adaptive_threshold = max(threshold, mean_diff + adaptive_factor * std_diff)
    motion_mask = diff_frame > adaptive_threshold
```
- Calculates mean and standard deviation of frame difference
- Sets threshold based on frame statistics
- Formula: `max(base_threshold, mean + factor * std)`
- Automatically adjusts to lighting conditions

**Result:** Binary mask where 255 = motion, 0 = no motion

#### Step 5.1.2: Convert to Binary Image
```python
motion_mask = motion_mask.astype(np.uint8) * 255
```
- Converts boolean mask to 8-bit image
- 255 = motion pixel, 0 = background pixel

#### Step 5.1.3: Create Morphological Kernels
```python
kernel_small_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_small, kernel_small))
kernel_medium_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_medium, kernel_medium))
kernel_large_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_large, kernel_large))
```
- Creates elliptical structuring elements for morphological operations
- Three sizes: small (noise removal), medium (gap filling), large (large gap filling)

#### Step 5.1.4: Morphological Closing (Medium Kernel)
```python
motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_medium_elem)
```
- **MORPH_CLOSE**: Dilation followed by erosion
- **Effect**: Fills small gaps within motion regions
- **Why**: Motion regions may have holes due to uniform colors

#### Step 5.1.5: Morphological Opening (Small Kernel)
```python
motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_OPEN, kernel_small_elem)
```
- **MORPH_OPEN**: Erosion followed by dilation
- **Effect**: Removes small noise regions
- **Why**: Eliminates isolated pixels and small false positives

#### Step 5.1.6: Morphological Closing (Large Kernel)
```python
motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_large_elem)
```
- **Effect**: Fills larger gaps within motion regions
- **Why**: Objects may have larger gaps (e.g., between body parts)

#### Step 5.1.7: Connected Components Analysis
```python
num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(motion_mask, connectivity=8)
```
- Finds all connected regions in the mask
- **num_labels**: Number of regions found (including background)
- **labels**: Image where each pixel is labeled with its region ID
- **stats**: Statistics for each region (area, bounding box, etc.)
- **centroids**: Center coordinates of each region
- **connectivity=8**: Checks 8 neighbors (including diagonals)

#### Step 5.1.8: Filter by Minimum Area Ratio
```python
filtered_mask = np.zeros_like(motion_mask)
for i in range(1, num_labels):  # Skip background (label 0)
    area = stats[i, cv.CC_STAT_AREA]
    if area > min_area * min_area_ratio:
        filtered_mask[labels == i] = 255
motion_mask = filtered_mask
```
- Iterates through all regions (skips background = label 0)
- Checks if region area > `min_area * min_area_ratio`
- Keeps only regions that meet area threshold
- Removes very small noise regions

#### Step 5.1.9: Find Contours
```python
contours, _ = cv.findContours(motion_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
```
- Finds contours (boundaries) of motion regions
- **RETR_EXTERNAL**: Only external contours (not holes)
- **CHAIN_APPROX_SIMPLE**: Compresses contour (removes redundant points)
- Returns list of contours (each is array of points)

#### Step 5.1.10: Process Each Contour
```python
bboxes = []
for contour in contours:
    area = cv.contourArea(contour)
    if area < min_area:
        continue
```
- Iterates through each contour
- Calculates contour area
- Skips contours smaller than `min_area`

#### Step 5.1.11: Contour Approximation
```python
epsilon = contour_epsilon_factor * cv.arcLength(contour, True)
approx_contour = cv.approxPolyDP(contour, epsilon, True)
```
- Approximates contour to reduce noise
- **epsilon**: Maximum distance from original contour
- **arcLength**: Calculates contour perimeter
- **approxPolyDP**: Douglas-Peucker algorithm for approximation
- Creates smoother, less noisy contour

#### Step 5.1.12: Convex Hull (Optional)
```python
if use_convex_hull and len(approx_contour) > 2:
    hull = cv.convexHull(approx_contour)
    x, y, w, h = cv.boundingRect(hull)
else:
    x, y, w, h = cv.boundingRect(approx_contour)
```
- **Convex Hull**: Smallest convex polygon containing contour
- **Effect**: Tighter bounding box fitting
- **Why**: Better represents object shape, especially for irregular objects
- If disabled, uses bounding rect of approximated contour

#### Step 5.1.13: Aspect Ratio Filtering
```python
aspect_ratio = max(w, h) / max(min(w, h), 1)
if aspect_ratio < aspect_ratio_filter:
    bboxes.append((x, y, w, h))
```
- Calculates aspect ratio (width/height or height/width, whichever is larger)
- Filters out very elongated regions (likely noise)
- Only adds boxes with reasonable aspect ratio

#### Step 5.1.14: Merge Nearby Boxes
```python
if merge_nearby_boxes and len(bboxes) > 1:
    bboxes = merge_close_boxes(bboxes, merge_threshold=merge_threshold)
```
- Merges boxes that are close together (likely same object)
- Detailed in Section 8.1

#### Step 5.1.15: Return Bounding Boxes
```python
return bboxes
```
- Returns list of bounding boxes: `[(x, y, w, h), ...]`

---

## 6. Temporal Tracking System

### 6.1 Box Matching (`match_bboxes()`)

**Location**: Line 267-299

#### Step 6.1.1: Initialize Matching
```python
matches = {}
used_prev = set()
```
- **matches**: Dictionary mapping current box index → previous box index
- **used_prev**: Set of previous box indices already matched

#### Step 6.1.2: Find Best Match for Each Current Box
```python
for i, curr_box in enumerate(current_bboxes):
    best_match = -1
    best_iou = 0
    
    for j, prev_box in enumerate(previous_bboxes):
        if j in used_prev:
            continue
        
        iou = calculate_iou(curr_box, prev_box)
        if iou > best_iou and iou >= iou_threshold:
            best_iou = iou
            best_match = j
```
- For each current box, finds best matching previous box
- Calculates IoU (Intersection over Union) for each pair
- Keeps track of best match (highest IoU above threshold)
- Skips previous boxes already matched

#### Step 6.1.3: Record Match
```python
if best_match != -1:
    matches[i] = best_match
    used_prev.add(best_match)
```
- Records match if found
- Marks previous box as used (prevents multiple matches)

### 6.2 IoU Calculation (`calculate_iou()`)

**Location**: Line 233-265

#### Step 6.2.1: Extract Box Coordinates
```python
x1, y1, w1, h1 = bbox1
x2, y2, w2, h2 = bbox2
```

#### Step 6.2.2: Calculate Intersection
```python
xi1 = max(x1, x2)      # Left edge of intersection
yi1 = max(y1, y2)      # Top edge of intersection
xi2 = min(x1 + w1, x2 + w2)  # Right edge of intersection
yi2 = min(y1 + h1, y2 + h2)  # Bottom edge of intersection

if xi2 <= xi1 or yi2 <= yi1:
    return 0.0  # No intersection

inter_area = (xi2 - xi1) * (yi2 - yi1)
```
- Calculates overlapping rectangle
- If no overlap, returns 0
- Calculates intersection area

#### Step 6.2.3: Calculate Union
```python
box1_area = w1 * h1
box2_area = w2 * h2
union_area = box1_area + box2_area - inter_area
```
- Calculates area of both boxes
- Union = sum of areas - intersection (to avoid double counting)

#### Step 6.2.4: Calculate IoU
```python
return inter_area / union_area
```
- IoU = Intersection / Union
- Value between 0 (no overlap) and 1 (perfect overlap)
- Higher IoU = better match

### 6.3 Track Management

**Location**: Line 522-577

#### Step 6.3.1: Update Existing Tracks
```python
for curr_idx, prev_idx in matches.items():
    prev_track_ids = list(prev_box_to_track.values())
    if prev_idx < len(prev_track_ids):
        track_id = prev_track_ids[prev_idx]
        motion_tracks[track_id]['bbox'] = current_bboxes[curr_idx]
        motion_tracks[track_id]['frame_count'] += 1
        motion_tracks[track_id]['last_seen'] = processed_frame_count
        current_box_to_track[curr_idx] = track_id
```
- For each matched box pair:
  - Finds track ID from previous frame mapping
  - Updates track's bounding box to current position
  - Increments frame_count (how many times detected)
  - Updates last_seen to current frame
  - Maps current box to track ID

#### Step 6.3.2: Create New Tracks
```python
matched_curr = set(matches.keys())
for i, bbox in enumerate(current_bboxes):
    if i not in matched_curr:
        motion_tracks[next_track_id] = {
            'bbox': bbox,
            'frame_count': 1,
            'last_seen': processed_frame_count
        }
        current_box_to_track[i] = next_track_id
        next_track_id += 1
```
- For unmatched current boxes:
  - Creates new track with unique ID
  - Initializes frame_count to 1
  - Sets last_seen to current frame
  - Maps box to new track ID
  - Increments next_track_id

#### Step 6.3.3: Remove Stale Tracks
```python
tracks_to_remove = []
for track_id, track_info in motion_tracks.items():
    if processed_frame_count - track_info['last_seen'] > track_removal_frames:
        tracks_to_remove.append(track_id)
for track_id in tracks_to_remove:
    del motion_tracks[track_id]
```
- Finds tracks not seen recently
- If `last_seen` is more than `track_removal_frames` ago, marks for removal
- Deletes stale tracks
- Prevents memory buildup from old tracks

#### Step 6.3.4: Filter by Minimum Frames
```python
valid_bboxes = []
for track_id, track_info in motion_tracks.items():
    if track_info['frame_count'] >= min_frames and track_info['last_seen'] == processed_frame_count:
        valid_bboxes.append(track_info['bbox'])
```
- Only includes tracks detected for at least `min_frames`
- Only includes tracks seen in current frame
- Filters out brief false positives

---

## 7. Output Generation

### 7.1 Draw Bounding Boxes

**Location**: Line 592-603

```python
output_frame = frame.copy()
if draw_boxes:
    for (x, y, w, h) in valid_bboxes:
        cv.rectangle(output_frame, (x, y), (x + w, y + h), box_color, box_thickness)
        if show_label:
            cv.putText(output_frame, 'Motion', (x, y - 10), 
                      cv.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
```

**What happens:**
- Creates copy of original frame (to preserve original)
- For each valid bounding box:
  - Draws rectangle with configured color and thickness
  - Optionally adds "Motion" label above box

### 7.2 Add Statistics Overlay

**Location**: Line 605-614

```python
if show_statistics:
    cv.putText(output_frame, f'Frame: {frame_count}/{total_frames}', (10, 30), ...)
    cv.putText(output_frame, f'Motion Regions: {len(valid_bboxes)}', (10, 60), ...)
    cv.putText(output_frame, f'Processed: {processed_frame_count}/{total_frames}', (10, 90), ...)
    cv.putText(output_frame, f'Active Tracks: {len(motion_tracks)}', (10, 120), ...)
```

**What happens:**
- Adds text overlays showing:
  - Current frame number
  - Number of detected motion regions
  - Number of processed frames
  - Number of active tracks

### 7.3 Add Method Label

**Location**: Line 615-617

```python
if method_label:
    cv.putText(output_frame, 'Method: Frame Differencing', 
              (10, height - 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, method_label_color, 2)
```
- Adds label showing detection method used

### 7.4 Write Frame to Output Video

**Location**: Line 620-623

```python
io_start = time.time()
out.write(output_frame)
io_time += time.time() - io_start
```
- Writes frame to output video file
- Tracks I/O time for performance statistics

### 7.5 Progress Updates

**Location**: Line 627-630

```python
if frame_count % progress_update_interval == 0:
    progress = (frame_count / total_frames) * 100
    print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames} frames, {processed_frame_count} processed)")
```
- Periodically prints progress
- Shows percentage, frame numbers, and processed count

### 7.6 Final Statistics

**Location**: Line 632-657

```python
cap.release()
out.release()

elapsed_time = time.time() - start_time
io_percentage = (io_time / elapsed_time * 100)
processing_percentage = (processing_time / elapsed_time * 100)

print(f"  Completed! Output saved to: {output_path}")
print(f"  Total time: {elapsed_time:.2f} seconds")
print(f"  ├─ I/O time (read/write): {io_time:.2f}s ({io_percentage:.1f}%)")
print(f"  ├─ Processing time: {processing_time:.2f}s ({processing_percentage:.1f}%)")
```

**What happens:**
- Releases video capture and writer
- Calculates total processing time
- Calculates time breakdown (I/O vs processing)
- Prints comprehensive statistics

---

## 8. Helper Functions

### 8.1 Merge Close Boxes (`merge_close_boxes()`)

**Location**: Line 173-231

#### Purpose
Merges bounding boxes that are close together, likely belonging to the same object.

#### Step 8.1.1: Initialize
```python
merged = []
used = [False] * len(bboxes)
```
- **merged**: List of merged boxes
- **used**: Tracks which boxes have been merged

#### Step 8.1.2: Group Nearby Boxes
```python
for i, bbox1 in enumerate(bboxes):
    if used[i]:
        continue
    
    x1, y1, w1, h1 = bbox1
    cx1 = x1 + w1 // 2  # Center X
    cy1 = y1 + h1 // 2  # Center Y
    
    group = [bbox1]
    used[i] = True
```
- For each unmerged box, starts a new group
- Calculates center coordinates

#### Step 8.1.3: Find Nearby Boxes
```python
for j, bbox2 in enumerate(bboxes[i+1:], start=i+1):
    if used[j]:
        continue
    
    x2, y2, w2, h2 = bbox2
    cx2 = x2 + w2 // 2
    cy2 = y2 + h2 // 2
    
    distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    overlap = not (x1 + w1 < x2 or x2 + w2 < x1 or y1 + h1 < y2 or y2 + h2 < y1)
    
    if distance < merge_threshold or overlap:
        group.append(bbox2)
        used[j] = True
```
- Checks distance between box centers
- Checks if boxes overlap
- If close or overlapping, adds to group

#### Step 8.1.4: Merge Group
```python
if len(group) == 1:
    merged.append(group[0])
else:
    min_x = min(b[0] for b in group)
    min_y = min(b[1] for b in group)
    max_x = max(b[0] + b[2] for b in group)
    max_y = max(b[1] + b[3] for b in group)
    merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
```
- If single box, adds as-is
- If multiple boxes, creates bounding box containing all

---

## 📊 Complete Flow Diagram

```
START
  │
  ├─> main()
  │   ├─> load_config() → Read YAML config
  │   ├─> Find video files
  │   └─> For each video:
  │       └─> process_video()
  │           │
  │           ├─> Initialize
  │           │   ├─> Open video
  │           │   ├─> Get properties (FPS, resolution, etc.)
  │           │   ├─> Create output writer
  │           │   ├─> Read first frame
  │           │   └─> Initialize tracking system
  │           │
  │           └─> MAIN LOOP (for each frame)
  │               │
  │               ├─> Read frame
  │               ├─> Check if should process (frame skip)
  │               │
  │               ├─> IF PROCESSING:
  │               │   ├─> Resize & convert to grayscale
  │               │   ├─> Apply blur
  │               │   ├─> Calculate frame difference
  │               │   │
  │               │   ├─> detect_motion_bboxes_frame_diff()
  │               │   │   ├─> Thresholding (fixed/adaptive)
  │               │   │   ├─> Morphological operations
  │               │   │   ├─> Connected components
  │               │   │   ├─> Find contours
  │               │   │   ├─> Extract bounding boxes
  │               │   │   └─> Merge nearby boxes
  │               │   │
  │               │   ├─> Scale boxes to original resolution
  │               │   │
  │               │   ├─> Temporal tracking
  │               │   │   ├─> match_bboxes() → IoU matching
  │               │   │   ├─> Update existing tracks
  │               │   │   ├─> Create new tracks
  │               │   │   └─> Remove stale tracks
  │               │   │
  │               │   └─> Filter by min_frames
  │               │
  │               ├─> ELSE (skipped frame):
  │               │   └─> Use last valid boxes
  │               │
  │               ├─> Draw bounding boxes
  │               ├─> Add statistics overlay
  │               ├─> Write frame to output
  │               └─> Update previous frame
  │
  └─> END
```

---

## 🔑 Key Concepts Summary

### Frame Differencing
- Compares consecutive frames pixel-by-pixel
- High difference = motion detected
- Fast and efficient

### Adaptive Thresholding
- Automatically adjusts sensitivity based on frame statistics
- Reduces false positives from lighting changes
- Formula: `max(base_threshold, mean + factor * std)`

### Morphological Operations
- **Opening**: Removes noise (erosion + dilation)
- **Closing**: Fills gaps (dilation + erosion)
- Uses elliptical kernels of different sizes

### Temporal Tracking
- Matches boxes across frames using IoU
- Tracks objects over time
- Filters brief false positives

### Minimum Frames Filter
- Requires motion to be detected in N consecutive frames
- Reduces false positives significantly
- Only shows stable detections

---

## 🎯 Performance Optimizations

1. **Frame Skipping**: Processes every Nth frame (configurable)
2. **Resolution Scaling**: Processes at lower resolution, scales boxes back
3. **Gaussian Blur**: Reduces noise, improves detection quality
4. **Efficient Algorithms**: Uses optimized OpenCV functions
5. **Timing Tracking**: Monitors performance for optimization

---

This completes the detailed explanation of the code flow. Each step builds upon the previous one to create a robust motion detection system.

