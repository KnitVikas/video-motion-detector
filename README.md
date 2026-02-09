# Video Motion Detector

A high-performance Python application for detecting and tracking moving objects in video files using **Frame Differencing** algorithm. The tool provides real-time motion detection with configurable parameters, temporal tracking, and comprehensive output visualization.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [How It Works](#how-it-works)
- [Usage Examples](#usage-examples)
- [Performance](#performance)
- [Output](#output)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

---

## ✨ Features

### Core Capabilities
- **Frame Differencing Algorithm**: Fast and efficient motion detection by comparing consecutive frames
- **Adaptive Thresholding**: Automatically adjusts detection sensitivity based on frame statistics
- **Temporal Tracking**: Tracks motion regions across frames using IoU-based matching
- **Configurable Parameters**: Extensive YAML-based configuration for fine-tuning detection
- **Batch Processing**: Process multiple videos automatically from a directory
- **Performance Optimization**: Optional frame resizing and frame skipping for faster processing

### Advanced Features
- **Morphological Operations**: Noise reduction and gap filling for cleaner detection
- **Convex Hull Fitting**: Tighter bounding box fitting for better object shape representation
- **Box Merging**: Intelligently merges nearby bounding boxes belonging to the same object
- **Aspect Ratio Filtering**: Filters out noise regions with extreme aspect ratios
- **Connected Components Filtering**: Removes small noise regions based on area thresholds
- **Progress Tracking**: Real-time progress updates and performance statistics

### Output Features
- **Bounding Box Visualization**: Draws green bounding boxes around detected motion regions
- **Statistics Overlay**: Displays frame count, motion regions count, and active tracks
- **Method Label**: Shows detection method used in the output video
- **High-Quality Output**: Maintains original video resolution and frame rate

---

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- OpenCV (cv2)
- NumPy
- PyYAML

### Install Dependencies

```bash
pip install opencv-python numpy pyyaml
```

Or using conda:

```bash
conda install opencv numpy pyyaml
```

### Verify Installation

```bash
python -c "import cv2, numpy, yaml; print('All dependencies installed successfully!')"
```

---

## 🎯 Quick Start

### 1. Prepare Your Videos

Place your video files in the `videos/` directory (or configure a custom directory in the config file).

Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`, `.flv`

### 2. Configure Settings (Optional)

Edit `motion_detect_config.yaml` to adjust detection parameters. The default settings work well for most scenarios.

### 3. Run Detection

```bash
python detect_motion.py
```

### 4. View Results

Output videos with motion bounding boxes will be saved in the `output_detect_motion/` directory (or your configured output directory).

---

## ⚙️ Configuration

The project uses a YAML configuration file (`motion_detect_config.yaml`) for all settings. Here's an overview of key parameters:

### Video Processing Settings

```yaml
video_settings:
  videos_dir: "videos"           # Input video directory
  output_dir: "output_detect_motion"  # Output directory
  frame_skip: 2                   # Process every Nth frame (1 = all frames)
  resize_width: 1280             # Resize width (None/0 = full resolution)
```

**Performance Tips:**
- `frame_skip: 2` = process every 2nd frame (2x faster)
- `resize_width: 640` = ~4x faster processing with good accuracy
- `resize_width: None` = maximum accuracy, slower processing

### Motion Detection Parameters

```yaml
motion_detection:
  threshold: 15                   # Frame difference threshold (0-255)
  min_area: 100                   # Minimum motion region area (pixels)
  min_frames: 3                   # Minimum consecutive frames for detection
```

**Tuning Guidelines:**
- **Lower threshold (5-15)**: More sensitive, detects small motions, more false positives
- **Medium threshold (20-40)**: Balanced (recommended: 25-30)
- **Higher threshold (50-100)**: Less sensitive, only significant motion, fewer false positives

### Advanced Settings

```yaml
advanced:
  use_adaptive_threshold: true     # Auto-adjust threshold based on frame stats
  adaptive_factor: 1.3             # Sensitivity factor for adaptive threshold
  use_convex_hull: true            # Tighter bounding box fitting
  merge_nearby_boxes: true         # Merge nearby boxes (same object)
  aspect_ratio_filter: 10          # Filter very thin regions (noise)
```

### Morphological Operations

```yaml
morphological:
  kernel_small: 5                  # Noise removal kernel
  kernel_medium: 7                 # Gap filling kernel
  kernel_large: 9                  # Large gap filling kernel
```

### Temporal Tracking

```yaml
tracking:
  iou_threshold: 0.3               # Minimum IoU for box matching
  track_removal_frames: 2          # Remove tracks after N missed frames
```

**See `motion_detect_config.yaml` for complete parameter documentation with recommended values.**

---

## 🔧 How It Works

### Detection Pipeline

1. **Frame Preprocessing**
   - Read video frames
   - Optional resizing for performance
   - Gaussian blur for noise reduction

2. **Frame Differencing**
   - Calculate absolute difference between consecutive frames
   - Apply thresholding (fixed or adaptive)

3. **Morphological Processing**
   - Close gaps within motion regions
   - Remove small noise regions
   - Fill larger gaps if needed

4. **Connected Components Analysis**
   - Identify distinct motion regions
   - Filter by minimum area threshold

5. **Contour Detection & Bounding Boxes**
   - Find contours of motion regions
   - Apply convex hull for tighter fitting (optional)
   - Extract bounding boxes
   - Filter by aspect ratio

6. **Box Merging**
   - Merge nearby boxes likely belonging to same object

7. **Temporal Tracking**
   - Match boxes across frames using IoU
   - Track motion regions over time
   - Filter by minimum consecutive detections

8. **Output Generation**
   - Draw bounding boxes on frames
   - Add statistics overlay
   - Write output video

### Adaptive Thresholding

When `use_adaptive_threshold: true`, the threshold is calculated as:

```
adaptive_threshold = max(base_threshold, mean_diff + adaptive_factor * std_diff)
```

This automatically adjusts sensitivity based on frame statistics, reducing false positives from lighting changes.

---

## 📖 Usage Examples

### Basic Usage

```bash
# Process all videos in default 'videos/' directory
python detect_motion.py
```

### Custom Configuration

```python
from detect_motion import process_video, load_config

# Load custom configuration
config = load_config('custom_config.yaml')

# Process a single video
process_video(
    video_path='path/to/video.mp4',
    output_dir='custom_output',
    config=config
)
```

### Programmatic Usage

```python
import detect_motion as dm

# Load config
config = dm.load_config('motion_detect_config.yaml')

# Process video with custom parameters
dm.process_video(
    video_path='video.mp4',
    output_dir='output',
    min_frames=5,
    frame_skip=1,
    resize_width=640,
    threshold=25,
    use_adaptive_threshold=True,
    config=config
)
```

### Processing Specific Video Formats

Edit `motion_detect_config.yaml`:

```yaml
video_extensions:
  - "*.mp4"
  - "*.avi"
  - "*.mov"
  - "*.mkv"
  - "*.flv"
  - "*.webm"  # Add custom formats
```

---

## ⚡ Performance

### Processing Speed

**Typical performance on modern hardware:**

| Resolution | Frame Skip | Resize Width | Speed (fps) | Notes |
|------------|------------|--------------|-------------|-------|
| 1920x1080  | 1          | None         | ~15-25      | Full accuracy |
| 1920x1080  | 2          | 1280         | ~40-60      | Good balance |
| 1920x1080  | 2          | 640          | ~80-120     | Fast processing |
| 1280x720   | 2          | 640          | ~100-150    | Real-time capable |

### Memory Usage

- **Base**: ~50-100 MB
- **Per video**: ~10-50 MB (depends on resolution)
- **Total**: Typically < 200 MB for batch processing

### Optimization Tips

1. **For Speed:**
   - Increase `frame_skip` to 2 or 3
   - Set `resize_width` to 640 or 1280
   - Disable `use_adaptive_threshold` (slight speedup)

2. **For Accuracy:**
   - Set `frame_skip` to 1
   - Set `resize_width` to None (full resolution)
   - Enable `use_adaptive_threshold`
   - Increase `min_frames` to 4-5

3. **For Small Objects:**
   - Decrease `threshold` to 10-15
   - Decrease `min_area` to 50-100
   - Decrease `min_frames` to 1-2
   - Decrease morphological kernel sizes

---

## 📊 Output

### Output Video

- **Format**: MP4 (H.264 codec)
- **Resolution**: Same as input video
- **Frame Rate**: Same as input video
- **Filename**: `{original_name}_motion_bboxes_framediff.mp4`

### Visual Elements

1. **Green Bounding Boxes**: Detected motion regions
2. **"Motion" Labels**: Text labels above bounding boxes
3. **Statistics Overlay** (top-left):
   - Frame: Current frame / Total frames
   - Motion Regions: Number of detected regions
   - Processed: Processed frames / Total frames
   - Active Tracks: Number of tracked objects
4. **Method Label** (bottom-left): "Method: Frame Differencing"

### Console Output

```
Processing video: videos/sample.mp4
  Method: Frame Differencing
  Frame skip: Processing every 2 frame(s)
  Video properties: 1920x1080, 30 FPS, 3000 frames
  Processing at: 1280x720, output at: 1920x1080
  Progress: 10.0% (300/3000 frames, 150 processed)
  ...
  Completed! Output saved to: output_detect_motion/sample_motion_bboxes_framediff.mp4
  Total time: 45.23 seconds (0m 45.23s)
  ├─ I/O time (read/write): 12.45s (27.5%)
  ├─ Processing time: 30.12s (66.6%)
  └─ Other time: 2.66s (5.9%)
  Processed 1500/3000 frames (frame skip: 2)
  Average per processed frame:
    ├─ Total: 0.030s
    ├─ I/O: 0.008s
    └─ Processing: 0.020s
```

---

## 🔍 Troubleshooting

### Common Issues

#### 1. No Motion Detected

**Symptoms**: Output video has no bounding boxes

**Solutions:**
- Decrease `threshold` (try 10-15)
- Decrease `min_area` (try 50-100)
- Decrease `min_frames` (try 1-2)
- Check if video actually contains motion
- Verify video is not corrupted

#### 2. Too Many False Positives

**Symptoms**: Many bounding boxes on static background

**Solutions:**
- Increase `threshold` (try 30-50)
- Increase `min_area` (try 200-400)
- Increase `min_frames` (try 4-6)
- Enable `use_adaptive_threshold: true`
- Increase `adaptive_factor` (try 1.5-2.0)
- Increase morphological kernel sizes

#### 3. Missing Small Objects

**Symptoms**: Small moving objects not detected

**Solutions:**
- Decrease `threshold` (try 10-15)
- Decrease `min_area` (try 50-100)
- Decrease `min_frames` (try 1-2)
- Decrease morphological kernel sizes
- Process at full resolution (`resize_width: None`)

#### 4. Slow Processing

**Symptoms**: Processing takes too long

**Solutions:**
- Increase `frame_skip` (try 2-3)
- Set `resize_width` to 640 or 1280
- Disable `use_adaptive_threshold` (slight speedup)
- Process videos in smaller batches

#### 5. Video Not Opening

**Symptoms**: "Error: Could not open video"

**Solutions:**
- Verify video file is not corrupted
- Check video codec is supported (H.264 recommended)
- Ensure file path is correct
- Try converting video to MP4 format

#### 6. Out of Memory

**Symptoms**: Memory errors during processing

**Solutions:**
- Process videos one at a time
- Reduce `resize_width` (try 640)
- Increase `frame_skip` (try 3-4)
- Close other applications

---

## 🚧 Future Improvements

### Planned Features

- [ ] **Background Subtraction Integration**: Hybrid detection method combining BG subtraction with frame differencing (see `TODO_HYBRID_IMPLEMENTATION.md`)
- [ ] **Multi-threading**: Parallel processing for batch video processing
- [ ] **GPU Acceleration**: CUDA support for faster processing
- [ ] **Real-time Processing**: Webcam/live stream support
- [ ] **Object Classification**: Classify detected objects (person, vehicle, etc.)
- [ ] **Export Annotations**: Export bounding boxes as JSON/CSV
- [ ] **Web Interface**: Browser-based UI for configuration and processing
- [ ] **Video Stabilization**: Automatic camera shake compensation

### Known Limitations

1. **Camera Motion**: Frame differencing struggles with moving cameras (pan/tilt/zoom)
2. **Lighting Changes**: Sudden lighting changes can cause false positives
3. **Shadows**: Moving shadows may be detected as motion
4. **Static Objects**: Objects that appear/disappear but don't move may not be detected

---

## 📚 Related Documentation

- `motion_detect_config.yaml` - Complete configuration reference
- `COMPARISON_ANALYSIS.md` - Comparison with optical flow method
- `TODO_HYBRID_IMPLEMENTATION.md` - Background subtraction integration plan
- `PARAMETERS_EXPLANATION.md` - Detailed parameter explanations (if available)

---

## 🤝 Contributing

Contributions are welcome! Areas for contribution:

- Performance optimizations
- Additional detection algorithms
- Bug fixes
- Documentation improvements
- Test cases

Please ensure code follows existing style and includes appropriate documentation.

---

## 📝 License

[Specify your license here]

---

## 🙏 Acknowledgments

- OpenCV community for excellent computer vision libraries
- Contributors and users who provide feedback

---

## 📧 Support

For issues, questions, or suggestions:
- Open an issue on the repository
- Check existing documentation
- Review configuration examples

---

## 🎓 Citation

If you use this project in your research, please cite:

```bibtex
@software{video_motion_detector,
  title = {Video Motion Detector: Frame Differencing Based Motion Detection},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/video-motion-detector}
}
```

---

**Last Updated**: 2024

**Version**: 1.0.0

