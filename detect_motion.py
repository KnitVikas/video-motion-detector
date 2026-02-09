import numpy as np
import cv2 as cv
import os
import glob
import time
import yaml
from pathlib import Path

def load_config(config_path='motion_detect_config.yaml'):
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
    
    Returns:
        Dictionary containing configuration parameters
    """
    if not os.path.exists(config_path):
        print(f"Warning: Config file '{config_path}' not found. Using default values.")
        return get_default_config()
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config

def get_default_config():
    """Return default configuration if YAML file is not found."""
    return {
        'video_settings': {
            'videos_dir': 'videos',
            'output_dir': 'output',
            'frame_skip': 2,
            'resize_width': 640
        },
        'motion_detection': {
            'threshold': 30,
            'min_area': 200,
            'min_frames': 4
        },
        'advanced': {
            'use_adaptive_threshold': True,
            'adaptive_factor': 1.5,
            'use_convex_hull': True,
            'contour_epsilon_factor': 0.02,
            'merge_nearby_boxes': True,
            'merge_threshold': 50,
            'aspect_ratio_filter': 10
        },
        'morphological': {
            'kernel_small': 5,
            'kernel_medium': 7,
            'kernel_large': 9
        },
        'tracking': {
            'iou_threshold': 0.3,
            'track_removal_frames': 2
        },
        'preprocessing': {
            'blur_size_resized': 3,
            'blur_size_full': 5
        },
        'filtering': {
            'min_area_ratio': 0.5
        },
        'output': {
            'draw_boxes': True,
            'box_color': [0, 255, 0],
            'box_thickness': 2,
            'show_label': True,
            'show_statistics': True,
            'statistics_color': [255, 255, 255],
            'method_label': True,
            'method_label_color': [255, 255, 0]
        },
        'performance': {
            'progress_update_interval': 30
        }
    }

def detect_motion_bboxes_frame_diff(diff_frame, threshold=30, min_area=200, 
                                    use_adaptive_threshold=True, use_convex_hull=True,
                                    contour_epsilon_factor=0.02, merge_nearby_boxes=True,
                                    adaptive_factor=1.5, merge_threshold=50,
                                    aspect_ratio_filter=10, kernel_small=5, kernel_medium=7,
                                    kernel_large=9, min_area_ratio=0.5,
                                    kernel_small_elem=None, kernel_medium_elem=None, kernel_large_elem=None):
    """
    Detect motion regions from frame difference and return bounding boxes.
    
    Args:
        diff_frame: Absolute difference between two consecutive frames (grayscale)
        threshold: Threshold value for motion detection (or base threshold for adaptive)
        min_area: Minimum area of motion region to draw bounding box
        use_adaptive_threshold: If True, use adaptive thresholding based on difference statistics
        use_convex_hull: If True, use convex hull for tighter fitting
        contour_epsilon_factor: Contour approximation factor (0.01-0.05, lower = tighter)
        merge_nearby_boxes: If True, merge nearby boxes that likely belong to same object
    
    Returns:
        List of bounding boxes [(x, y, w, h), ...]
    """
    # Apply thresholding
    if use_adaptive_threshold:
        # Optimized: Use cv2.meanStdDev for faster statistics calculation
        mean_std = cv.meanStdDev(diff_frame)
        mean_diff = mean_std[0][0]
        std_diff = mean_std[1][0]
        # Use adaptive threshold: mean + (std * factor) or fixed threshold, whichever is higher
        adaptive_threshold = max(threshold, mean_diff + adaptive_factor * std_diff)
        motion_mask = diff_frame > adaptive_threshold
    else:
        # Use fixed threshold
        motion_mask = diff_frame > threshold
    
    # Convert to uint8 for morphological operations
    motion_mask = motion_mask.astype(np.uint8) * 255
    
    # Improved morphological operations to better preserve object shape
    # Optimization: Create kernels only if not provided (backward compatibility)
    if kernel_small_elem is None:
        kernel_small_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_small, kernel_small))
    if kernel_medium_elem is None:
        kernel_medium_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_medium, kernel_medium))
    if kernel_large_elem is None:
        kernel_large_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_large, kernel_large))
    
    # Close small gaps within motion regions
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_medium_elem)
    # Remove small noise regions
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_OPEN, kernel_small_elem)
    # Fill larger gaps if needed
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_large_elem)
    
    # Additional filtering: remove very small regions
    # Optimization: Vectorized filtering using NumPy
    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(motion_mask, connectivity=8)
    min_area_threshold = min_area * min_area_ratio
    if num_labels > 1:
        # Vectorized filtering: find valid labels in one operation
        valid_labels = np.where(stats[1:, cv.CC_STAT_AREA] > min_area_threshold)[0] + 1
        if len(valid_labels) > 0:
            # Use NumPy's isin for faster filtering
            mask = np.isin(labels, valid_labels)
            motion_mask = (mask * 255).astype(np.uint8)
        else:
            motion_mask = np.zeros_like(motion_mask)
    else:
        motion_mask = np.zeros_like(motion_mask)
    
    # Find contours of motion regions
    contours, _ = cv.findContours(motion_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    # Process contours for tighter bounding boxes
    bboxes = []
    for contour in contours:
        area = cv.contourArea(contour)
        if area < min_area:
            continue
        
        # Approximate contour to reduce noise and get smoother shape
        epsilon = contour_epsilon_factor * cv.arcLength(contour, True)
        approx_contour = cv.approxPolyDP(contour, epsilon, True)
        
        # Use convex hull for tighter fitting if enabled
        if use_convex_hull and len(approx_contour) > 2:
            # Convex hull gives tighter fit to the actual object shape
            hull = cv.convexHull(approx_contour)
            x, y, w, h = cv.boundingRect(hull)
        else:
            # Use approximated contour directly
            x, y, w, h = cv.boundingRect(approx_contour)
        
        # Additional check: aspect ratio to filter out very thin regions (likely noise)
        aspect_ratio = max(w, h) / max(min(w, h), 1)
        if aspect_ratio < aspect_ratio_filter:  # Filter out very elongated regions
            bboxes.append((x, y, w, h))
    
    # Merge nearby boxes that likely belong to the same object
    if merge_nearby_boxes and len(bboxes) > 1:
        bboxes = merge_close_boxes(bboxes, merge_threshold=merge_threshold)
    
    return bboxes

def merge_close_boxes(bboxes, merge_threshold=50):
    """
    Merge bounding boxes that are close to each other (likely same object).
    
    Args:
        bboxes: List of bounding boxes [(x, y, w, h), ...]
        merge_threshold: Maximum distance between boxes to merge (in pixels)
    
    Returns:
        List of merged bounding boxes
    """
    if len(bboxes) == 0:
        return []
    
    merged = []
    used = [False] * len(bboxes)
    
    for i, bbox1 in enumerate(bboxes):
        if used[i]:
            continue
        
        x1, y1, w1, h1 = bbox1
        cx1 = x1 + w1 // 2
        cy1 = y1 + h1 // 2
        
        # Find all nearby boxes to merge
        group = [bbox1]
        used[i] = True
        
        for j, bbox2 in enumerate(bboxes[i+1:], start=i+1):
            if used[j]:
                continue
            
            x2, y2, w2, h2 = bbox2
            cx2 = x2 + w2 // 2
            cy2 = y2 + h2 // 2
            
            # Calculate distance between centers
            distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
            
            # Check if boxes overlap or are close
            overlap = not (x1 + w1 < x2 or x2 + w2 < x1 or y1 + h1 < y2 or y2 + h2 < y1)
            
            if distance < merge_threshold or overlap:
                group.append(bbox2)
                used[j] = True
        
        # Merge boxes in the group
        if len(group) == 1:
            merged.append(group[0])
        else:
            # Calculate bounding box that contains all boxes in group
            min_x = min(b[0] for b in group)
            min_y = min(b[1] for b in group)
            max_x = max(b[0] + b[2] for b in group)
            max_y = max(b[1] + b[3] for b in group)
            merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
    
    return merged

def calculate_iou(bbox1, bbox2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        bbox1, bbox2: (x, y, w, h) tuples
    
    Returns:
        IoU value between 0 and 1
    """
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    
    # Calculate intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    inter_area = (xi2 - xi1) * (yi2 - yi1)
    
    # Calculate union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area

def match_bboxes(current_bboxes, previous_bboxes, iou_threshold=0.3):
    """
    Match current bounding boxes with previous ones based on IoU.
    
    Args:
        current_bboxes: List of current frame bounding boxes
        previous_bboxes: List of previous frame bounding boxes
        iou_threshold: Minimum IoU to consider a match
    
    Returns:
        Dictionary mapping current box indices to previous box indices
    """
    matches = {}
    used_prev = set()
    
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
        
        if best_match != -1:
            matches[i] = best_match
            used_prev.add(best_match)
    
    return matches

def process_video(video_path, output_dir='output', min_frames=4, frame_skip=1, 
                  resize_width=None, threshold=30, use_adaptive_threshold=True, config=None):
    """
    Process a single video file and detect motion bounding boxes using frame differencing.
    
    Args:
        video_path: Path to input video file
        output_dir: Directory to save output video
        min_frames: Minimum number of consecutive frames motion must be detected in (default: 4)
        frame_skip: Process every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)
        resize_width: Resize frames to this width for processing (None = no resize, e.g., 640 for faster processing)
        threshold: Threshold value for frame difference (default: 30)
        use_adaptive_threshold: If True, use adaptive thresholding (default: True)
    """
    start_time = time.time()
    print(f"Processing video: {video_path}")
    print(f"  Method: Frame Differencing")
    print(f"  Frame skip: Processing every {frame_skip} frame(s)")
    
    # Open video
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv.CAP_PROP_FPS))
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    
    # Calculate resize dimensions if resize_width is specified
    if resize_width and resize_width > 0:
        # Calculate aspect ratio and new height
        aspect_ratio = height / width
        flow_width = resize_width
        flow_height = int(resize_width * aspect_ratio)
        scale_factor = width / flow_width
        print(f"  Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        print(f"  Processing at: {flow_width}x{flow_height}, output at: {width}x{height}")
    else:
        flow_width = width
        flow_height = height
        scale_factor = 1.0
        print(f"  Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create output video path
    video_name = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{video_name}_motion_bboxes_framediff.mp4")
    
    # Define codec and create VideoWriter
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Read first frame
    ret, old_frame = cap.read()
    if not ret:
        print(f"Error: Could not read first frame from {video_path}")
        cap.release()
        return
    
    # Resize first frame if needed
    if resize_width and resize_width > 0:
        old_frame_small = cv.resize(old_frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
        old_gray = cv.cvtColor(old_frame_small, cv.COLOR_BGR2GRAY)
    else:
        old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)
    
    # Load parameters from config if provided, otherwise use function arguments
    if config:
        motion_cfg = config.get('motion_detection', {})
        advanced_cfg = config.get('advanced', {})
        morphological_cfg = config.get('morphological', {})
        tracking_cfg = config.get('tracking', {})
        preprocessing_cfg = config.get('preprocessing', {})
        filtering_cfg = config.get('filtering', {})
        output_cfg = config.get('output', {})
        performance_cfg = config.get('performance', {})
        
        # Override function arguments with config values
        threshold = motion_cfg.get('threshold', threshold)
        base_min_area = motion_cfg.get('min_area', 200)
        min_frames = motion_cfg.get('min_frames', min_frames)
        use_adaptive_threshold = advanced_cfg.get('use_adaptive_threshold', use_adaptive_threshold)
        adaptive_factor = advanced_cfg.get('adaptive_factor', 1.5)
        use_convex_hull = advanced_cfg.get('use_convex_hull', True)
        contour_epsilon_factor = advanced_cfg.get('contour_epsilon_factor', 0.02)
        merge_nearby_boxes = advanced_cfg.get('merge_nearby_boxes', True)
        merge_threshold = advanced_cfg.get('merge_threshold', 50)
        aspect_ratio_filter = advanced_cfg.get('aspect_ratio_filter', 10)
        kernel_small = morphological_cfg.get('kernel_small', 5)
        kernel_medium = morphological_cfg.get('kernel_medium', 7)
        kernel_large = morphological_cfg.get('kernel_large', 9)
        iou_threshold = tracking_cfg.get('iou_threshold', 0.3)
        track_removal_frames = tracking_cfg.get('track_removal_frames', 2)
        blur_size_resized = preprocessing_cfg.get('blur_size_resized', 3)
        blur_size_full = preprocessing_cfg.get('blur_size_full', 5)
        min_area_ratio = filtering_cfg.get('min_area_ratio', 0.5)
        draw_boxes = output_cfg.get('draw_boxes', True)
        box_color = tuple(output_cfg.get('box_color', [0, 255, 0]))
        box_thickness = output_cfg.get('box_thickness', 2)
        show_label = output_cfg.get('show_label', True)
        show_statistics = output_cfg.get('show_statistics', True)
        statistics_color = tuple(output_cfg.get('statistics_color', [255, 255, 255]))
        method_label = output_cfg.get('method_label', True)
        method_label_color = tuple(output_cfg.get('method_label_color', [255, 255, 0]))
        progress_update_interval = performance_cfg.get('progress_update_interval', 30)
    else:
        # Use defaults if no config provided
        base_min_area = 200
        adaptive_factor = 1.5
        use_convex_hull = True
        contour_epsilon_factor = 0.02
        merge_nearby_boxes = True
        merge_threshold = 50
        aspect_ratio_filter = 10
        kernel_small = 5
        kernel_medium = 7
        kernel_large = 9
        iou_threshold = 0.3
        track_removal_frames = 2
        blur_size_resized = 3
        blur_size_full = 5
        min_area_ratio = 0.5
        draw_boxes = True
        box_color = (0, 255, 0)
        box_thickness = 2
        show_label = True
        show_statistics = True
        statistics_color = (255, 255, 255)
        method_label = True
        method_label_color = (255, 255, 0)
        progress_update_interval = 30
    
    # Apply Gaussian blur to reduce noise
    blur_size = blur_size_resized if resize_width and resize_width > 0 else blur_size_full
    old_gray = cv.GaussianBlur(old_gray, (blur_size, blur_size), 0)
    
    frame_count = 0
    processed_frame_count = 0
    
    # Scale min_area based on resize factor
    if resize_width and resize_width > 0:
        min_area = int(base_min_area * (flow_width / width) * (flow_height / height))
    else:
        min_area = base_min_area
    
    # Optimization: Create morphological kernels once (not every frame)
    kernel_small_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_small, kernel_small))
    kernel_medium_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_medium, kernel_medium))
    kernel_large_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_large, kernel_large))
    
    # Temporal filtering: track motion regions across frames
    # Dictionary: track_id -> {'bbox': (x,y,w,h), 'frame_count': int, 'last_seen': int}
    motion_tracks = {}
    next_track_id = 0
    # Map previous frame box indices to track IDs
    prev_box_to_track = {}
    
    # Track last valid bboxes for skipped frames
    last_valid_bboxes = []
    
    # Timing variables
    io_time = 0.0  # Time spent on I/O operations (reading/writing frames)
    processing_time = 0.0  # Time spent on processing (motion detection, tracking, etc.)
    
    while True:
        # I/O: Read frame
        io_start = time.time()
        ret, frame = cap.read()
        io_time += time.time() - io_start
        if not ret:
            break
        
        # Check if we should process this frame
        should_process = (frame_count % frame_skip == 0) or (frame_count == 0)
        
        if should_process:
            processed_frame_count += 1
            
            # Start processing timer
            proc_start = time.time()
            
            # Resize frame if needed for processing
            if resize_width and resize_width > 0:
                frame_small = cv.resize(frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
                frame_gray = cv.cvtColor(frame_small, cv.COLOR_BGR2GRAY)
            else:
                frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur to reduce noise
            frame_gray = cv.GaussianBlur(frame_gray, (blur_size, blur_size), 0)
            
            # Calculate absolute difference between frames
            diff_frame = cv.absdiff(old_gray, frame_gray)
            
            # Detect motion bounding boxes from frame difference
            # Optimization: Pass pre-created kernels to avoid recreating them every frame
            current_bboxes = detect_motion_bboxes_frame_diff(diff_frame,
                                                             threshold=threshold,
                                                             min_area=min_area,
                                                             use_adaptive_threshold=use_adaptive_threshold,
                                                             use_convex_hull=use_convex_hull,
                                                             contour_epsilon_factor=contour_epsilon_factor,
                                                             merge_nearby_boxes=merge_nearby_boxes,
                                                             adaptive_factor=adaptive_factor,
                                                             merge_threshold=merge_threshold,
                                                             aspect_ratio_filter=aspect_ratio_filter,
                                                             kernel_small=kernel_small,
                                                             kernel_medium=kernel_medium,
                                                             kernel_large=kernel_large,
                                                             min_area_ratio=min_area_ratio,
                                                             kernel_small_elem=kernel_small_elem,
                                                             kernel_medium_elem=kernel_medium_elem,
                                                             kernel_large_elem=kernel_large_elem)
            
            # Scale bounding boxes back to original resolution if resized
            # Optimization: Vectorized scaling using NumPy
            if resize_width and resize_width > 0 and len(current_bboxes) > 0:
                bboxes_array = np.array(current_bboxes, dtype=np.float32)
                bboxes_array *= scale_factor
                current_bboxes = bboxes_array.astype(np.int32).tolist()
            
            # Match current boxes with previous boxes for temporal tracking
            current_box_to_track = {}
            
            if prev_box_to_track:
                # Optimization: Create previous boxes list once
                prev_track_ids_list = list(prev_box_to_track.values())
                prev_bboxes_list = [motion_tracks[track_id]['bbox'] for track_id in prev_track_ids_list]
                
                # Match current boxes with previous boxes
                matches = match_bboxes(current_bboxes, prev_bboxes_list, iou_threshold=iou_threshold)
                
                # Update existing tracks
                for curr_idx, prev_idx in matches.items():
                    # Optimization: Direct access using cached list
                    if prev_idx < len(prev_track_ids_list):
                        track_id = prev_track_ids_list[prev_idx]
                        # Update track
                        motion_tracks[track_id]['bbox'] = current_bboxes[curr_idx]
                        motion_tracks[track_id]['frame_count'] += 1
                        motion_tracks[track_id]['last_seen'] = processed_frame_count
                        current_box_to_track[curr_idx] = track_id
                
                # Create new tracks for unmatched boxes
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
            else:
                # First frame: create tracks for all boxes
                for i, bbox in enumerate(current_bboxes):
                    motion_tracks[next_track_id] = {
                        'bbox': bbox,
                        'frame_count': 1,
                        'last_seen': processed_frame_count
                    }
                    current_box_to_track[i] = next_track_id
                    next_track_id += 1
            
            # Remove tracks that haven't been seen recently
            # Optimization: Single-pass dictionary comprehension
            motion_tracks = {
                track_id: track_info 
                for track_id, track_info in motion_tracks.items()
                if processed_frame_count - track_info['last_seen'] <= track_removal_frames
            }
            
            # Filter: only show boxes that have been detected in at least min_frames frames
            # Optimization: List comprehension for faster creation
            valid_bboxes = [
                track_info['bbox'] 
                for track_info in motion_tracks.values()
                if track_info['frame_count'] >= min_frames and track_info['last_seen'] == processed_frame_count
            ]
            
            # Update mapping for next iteration
            prev_box_to_track = current_box_to_track
            last_valid_bboxes = valid_bboxes.copy()
            
            # Update previous frame for frame differencing
            old_gray = frame_gray.copy()
            
            # End processing timer
            processing_time += time.time() - proc_start
        else:
            # For skipped frames, use the last valid bboxes
            valid_bboxes = last_valid_bboxes.copy()
        
        # Draw bounding boxes on frame (only for validated motion)
        # I/O: Drawing operations (considered part of processing for timing)
        draw_start = time.time()
        # Optimization: Only copy frame if we need to modify it
        if draw_boxes or show_statistics or method_label:
            output_frame = frame.copy()
        else:
            output_frame = frame
        if draw_boxes:
            for (x, y, w, h) in valid_bboxes:
                # Draw rectangle
                cv.rectangle(output_frame, (x, y), (x + w, y + h), box_color, box_thickness)
                # Add label
                if show_label:
                    cv.putText(output_frame, 'Motion', (x, y - 10), 
                              cv.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
        
        # Add frame counter and statistics
        if show_statistics:
            cv.putText(output_frame, f'Frame: {frame_count}/{total_frames}', 
                      (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, statistics_color, 2)
            cv.putText(output_frame, f'Motion Regions: {len(valid_bboxes)}', 
                      (10, 60), cv.FONT_HERSHEY_SIMPLEX, 1, statistics_color, 2)
            cv.putText(output_frame, f'Processed: {processed_frame_count}/{total_frames}', 
                      (10, 90), cv.FONT_HERSHEY_SIMPLEX, 1, statistics_color, 2)
            cv.putText(output_frame, f'Active Tracks: {len(motion_tracks)}', 
                      (10, 120), cv.FONT_HERSHEY_SIMPLEX, 1, statistics_color, 2)
        if method_label:
            cv.putText(output_frame, 'Method: Frame Differencing', 
                      (10, height - 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, method_label_color, 2)
        processing_time += time.time() - draw_start
        
        # I/O: Write frame to output video
        io_start = time.time()
        out.write(output_frame)
        io_time += time.time() - io_start
        
        frame_count += 1
        
        # Progress update
        if frame_count % progress_update_interval == 0:
            progress = (frame_count / total_frames) * 100
            print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames} frames, {processed_frame_count} processed)")
    
    # Release everything
    cap.release()
    out.release()
    
    # Calculate and log processing time
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60
    
    # Calculate percentages
    io_percentage = (io_time / elapsed_time * 100) if elapsed_time > 0 else 0
    processing_percentage = (processing_time / elapsed_time * 100) if elapsed_time > 0 else 0
    other_time = elapsed_time - io_time - processing_time
    other_percentage = (other_time / elapsed_time * 100) if elapsed_time > 0 else 0
    
    print(f"  Completed! Output saved to: {output_path}")
    print(f"  Total time: {elapsed_time:.2f} seconds ({minutes}m {seconds:.2f}s)")
    print(f"  ├─ I/O time (read/write): {io_time:.2f}s ({io_percentage:.1f}%)")
    print(f"  ├─ Processing time: {processing_time:.2f}s ({processing_percentage:.1f}%)")
    print(f"  └─ Other time: {other_time:.2f}s ({other_percentage:.1f}%)")
    print(f"  Processed {processed_frame_count}/{total_frames} frames (frame skip: {frame_skip})")
    if processed_frame_count > 0:
        print(f"  Average per processed frame:")
        print(f"    ├─ Total: {elapsed_time/processed_frame_count:.3f}s")
        print(f"    ├─ I/O: {io_time/processed_frame_count:.3f}s")
        print(f"    └─ Processing: {processing_time/processed_frame_count:.3f}s\n")

def main():
    """Main function to process all videos in the videos folder."""
    # Load configuration from YAML file
    config = load_config('motion_detect_config.yaml')
    
    # Get video settings from config
    video_settings = config.get('video_settings', {})
    videos_dir = video_settings.get('videos_dir', 'videos')
    output_dir = video_settings.get('output_dir', 'output')
    frame_skip = video_settings.get('frame_skip', 2)
    resize_width = video_settings.get('resize_width', None)
    if resize_width == 0:
        resize_width = None
    
    # Get motion detection settings
    motion_detection = config.get('motion_detection', {})
    threshold = motion_detection.get('threshold', 30)
    min_frames = motion_detection.get('min_frames', 4)
    use_adaptive_threshold = config.get('advanced', {}).get('use_adaptive_threshold', True)
    
    # Get video extensions from config
    video_extensions = config.get('video_extensions', ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv'])
    
    # Check if videos directory exists
    if not os.path.exists(videos_dir):
        print(f"Error: Videos directory '{videos_dir}' not found!")
        return
    
    # Find all video files
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(videos_dir, ext)))
        video_files.extend(glob.glob(os.path.join(videos_dir, ext.upper())))
    
    if not video_files:
        print(f"No video files found in '{videos_dir}' directory!")
        return
    
    print(f"Found {len(video_files)} video file(s) to process")
    print(f"Configuration loaded from motion_detect_config.yaml")
    print(f"  frame_skip={frame_skip}, resize_width={resize_width}, threshold={threshold}")
    print(f"  min_frames={min_frames}, use_adaptive_threshold={use_adaptive_threshold}\n")
    

    t3 = time.time()
    # Process each video
    for i, video_path in enumerate(video_files, 1):
        print(f"[{i}/{len(video_files)}]")
        try:
            t1 = time.time()
            process_video(video_path, output_dir, 
                        frame_skip=frame_skip, 
                        resize_width=resize_width,
                        threshold=threshold,
                        min_frames=min_frames,
                        use_adaptive_threshold=use_adaptive_threshold,
                        config=config)
            t2 = time.time()
            print(f"Time taken to process video {video_path}: {t2 - t1:.2f} seconds")

        except Exception as e:
            print(f"Error processing {video_path}: {str(e)}\n")
    t4 = time.time()
    print(f"Time taken to process all videos: {t4 - t3:.2f} seconds")
    print(f"Time taken per video: {(t4 - t3) / len(video_files):.2f} seconds for {len(video_files)} videos", f"Average fps: {len(video_files) / (t4 - t3):.2f} fps")
   
    print("All videos processed!")

if __name__ == "__main__":
    main()

