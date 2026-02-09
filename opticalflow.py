import numpy as np
import cv2 as cv
import os
import glob
import time
import yaml
from pathlib import Path

def load_config(config_path='opticalflow_config.yaml'):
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
            'adaptive_factor': 2.0,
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
        'optical_flow': {
            'pyr_scale': 0.5,
            'levels': 3,
            'winsize': 15,
            'iterations': 3,
            'poly_n': 7,
            'poly_sigma': 1.5,
            'magnitude_threshold': 6.0,
            'adaptive_factor': 2.0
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

def detect_motion_bboxes(flow, magnitude_threshold=6.0, min_area=100, use_adaptive_threshold=True, 
                         use_convex_hull=True, contour_epsilon_factor=0.02, merge_nearby_boxes=True,
                         adaptive_factor=2.0, merge_threshold=50, aspect_ratio_filter=10,
                         kernel_small=5, kernel_medium=7, kernel_large=9, min_area_ratio=0.5):
    """
    Detect motion regions from optical flow and return bounding boxes.
    Improved version with tighter bounding boxes around moving objects.
    
    Args:
        flow: Optical flow field (2-channel array with flow vectors)
        magnitude_threshold: Minimum magnitude of flow to consider as motion (or base threshold for adaptive)
        min_area: Minimum area of motion region to draw bounding box
        use_adaptive_threshold: If True, use adaptive thresholding based on flow statistics
        use_convex_hull: If True, use convex hull for tighter fitting (default: True)
        contour_epsilon_factor: Contour approximation factor (0.01-0.05, lower = tighter) (default: 0.02)
        merge_nearby_boxes: If True, merge nearby boxes that likely belong to same object (default: True)
    
    Returns:
        List of bounding boxes [(x, y, w, h), ...]
    """
    # Calculate magnitude of flow vectors
    magnitude, angle = cv.cartToPolar(flow[..., 0], flow[..., 1])
     
    # Apply adaptive thresholding to reduce sensitivity to lighting changes
    if use_adaptive_threshold:
        # Calculate statistics of flow magnitude
        mean_mag = np.mean(magnitude)
        std_mag = np.std(magnitude)
        # Use adaptive threshold: mean + (std * factor) or fixed threshold, whichever is higher
        adaptive_threshold = max(magnitude_threshold, mean_mag + adaptive_factor * std_mag)
        motion_mask = magnitude > adaptive_threshold
    else:
        # Use fixed threshold
        motion_mask = magnitude > magnitude_threshold
    
    # Convert to uint8 for morphological operations
    motion_mask = motion_mask.astype(np.uint8) * 255
    
    # Improved morphological operations to better preserve object shape
    # Use smaller kernels first to preserve details, then larger ones to fill gaps
    kernel_small_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_small, kernel_small))
    kernel_medium_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_medium, kernel_medium))
    kernel_large_elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_large, kernel_large))
    
    # First, close small gaps within motion regions (preserves object shape better)
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_medium_elem)
    # Remove small noise regions
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_OPEN, kernel_small_elem)
    # Fill larger gaps if needed
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_large_elem)
    
    # Additional filtering: remove very small regions
    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(motion_mask, connectivity=8)
    filtered_mask = np.zeros_like(motion_mask)
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv.CC_STAT_AREA]
        if area > min_area * min_area_ratio:  # Keep regions based on min_area_ratio
            filtered_mask[labels == i] = 255
    motion_mask = filtered_mask
    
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

def process_video(video_path, output_dir='output', min_frames=4, frame_skip=1, resize_width=None, config=None):
    """
    Process a single video file and detect motion bounding boxes.
    
    Args:
        video_path: Path to input video file
        output_dir: Directory to save output video
        min_frames: Minimum number of consecutive frames motion must be detected in (default: 4)
        frame_skip: Process every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)
        resize_width: Resize frames to this width for processing (None = no resize, e.g., 640 for faster processing)
    """
    start_time = time.time()
    print(f"Processing video: {video_path}")
    
    # Load parameters from config if provided, otherwise use function arguments
    if config:
        video_cfg = config.get('video_settings', {})
        motion_cfg = config.get('motion_detection', {})
        advanced_cfg = config.get('advanced', {})
        morphological_cfg = config.get('morphological', {})
        tracking_cfg = config.get('tracking', {})
        preprocessing_cfg = config.get('preprocessing', {})
        filtering_cfg = config.get('filtering', {})
        optical_flow_cfg = config.get('optical_flow', {})
        output_cfg = config.get('output', {})
        performance_cfg = config.get('performance', {})
        
        # Override function arguments with config values
        output_dir = video_cfg.get('output_dir', output_dir)
        frame_skip = video_cfg.get('frame_skip', frame_skip)
        resize_width = video_cfg.get('resize_width', resize_width)
        
        min_frames = motion_cfg.get('min_frames', min_frames)
        base_min_area = motion_cfg.get('min_area', 200)
        
        use_adaptive_threshold = advanced_cfg.get('use_adaptive_threshold', True)
        adaptive_factor = advanced_cfg.get('adaptive_factor', 2.0)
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
        
        # Optical flow parameters
        pyr_scale = optical_flow_cfg.get('pyr_scale', 0.5)
        levels = optical_flow_cfg.get('levels', 3)
        winsize = optical_flow_cfg.get('winsize', 15)
        iterations = optical_flow_cfg.get('iterations', 3)
        poly_n = optical_flow_cfg.get('poly_n', 7)
        poly_sigma = optical_flow_cfg.get('poly_sigma', 1.5)
        magnitude_threshold = optical_flow_cfg.get('magnitude_threshold', 6.0)
        optical_adaptive_factor = optical_flow_cfg.get('adaptive_factor', 2.0)
        
        draw_boxes = output_cfg.get('draw_boxes', True)
        box_color = output_cfg.get('box_color', [0, 255, 0])
        box_thickness = output_cfg.get('box_thickness', 2)
        show_label = output_cfg.get('show_label', True)
        show_statistics = output_cfg.get('show_statistics', True)
        statistics_color = output_cfg.get('statistics_color', [255, 255, 255])
        method_label = output_cfg.get('method_label', True)
        method_label_color = output_cfg.get('method_label_color', [255, 255, 0])
        
        progress_update_interval = performance_cfg.get('progress_update_interval', 30)
    else:
        # Use default values if no config
        base_min_area = 200
        use_adaptive_threshold = True
        adaptive_factor = 2.0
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
        pyr_scale = 0.5
        levels = 3
        winsize = 15
        iterations = 3
        poly_n = 7
        poly_sigma = 1.5
        magnitude_threshold = 6.0
        optical_adaptive_factor = 2.0
        draw_boxes = True
        box_color = [0, 255, 0]
        box_thickness = 2
        show_label = True
        show_statistics = True
        statistics_color = [255, 255, 255]
        method_label = True
        method_label_color = [255, 255, 0]
        progress_update_interval = 30
    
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
        print(f"  Processing at: {flow_width}x{flow_height} (optical flow), output at: {width}x{height}")
    else:
        flow_width = width
        flow_height = height
        scale_factor = 1.0
        print(f"  Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create output video path
    video_name = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{video_name}_motion_bboxes.mp4")
    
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
    
    # Apply Gaussian blur to reduce sensitivity to lighting changes and noise
    blur_size = blur_size_resized if resize_width and resize_width > 0 else blur_size_full
    old_gray = cv.GaussianBlur(old_gray, (blur_size, blur_size), 0)
    
    frame_count = 0
    
    # Parameters for Farneback optical flow - from config
    flow_params = dict(
        pyr_scale=pyr_scale,
        levels=levels,
        winsize=winsize,
        iterations=iterations,
        poly_n=poly_n,
        poly_sigma=poly_sigma,
        flags=0
    )
    
    # Scale min_area based on resize factor
    if resize_width and resize_width > 0:
        min_area = int(base_min_area * (flow_width / width) * (flow_height / height))
    else:
        min_area = base_min_area
    
    # Temporal filtering: track motion regions across frames
    # Dictionary: track_id -> {'bbox': (x,y,w,h), 'frame_count': int, 'last_seen': int}
    motion_tracks = {}
    next_track_id = 0
    # Map previous frame box indices to track IDs
    prev_box_to_track = {}
    
    # Track last valid bboxes for skipped frames
    last_valid_bboxes = []
    processed_frame_count = 0
    
    # Timing accumulators
    io_read_time = 0.0
    io_write_time = 0.0
    processing_time = 0.0
    optical_flow_time = 0.0
    motion_detection_time = 0.0
    tracking_time = 0.0
    drawing_time = 0.0
    
    while True:
        # Time frame reading (I/O)
        io_start = time.time()
        ret, frame = cap.read()
        io_read_time += time.time() - io_start
        
        if not ret:
            break
        
        # Check if we should process this frame
        should_process = (frame_count % frame_skip == 0) or (frame_count == 0)
        
        if should_process:
            # Start processing timer
            processing_start = time.time()
            processed_frame_count += 1
            
            # Resize frame if needed for processing
            if resize_width and resize_width > 0:
                frame_small = cv.resize(frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
                frame_gray = cv.cvtColor(frame_small, cv.COLOR_BGR2GRAY)
            else:
                frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur to reduce sensitivity to lighting changes and noise
            blur_size = blur_size_resized if resize_width and resize_width > 0 else blur_size_full
            frame_gray = cv.GaussianBlur(frame_gray, (blur_size, blur_size), 0)
            
            # Calculate dense optical flow using Farneback method
            of_start = time.time()
            flow = cv.calcOpticalFlowFarneback(old_gray, frame_gray, None, **flow_params)
            optical_flow_time += time.time() - of_start
            
            # Detect motion bounding boxes with parameters from config
            md_start = time.time()
            current_bboxes = detect_motion_bboxes(flow, 
                                                  magnitude_threshold=magnitude_threshold, 
                                                  min_area=min_area,
                                                  use_adaptive_threshold=use_adaptive_threshold,
                                                  use_convex_hull=use_convex_hull,
                                                  contour_epsilon_factor=contour_epsilon_factor,
                                                  merge_nearby_boxes=merge_nearby_boxes,
                                                  adaptive_factor=optical_adaptive_factor,
                                                  merge_threshold=merge_threshold,
                                                  aspect_ratio_filter=aspect_ratio_filter,
                                                  kernel_small=kernel_small,
                                                  kernel_medium=kernel_medium,
                                                  kernel_large=kernel_large,
                                                  min_area_ratio=min_area_ratio)
            motion_detection_time += time.time() - md_start
            
            # Scale bounding boxes back to original resolution if resized
            if resize_width and resize_width > 0:
                scaled_bboxes = []
                for (x, y, w, h) in current_bboxes:
                    x_scaled = int(x * scale_factor)
                    y_scaled = int(y * scale_factor)
                    w_scaled = int(w * scale_factor)
                    h_scaled = int(h * scale_factor)
                    scaled_bboxes.append((x_scaled, y_scaled, w_scaled, h_scaled))
                current_bboxes = scaled_bboxes
            
            # Match current boxes with previous boxes for temporal tracking
            track_start = time.time()
            current_box_to_track = {}
            
            if prev_box_to_track:
                # Match current boxes with previous boxes
                matches = match_bboxes(current_bboxes, 
                                       [motion_tracks[track_id]['bbox'] for track_id in prev_box_to_track.values()],
                                       iou_threshold=iou_threshold)
                
                # Update existing tracks
                for curr_idx, prev_idx in matches.items():
                    # Get the track_id from previous frame mapping
                    prev_track_ids = list(prev_box_to_track.values())
                    if prev_idx < len(prev_track_ids):
                        track_id = prev_track_ids[prev_idx]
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
            tracks_to_remove = []
            for track_id, track_info in motion_tracks.items():
                if processed_frame_count - track_info['last_seen'] > track_removal_frames:
                    tracks_to_remove.append(track_id)
            for track_id in tracks_to_remove:
                del motion_tracks[track_id]
            
            # Filter: only show boxes that have been detected in at least min_frames frames
            valid_bboxes = []
            for track_id, track_info in motion_tracks.items():
                if track_info['frame_count'] >= min_frames and track_info['last_seen'] == processed_frame_count:
                    valid_bboxes.append(track_info['bbox'])
            
            # Update mapping for next iteration
            prev_box_to_track = current_box_to_track
            last_valid_bboxes = valid_bboxes.copy()
            
            # Update previous frame for optical flow
            old_gray = frame_gray.copy()
            
            tracking_time += time.time() - track_start
            processing_time += time.time() - processing_start
        else:
            # For skipped frames, use the last valid bboxes
            valid_bboxes = last_valid_bboxes.copy()
        
        # Draw bounding boxes on frame (only for validated motion)
        draw_start = time.time()
        output_frame = frame.copy()
        if draw_boxes:
            for (x, y, w, h) in valid_bboxes:
                # Draw rectangle
                cv.rectangle(output_frame, (x, y), (x + w, y + h), tuple(box_color), box_thickness)
                # Add label
                if show_label:
                    cv.putText(output_frame, 'Motion', (x, y - 10), 
                              cv.FONT_HERSHEY_SIMPLEX, 0.5, tuple(box_color), 2)
        
        # Add frame counter and statistics
        if show_statistics:
            cv.putText(output_frame, f'Frame: {frame_count}/{total_frames}', 
                      (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, tuple(statistics_color), 2)
            cv.putText(output_frame, f'Motion Regions (validated): {len(valid_bboxes)}', 
                      (10, 60), cv.FONT_HERSHEY_SIMPLEX, 1, tuple(statistics_color), 2)
            cv.putText(output_frame, f'Processed: {processed_frame_count}/{total_frames}', 
                      (10, 90), cv.FONT_HERSHEY_SIMPLEX, 1, tuple(statistics_color), 2)
            cv.putText(output_frame, f'Active Tracks: {len(motion_tracks)}', 
                      (10, 120), cv.FONT_HERSHEY_SIMPLEX, 1, tuple(statistics_color), 2)
        
        if method_label:
            cv.putText(output_frame, 'Method: Optical Flow', 
                      (10, height - 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, tuple(method_label_color), 2)
        drawing_time += time.time() - draw_start
        
        # Write frame to output video (I/O)
        io_write_start = time.time()
        out.write(output_frame)
        io_write_time += time.time() - io_write_start
        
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
    io_total_time = io_read_time + io_write_time
    io_percentage = (io_total_time / elapsed_time * 100) if elapsed_time > 0 else 0
    processing_percentage = (processing_time / elapsed_time * 100) if elapsed_time > 0 else 0
    
    print(f"  Completed! Output saved to: {output_path}")
    print(f"  ========================================")
    print(f"  Total Processing Time: {elapsed_time:.2f} seconds ({minutes}m {seconds:.2f}s)")
    print(f"  ========================================")
    print(f"  I/O Time Breakdown:")
    print(f"    - Frame Reading: {io_read_time:.2f}s ({io_read_time/elapsed_time*100:.1f}%)")
    print(f"    - Frame Writing: {io_write_time:.2f}s ({io_write_time/elapsed_time*100:.1f}%)")
    print(f"    - Total I/O: {io_total_time:.2f}s ({io_percentage:.1f}%)")
    print(f"  Processing Time Breakdown:")
    print(f"    - Optical Flow Calculation: {optical_flow_time:.2f}s ({optical_flow_time/elapsed_time*100:.1f}%)")
    print(f"    - Motion Detection: {motion_detection_time:.2f}s ({motion_detection_time/elapsed_time*100:.1f}%)")
    print(f"    - Tracking: {tracking_time:.2f}s ({tracking_time/elapsed_time*100:.1f}%)")
    print(f"    - Drawing/Rendering: {drawing_time:.2f}s ({drawing_time/elapsed_time*100:.1f}%)")
    print(f"    - Total Processing: {processing_time:.2f}s ({processing_percentage:.1f}%)")
    print(f"  ========================================")
    print(f"  Processed {processed_frame_count}/{total_frames} frames (frame skip: {frame_skip})")
    if processed_frame_count > 0:
        print(f"  Average per processed frame:")
        print(f"    - Total: {elapsed_time/processed_frame_count:.3f}s")
        print(f"    - I/O: {io_total_time/processed_frame_count:.3f}s")
        print(f"    - Processing: {processing_time/processed_frame_count:.3f}s")
        print(f"    - Optical Flow: {optical_flow_time/processed_frame_count:.3f}s")
        print(f"    - Motion Detection: {motion_detection_time/processed_frame_count:.3f}s")
    print()

def main():
    """Main function to process all videos in the videos folder."""
    # Load configuration
    config = load_config()
    if config is None:
        config = get_default_config()
        print("Using default configuration.")
    else:
        print("Config loaded successfully!")
    
    # Extract parameters from config
    video_settings = config.get('video_settings', {})
    motion_detection_settings = config.get('motion_detection', {})
    advanced_settings = config.get('advanced', {})
    optical_flow_settings = config.get('optical_flow', {})
    performance_settings = config.get('performance', {})
    video_extensions = config.get('video_extensions', [])
    
    videos_dir = video_settings.get('videos_dir', 'videos')
    output_dir = video_settings.get('output_dir', 'output')
    frame_skip = video_settings.get('frame_skip', 2)
    resize_width = video_settings.get('resize_width', 640)
    magnitude_threshold = optical_flow_settings.get('magnitude_threshold', 6.0)
    use_adaptive_threshold = advanced_settings.get('use_adaptive_threshold', True)
    progress_update_interval = performance_settings.get('progress_update_interval', 30)
    
    print(f"Threshold: {magnitude_threshold}")
    print(f"Frame skip: {frame_skip}")
    print(f"Adaptive factor: {optical_flow_settings.get('adaptive_factor', 2.0)}\n")
    
    # Check if videos directory exists
    if not os.path.exists(videos_dir):
        print(f"Error: Videos directory '{videos_dir}' not found!")
        return
    
    # Find all video files
    if not video_extensions:
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv']
    
    video_files = []
    for ext in video_extensions:
        # Remove asterisk if present
        ext_clean = ext.replace('*.', '')
        video_files.extend(glob.glob(os.path.join(videos_dir, f"*.{ext_clean}")))
        video_files.extend(glob.glob(os.path.join(videos_dir, f"*.{ext_clean.upper()}")))
    
    if not video_files:
        print(f"No video files found in '{videos_dir}' directory!")
        return
    
    print(f"Found {len(video_files)} video file(s) to process\n")
    
    # Process each video
    for i, video_path in enumerate(video_files, 1):
        print(f"[{i}/{len(video_files)}]")
        try:
            process_video(video_path, output_dir, frame_skip=frame_skip, resize_width=resize_width, config=config)
        except Exception as e:
            print(f"Error processing {video_path}: {str(e)}\n")
    
    print("All videos processed!")

if __name__ == "__main__":
    main()
