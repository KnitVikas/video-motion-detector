import numpy as np
import cv2 as cv
import os
import glob
import time
from pathlib import Path

def detect_motion_bboxes(flow, magnitude_threshold=6.0, min_area=200, use_adaptive_threshold=False):
    """
    Detect motion regions from optical flow and return bounding boxes.
    Optimized version with fixed threshold by default to avoid expensive mean/std calculations.
    
    Args:
        flow: Optical flow field (2-channel array with flow vectors)
        magnitude_threshold: Minimum magnitude of flow to consider as motion
        min_area: Minimum area of motion region to draw bounding box
        use_adaptive_threshold: If True, use adaptive thresholding (slower but more robust)
    
    Returns:
        List of bounding boxes [(x, y, w, h), ...]
    """
    # Calculate magnitude of flow vectors
    magnitude, angle = cv.cartToPolar(flow[..., 0], flow[..., 1])
     
    # Apply thresholding
    if use_adaptive_threshold:
        # Calculate statistics of flow magnitude (expensive operation)
        mean_mag = np.mean(magnitude)
        std_mag = np.std(magnitude)
        # Use adaptive threshold: mean + (std * factor) or fixed threshold, whichever is higher
        adaptive_threshold = max(magnitude_threshold, mean_mag + 2.0 * std_mag)
        motion_mask = magnitude > adaptive_threshold
    else:
        # Use fixed threshold (much faster)
        motion_mask = magnitude > magnitude_threshold
    
    # Convert to uint8 for morphological operations
    motion_mask = motion_mask.astype(np.uint8) * 255
    
    # Optimized morphological operations with smaller kernels for speed
    kernel_close = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))  # Reduced from 9x9
    kernel_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))  # Reduced from 7x7
    
    # Close small gaps within motion regions
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_CLOSE, kernel_close)
    # Remove small noise regions
    motion_mask = cv.morphologyEx(motion_mask, cv.MORPH_OPEN, kernel_open)
    
    # Additional filtering: remove very small regions
    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(motion_mask, connectivity=8)
    filtered_mask = np.zeros_like(motion_mask)
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv.CC_STAT_AREA]
        if area > min_area // 2:  # Keep regions that are at least half of min_area
            filtered_mask[labels == i] = 255
    motion_mask = filtered_mask
    
    # Find contours of motion regions
    contours, _ = cv.findContours(motion_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    # Get bounding boxes for contours above minimum area
    bboxes = []
    for contour in contours:
        area = cv.contourArea(contour)
        if area > min_area:
            x, y, w, h = cv.boundingRect(contour)
            # Additional check: aspect ratio to filter out very thin regions (likely noise)
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            if aspect_ratio < 10:  # Filter out very elongated regions
                bboxes.append((x, y, w, h))
    
    return bboxes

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

def process_video(video_path, output_dir='output', min_frames=4, 
                  scale_factor=0.5, frame_skip=1, use_adaptive_threshold=False):
    """
    Process a single video file and detect motion bounding boxes.
    Optimized version with downscaling and frame skipping.
    
    Args:
        video_path: Path to input video file
        output_dir: Directory to save output video
        min_frames: Minimum number of consecutive frames motion must be detected in (default: 4)
        scale_factor: Scale factor for downscaling frames before optical flow (0.5 = half size, 4x faster)
        frame_skip: Process every Nth frame (1 = all frames, 2 = every other frame, etc.)
        use_adaptive_threshold: If True, use adaptive thresholding (slower but more robust)
    """
    start_time = time.time()
    print(f"Processing video: {video_path}")
    print(f"  Optimization settings: scale_factor={scale_factor}, frame_skip={frame_skip}, adaptive_threshold={use_adaptive_threshold}")
    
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
    
    print(f"  Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Calculate downscaled dimensions for optical flow
    flow_width = int(width * scale_factor)
    flow_height = int(height * scale_factor)
    print(f"  Processing at: {flow_width}x{flow_height} (optical flow), output at: {width}x{height}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create output video path
    video_name = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{video_name}_motion_bboxes_optimized.mp4")
    
    # Define codec and create VideoWriter
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Read first frame
    ret, old_frame = cap.read()
    if not ret:
        print(f"Error: Could not read first frame from {video_path}")
        cap.release()
        return
    
    # Downscale for optical flow processing
    old_frame_small = cv.resize(old_frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
    old_gray = cv.cvtColor(old_frame_small, cv.COLOR_BGR2GRAY)
    # Apply Gaussian blur (smaller kernel for smaller image)
    old_gray = cv.GaussianBlur(old_gray, (3, 3), 0)
    
    frame_count = 0
    processed_frame_count = 0
    
    # Optimized parameters for Farneback optical flow - reduced for speed
    flow_params = dict(
        pyr_scale=0.5,
        levels=2,  # Reduced from 3 for speed
        winsize=11,  # Reduced from 15 for speed
        iterations=2,  # Reduced from 3 for speed
        poly_n=5,  # Reduced from 7 for speed
        poly_sigma=1.2,  # Reduced from 1.5
        flags=0
    )
    
    # Motion detection parameters (adjusted for downscaled images)
    magnitude_threshold = 6.0
    min_area = int(200 * scale_factor * scale_factor)  # Scale min_area proportionally
    
    # Temporal filtering: track motion regions across frames
    # Dictionary: track_id -> {'bbox': (x,y,w,h), 'frame_count': int, 'last_seen': int}
    motion_tracks = {}
    next_track_id = 0
    # Map previous frame box indices to track IDs
    prev_box_to_track = {}
    
    # Store all frames for output (since we may skip some)
    frame_buffer = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Skip frames if frame_skip > 1
        if frame_count % frame_skip != 0:
            # Still need to write this frame to output, but without processing
            frame_buffer.append((frame_count, frame.copy(), []))
            continue
        
        processed_frame_count += 1
        
        # Downscale for optical flow processing
        frame_small = cv.resize(frame, (flow_width, flow_height), interpolation=cv.INTER_AREA)
        frame_gray = cv.cvtColor(frame_small, cv.COLOR_BGR2GRAY)
        # Apply Gaussian blur
        frame_gray = cv.GaussianBlur(frame_gray, (3, 3), 0)
        
        # Calculate dense optical flow using Farneback method (on downscaled image)
        flow = cv.calcOpticalFlowFarneback(old_gray, frame_gray, None, **flow_params)
        
        # Detect motion bounding boxes
        current_bboxes = detect_motion_bboxes(flow, 
                                              magnitude_threshold=magnitude_threshold, 
                                              min_area=min_area,
                                              use_adaptive_threshold=use_adaptive_threshold)
        
        # Scale bounding boxes back to original resolution
        scaled_bboxes = []
        for (x, y, w, h) in current_bboxes:
            # Scale coordinates and dimensions back to original size
            x_scaled = int(x / scale_factor)
            y_scaled = int(y / scale_factor)
            w_scaled = int(w / scale_factor)
            h_scaled = int(h / scale_factor)
            scaled_bboxes.append((x_scaled, y_scaled, w_scaled, h_scaled))
        
        current_bboxes = scaled_bboxes
        
        # Match current boxes with previous boxes for temporal tracking
        current_box_to_track = {}
        
        if prev_box_to_track:
            # Match current boxes with previous boxes
            matches = match_bboxes(current_bboxes, 
                                   [motion_tracks[track_id]['bbox'] for track_id in prev_box_to_track.values()],
                                   iou_threshold=0.3)
            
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
        
        # Remove tracks that haven't been seen recently (more than 2 frames ago)
        tracks_to_remove = []
        for track_id, track_info in motion_tracks.items():
            if processed_frame_count - track_info['last_seen'] > 2:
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
        
        # Store frame with bounding boxes for output
        frame_buffer.append((frame_count, frame.copy(), valid_bboxes))
        
        # Update previous frame for optical flow
        old_gray = frame_gray.copy()
        
        # Progress update
        if processed_frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames} frames, {processed_frame_count} processed)")
    
    # Write all frames to output video
    print(f"  Writing {len(frame_buffer)} frames to output video...")
    for frame_num, output_frame, valid_bboxes in frame_buffer:
        # Draw bounding boxes on frame (only for validated motion)
        for (x, y, w, h) in valid_bboxes:
            # Draw rectangle
            cv.rectangle(output_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Add label
            cv.putText(output_frame, 'Motion', (x, y - 10), 
                      cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Add frame counter and statistics
        cv.putText(output_frame, f'Frame: {frame_num}/{total_frames}', 
                  (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv.putText(output_frame, f'Motion Regions: {len(valid_bboxes)}', 
                  (10, 60), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv.putText(output_frame, f'Processed: {processed_frame_count}/{total_frames}', 
                  (10, 90), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Write frame to output video
        out.write(output_frame)
    
    # Release everything
    cap.release()
    out.release()
    
    # Calculate and log processing time
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60
    speedup = total_frames / processed_frame_count if processed_frame_count > 0 else 1
    print(f"  Completed! Output saved to: {output_path}")
    print(f"  Processing time: {elapsed_time:.2f} seconds ({minutes}m {seconds:.2f}s)")
    print(f"  Processed {processed_frame_count}/{total_frames} frames (frame skip: {frame_skip})")
    print(f"  Average: {elapsed_time/processed_frame_count:.3f}s per processed frame\n")

def main():
    """Main function to process all videos in the videos folder."""
    videos_dir = 'videos'
    output_dir = 'output'
    
    # Optimization parameters - adjust these for speed vs quality tradeoff
    SCALE_FACTOR = 0.5  # 0.5 = half size (4x faster), 0.75 = 1.78x faster, 1.0 = no downscaling
    FRAME_SKIP = 1  # 1 = all frames, 2 = every other frame (2x faster), 3 = every 3rd frame (3x faster)
    USE_ADAPTIVE_THRESHOLD = False  # False = faster, True = more robust but slower
    
    # Check if videos directory exists
    if not os.path.exists(videos_dir):
        print(f"Error: Videos directory '{videos_dir}' not found!")
        return
    
    # Find all video files
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(videos_dir, ext)))
        video_files.extend(glob.glob(os.path.join(videos_dir, ext.upper())))
    
    if not video_files:
        print(f"No video files found in '{videos_dir}' directory!")
        return
    
    print(f"Found {len(video_files)} video file(s) to process")
    print(f"Optimization settings: scale_factor={SCALE_FACTOR}, frame_skip={FRAME_SKIP}, adaptive_threshold={USE_ADAPTIVE_THRESHOLD}\n")
    
    # Process each video
    for i, video_path in enumerate(video_files, 1):
        print(f"[{i}/{len(video_files)}]")
        try:
            process_video(video_path, output_dir, 
                        scale_factor=SCALE_FACTOR, 
                        frame_skip=FRAME_SKIP,
                        use_adaptive_threshold=USE_ADAPTIVE_THRESHOLD)
        except Exception as e:
            print(f"Error processing {video_path}: {str(e)}\n")
    
    print("All videos processed!")

if __name__ == "__main__":
    main()

