# TODO: Hybrid Background Subtraction + Frame Differencing Implementation

## Overview
This document outlines the implementation plan for combining Background Subtraction with the existing Frame Differencing method to improve motion detection accuracy and reduce false positives.

---

## Phase 1: Configuration Setup

### 1.1 Add Hybrid Detection Configuration
- [ ] Add `hybrid_detection` section to `motion_detect_config.yaml`
  - [ ] `enable_background_subtraction`: boolean flag to enable/disable hybrid mode
  - [ ] `combination_method`: string ("intersection", "union", "weighted", "filter")
  - [ ] `bg_weight`: float (0.0-1.0) for weighted combination method
  - [ ] `fd_weight`: float (0.0-1.0) for weighted combination method

### 1.2 Add Background Subtraction Configuration
- [ ] Add `background_subtraction` section to `motion_detect_config.yaml`
  - [ ] `algorithm`: string ("MOG2" or "KNN")
  - [ ] `history`: integer (number of frames for background model, default: 500)
  - [ ] `var_threshold`: float (sensitivity threshold, default: 16 for MOG2, 400 for KNN)
  - [ ] `detect_shadows`: boolean (enable shadow detection, default: true)
  - [ ] `learning_rate`: float (-1 for auto, 0-1 for manual, default: -1)
  - [ ] `background_init_frames`: integer (frames to build initial model, default: 30)

### 1.3 Update Default Configuration
- [ ] Update `get_default_config()` function in `detect_motion.py`
  - [ ] Add default values for `hybrid_detection` section
  - [ ] Add default values for `background_subtraction` section

---

## Phase 2: Core Function Implementation

### 2.1 Background Subtractor Initialization Function
- [ ] Create `create_background_subtractor()` function
  - [ ] Accept parameters: algorithm, history, var_threshold, detect_shadows, learning_rate
  - [ ] Support MOG2 algorithm initialization
  - [ ] Support KNN algorithm initialization
  - [ ] Set learning rate if provided (>= 0)
  - [ ] Return configured background subtractor object
  - [ ] Add error handling for invalid algorithm names

### 2.2 Background Subtraction Mask Processing Function
- [ ] Create `process_background_subtraction()` function
  - [ ] Accept parameters: frame, bg_subtractor, remove_shadows flag
  - [ ] Apply background subtractor to frame
  - [ ] Optionally remove shadow pixels (value 127/128) if `remove_shadows=True`
  - [ ] Return foreground mask (binary or grayscale)
  - [ ] Handle edge cases (empty frames, None inputs)

### 2.3 Mask Combination Functions
- [ ] Create `combine_masks_intersection()` function
  - [ ] Accept two masks (bg_mask, fd_mask)
  - [ ] Perform bitwise AND operation
  - [ ] Return combined mask
  - [ ] Add validation for mask dimensions matching

- [ ] Create `combine_masks_union()` function
  - [ ] Accept two masks (bg_mask, fd_mask)
  - [ ] Perform bitwise OR operation
  - [ ] Return combined mask
  - [ ] Add validation for mask dimensions matching

- [ ] Create `combine_masks_weighted()` function
  - [ ] Accept two masks and weights (bg_mask, fd_mask, bg_weight, fd_weight)
  - [ ] Normalize masks to 0-1 range
  - [ ] Apply weighted combination: `combined = bg_weight * bg_mask + fd_weight * fd_mask`
  - [ ] Threshold result (default: 0.5)
  - [ ] Return binary combined mask
  - [ ] Validate weights sum to 1.0 (or normalize automatically)

- [ ] Create `combine_masks_filter()` function (Recommended)
  - [ ] Accept bg_mask and fd_mask
  - [ ] Filter frame diff mask using background subtraction mask
  - [ ] Remove shadow pixels from bg_mask (threshold > 200)
  - [ ] Apply bitwise AND: `filtered_fd = fd_mask AND bg_mask`
  - [ ] Return filtered mask

### 2.4 Unified Mask Combination Function
- [ ] Create `combine_detection_masks()` function
  - [ ] Accept parameters: bg_mask, fd_mask, combination_method, weights (optional)
  - [ ] Route to appropriate combination function based on method
  - [ ] Support: "intersection", "union", "weighted", "filter"
  - [ ] Return combined mask
  - [ ] Add error handling for invalid combination methods

---

## Phase 3: Integration with Existing Code

### 3.1 Update `process_video()` Function - Initialization
- [ ] Load hybrid detection configuration from config
  - [ ] Read `enable_background_subtraction` flag
  - [ ] Read `combination_method` setting
  - [ ] Read background subtraction parameters

- [ ] Initialize background subtractor (if enabled)
  - [ ] Call `create_background_subtractor()` with config parameters
  - [ ] Store subtractor in variable for frame processing
  - [ ] Add initialization counter for background model building

- [ ] Add background initialization phase
  - [ ] Skip detection for first N frames (background_init_frames)
  - [ ] Only apply background subtractor to build model
  - [ ] Track initialization progress
  - [ ] Print status message when initialization completes

### 3.2 Update `process_video()` Function - Frame Processing
- [ ] Modify frame processing loop to support hybrid mode
  - [ ] Check if hybrid mode is enabled
  - [ ] If enabled, run both methods; if disabled, use existing frame differencing only

- [ ] Add background subtraction processing (when enabled)
  - [ ] Apply background subtractor to current frame
  - [ ] Get foreground mask from background subtraction
  - [ ] Store mask for combination step

- [ ] Keep existing frame differencing processing
  - [ ] Maintain current `diff_frame` calculation
  - [ ] Keep existing thresholding logic
  - [ ] Store frame difference mask

- [ ] Add mask combination step (when hybrid enabled)
  - [ ] Call `combine_detection_masks()` with both masks
  - [ ] Use configured combination method
  - [ ] Get combined mask

- [ ] Update bounding box detection
  - [ ] If hybrid enabled: extract boxes from combined mask
  - [ ] If hybrid disabled: use existing frame diff detection
  - [ ] Reuse existing `detect_motion_bboxes_frame_diff()` or create new function for mask input

### 3.3 Create Mask-Based Bounding Box Detection
- [ ] Create `detect_motion_bboxes_from_mask()` function
  - [ ] Accept binary mask as input (instead of diff_frame)
  - [ ] Reuse existing morphological operations logic
  - [ ] Reuse existing contour detection logic
  - [ ] Reuse existing bounding box extraction logic
  - [ ] Support same parameters as `detect_motion_bboxes_frame_diff()`
  - [ ] Return list of bounding boxes

- [ ] OR: Refactor existing function to accept both diff_frame and mask
  - [ ] Add parameter to specify input type
  - [ ] Handle both diff_frame thresholding and direct mask input
  - [ ] Maintain backward compatibility

---

## Phase 4: Output and Logging Updates

### 4.1 Update Method Label
- [ ] Modify output method label display
  - [ ] If hybrid enabled: show "Method: Hybrid (BG Subtraction + Frame Differencing)"
  - [ ] If hybrid disabled: show "Method: Frame Differencing"
  - [ ] Include combination method in label (optional)

### 4.2 Update Progress Messages
- [ ] Add background subtraction status to initialization messages
  - [ ] Show algorithm type (MOG2/KNN)
  - [ ] Show initialization progress during background model building
  - [ ] Indicate when background model is ready

- [ ] Update processing statistics display
  - [ ] Show if hybrid mode is active
  - [ ] Optionally show mask statistics (bg_mask area, fd_mask area, combined area)

### 4.3 Update Output Video Filename
- [ ] Modify output video filename generation
  - [ ] If hybrid enabled: append "_hybrid" or "_bgsub_fd" suffix
  - [ ] If hybrid disabled: keep existing "_framediff" suffix
  - [ ] Include combination method in filename (optional)

---

## Phase 5: Testing and Validation

### 5.1 Unit Tests
- [ ] Test `create_background_subtractor()` function
  - [ ] Test MOG2 initialization
  - [ ] Test KNN initialization
  - [ ] Test invalid algorithm handling
  - [ ] Test parameter validation

- [ ] Test mask combination functions
  - [ ] Test intersection method
  - [ ] Test union method
  - [ ] Test weighted method
  - [ ] Test filter method
  - [ ] Test with different mask sizes
  - [ ] Test with empty masks

- [ ] Test `detect_motion_bboxes_from_mask()` function
  - [ ] Test with various mask inputs
  - [ ] Test with different morphological parameters
  - [ ] Test bounding box extraction accuracy

### 5.2 Integration Tests
- [ ] Test hybrid mode with sample videos
  - [ ] Test with static camera videos
  - [ ] Test with moving camera videos
  - [ ] Test with different lighting conditions
  - [ ] Test with shadow scenarios

- [ ] Compare results: hybrid vs frame differencing only
  - [ ] Measure false positive reduction
  - [ ] Measure precision improvement
  - [ ] Measure recall (should be similar or better)
  - [ ] Measure processing time increase

### 5.3 Performance Testing
- [ ] Benchmark processing time
  - [ ] Measure frame differencing only (baseline)
  - [ ] Measure hybrid mode processing time
  - [ ] Calculate overhead percentage
  - [ ] Test with different resolutions

- [ ] Memory usage testing
  - [ ] Measure memory footprint with background subtractor
  - [ ] Test with different history values
  - [ ] Verify no memory leaks

### 5.4 Parameter Tuning
- [ ] Test different combination methods
  - [ ] Compare intersection vs union vs weighted vs filter
  - [ ] Document which method works best for different scenarios

- [ ] Test background subtraction parameters
  - [ ] Test different history values (200, 500, 1000)
  - [ ] Test different var_threshold values
  - [ ] Test with/without shadow detection
  - [ ] Document optimal parameters for different use cases

---

## Phase 6: Documentation

### 6.1 Code Documentation
- [ ] Add docstrings to all new functions
  - [ ] Function purpose
  - [ ] Parameter descriptions
  - [ ] Return value descriptions
  - [ ] Usage examples

- [ ] Add inline comments for complex logic
  - [ ] Explain mask combination strategies
  - [ ] Explain background model initialization
  - [ ] Explain shadow handling

### 6.2 Configuration Documentation
- [ ] Update `motion_detect_config.yaml` with comments
  - [ ] Explain each hybrid_detection parameter
  - [ ] Explain each background_subtraction parameter
  - [ ] Provide recommended values
  - [ ] Explain trade-offs

### 6.3 User Documentation
- [ ] Create `HYBRID_METHOD_GUIDE.md`
  - [ ] Explain hybrid approach concept
  - [ ] Explain when to use hybrid vs frame differencing only
  - [ ] Explain combination methods and when to use each
  - [ ] Provide configuration examples
  - [ ] Provide troubleshooting guide

- [ ] Update main README (if exists)
  - [ ] Add section about hybrid detection
  - [ ] Update feature list
  - [ ] Add performance comparison

---

## Phase 7: Optimization (Optional)

### 7.1 Performance Optimization
- [ ] Optimize mask combination operations
  - [ ] Use vectorized operations where possible
  - [ ] Minimize memory allocations
  - [ ] Profile and optimize hot paths

- [ ] Optimize background subtraction
  - [ ] Test different algorithms (MOG2 vs KNN) for speed
  - [ ] Optimize history size vs accuracy trade-off
  - [ ] Consider frame skipping for background model updates

### 7.2 Code Optimization
- [ ] Refactor common mask processing code
  - [ ] Extract shared morphological operations
  - [ ] Reduce code duplication
  - [ ] Improve code organization

---

## Implementation Priority

### High Priority (Core Functionality)
1. Phase 1: Configuration Setup
2. Phase 2.1-2.2: Background Subtractor Functions
3. Phase 2.4: Unified Mask Combination
4. Phase 3.1-3.2: Integration with process_video()

### Medium Priority (Features)
5. Phase 2.3: All Combination Methods
6. Phase 3.3: Mask-Based Detection
7. Phase 4: Output Updates

### Low Priority (Polish)
8. Phase 5: Testing
9. Phase 6: Documentation
10. Phase 7: Optimization

---

## Notes

- **Recommended Combination Method**: Start with "filter" method (background subtraction filters frame differencing results)
- **Initial Testing**: Test with intersection method first (most conservative, easiest to validate)
- **Performance Impact**: Expect 2-3x slower processing, but significantly better accuracy
- **Memory**: Background subtractor adds ~2-5MB memory overhead
- **Compatibility**: Maintain backward compatibility - hybrid mode should be opt-in via configuration

---

## Estimated Timeline

- **Phase 1-2**: 2-3 hours (Configuration + Core Functions)
- **Phase 3**: 3-4 hours (Integration)
- **Phase 4**: 1 hour (Output Updates)
- **Phase 5**: 4-6 hours (Testing)
- **Phase 6**: 2-3 hours (Documentation)
- **Phase 7**: 2-4 hours (Optimization - Optional)

**Total**: ~14-21 hours for complete implementation

---

## Success Criteria

- [ ] Hybrid mode can be enabled/disabled via configuration
- [ ] All combination methods work correctly
- [ ] False positive rate reduced by 40-60%
- [ ] Precision improved by 15-25%
- [ ] Processing time increase is acceptable (<3x baseline)
- [ ] Code is well-documented and tested
- [ ] Backward compatibility maintained (existing configs still work)

