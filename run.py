#!/usr/bin/env python3
import os
import sys
import time
import cv2
import numpy as np
import torch
from pathlib import Path

# Set environment variable to handle OpenMP conflict
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Set MPS fallback for operations not supported on Apple Silicon
if hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Import our modules
from detection_model import ObjectDetector
from depth_model import DepthEstimator
from bbox3d_utils import BBox3DEstimator, BirdEyeView
from load_camera_params import load_camera_params, apply_camera_params_to_estimator, list_realsense_devices, get_realsense_camera_params, save_realsense_params_to_json

# Import RealSense
try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("Warning: pyrealsense2 not available. Falling back to regular camera.")

def setup_realsense_camera():
    """
    Setup RealSense camera and return pipeline and camera parameters
    
    Returns:
        tuple: (pipeline, params, config) or (None, None, None) if failed
    """
    if not REALSENSE_AVAILABLE:
        return None, None, None
    
    try:
        # List available devices
        devices = list_realsense_devices()
        if not devices:
            print("No RealSense devices found.")
            return None, None, None
        
        # Use the first available device
        device_info = devices[0]
        print(f"Using RealSense device: {device_info['name']} (Serial: {device_info['serial']})")
        
        # Configure RealSense pipeline
        pipeline = rs.pipeline()
        config = rs.config()
        
        # Enable device by serial number
        config.enable_device(device_info['serial'])
        
        # Enable streams - CRITICAL: Make sure these formats are supported
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        
        # Start pipeline with config - FIXED: Pass config to start()
        print("Starting RealSense pipeline...")
        profile = pipeline.start(config)
        
        # Wait a moment for the camera to stabilize
        print("Waiting for camera to stabilize...")
        time.sleep(2)
        
        # Test frame acquisition
        print("Testing frame acquisition...")
        test_frames = pipeline.wait_for_frames(timeout_ms=5000)  # Reasonable timeout
        if not test_frames:
            print("Failed to get test frames")
            pipeline.stop()
            return None, None, None
        
        print("Frame acquisition test successful!")
        
        # Get camera parameters
        params_file = "realsense_d435i_params.json"
        
        # Try to load existing parameters or get new ones
        if os.path.exists(params_file):
            print(f"Loaded camera parameters from {params_file}")
            params = load_camera_params(params_file)
        else:
            print("Getting camera parameters from RealSense...")
            params = get_realsense_camera_params(device_info['serial'])
            if params:
                save_realsense_params_to_json(params, params_file)
        
        return pipeline, params, config
        
    except Exception as e:
        print(f"Error setting up RealSense camera: {e}")
        return None, None, None

def get_realsense_frames(pipeline):
    """
    Get color and depth frames from RealSense pipeline
    
    Args:
        pipeline: RealSense pipeline
        
    Returns:
        tuple: (color_frame, depth_frame, color_image, depth_image) or (None, None, None, None)
    """
    try:
        # FIXED: Use reasonable timeout (5 seconds instead of 25)
        frames = pipeline.wait_for_frames(timeout_ms=5000)
        
        # FIXED: Check if frames object exists
        if not frames:
            print("No frames received from pipeline")
            return None, None, None, None
        
        # Get color and depth frames
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        
        # FIXED: More detailed frame validation
        if not color_frame:
            print("No color frame received")
            return None, None, None, None
            
        if not depth_frame:
            print("No depth frame received")
            return None, None, None, None
        
        # Convert to numpy arrays
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        
        # FIXED: Validate image data
        if color_image is None or color_image.size == 0:
            print("Invalid color image data")
            return None, None, None, None
            
        if depth_image is None or depth_image.size == 0:
            print("Invalid depth image data")
            return None, None, None, None
        
        return color_frame, depth_frame, color_image, depth_image
        
    except RuntimeError as e:
        print(f"RealSense runtime error: {e}")
        return None, None, None, None
    except Exception as e:
        print(f"Error getting RealSense frames: {e}")
        return None, None, None, None

def main():
    """Main function."""
    # Configuration variables (modify these as needed)
    # ===============================================
    
    # Input/Output - Let the system choose the camera source
    fallback_source = 0  # Fallback to default camera if RealSense fails
    output_path = "output.mp4"  # Path to output video file
    
    # Model settings
    yolo_model_size = "nano"  # YOLOv11 model size: "nano", "small", "medium", "large", "extra"
    depth_model_size = "small"  # Depth Anything v2 model size: "small", "base", "large"
    
    # Device settings
    device = 'cpu'  # Force CPU for stability
    
    # Detection settings
    conf_threshold = 0.25  # Confidence threshold for object detection
    iou_threshold = 0.45  # IoU threshold for NMS
    classes = None  # Filter by class, e.g., [0, 1, 2] for specific classes, None for all classes
    
    # Feature toggles
    enable_tracking = True  # Enable object tracking
    enable_bev = True  # Enable Bird's Eye View visualization
    enable_pseudo_3d = True  # Enable pseudo-3D visualization
    
    # Camera parameters
    use_realsense_depth = True  # Use RealSense depth data when available
    # ===============================================
    
    print(f"Using device: {device}")
    
    # Setup camera - prioritize RealSense
    rs_pipeline = None
    rs_params = None
    use_realsense = False
    cap = None
    
    # Try to setup RealSense first
    if REALSENSE_AVAILABLE:
        print("Attempting to setup RealSense camera...")
        rs_pipeline, rs_params, rs_config = setup_realsense_camera()
        if rs_pipeline:
            use_realsense = True
            print("RealSense camera setup successful!")
        else:
            print("RealSense setup failed, falling back to regular camera...")
    
    # Fallback to regular camera if RealSense is not available
    if not use_realsense:
        print(f"Opening fallback video source: {fallback_source}")
        cap = cv2.VideoCapture(fallback_source)
        if not cap.isOpened():
            print(f"Error: Could not open video source {fallback_source}")
            return
    
    # Get video properties
    if use_realsense:
        # RealSense properties
        width = 640
        height = 480
        fps = 30
    else:
        # Regular camera properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:  # Sometimes happens with webcams
            fps = 30
    
    print(f"Video properties: {width}x{height} @ {fps}fps")
    
    # Initialize models
    print("Initializing models...")
    try:
        detector = ObjectDetector(
            model_size=yolo_model_size,
            conf_thres=conf_threshold,
            iou_thres=iou_threshold,
            classes=classes,
            device=device
        )
    except Exception as e:
        print(f"Error initializing object detector: {e}")
        print("Falling back to CPU for object detection")
        detector = ObjectDetector(
            model_size=yolo_model_size,
            conf_thres=conf_threshold,
            iou_thres=iou_threshold,
            classes=classes,
            device='cpu'
        )
    
    try:
        depth_estimator = DepthEstimator(
            model_size=depth_model_size,
            device=device
        )
    except Exception as e:
        print(f"Error initializing depth estimator: {e}")
        print("Falling back to CPU for depth estimation")
        depth_estimator = DepthEstimator(
            model_size=depth_model_size,
            device='cpu'
        )
    
    # Initialize 3D bounding box estimator
    bbox3d_estimator = BBox3DEstimator()
    
    # Apply RealSense camera parameters if available
    if rs_params:
        print("Applying RealSense camera parameters...")
        bbox3d_estimator = apply_camera_params_to_estimator(bbox3d_estimator, rs_params, use_color_camera=True)
        print("Applied color camera parameters to 3D bounding box estimator")
    
    # Initialize Bird's Eye View if enabled
    if enable_bev:
        # Use a scale that works well for the 1-5 meter range
        bev = BirdEyeView(scale=60, size=(300, 300))  # Increased scale to spread objects out
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize variables for FPS calculation
    frame_count = 0
    start_time = time.time()
    fps_display = "FPS: --"
    
    print("Starting processing...")
    print("Press 'q' or ESC to quit...")
    
    # FIXED: Add frame skip counter for failed frames
    failed_frame_count = 0
    max_failed_frames = 10  # Exit if too many consecutive failures
    
    # Main loop
    while True:
        # Check for key press at the beginning of each loop
        key = cv2.waitKey(1)
        if key == ord('q') or key == 27 or (key & 0xFF) == ord('q') or (key & 0xFF) == 27:
            print("Exiting program...")
            break
            
        try:
            # Read frame
            if use_realsense:
                color_frame, depth_frame, frame, rs_depth_image = get_realsense_frames(rs_pipeline)
                if frame is None:
                    failed_frame_count += 1
                    print(f"Failed to get RealSense frames (attempt {failed_frame_count})")
                    
                    # If too many consecutive failures, exit
                    if failed_frame_count >= max_failed_frames:
                        print(f"Too many consecutive frame failures ({max_failed_frames}). Exiting.")
                        break
                    continue
                else:
                    failed_frame_count = 0  # Reset counter on success
                ret = True
            else:
                ret, frame = cap.read()
                rs_depth_image = None
            
            if not ret:
                print("Failed to read frame")
                break
            
            # Make copies for different visualizations
            original_frame = frame.copy()
            detection_frame = frame.copy()
            depth_frame_viz = frame.copy()
            result_frame = frame.copy()
            
            # Step 1: Object Detection
            try:
                detection_frame, detections = detector.detect(detection_frame, track=enable_tracking)
            except Exception as e:
                print(f"Error during object detection: {e}")
                detections = []
                cv2.putText(detection_frame, "Detection Error", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Step 2: Depth Estimation
            try:
                if use_realsense and use_realsense_depth and rs_depth_image is not None:
                    # Use RealSense depth data
                    depth_map = rs_depth_image.astype(np.float32) / 1000.0  # Convert to meters
                    # Normalize for visualization
                    depth_normalized = np.clip(depth_map / 5.0, 0, 1)  # Assume max depth of 5m
                    depth_colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    depth_method = "RealSense"
                else:
                    # Use AI depth estimation
                    depth_map = depth_estimator.estimate_depth(original_frame)
                    depth_colored = depth_estimator.colorize_depth(depth_map)
                    depth_method = "AI"
            except Exception as e:
                print(f"Error during depth estimation: {e}")
                # Create a dummy depth map
                depth_map = np.zeros((height, width), dtype=np.float32)
                depth_colored = np.zeros((height, width, 3), dtype=np.uint8)
                depth_method = "Error"
                cv2.putText(depth_colored, "Depth Error", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Step 3: 3D Bounding Box Estimation
            boxes_3d = []
            active_ids = []
            
            for detection in detections:
                try:
                    bbox, score, class_id, obj_id = detection
                    
                    # Get class name
                    class_name = detector.get_class_names()[class_id]
                    
                    # Get depth in the region of the bounding box
                    if use_realsense and use_realsense_depth and rs_depth_image is not None:
                        # Use RealSense depth data
                        if class_name.lower() in ['person', 'cat', 'dog']:
                            # For people and animals, use the center point depth
                            center_x = int((bbox[0] + bbox[2]) / 2)
                            center_y = int((bbox[1] + bbox[3]) / 2)
                            # Get depth from RealSense data
                            if 0 <= center_x < rs_depth_image.shape[1] and 0 <= center_y < rs_depth_image.shape[0]:
                                depth_raw = rs_depth_image[center_y, center_x]
                                depth_value = depth_raw / 1000.0 if depth_raw > 0 else 0.5  # Convert to meters
                            else:
                                depth_value = 0.5
                            depth_method_detail = 'RealSense-center'
                        else:
                            # For other objects, use the median depth in the region
                            x1, y1, x2, y2 = [int(coord) for coord in bbox]
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(rs_depth_image.shape[1], x2), min(rs_depth_image.shape[0], y2)
                            
                            if x2 > x1 and y2 > y1:
                                depth_region = rs_depth_image[y1:y2, x1:x2]
                                valid_depths = depth_region[depth_region > 0] / 1000.0  # Convert to meters
                                depth_value = np.median(valid_depths) if len(valid_depths) > 0 else 0.5
                            else:
                                depth_value = 0.5
                            depth_method_detail = 'RealSense-median'
                    else:
                        # Use AI depth estimation
                        if class_name.lower() in ['person', 'cat', 'dog']:
                            # For people and animals, use the center point depth
                            center_x = int((bbox[0] + bbox[2]) / 2)
                            center_y = int((bbox[1] + bbox[3]) / 2)
                            depth_value = depth_estimator.get_depth_at_point(depth_map, center_x, center_y)
                            depth_method_detail = 'AI-center'
                        else:
                            # For other objects, use the median depth in the region
                            depth_value = depth_estimator.get_depth_in_region(depth_map, bbox, method='median')
                            depth_method_detail = 'AI-median'
                    
                    # Create a simplified 3D box representation
                    box_3d = {
                        'bbox_2d': bbox,
                        'depth_value': depth_value,
                        'depth_method': depth_method_detail,
                        'class_name': class_name,
                        'object_id': obj_id,
                        'score': score
                    }
                    
                    boxes_3d.append(box_3d)
                    
                    # Keep track of active IDs for tracker cleanup
                    if obj_id is not None:
                        active_ids.append(obj_id)
                except Exception as e:
                    print(f"Error processing detection: {e}")
                    continue
            
            # Clean up trackers for objects that are no longer detected
            bbox3d_estimator.cleanup_trackers(active_ids)
            
            # Step 4: Visualization
            # Draw boxes on the result frame
            for box_3d in boxes_3d:
                try:
                    # Determine color based on class
                    class_name = box_3d['class_name'].lower()
                    if 'car' in class_name or 'vehicle' in class_name:
                        color = (0, 0, 255)  # Red
                    elif 'person' in class_name:
                        color = (0, 255, 0)  # Green
                    elif 'bicycle' in class_name or 'motorcycle' in class_name:
                        color = (255, 0, 0)  # Blue
                    elif 'potted plant' in class_name or 'plant' in class_name:
                        color = (0, 255, 255)  # Yellow
                    else:
                        color = (255, 255, 255)  # White
                    
                    # Draw box with depth information
                    result_frame = bbox3d_estimator.draw_box_3d(result_frame, box_3d, color=color)
                except Exception as e:
                    print(f"Error drawing box: {e}")
                    continue
            
            # Draw Bird's Eye View if enabled
            if enable_bev:
                try:
                    # Reset BEV and draw objects
                    bev.reset()
                    for box_3d in boxes_3d:
                        bev.draw_box(box_3d)
                    bev_image = bev.get_image()
                    
                    # Resize BEV image to fit in the corner of the result frame
                    bev_height = height // 4  # Reduced from height/3 to height/4 for better fit
                    bev_width = bev_height
                    
                    # Ensure dimensions are valid
                    if bev_height > 0 and bev_width > 0:
                        # Resize BEV image
                        bev_resized = cv2.resize(bev_image, (bev_width, bev_height))
                        
                        # Create a region of interest in the result frame
                        roi = result_frame[height - bev_height:height, 0:bev_width]
                        
                        # Simple overlay - just copy the BEV image to the ROI
                        result_frame[height - bev_height:height, 0:bev_width] = bev_resized
                        
                        # Add a border around the BEV visualization
                        cv2.rectangle(result_frame, 
                                     (0, height - bev_height), 
                                     (bev_width, height), 
                                     (255, 255, 255), 1)
                        
                        # Add a title to the BEV visualization
                        cv2.putText(result_frame, "Bird's Eye View", 
                                   (10, height - bev_height + 20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                except Exception as e:
                    print(f"Error drawing BEV: {e}")
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % 10 == 0:  # Update FPS every 10 frames
                end_time = time.time()
                elapsed_time = end_time - start_time
                fps_value = frame_count / elapsed_time
                fps_display = f"FPS: {fps_value:.1f}"
            
            # Add camera info to display
            camera_info = "RealSense" if use_realsense else "Regular"
            
            # Add FPS, device info, and camera info to the result frame
            cv2.putText(result_frame, f"{fps_display} | {device} | {camera_info} | Depth: {depth_method}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Add depth map to the corner of the result frame
            try:
                depth_height = height // 4
                depth_width = depth_height * width // height
                depth_resized = cv2.resize(depth_colored, (depth_width, depth_height))
                result_frame[0:depth_height, 0:depth_width] = depth_resized
            except Exception as e:
                print(f"Error adding depth map to result: {e}")
            
            # Write frame to output video
            out.write(result_frame)
            
            # Display frames
            cv2.imshow("3D Object Detection", result_frame)
            cv2.imshow("Depth Map", depth_colored)
            cv2.imshow("Object Detection", detection_frame)
            
            # Check for key press again at the end of the loop
            key = cv2.waitKey(1)
            if key == ord('q') or key == 27 or (key & 0xFF) == ord('q') or (key & 0xFF) == 27:
                print("Exiting program...")
                break
        
        except Exception as e:
            print(f"Error processing frame: {e}")
            # Also check for key press during exception handling
            key = cv2.waitKey(1)
            if key == ord('q') or key == 27 or (key & 0xFF) == ord('q') or (key & 0xFF) == 27:
                print("Exiting program...")
                break
            continue
    
    # Clean up
    print("Cleaning up resources...")
    
    if use_realsense and rs_pipeline:
        try:
            rs_pipeline.stop()
        except:
            pass
    
    if cap:
        cap.release()
    
    out.release()
    cv2.destroyAllWindows()
    
    print(f"Processing complete. Output saved to {output_path}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user (Ctrl+C)")
        # Clean up OpenCV windows
        cv2.destroyAllWindows()