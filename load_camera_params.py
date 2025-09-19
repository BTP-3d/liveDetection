#!/usr/bin/env python3
import os
import json
import numpy as np
from pathlib import Path
import pyrealsense2 as rs

# Set environment variable to handle OpenMP conflict
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

def get_realsense_camera_params(device_serial=None):
    """
    Get camera parameters directly from Intel RealSense D435i camera.
    
    Args:
        device_serial (str, optional): Serial number of specific RealSense device
        
    Returns:
        dict: Dictionary containing camera parameters
    """
    try:
        # Configure RealSense pipeline
        pipeline = rs.pipeline()
        config = rs.config()
        
        # If specific device serial is provided, enable it
        if device_serial:
            config.enable_device(device_serial)
        
        # Enable streams (D435i supports color, depth, and IMU)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        
        # Start pipeline
        profile = pipeline.start(config)
        
        # Get camera intrinsics
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intrinsics = color_profile.get_intrinsics()
        
        depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        depth_intrinsics = depth_profile.get_intrinsics()
        
        # Get extrinsics (transformation between color and depth)
        depth_to_color_extrinsics = depth_profile.get_extrinsics_to(color_profile)
        
        # Create camera matrix from intrinsics
        color_camera_matrix = np.array([
            [color_intrinsics.fx, 0, color_intrinsics.ppx],
            [0, color_intrinsics.fy, color_intrinsics.ppy],
            [0, 0, 1]
        ])
        
        depth_camera_matrix = np.array([
            [depth_intrinsics.fx, 0, depth_intrinsics.ppx],
            [0, depth_intrinsics.fy, depth_intrinsics.ppy],
            [0, 0, 1]
        ])
        
        # Convert distortion coefficients
        color_dist_coeffs = np.array(color_intrinsics.coeffs)
        depth_dist_coeffs = np.array(depth_intrinsics.coeffs)
        
        # Create rotation and translation matrices from extrinsics
        R = np.array(depth_to_color_extrinsics.rotation).reshape(3, 3)
        t = np.array(depth_to_color_extrinsics.translation).reshape(3, 1)
        
        # Create projection matrix
        RT = np.hstack((R, t))
        color_projection_matrix = color_camera_matrix @ RT
        depth_projection_matrix = depth_camera_matrix @ np.hstack((np.eye(3), np.zeros((3, 1))))
        
        # Stop pipeline
        pipeline.stop()
        
        # Package parameters
        params = {
            'color': {
                'camera_matrix': color_camera_matrix,
                'dist_coeffs': color_dist_coeffs,
                'projection_matrix': color_projection_matrix,
                'image_width': color_intrinsics.width,
                'image_height': color_intrinsics.height
            },
            'depth': {
                'camera_matrix': depth_camera_matrix,
                'dist_coeffs': depth_dist_coeffs,
                'projection_matrix': depth_projection_matrix,
                'image_width': depth_intrinsics.width,
                'image_height': depth_intrinsics.height
            },
            'extrinsics': {
                'rotation': R,
                'translation': t
            },
            'device_info': {
                'name': profile.get_device().get_info(rs.camera_info.name),
                'serial_number': profile.get_device().get_info(rs.camera_info.serial_number),
                'firmware_version': profile.get_device().get_info(rs.camera_info.firmware_version)
            }
        }
        
        print(f"Successfully retrieved parameters from RealSense camera")
        print(f"Device: {params['device_info']['name']}")
        print(f"Serial: {params['device_info']['serial_number']}")
        print(f"Color resolution: {color_intrinsics.width}x{color_intrinsics.height}")
        print(f"Depth resolution: {depth_intrinsics.width}x{depth_intrinsics.height}")
        
        return params
        
    except Exception as e:
        print(f"Error accessing RealSense camera: {e}")
        print("Make sure the camera is connected and RealSense SDK is installed")
        return None

def save_realsense_params_to_json(params, filename="realsense_d435i_params.json"):
    """
    Save RealSense camera parameters to JSON file.
    
    Args:
        params (dict): Camera parameters dictionary
        filename (str): Output JSON filename
    """
    if params is None:
        print("No parameters to save")
        return
    
    # Convert numpy arrays to lists for JSON serialization
    json_params = {}
    for camera_type in ['color', 'depth']:
        json_params[camera_type] = {}
        for key, value in params[camera_type].items():
            if isinstance(value, np.ndarray):
                json_params[camera_type][key] = value.tolist()
            else:
                json_params[camera_type][key] = value
    
    # Add extrinsics
    json_params['extrinsics'] = {
        'rotation': params['extrinsics']['rotation'].tolist(),
        'translation': params['extrinsics']['translation'].tolist()
    }
    
    # Add device info
    json_params['device_info'] = params['device_info']
    
    try:
        with open(filename, 'w') as f:
            json.dump(json_params, f, indent=4)
        print(f"Camera parameters saved to {filename}")
    except Exception as e:
        print(f"Error saving parameters: {e}")

def load_camera_params(params_file):
    """
    Load camera parameters from a JSON file.
    
    Args:
        params_file (str): Path to the JSON file containing camera parameters
        
    Returns:
        dict: Dictionary containing camera parameters
    """
    if not os.path.exists(params_file):
        print(f"Warning: Camera parameters file {params_file} not found.")
        print("Attempting to get parameters directly from RealSense camera...")
        
        # Try to get parameters directly from camera
        params = get_realsense_camera_params()
        if params:
            save_realsense_params_to_json(params, params_file)
        return params
    
    try:
        with open(params_file, 'r') as f:
            params = json.load(f)
        
        # Convert lists back to numpy arrays
        for camera_type in ['color', 'depth']:
            if camera_type in params:
                params[camera_type]['camera_matrix'] = np.array(params[camera_type]['camera_matrix'])
                params[camera_type]['dist_coeffs'] = np.array(params[camera_type]['dist_coeffs'])
                params[camera_type]['projection_matrix'] = np.array(params[camera_type]['projection_matrix'])
        
        if 'extrinsics' in params:
            params['extrinsics']['rotation'] = np.array(params['extrinsics']['rotation'])
            params['extrinsics']['translation'] = np.array(params['extrinsics']['translation'])
        
        print(f"Loaded camera parameters from {params_file}")
        return params
    
    except Exception as e:
        print(f"Error loading camera parameters: {e}")
        return None

def create_projection_matrix(camera_matrix, R=None, t=None):
    """
    Create a projection matrix from camera intrinsic and extrinsic parameters.
    
    Args:
        camera_matrix (numpy.ndarray): Camera intrinsic matrix (3x3)
        R (numpy.ndarray): Rotation matrix (3x3)
        t (numpy.ndarray): Translation vector (3x1)
        
    Returns:
        numpy.ndarray: Projection matrix (3x4)
    """
    if R is None:
        R = np.eye(3)
    
    if t is None:
        t = np.zeros((3, 1))
    
    # Combine rotation and translation
    RT = np.hstack((R, t))
    
    # Create projection matrix
    projection_matrix = camera_matrix @ RT
    
    return projection_matrix

def apply_camera_params_to_estimator(bbox3d_estimator, params, use_color_camera=True):
    """
    Apply camera parameters to a 3D bounding box estimator.
    
    Args:
        bbox3d_estimator: BBox3DEstimator instance
        params (dict): Dictionary containing camera parameters
        use_color_camera (bool): Whether to use color or depth camera parameters
        
    Returns:
        bbox3d_estimator: Updated BBox3DEstimator instance
    """
    if params is None:
        print("Warning: No camera parameters provided. Using default parameters.")
        return bbox3d_estimator
    
    camera_type = 'color' if use_color_camera else 'depth'
    
    if camera_type not in params:
        print(f"Warning: {camera_type} camera parameters not found.")
        return bbox3d_estimator
    
    # Update camera matrix
    if 'camera_matrix' in params[camera_type]:
        bbox3d_estimator.K = params[camera_type]['camera_matrix']
    
    # Update projection matrix
    if 'projection_matrix' in params[camera_type]:
        bbox3d_estimator.P = params[camera_type]['projection_matrix']
    
    print(f"Applied {camera_type} camera parameters to 3D bounding box estimator")
    
    return bbox3d_estimator

def list_realsense_devices():
    """List all connected RealSense devices."""
    try:
        ctx = rs.context()
        devices = ctx.query_devices()
        
        if len(devices) == 0:
            print("No RealSense devices connected")
            return []
        
        device_list = []
        print("Connected RealSense devices:")
        for i, device in enumerate(devices):
            name = device.get_info(rs.camera_info.name)
            serial = device.get_info(rs.camera_info.serial_number)
            print(f"  {i}: {name} (Serial: {serial})")
            device_list.append({'name': name, 'serial': serial})
        
        return device_list
        
    except Exception as e:
        print(f"Error listing devices: {e}")
        return []

# Fixed BirdEyeView class to work with the provided BBox3DEstimator
class BirdEyeViewFixed:
    """
    Bird's Eye View visualization - Fixed version that works with provided BBox3DEstimator
    """
    def __init__(self, size=(400, 400), scale=30, camera_height=1.2):
        """
        Initialize the Bird's Eye View visualizer
        
        Args:
            size (tuple): Size of the BEV image (width, height)
            scale (float): Scale factor (pixels per meter)
            camera_height (float): Height of the camera above ground (meters)
        """
        self.width, self.height = size
        self.scale = scale
        self.camera_height = camera_height
        
        # Create empty BEV image
        self.bev_image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Set origin at the bottom center of the image
        self.origin_x = self.width // 2
        self.origin_y = self.height - 50
    
    def reset(self):
        """
        Reset the BEV image
        """
        # Create a dark background
        self.bev_image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.bev_image[:, :] = (20, 20, 20)  # Dark gray background
        
        # Draw grid lines
        grid_spacing = max(int(self.scale), 20)  # At least 20 pixels between grid lines
        
        # Draw horizontal grid lines
        for y in range(self.origin_y, 0, -grid_spacing):
            cv2.line(self.bev_image, (0, y), (self.width, y), (50, 50, 50), 1)
        
        # Draw vertical grid lines
        for x in range(0, self.width, grid_spacing):
            cv2.line(self.bev_image, (x, 0), (x, self.height), (50, 50, 50), 1)
        
        # Draw coordinate system
        axis_length = min(80, self.height // 5)
        
        # X-axis (upward)
        cv2.line(self.bev_image, 
                (self.origin_x, self.origin_y), 
                (self.origin_x, self.origin_y - axis_length), 
                (0, 200, 0), 2)  # Green for X-axis
        
        # Y-axis (rightward)
        cv2.line(self.bev_image, 
                (self.origin_x, self.origin_y), 
                (self.origin_x + axis_length, self.origin_y), 
                (0, 0, 200), 2)  # Red for Y-axis
        
        # Add axis labels
        cv2.putText(self.bev_image, "X", 
                   (self.origin_x - 15, self.origin_y - axis_length + 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
        
        cv2.putText(self.bev_image, "Y", 
                   (self.origin_x + axis_length - 15, self.origin_y + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        
        # Draw distance markers specifically for 1-5 meter range
        # Use fixed steps of 1 meter with intermediate markers at 0.5 meters
        distance_markers = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        
        for dist in distance_markers:
            y = self.origin_y - int(dist * self.scale)
            
            if y < 20:  # Skip if too close to top
                continue
            
            # Check if distance is a whole number - FIXED
            is_whole_number = (dist % 1.0 == 0)
            
            # Draw tick mark - thicker for whole meters
            thickness = 2 if is_whole_number else 1
            cv2.line(self.bev_image, 
                    (self.origin_x - 5, y), 
                    (self.origin_x + 5, y), 
                    (120, 120, 120), thickness)
            
            # Only show text for whole meters
            if is_whole_number:
                cv2.putText(self.bev_image, f"{int(dist)}m", 
                           (self.origin_x + 10, y + 4), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    
    def draw_box(self, box_3d, color=None):
        """
        Draw a more realistic representation of an object on the BEV image
        
        Args:
            box_3d (dict): 3D bounding box parameters
            color (tuple): Color in BGR format (None for automatic color based on class)
        """
        try:
            # Extract parameters
            class_name = box_3d['class_name'].lower()
            
            # Scale depth to fit within 1-5 meters range
            depth_value = box_3d.get('depth_value', 0.5)
            # Map depth value (0-1) to a range of 1-5 meters
            depth = 1.0 + depth_value * 4.0
            
            # Get 2D box dimensions for size estimation
            if 'bbox_2d' in box_3d:
                x1, y1, x2, y2 = box_3d['bbox_2d']
                width_2d = x2 - x1
                height_2d = y2 - y1
                size_factor = width_2d / 100
                size_factor = max(0.5, min(size_factor, 2.0))
            else:
                size_factor = 1.0
            
            # Determine color based on class
            if color is None:
                if 'car' in class_name or 'vehicle' in class_name:
                    color = (0, 0, 255)  # Red
                elif 'truck' in class_name or 'bus' in class_name:
                    color = (0, 165, 255)  # Orange
                elif 'person' in class_name:
                    color = (0, 255, 0)  # Green
                elif 'bicycle' in class_name or 'motorcycle' in class_name:
                    color = (255, 0, 0)  # Blue
                elif 'potted plant' in class_name or 'plant' in class_name:
                    color = (0, 255, 255)  # Yellow
                else:
                    color = (255, 255, 255)  # White
            
            # Get object ID if available
            obj_id = box_3d.get('object_id', None)
            
            # Calculate position in BEV with flipped axes
            # X-axis points upward, Y-axis points rightward
            
            # Calculate Y position (upward) based on depth
            bev_y = self.origin_y - int(depth * self.scale)
            
            # Calculate X position (rightward) based on horizontal position in image
            if 'bbox_2d' in box_3d:
                center_x_2d = (x1 + x2) / 2
                image_width = self.bev_image.shape[1]
                rel_x = (center_x_2d / image_width) - 0.5
                bev_x = self.origin_x + int(rel_x * self.width * 0.6)
            else:
                bev_x = self.origin_x
            
            # Ensure the object stays within the visible area
            bev_x = max(20, min(bev_x, self.width - 20))
            bev_y = max(20, min(bev_y, self.origin_y - 10))
            
            # Draw object based on type
            if 'person' in class_name:
                # Draw person as a circle
                radius = int(4 * size_factor)
                cv2.circle(self.bev_image, (bev_x, bev_y), radius, color, -1)
                
            elif 'car' in class_name or 'vehicle' in class_name or 'truck' in class_name or 'bus' in class_name:
                # Draw vehicle as a rectangle
                rect_width = int(12 * size_factor)
                rect_length = int(18 * size_factor)
                
                if 'truck' in class_name or 'bus' in class_name:
                    rect_length = int(24 * size_factor)  # Longer for trucks/buses
                
                # Draw vehicle body
                cv2.rectangle(self.bev_image,
                             (bev_x - rect_width//2, bev_y - rect_length//2),
                             (bev_x + rect_width//2, bev_y + rect_length//2),
                             color, -1)
                
            elif 'plant' in class_name or 'potted plant' in class_name:
                # Draw plant as a circle
                radius = int(8 * size_factor)
                cv2.circle(self.bev_image, (bev_x, bev_y), radius, color, -1)
                
            else:
                # Default: draw a square for other objects
                size = int(8 * size_factor)
                cv2.rectangle(self.bev_image,
                             (bev_x - size, bev_y - size),
                             (bev_x + size, bev_y + size),
                             color, -1)
            
            # Draw object ID if available
            if obj_id is not None:
                cv2.putText(self.bev_image, f"{obj_id}", 
                           (bev_x - 5, bev_y - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Draw distance line from origin to object
            cv2.line(self.bev_image, 
                    (self.origin_x, self.origin_y),
                    (bev_x, bev_y),
                    (70, 70, 70), 1)
                    
        except Exception as e:
            print(f"Error drawing box in BEV: {e}")
    
    def get_image(self):
        """
        Get the BEV image
        
        Returns:
            numpy.ndarray: BEV image
        """
        return self.bev_image

def main():
    """Example usage of the RealSense camera parameter functions."""
    # Configuration variables (modify these as needed)
    # ===============================================
    
    # Input file
    params_file = "realsense_d435i_params.json"  # Path to camera parameters JSON file
    
    # Camera position (for example purposes)
    camera_height = 1.65  # Camera height above ground in meters
    
    # Use color or depth camera for 3D estimation
    use_color_camera = True
    # ===============================================
    
    print("Intel RealSense D435i Camera Integration")
    print("=" * 40)
    
    # List connected devices
    devices = list_realsense_devices()
    
    if not devices:
        print("No RealSense devices found. Please connect your D435i camera.")
        return
    
    # Load or capture camera parameters
    params = load_camera_params(params_file)
    
    if params:
        camera_type = 'color' if use_color_camera else 'depth'
        print(f"\n{camera_type.title()} Camera Parameters:")
        print(f"Image dimensions: {params[camera_type]['image_width']}x{params[camera_type]['image_height']}")
        print(f"Camera matrix:\n{params[camera_type]['camera_matrix']}")
        print(f"Distortion coefficients: {params[camera_type]['dist_coeffs']}")
        
        # Example of creating a projection matrix with different extrinsic parameters
        print(f"\nExample: Creating a projection matrix with camera raised {camera_height}m above ground")
        R = np.eye(3)
        t = np.array([[0], [camera_height], [0]])  # Camera above ground
        
        projection_matrix = create_projection_matrix(params[camera_type]['camera_matrix'], R, t)
        print(f"New projection matrix:\n{projection_matrix}")
        
        # Show device information
        if 'device_info' in params:
            print(f"\nDevice Information:")
            print(f"Name: {params['device_info']['name']}")
            print(f"Serial Number: {params['device_info']['serial_number']}")
            print(f"Firmware Version: {params['device_info']['firmware_version']}")

if __name__ == "__main__":
    main()