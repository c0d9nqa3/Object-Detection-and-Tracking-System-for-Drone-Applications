# Object Detection and Tracking System for Drone Applications

A real-time object detection and tracking system designed for drone applications, capable of detecting humans, vehicles, and various other targets. Features YOLOv8 and RT-DETRv2 models with map-based visualization capabilities.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Hardware Requirements](#hardware-requirements)
- [Software Requirements](#software-requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Architecture](#architecture)
- [Map Marking Implementation Plan](#map-marking-implementation-plan)
- [Future Roadmap](#future-roadmap)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project provides a comprehensive solution for detecting and tracking various objects (humans, vehicles, and other targets) from drone video feeds. The system supports multiple detection models (YOLOv8 and RT-DETRv2), real-time video processing, and future integration with map-based visualization for target location tracking.

## Features

### Current Features

- Real-time object detection (humans, vehicles, and other targets) using YOLOv8 and RT-DETRv2 models
- Support for local video files and RTSP/UDP video streams
- Configurable detection parameters (confidence threshold, IoU, input size)
- Small target detection optimization (image enhancement, multi-scale detection)
- Frame rate control and automatic frame skipping for smooth playback
- Customizable visualization (box thickness, label display)
- Performance monitoring (processing FPS, video FPS)

### Planned Features

- GPS coordinate mapping for detected targets
- Real-time map visualization
- Multi-frame verification for detection accuracy
- Target tracking and trajectory visualization
- Manual confirmation interface for critical detections
- Data logging and export capabilities

## Hardware Requirements

### Recommended Drone Platforms

#### Option 1: DJI Drones (Recommended for Beginners)

**DJI Mavic Series**
- DJI Mavic 3 / Mavic 3 Pro
- DJI Mavic Air 2 / Air 2S
- DJI Mini 3 Pro / Mini 4 Pro
- Advantages: Easy integration, stable platform, good camera quality
- SDK Support: DJI Mobile SDK, DJI Onboard SDK

**DJI Phantom Series**
- DJI Phantom 4 Pro / RTK
- DJI Phantom 4 Advanced
- Advantages: Professional-grade, RTK GPS support, high accuracy

**DJI Matrice Series**
- DJI Matrice 300 RTK
- DJI Matrice 350 RTK
- Advantages: Enterprise-grade, payload capacity, multiple sensor support

#### Option 2: Custom/Open Source Drones

**ArduPilot Compatible Platforms**
- Pixhawk-based drones
- Advantages: Full control, customizable, open source
- Requirements: Advanced technical knowledge

**PX4 Compatible Platforms**
- PX4 autopilot systems
- Advantages: Open source, extensive community support

### Video Transmission (图传)

#### Digital Video Transmission

**DJI OcuSync**
- OcuSync 2.0 / 3.0 / 4.0
- Range: Up to 15km (depending on model)
- Latency: <40ms
- Resolution: Up to 4K@60fps
- Protocol: Proprietary (RTSP support available)

**Lightbridge 2**
- Range: Up to 5km
- Latency: <50ms
- Resolution: Up to 1080p@60fps

#### Analog Video Transmission

**5.8GHz FPV Systems**
- Range: 1-3km (depending on power)
- Latency: <30ms
- Resolution: Up to 1080p
- Requires: Video capture card for digitization

#### Custom RTSP Streaming

**Raspberry Pi + Camera Module**
- Cost-effective solution
- Custom RTSP server setup
- Range: Limited by WiFi/network range

**Onboard Computer Solutions**
- NVIDIA Jetson Nano/Xavier
- Intel NUC
- Custom SBC with RTSP streaming capability

### Data Transmission (数传)

#### Telemetry Data Transmission

**DJI Data Link**
- Integrated with DJI drones
- Supports telemetry, GPS, attitude data
- Protocol: DJI SDK

**3DR Radio Telemetry**
- Range: Up to 40km (915MHz) or 1km (433MHz)
- Baud Rate: Up to 57600
- Protocol: MAVLink

**SiK Radio**
- Open source radio modem
- Range: Up to 1km (2.4GHz) or 40km (915MHz)
- Protocol: MAVLink, custom protocols

**4G/5G LTE Modems**
- Long range (unlimited with network coverage)
- Higher latency (50-200ms)
- Requires: SIM card and data plan
- Examples: Quectel EC25, SIM7600 series

**WiFi Telemetry**
- Short range (<1km)
- Low latency (<50ms)
- Easy setup
- Examples: ESP32, Raspberry Pi WiFi

### GPS and Positioning

**Standard GPS**
- Accuracy: 3-5 meters
- Suitable for: General applications

**RTK GPS (Recommended for Mapping)**
- Accuracy: Centimeter-level (1-2cm)
- Suitable for: Precise mapping and positioning
- Examples: DJI D-RTK 2, Here+ RTK, Reach RTK

**GNSS Modules**
- Multi-constellation support (GPS, GLONASS, BeiDou, Galileo)
- Examples: u-blox M8N/M9N, Quectel L76-L

### Onboard Computing (Optional)

**NVIDIA Jetson Series**
- Jetson Nano: Entry-level, 5W power
- Jetson Xavier NX: Mid-range, 15W power
- Jetson AGX Xavier: High-performance, 30W power
- Advantages: GPU acceleration for real-time inference

**Intel NUC**
- x86 architecture
- Good for: CPU-based inference, general computing

**Raspberry Pi 4/5**
- Low cost, low power
- Suitable for: Lightweight processing, data logging

## Software Requirements

### Operating System

- Windows 10/11
- Linux (Ubuntu 20.04+ recommended)
- macOS (with limitations for some features)

### Python Version

- Python 3.8 or higher

### Dependencies

See `requirements.txt` for complete list. Key dependencies include:

- PyTorch (CPU or CUDA)
- Ultralytics YOLOv8
- OpenCV
- NumPy
- Transformers (for RT-DETRv2)

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Human_Recognize.git
cd Human_Recognize
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Model Weights

Place your trained YOLOv8 model (`best.pt`) in the `yolov8/` directory.

For RT-DETRv2, ensure model files are in the `RT-DETRv2/` directory:
- `config.json`
- `model.safetensors`
- `preprocessor_config.json`

## Configuration

### Basic Configuration

Edit `yolov8/config.json` or `RT-DETRv2/detect.py` to configure:

- Model path
- Video source (local file, RTSP stream, UDP stream, camera)
- Detection parameters (confidence threshold, IoU)
- Input image size
- Performance settings (frame skipping, image enhancement)

### Video Source Configuration

**Local Video File:**
```json
{
  "video_path": "path/to/video.mp4"
}
```

**RTSP Stream:**
```json
{
  "video_path": "rtsp://username:password@ip:port/stream"
}
```

**UDP Stream:**
```json
{
  "video_path": "udp://@ip:port"
}
```

**USB Camera:**
```json
{
  "video_path": "0"
}
```

### Detection Parameters

```json
{
  "conf": 0.15,              // Confidence threshold (lower for small targets)
  "iou": 0.45,              // IoU threshold for NMS
  "input_size": 1280,       // Input image size (larger for small targets)
  "skip_frames": 0,         // Frame skipping (0 = process all frames)
  "auto_skip_frames": true, // Auto-adjust skipping based on performance
  "enable_image_enhancement": true  // CLAHE enhancement for small targets
}
```

## Usage

### YOLOv8 Detection

```bash
cd yolov8
python yolov8_detect.py
```

### RT-DETRv2 Detection

```bash
cd RT-DETRv2
python detect.py
```

### Controls

- Press 'q' to quit
- Detection results are displayed in real-time
- Processing FPS and video FPS are shown on screen

## Architecture

### Current Architecture

```
Video Source (File/RTSP/UDP)
    |
    v
Video Capture (OpenCV)
    |
    v
Frame Processing
    |
    +---> Image Enhancement (Optional)
    |
    v
Object Detection (YOLOv8/RT-DETRv2)
    |
    v
Result Visualization
    |
    v
Display (OpenCV Window)
```

### Planned Architecture (with Map Integration)

```
Video Source + GPS/Telemetry Data
    |
    v
Data Synchronization Module
    |
    +---> Video Frame
    +---> GPS Coordinates
    +---> Attitude Data (Pitch, Yaw, Roll)
    |
    v
Object Detection Module
    |
    v
Coordinate Transformation Module
    |
    +---> Image Coordinates -> Camera Coordinates
    +---> Camera Coordinates -> Drone Coordinates
    +---> Drone Coordinates -> Geographic Coordinates
    |
    v
Verification Module
    |
    +---> Multi-frame Verification
    +---> Confidence Filtering
    +---> Position Validation
    |
    v
Map Visualization Module
    |
    +---> Real-time Map Updates
    +---> Marker Management
    +---> Trajectory Visualization
```

## Map Marking Implementation Plan

### Phase 1: Data Collection and Synchronization

#### Step 1.1: GPS Data Integration

**Requirements:**
- GPS receiver connected to drone
- Data transmission link (telemetry radio, 4G, WiFi)
- GPS data parser

**Implementation:**
1. Set up GPS data receiver (serial port, network socket, MAVLink)
2. Parse GPS messages (NMEA, MAVLink, custom protocol)
3. Extract: Latitude, Longitude, Altitude, Timestamp
4. Store GPS data with timestamps

**Data Format:**
```python
{
    "timestamp": 1234567890.123,
    "latitude": 39.9042,
    "longitude": 116.4074,
    "altitude": 100.5,
    "accuracy": 2.5  // meters
}
```

#### Step 1.2: Attitude Data Integration

**Requirements:**
- IMU/Gyroscope data from drone
- Attitude estimation system

**Implementation:**
1. Receive attitude data (Pitch, Yaw, Roll)
2. Extract camera gimbal angles (if applicable)
3. Store attitude data with timestamps

**Data Format:**
```python
{
    "timestamp": 1234567890.123,
    "pitch": 15.5,    // degrees
    "yaw": 45.2,      // degrees
    "roll": 0.3,      // degrees
    "gimbal_pitch": -10.0,  // camera gimbal angle
    "gimbal_yaw": 0.0
}
```

#### Step 1.3: Camera Calibration

**Requirements:**
- Camera intrinsic parameters
- Camera extrinsic parameters (mounting position/angle)

**Implementation:**
1. Perform camera calibration (using chessboard pattern)
2. Obtain: Focal length, Principal point, Distortion coefficients
3. Measure: Camera mounting position relative to drone center
4. Measure: Camera mounting angle (if fixed mount)

**Calibration Data:**
```python
{
    "camera_intrinsics": {
        "fx": 1000.0,  // focal length x
        "fy": 1000.0,  // focal length y
        "cx": 640.0,   // principal point x
        "cy": 360.0,   // principal point y
        "k1": 0.0,     // distortion coefficients
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0
    },
    "camera_extrinsics": {
        "mount_position": [0.0, 0.0, 0.1],  // relative to drone center (meters)
        "mount_angle": [0.0, -90.0, 0.0]    // pitch, yaw, roll (degrees)
    },
    "fov_horizontal": 84.0,  // degrees
    "fov_vertical": 53.0     // degrees
}
```

#### Step 1.4: Frame-GPS Synchronization

**Implementation:**
1. Timestamp all video frames
2. Match video frame timestamps with GPS/attitude data
3. Handle missing or delayed GPS data (interpolation, extrapolation)
4. Create synchronized data structure

**Synchronization Method:**
- Use system timestamps for both video and GPS
- Interpolate GPS data for frame timestamps
- Handle clock drift and network delays

### Phase 2: Coordinate Transformation

#### Step 2.1: Image to Camera Coordinates

**Implementation:**
1. Extract detection box center coordinates (u, v) in image pixels
2. Apply camera distortion correction
3. Convert to normalized camera coordinates
4. Apply camera intrinsic matrix inverse

**Transformation:**
```
Image Pixel (u, v) 
    -> Undistort 
    -> Normalized Camera Coordinates (x_cam, y_cam)
    -> 3D Ray Direction (assuming depth = 1)
```

#### Step 2.2: Camera to Drone Coordinates

**Implementation:**
1. Apply camera mounting angle rotation
2. Transform from camera frame to drone body frame
3. Account for gimbal angles (if applicable)

**Transformation:**
```
Camera Coordinates 
    -> Apply Mount Rotation Matrix
    -> Apply Gimbal Rotation (if applicable)
    -> Drone Body Coordinates
```

#### Step 2.3: Drone to Geographic Coordinates

**Implementation:**
1. Apply drone attitude rotation (pitch, yaw, roll)
2. Project ray to ground plane (using altitude)
3. Calculate ground intersection point
4. Convert to geographic coordinates (latitude, longitude)

**Ground Projection:**
- Method 1: Simple vertical projection (for nadir/vertical camera)
- Method 2: Ray-ground intersection (for oblique camera angles)
- Method 3: DTM/DSM integration (for terrain-aware projection)

**Transformation:**
```
Drone Body Coordinates
    -> Apply Attitude Rotation Matrix
    -> Project to Ground Plane
    -> Calculate Geographic Offset
    -> Add to Drone GPS Position
    -> Final Geographic Coordinates (lat, lon)
```

### Phase 3: Detection Verification

#### Step 3.1: Multi-frame Verification

**Implementation:**
1. Track detections across multiple frames
2. Use tracking algorithm (DeepSORT, ByteTrack, or simple IoU tracking)
3. Require N consecutive detections before marking on map
4. Filter out transient false positives

**Tracking Parameters:**
- Minimum track length: 5-10 frames
- Maximum track gap: 2-3 frames
- IoU threshold for association: 0.3-0.5

#### Step 3.2: Confidence Filtering

**Implementation:**
1. Set higher confidence threshold for map marking (e.g., 0.5-0.7)
2. Filter low-confidence detections
3. Use ensemble methods (if multiple models available)

#### Step 3.3: Position Validation

**Implementation:**
1. Check if calculated position is within reasonable bounds
2. Validate against known obstacles (buildings, water, etc.)
3. Check for position outliers (statistical filtering)
4. Validate target size vs. distance relationship

#### Step 3.4: Manual Confirmation Interface

**Implementation:**
1. Create web-based or desktop confirmation interface
2. Display detection images with map location
3. Allow operators to confirm/reject detections
4. Store confirmation status in database
5. Update map markers based on confirmation status

### Phase 4: Map Visualization

#### Step 4.1: Map API Integration

**Options:**
- Google Maps JavaScript API
- OpenStreetMap (Leaflet.js)
- Baidu Maps API (for China)
- Gaode Maps API (for China)
- Mapbox GL JS

**Implementation:**
1. Choose map provider based on region and requirements
2. Set up API keys and authentication
3. Create map initialization code
4. Set up map viewport and controls

#### Step 4.2: Marker Management

**Implementation:**
1. Create marker for each verified detection
2. Use different marker styles for:
   - Confirmed detections (green)
   - Pending confirmations (yellow)
   - Rejected detections (red, optional)
3. Add marker click events to show detection details
4. Implement marker clustering for dense detections

**Marker Information:**
- Detection timestamp
- Detection confidence
- Target class (human, vehicle, etc.)
- Detection image thumbnail
- GPS coordinates
- Confirmation status

#### Step 4.3: Real-time Updates

**Implementation:**
1. Set up WebSocket or Server-Sent Events (SSE) connection
2. Push new detections to map in real-time
3. Update marker positions for moving targets
4. Handle marker removal (for expired tracks)

#### Step 4.4: Trajectory Visualization

**Implementation:**
1. Store target positions over time
2. Draw polyline connecting positions
3. Show trajectory with time-based coloring
4. Add trajectory animation (optional)

### Phase 5: Data Storage and Export

#### Step 5.1: Database Design

**Tables:**
- Detections: detection_id, timestamp, image_path, bbox, confidence, class
- GPS_data: gps_id, timestamp, latitude, longitude, altitude
- Attitude_data: attitude_id, timestamp, pitch, yaw, roll
- Map_markers: marker_id, detection_id, latitude, longitude, status, confirmed_by
- Trajectories: trajectory_id, target_id, timestamp, latitude, longitude

**Database Options:**
- SQLite (for small deployments)
- PostgreSQL (for production)
- MongoDB (for flexible schema)

#### Step 5.2: Data Logging

**Implementation:**
1. Log all detections with metadata
2. Log GPS and attitude data
3. Log coordinate transformations
4. Log user confirmations/rejections
5. Create data export functionality (CSV, JSON, KML)

#### Step 5.3: Export Formats

**KML Export:**
- For Google Earth visualization
- Include detection markers and trajectories
- Include detection images as placemarks

**GeoJSON Export:**
- For GIS software integration
- Standard format for geographic data

**CSV Export:**
- For data analysis
- Include all detection metadata

### Implementation Timeline

**Phase 1: Data Collection (Weeks 1-2)**
- GPS data integration
- Attitude data integration
- Camera calibration
- Frame-GPS synchronization

**Phase 2: Coordinate Transformation (Weeks 3-4)**
- Image to camera coordinates
- Camera to drone coordinates
- Drone to geographic coordinates
- Testing and validation

**Phase 3: Detection Verification (Weeks 5-6)**
- Multi-frame tracking
- Confidence filtering
- Position validation
- Manual confirmation interface

**Phase 4: Map Visualization (Weeks 7-8)**
- Map API integration
- Marker management
- Real-time updates
- Trajectory visualization

**Phase 5: Data Storage (Weeks 9-10)**
- Database setup
- Data logging
- Export functionality
- Documentation

## Future Roadmap

### Short-term (1-3 months)

- [ ] GPS data integration module
- [ ] Basic coordinate transformation
- [ ] Simple map visualization (OpenStreetMap)
- [ ] Multi-frame verification system
- [ ] Data logging to SQLite database

### Medium-term (3-6 months)

- [ ] RTK GPS support for high accuracy
- [ ] Advanced tracking algorithms (DeepSORT)
- [ ] Web-based confirmation interface
- [ ] Real-time map updates via WebSocket
- [ ] Trajectory visualization
- [ ] KML/GeoJSON export

### Long-term (6-12 months)

- [ ] Multi-drone coordination
- [ ] AI-powered false positive reduction
- [ ] 3D visualization (Cesium.js)
- [ ] Integration with mission planning software
- [ ] Mobile app for field operations
- [ ] Cloud-based processing and storage

## Contributing

Contributions are welcome. Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Ultralytics for YOLOv8
- Hugging Face for RT-DETRv2
- OpenCV community
- All contributors and testers

## Contact

For questions and support, please open an issue on GitHub.
