Hand Detection and Safety System
A real-time hand tracking and safety detection system using OpenCV and computer vision techniques. This project implements a virtual boundary system that monitors hand proximity and provides visual feedback through color-coded states (SAFE, WARNING, DANGER).

Features
Real-time Hand Tracking: Uses HSV color segmentation to detect and track hands in video feed
Virtual Boundary System: Defines a configurable red square boundary for safety monitoring
Dynamic State Logic: Three-state system based on distance from hand to boundary:
SAFE (Green): Hand is far from boundary
WARNING (Yellow): Hand approaching boundary
DANGER (Red): Hand too close to boundary with flashing warning overlay
Visual Feedback: Real-time overlay showing state, distance, and boundary
Performance Monitoring: FPS counter for real-time performance tracking
Requirements
Python 3.x
OpenCV (cv2)
NumPy
Installation
Clone the repository:

git clone https://github.com/aryan200601/hand-detection.git
cd hand-detection
Install dependencies:

pip install opencv-python numpy
Usage
Run the hand tracking system:


python hand.py
Controls
Press 'Q' to exit the application
Configuration
The system can be configured through constants at the top of hand.py:

Boundary Position: BOUNDARY_CENTER_X_NORM, BOUNDARY_CENTER_Y_NORM
Boundary Size: BOUNDARY_SIZE
Distance Thresholds: THRESHOLD_WARNING, THRESHOLD_DANGER
Skin Color Range: LOWER_SKIN, UPPER_SKIN (may need adjustment for different lighting/skin tones)
How It Works
Hand Segmentation: Converts video frames to HSV color space and applies skin color filtering
Contour Detection: Finds contours in the filtered mask and identifies the largest contour as the hand
Centroid Calculation: Computes the center point of the detected hand
Distance Measurement: Calculates Euclidean distance from hand center to boundary center
State Determination: Updates system state based on distance thresholds
Visual Rendering: Draws boundary, state indicators, and warning overlays on the video feed
Technical Details
Algorithm: Classical computer vision with color-based segmentation
Performance: Optimized for real-time processing with morphological operations and Gaussian blur
Compatibility: Designed for maximum OpenCV compatibility with error handling
Contributing
Fork the repository
Create a feature branch
Make your changes
Test thoroughly
Submit a pull request
