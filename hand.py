import cv2
import numpy as np
import time

# --- Configuration Constants ---

# 1. Virtual Boundary Definition (A red square in the center-right of the screen)
BOUNDARY_CENTER_X_NORM = 0.7  # 70% from the left edge
BOUNDARY_CENTER_Y_NORM = 0.5  # 50% from the top edge
BOUNDARY_SIZE = 150 # Size of the square in pixels

# 2. Distance Thresholds (in pixels)
# Distance is measured from the hand centroid to the center of the boundary.
THRESHOLD_DANGER = 100  # Distance at which DANGER state triggers
THRESHOLD_WARNING = 250 # Distance at which WARNING state triggers (must be > DANGER)

# 3. Hand Tracking - HSV Color Segmentation Range for common skin tones
# This range is a common starting point for skin color detection, but may need adjustment
# based on lighting conditions and skin tone of the user.
# H: Hue (0-179), S: Saturation (0-255), V: Value/Brightness (0-255)
# Lower bound: Light skin/tan
LOWER_SKIN = np.array([0, 40, 60], dtype="uint8")
# Upper bound: Darker skin
UPPER_SKIN = np.array([20, 150, 255], dtype="uint8")

# --- Utility Functions ---

def get_status_and_color(distance):
    """Determines the application state based on the distance to the boundary."""
    if distance < THRESHOLD_DANGER:
        # State: DANGER
        # Color: Bright Red (BGR)
        return "DANGER", (0, 0, 255)
    elif distance < THRESHOLD_WARNING:
        # State: WARNING
        # Color: Yellow (BGR)
        return "WARNING", (0, 255, 255)
    else:
        # State: SAFE
        # Color: Bright Green (BGR)
        return "SAFE", (0, 255, 0)

# --- Main Application Loop ---

def run_hand_tracker():
    """Initializes and runs the hand tracking and safety detection system."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Set up basic frame dimensions (may vary by camera)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Calculate the fixed position of the virtual boundary
    boundary_x = int(frame_width * BOUNDARY_CENTER_X_NORM)
    boundary_y = int(frame_height * BOUNDARY_CENTER_Y_NORM)
    
    # Coordinates for drawing the square (top-left and bottom-right)
    boundary_tl = (boundary_x - BOUNDARY_SIZE // 2, boundary_y - BOUNDARY_SIZE // 2)
    boundary_br = (boundary_x + BOUNDARY_SIZE // 2, boundary_y + BOUNDARY_SIZE // 2)

    # Variables for FPS calculation
    prev_time = time.time()
    
    print(f"Tracking initialized. Virtual Boundary Center: ({boundary_x}, {boundary_y})")
    print(f"WARNING Threshold: {THRESHOLD_WARNING} px, DANGER Threshold: {THRESHOLD_DANGER} px")

    while True:
        # 1. Read Frame
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip the frame horizontally for a more intuitive "mirror" view
        frame = cv2.flip(frame, 1)

        # 2. Hand Segmentation (Classical CV Technique: Color Segmentation)
        
        # Convert the frame to the HSV color space
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create a mask for skin color
        skin_mask = cv2.inRange(hsv_frame, LOWER_SKIN, UPPER_SKIN)
        
        # Clean up the mask using morphological operations
        # Erosion removes small white noise; Dilation restores the size of the main object
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.erode(skin_mask, kernel, iterations=2)
        skin_mask = cv2.dilate(skin_mask, kernel, iterations=2)
        
        # Apply Gaussian blur to the mask to smooth edges
        skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
        
        # 3. Find Contours and Identify Hand
        
        # Find contours in the cleaned mask
        contours, _ = cv2.findContours(skin_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hand_center = None
        min_distance = float('inf')
        current_state = "SAFE"
        state_color = (0, 255, 0) # Default to Green (SAFE)

        if contours:
            # Find the largest contour, which is likely the hand
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Only proceed if the contour is large enough to be a hand (filter noise)
            if cv2.contourArea(largest_contour) > 5000:
                # Find the center of the largest contour (Centroid moment calculation)
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    hand_center = (cX, cY)
                    
                    # Draw the contour (optional, but helpful for visualization)
                    cv2.drawContours(frame, [largest_contour], -1, (255, 0, 0), 2)
                    
                    # Draw the hand centroid
                    cv2.circle(frame, hand_center, 10, (255, 255, 255), -1)

                    # 4. Dynamic Distance-based State Logic
                    
                    # Calculate distance from the hand center to the boundary center
                    dist_x = hand_center[0] - boundary_x
                    dist_y = hand_center[1] - boundary_y
                    min_distance = np.sqrt(dist_x**2 + dist_y**2)

                    current_state, state_color = get_status_and_color(min_distance)

        # 5. Visual State Feedback Overlay and Drawing

        # Draw the Virtual Boundary (always visible)
        # The color of the boundary reflects the nearest state (e.g., it turns yellow/red as the hand approaches)
        cv2.rectangle(frame, boundary_tl, boundary_br, state_color, 4)
        cv2.putText(frame, "VIRTUAL BOUNDARY", 
                    (boundary_tl[0], boundary_tl[1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw the current STATE text at the top left
        cv2.rectangle(frame, (10, 10), (350, 60), state_color, -1) # Background for state
        cv2.putText(frame, f"STATE: {current_state}", (20, 45), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)

        # Draw the Distance Info
        distance_text = f"Dist: {min_distance:.0f} px" if min_distance != float('inf') else "Dist: --"
        cv2.putText(frame, distance_text, (frame_width - 200, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        
        # DANGER DANGER Warning Overlay
        if current_state == "DANGER":
            # Draw a massive, flashing warning overlay
            # Simple "flashing" effect using time
            if int(time.time() * 5) % 2 == 0:
                cv2.putText(frame, "!!! DANGER DANGER !!!", (50, frame_height // 2), 
                            cv2.FONT_HERSHEY_TRIPLEX, 2.5, state_color, 5, cv2.LINE_AA)
            else:
                 cv2.putText(frame, "!!! DANGER DANGER !!!", (50, frame_height // 2), 
                            cv2.FONT_HERSHEY_TRIPLEX, 2.5, (0, 0, 0), 5, cv2.LINE_AA)

        # 6. Real-time Performance (FPS)

        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        # Draw FPS counter
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame_height - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Display the resulting frame
        cv2.imshow('Arvyax Safety Prototype (Press Q to exit)', frame)

        # 7. Handle Exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # Increase the logging level to suppress unnecessary OpenCV warnings for maximum compatibility.
    try:
        cv2.setLogLevel(cv2.LOG_LEVEL_ERROR) 
    except AttributeError:
        # Pass silently if the version of OpenCV doesn't support setLogLevel
        pass
    run_hand_tracker()