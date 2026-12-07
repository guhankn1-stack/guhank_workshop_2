## Real-Time Object Detection Using OpenCV and Laptop Camera

# Aim

To access the laptop camera, capture real-time video frames, and detect moving objects using OpenCV Background Subtraction (MOG2).

Requirements

Anaconda

Jupyter Notebook

Python

OpenCV

NumPy

Laptop Camera

# Steps

Open Jupyter Notebook using Anaconda.

Import the required OpenCV library.

Access the laptop camera using OpenCV.

Initialize the Background Subtraction MOG2 algorithm.

Capture real-time video frames from the webcam.

Apply background subtraction to identify foreground objects.

Remove small noise using morphological operations.

Detect object contours from the foreground mask.

Draw bounding boxes around detected objects.

Display the detected objects in real time.

Press Q to stop the camera.

# Algorithm

       Laptop Camera
             |
             v
      Capture Video Frame
             |
             v
    Background Subtraction
          (MOG2)
             |
             v
      Create Foreground Mask
             |
             v
       Noise Removal
    (Morphological Operations)
             |
             v
       Find Contours
             |
             v
      Calculate Object Area
             |
             v
      Draw Bounding Boxes
             |
             v
       Display Output
             |
             v
       Press Q to Exit

# Program
```
import cv2

# Open the web camera
cap = cv2.VideoCapture(0)

# Background subtractor for foreground-object detection
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True
)

while True:

    # Read frame from webcam
    ret, frame = cap.read()

    if not ret:
        print("Cannot read frame from web camera")
        break

    # Create foreground mask
    mask = bg_subtractor.apply(frame)

    # Remove small noise
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_DILATE,
        kernel
    )

    # Find contours of detected objects
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Process each detected contour
    for contour in contours:

        # Calculate contour area
        area = cv2.contourArea(contour)

        # Ignore very small regions
        if area > 2500:

            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Display detection text
            cv2.putText(
                frame,
                "Object Detected",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # Display camera frame
    cv2.imshow(
        "Workshop 2 - Object Detection",
        frame
    )

    # Press 'q' to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        ```

# Release the webcam
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()
```

# Output

The laptop camera successfully captures real-time video. Moving foreground regions are detected and highlighted using green bounding boxes with the label "Object Detected".

# Output Screenshot

<img width="781" height="623" alt="image" src="https://github.com/user-attachments/assets/e9dfcaba-71f2-486b-9c98-8280ee3ba3ce" />

# Result

Thus, the laptop camera was accessed successfully using OpenCV. Real-time video frames were captured, and moving foreground objects were detected using the Background Subtraction MOG2 algorithm. Noise was reduced using morphological operations, and detected regions were displayed with green bounding boxes and labels.

The experiment was performed successfully using Anaconda, Jupyter Notebook, and OpenCV.
