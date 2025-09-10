import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import ObjectDetectorOptions
from mediapipe import Image as mp_Image

# Take the imput data from the camera
# ~ the 2 sets the external camera for me
cap = cv2.VideoCapture(2)

if not cap.isOpened():
    print("Impossible to open the camera.\n")
    exit()

# Object Detection model (TFLite)
base_options = mp.tasks.BaseOptions(model_asset_path="efficientdet_lite0.tflite")
options = ObjectDetectorOptions(base_options=base_options, score_threshold=0.5)

# Make the Object detector
detector = vision.ObjectDetector.create_from_options(options)

while True:
    # Read the frame
    ret, frame = cap.read()

    if not ret:
        print("Impossible to receive the frame.\n")
        break

    # Convert the fram in RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Make the image for MEdiaPipe
    mp_image = mp_Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Detect the objects
    detection_result = detector.detect(mp_image)

    # Draw the result on the frame
    for detection in detection_result.detections:
        box = detection.bounding_box
        start = (int(box.origin_x), int(box.origin_y))
        end = (int(box.origin_x) + box.width, int(box.origin_y) + box.height)
        cv2.rectangle(frame, start, end, (0, 255, 0), 2)


    # Show the frame
    cv2.imshow("MediaPipe Object Detection", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all windows
cap.release()
cv2.destroyAllWindows()