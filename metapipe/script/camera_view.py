import cv2

cap = cv2.VideoCapture(2)

if not cap.isOpened():
    print("Impossible to open the camera.\n")
    exit()

while True:
    # Read the frame
    ret, frame = cap.read()

    if not ret:
        print("Impossible to receive the frame.\n")
        break

    # Show the frame
    cv2.imshow('Camera', frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all windows
cap.release()
cv2.destroyAllWindows()