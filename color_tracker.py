import cv2
import numpy as np
#webcam
cap = cv2.VideoCapture(0)
#capture frame
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
#convert rgb to hsv
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    colors = {
    "Red1": ([0, 120, 70], [10, 255, 255], (0, 0, 255)),
    "Red2": ([170, 120, 70], [180, 255, 255], (0, 0, 255)),

    "Green": ([40, 70, 70], [80, 255, 255], (0, 255, 0)),

    "Blue": ([100, 150, 50], [140, 255, 255], (255, 0, 0)),

    "Yellow": ([20, 100, 100], [30, 255, 255], (0, 255, 255)),

    "Orange": ([10, 100, 20], [20, 255, 255], (0, 165, 255)),

    "Purple": ([130, 50, 50], [160, 255, 255], (255, 0, 255)),

    "Black": ([0, 0, 0], [180, 255, 30], (50, 50, 50)),

    "White": ([0, 0, 200], [180, 30, 255], (255, 255, 255))
}

 
    for color_name, (lower, upper, box_color) in colors.items():

        lower = np.array(lower)
        upper = np.array(upper)
#create mask useing thershold
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1000:

                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)

                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                    cv2.circle(frame, (cx, cy), 7, box_color, -1)

                    text = f"{color_name} ({cx}, {cy})"
                    cv2.putText(frame, text, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

    cv2.imshow("Multi Color Tracker", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
