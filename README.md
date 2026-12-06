# PROJECT-Face-Detection-with-Haar-Cascades
## Name : DAKSHA C
## Reg No : 212224230048


## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  

## PROGRAM

```


import cv2
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

# ==================================================
# 1. LOAD HAAR CASCADE CLASSIFIERS
# ==================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

print("Face Cascade Loaded:", not face_cascade.empty())
print("Eye Cascade Loaded:", not eye_cascade.empty())


# ==================================================
# 2. READ AND DISPLAY GROUP IMAGE
# ==================================================

image = cv2.imread('group.jpg')

if image is None:
    raise FileNotFoundError("Image not found. Check group.jpg filename.")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 6))
plt.imshow(image_rgb)
plt.title("Original Group Image")
plt.axis('off')
plt.show()


# ==================================================
# 3. EXTRACT ROI (REGION OF INTEREST)
# ==================================================

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:
    roi = image[y:y+h, x:x+w]

    plt.figure(figsize=(4, 4))
    plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    plt.title("Extracted Face ROI")
    plt.axis('off')
    plt.show()


# ==================================================
# 4. FACE DETECTION USING HAAR CASCADE
# ==================================================

image = cv2.imread('group.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:
    cv2.rectangle(
        image,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Group Face Detection")
plt.axis('off')
plt.show()

print("Number of faces detected:", len(faces))


# ==================================================
# 5. EYE DETECTION USING HAAR CASCADE
# ==================================================

image = cv2.imread('group.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:

    # Draw face rectangle
    cv2.rectangle(
        image,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    # Extract face ROI
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = image[y:y+h, x:x+w]

    # Detect eyes
    eyes = eye_cascade.detectMultiScale(
        roi_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Draw eye rectangles
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            roi_color,
            (ex, ey),
            (ex+ew, ey+eh),
            (255, 0, 0),
            2
        )

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Face and Eye Detection")
plt.axis('off')
plt.show()


# ==================================================
# 6. REAL-TIME FACE DETECTION USING WEBCAM
# ==================================================

import cv2
import matplotlib.pyplot as plt
from IPython.display import display

# Open webcam
cap = cv2.VideoCapture(0)

# Create Matplotlib figure
fig, ax = plt.subplots(figsize=(8, 6))

display_handle = display(fig, display_id=True)

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Unable to access webcam")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Draw rectangle and label
    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "FACE",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Display using Matplotlib
    ax.clear()
    ax.imshow(frame)
    ax.set_title("Real-Time Face Detection")
    ax.axis('off')

    display_handle.update(fig)
    plt.pause(0.03)

    if not cap.isOpened():
        break

# Release webcam
cap.release()
plt.close(fig)
```

### OUTPUT:

## Original Input Image

<img width="552" height="288" alt="Screenshot 2026-12-06 182621" src="https://github.com/user-attachments/assets/79e765ef-88f4-4d09-a761-af3c20d0790d" />

## Extracted ROI:
<img width="507" height="280" alt="Screenshot 2026-12-06 182957" src="https://github.com/user-attachments/assets/ffb142a6-07ce-4594-b14f-7704e814a024" />
 

## Canny Edge Detection :
<img width="488" height="282" alt="Screenshot 2026-12-06 182631" src="https://github.com/user-attachments/assets/61ad22fb-a5b9-4588-bde8-7db1025a66d5" />

## Contour Detection :
<img width="492" height="270" alt="Screenshot 2026-12-06 182639" src="https://github.com/user-attachments/assets/9db393a0-d6e6-41b4-bd48-76954ae0a8c9" />

## Face Detection Using Haar Cascade:
<img width="587" height="335" alt="Screenshot 2026-12-06 182717" src="https://github.com/user-attachments/assets/9e1d325c-80a3-4e43-abd6-642e3323eb5e" />

## Face and Eye Detection:
<img width="581" height="330" alt="Screenshot 2026-12-06 182723" src="https://github.com/user-attachments/assets/b20924e3-6adf-4cbb-b388-1d7f7c4c11b2" />


## Real-Time Face Detection Using Webcam: 
<img width="867" height="655" alt="Screenshot 2026-12-06 182736" src="https://github.com/user-attachments/assets/cbda276d-cf3a-459c-962b-0684a7b8062c" />

### RESULT :
Thus, the Face Detection System was successfully implemented using Python and OpenCV with Haar Cascade classifiers.

































