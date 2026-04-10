import cv2
import time
import tkinter as tk
import winsound
import os
import numpy as np
from PIL import Image, ImageTk
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Global variables
cap = None

# Load pre-trained face and eye cascade classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Paths for drowsy and non-drowsy images
drowsy_path = "C:\\Users\\ruchi\\OneDrive\\Desktop\\Drowsiness-Detection-System-in-Drivers-using-Machine-Learning-and-Python--main\\Drowsy Images"
non_drowsy_path = "C:\\Users\\ruchi\\OneDrive\\Desktop\\Drowsiness-Detection-System-in-Drivers-using-Machine-Learning-and-Python--main\\Non Drowsy Images"

# Start camera
def start_camera():
    global cap
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Failed to open the camera")
        return
    run_camera_loop()

# Stop camera
def stop_camera():
    global cap
    if cap is not None:
        cap.release()
        cv2.destroyAllWindows()

# Function to capture and save images
def capture_and_save_image(frame, is_drowsy):
    folder_path = drowsy_path if is_drowsy else non_drowsy_path
    filename = os.path.join(folder_path, f"image_{int(time.time())}.jpg")
    cv2.imwrite(filename, frame)
    print("Image captured:", filename)
    if is_drowsy:
        winsound.Beep(500, 1000)

# Reload images from folder
def reload_images(folder_path, label, target_shape):
    images, labels = [], []
    for filename in os.listdir(folder_path):
        img = cv2.imread(os.path.join(folder_path, filename), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img_resized = cv2.resize(img, target_shape)
            images.append(img_resized)
            labels.append(label)
    return images, labels

# Camera loop
def run_camera_loop():
    global cap
    if cap is None or not cap.isOpened():
        print("Error: Camera is not opened")
        return
    
    ret, frame = cap.read()
    if ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            roi_color = frame[y:y+h, x:x+w]
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)

            is_drowsy = detect_drowsiness(eyes)
            capture_and_save_image(roi_color, is_drowsy)

            label = "Drowsy" if is_drowsy else "Non Drowsy"
            color = (0, 0, 255) if is_drowsy else (0, 255, 0)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) == 27:  # Exit on pressing 'Esc'
        stop_camera()
        return

    root.after(10, run_camera_loop)

# Detect drowsiness based on eye presence
def detect_drowsiness(eyes):
    return len(eyes) == 0  # Drowsy if no eyes detected

# CNN Model
def cnn_model(drowsy_images, non_drowsy_images, drowsy_labels, non_drowsy_labels):
    X = np.array(drowsy_images + non_drowsy_images)
    y = np.concatenate([drowsy_labels, non_drowsy_labels])

    min_size = min(len(X), len(y))
    X, y = X[:min_size], y[:min_size]

    X = X / 255.0
    X = X.reshape(-1, X.shape[1], X.shape[2], 1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cnn = Sequential([
        Conv2D(4, (2, 2), activation='relu', input_shape=(X_train.shape[1], X_train.shape[2], 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(8, (2, 2), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    cnn.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

    loss, accuracy = cnn.evaluate(X_test, y_test)
    print("CNN Accuracy:", accuracy)

# KNN Model
def knn_model():
    common_shape = (100, 100)
    drowsy_images, drowsy_labels = reload_images(drowsy_path, 1, common_shape)
    non_drowsy_images, non_drowsy_labels = reload_images(non_drowsy_path, 0, common_shape)

    X = np.concatenate([drowsy_images, non_drowsy_images])
    y = np.concatenate([drowsy_labels, non_drowsy_labels])

    X_flat = np.array([img.flatten() for img in X])
    X_train, X_test, y_train, y_test = train_test_split(X_flat, y, test_size=0.2, random_state=42)

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("KNN Accuracy:", accuracy)

# Random Forest Model
def random_forest_model():
    common_shape = (100, 100)
    drowsy_images, drowsy_labels = reload_images(drowsy_path, 1, common_shape)
    non_drowsy_images, non_drowsy_labels = reload_images(non_drowsy_path, 0, common_shape)

    X = np.concatenate([drowsy_images, non_drowsy_images])
    y = np.concatenate([drowsy_labels, non_drowsy_labels])

    X_flat = np.array([img.flatten() for img in X])
    X_train, X_test, y_train, y_test = train_test_split(X_flat, y, test_size=0.2, random_state=42)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("Random Forest Accuracy:", accuracy)

# Main function to start the GUI
if __name__ == "__main__":

    # Initialize tkinter
    root = tk.Tk()
    root.title("Drowsiness Detection")

    # Create a frame
    frame = tk.Frame(root)
    frame.pack(padx=60, pady=60)

    # Create a label for the camera feed
    label = tk.Label(frame)
    label.pack()

    # Create buttons
    open_camera_button = tk.Button(frame, text="Open Camera", command=start_camera)
    open_camera_button.pack(side=tk.LEFT, padx=10)

    stop_button = tk.Button(frame, text="Close Camera", command=stop_camera)
    stop_button.pack(side=tk.LEFT, padx=20)

    root.mainloop()

    # Load images and run models
    target_shape = (100, 100)
    drowsy_images, drowsy_labels = reload_images(drowsy_path, 1, target_shape)
    non_drowsy_images, non_drowsy_labels = reload_images(non_drowsy_path, 0, target_shape)

    cnn_model(drowsy_images, non_drowsy_images, drowsy_labels, non_drowsy_labels)
    knn_model()
    random_forest_model()