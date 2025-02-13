import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np
import onnxruntime as ort
from picamera2 import Picamera2

# Load ONNX model using onnxruntime
model_path = "C:/PD1/Tkinter/yolov5/runs/train/custom_model/weights/best.onnx"
session = ort.InferenceSession(model_path)

# Initialize Raspberry Pi Camera
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.configure("preview")
picam2.start()

# Function to preprocess input image
def preprocess(image):
    image = cv2.resize(image, (640, 640))  # Resize to match YOLOv5 input
    image = image / 255.0  # Normalize
    image = image.transpose(2, 0, 1)  # Change to (C, H, W) format
    image = np.expand_dims(image, axis=0).astype(np.float32)  # Add batch dimension
    return image

# Function to perform inference and return bounding boxes
def detect_objects(image):
    input_tensor = preprocess(image)
    outputs = session.run(None, {session.get_inputs()[0].name: input_tensor})
    
    # Process ONNX output (adjust indices based on your model's format)
    predictions = outputs[0][0]  # First batch
    detected_objects = []
    
    for pred in predictions:
        x1, y1, x2, y2, conf, class_id = pred[:6]
        if conf > 0.5:  # Confidence threshold
            detected_objects.append((int(x1), int(y1), int(x2), int(y2), int(class_id)))
    
    return detected_objects

# Function to process video feed in real-time
def video_stream():
    frame = picam2.capture_array()
    if frame is None:
        root.after(10, video_stream)
        return
    
    # Convert to correct format
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    # Perform detection
    detections = detect_objects(frame)

    # Draw bounding boxes
    for x1, y1, x2, y2, class_id in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Angle: {class_id}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Convert frame to ImageTk format
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img = img.resize((640, 480))
    img_tk = ImageTk.PhotoImage(img)

    # Update the UI with the new frame
    result_image_label.config(image=img_tk)
    result_image_label.image = img_tk

    # Update angle text
    detected_angles = [str(obj[4]) for obj in detections]  # Extract class IDs
    angle_text_label.config(text=f"Detected Angle: {', '.join(detected_angles) if detected_angles else 'N/A'}")

    # Schedule the next frame update
    root.after(10, video_stream)

# Set up the main window
root = tk.Tk()
root.title("Real-Time Image Angle Detection")
root.geometry("800x500")
root.configure(bg="#f4f4f4")

# Frame for Video Feed
video_frame = tk.Frame(root, bg="#e6f0fa", width=640, height=480)
video_frame.pack_propagate(False)
video_frame.pack(pady=10)

result_image_label = tk.Label(video_frame, bg="#003366")
result_image_label.pack()

# Detected angle text
angle_text_label = tk.Label(
    root, text="Detected Angle: N/A", font=("Helvetica", 14, "bold"),
    bg="#00509e", fg="white", width=30, height=2
)
angle_text_label.pack(pady=10)

# Start video processing
video_stream()

# Run the application
root.mainloop()

# Release resources when the window is closed
picam2.stop()
