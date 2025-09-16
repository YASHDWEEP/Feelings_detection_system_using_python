import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

# Load trained CNN model
model = load_model("emotion_model.h5")

# Emotion labels (must match your dataset classes)
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Human Emotion Detection")
        self.root.geometry("800x600")
        self.root.configure(bg="lightblue")

        # Title
        self.title_label = tk.Label(root, text="😊 Human Emotion Detection 😊", 
                                    font=("Arial", 22, "bold"), bg="lightblue", fg="darkblue")
        self.title_label.pack(pady=20)

        # Video panel
        self.video_label = tk.Label(root, bg="black")
        self.video_label.pack(pady=10)

        # Emotion display
        self.emotion_var = tk.StringVar()
        self.emotion_label = tk.Label(root, textvariable=self.emotion_var,
                                      font=("Arial", 18, "bold"), bg="lightblue", fg="green")
        self.emotion_label.pack(pady=20)

        # Buttons
        self.start_button = tk.Button(root, text="▶ Start Detection", command=self.start_detection, 
                                      font=("Arial", 14), bg="green", fg="white", width=18)
        self.start_button.pack(pady=10)

        self.stop_button = tk.Button(root, text="⏹ Stop Detection", command=self.stop_detection, 
                                     font=("Arial", 14), bg="red", fg="white", width=18)
        self.stop_button.pack(pady=10)

        self.cap = None
        self.running = False

    def start_detection(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            self.running = True
            self.update_video()

    def stop_detection(self):
        if self.running:
            self.running = False
            if self.cap:
                self.cap.release()
            self.video_label.config(image="")  
            self.emotion_var.set("")

    def update_video(self):
        if self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x,y,w,h) in faces:
                    roi = gray[y:y+h, x:x+w]
                    roi = cv2.resize(roi, (48,48))
                    roi = roi.astype("float") / 255.0
                    roi = np.expand_dims(roi, axis=0)
                    roi = np.expand_dims(roi, axis=-1)

                    # Predict emotion
                    prediction = model.predict(roi, verbose=0)[0]
                    label = emotions[np.argmax(prediction)]

                    # Draw rectangle + label
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                    cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                0.9, (255,255,0), 2)

                    self.emotion_var.set(f"Detected Emotion: {label}")

                # Convert frame for Tkinter
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.config(image=imgtk)

            self.video_label.after(10, self.update_video)

if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionApp(root)
    root.mainloop()
