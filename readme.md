📂 Project Structure
Emotion-Detection/
│
├── dataset/               # Folder containing training images (organized by emotion labels)
│   ├── happy/
│   ├── sad/
│   ├── angry/
│   ├── neutral/
│
├── models/                # Saved trained models
│   └── emotion_model.h5
│
├── rewat.py               # Main GUI application (real-time detection)
├── train_model.py         # Script to train the CNN model
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation


⚙️ Installation

Clone or download this repository.

Install required dependencies:

pip install -r requirements.txt

requirements.txt should include:
tensorflow
keras
opencv-python
numpy
pillow
tkintertable

Training the Model

dataset/
├── happy/
├── sad/
├── angry/
├── neutral/

Run the training script:
python train_model.py

The trained model will be saved in the models/ folder as:
models/emotion_model.h5


🎥 Running the Real-Time Detection

After training, run the GUI application:
python face.py

This will open a window showing:

Live webcam feed

A green box around detected faces

The predicted emotion displayed above the face and at the bottom of the UI

🚀 Features

✅ Real-time face detection using OpenCV
✅ Emotion classification using CNN (Keras/TensorFlow)
✅ Tkinter-based graphical interface
✅ Custom dataset support (train with your own images)
✅ Live webcam or test image fallback

📊 Supported Emotions

Happy

Sad

Angry

Neutral

Surprise (optional, if included in dataset)

🔮 Future Improvements

Add more emotions (Disgust, Fear, etc.)

Use a pre-trained model (FER-2013, AffectNet) for higher accuracy

Deploy as a web app (Flask/Django + React)

Add voice feedback for detected emotions

👨‍💻 Author

Developed by Rewat Khedkar ✨
