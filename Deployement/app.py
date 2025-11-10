
import os
import torch
import numpy as np
import librosa
from flask import Flask, request, jsonify, render_template
from torchvision import models, transforms

app = Flask(__name__, template_folder='templates', static_folder='static')

# Chemins
MODEL_PATH = r"C:\Users\moham\Downloads\best_resnet50_emotion.pth"

SR = 22050
N_MELS = 128
LABELS = ['Anger', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness']

# Transforms
transform = transforms.Compose([
    transforms.Resize((300, 128)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Modèle
def load_model():
    model = models.resnet50(pretrained=False)
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.7),
        torch.nn.Linear(model.fc.in_features, len(LABELS))
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model

model = load_model()

def preprocess_audio(filepath):
    y, sr = librosa.load(filepath, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=20)
    y = y / (np.max(np.abs(y)) + 1e-6)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)

    mel_tensor = torch.tensor(mel_norm).unsqueeze(0).repeat(3, 1, 1)
    mel_tensor = transform(mel_tensor).unsqueeze(0)
    return mel_tensor

def predict_emotion(filepath):
    input_tensor = preprocess_audio(filepath)
    with torch.no_grad():
        output = model(input_tensor)
        pred_idx = torch.argmax(output, dim=1).item()
        return LABELS[pred_idx]

# 👇 Page d'accueil : formulaire HTML
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# 🔍 POST pour prédiction
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", error="Aucun fichier reçu.")

    file = request.files["file"]
    if not file.filename.endswith(".wav"):
        return render_template("index.html", error="Veuillez uploader un fichier .wav.")

    temp_path = "temp.wav"
    file.save(temp_path)

    try:
        emotion = predict_emotion(temp_path)
        return render_template("index.html", prediction=emotion)
    except Exception as e:
        return render_template("index.html", error=f"Erreur : {str(e)}")
    finally:
        os.remove(temp_path)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
