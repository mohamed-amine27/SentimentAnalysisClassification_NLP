import os
import librosa
import pandas as pd
def parse_emodb(emodb_dir):
    data = []
    emotion_map = {
        'W': 'Anger', 'L': 'Boredom', 'E': 'Disgust',
        'A': 'Fear', 'F': 'Happiness', 'T': 'Sadness', 'N': 'Neutral'
    }
    for file in os.listdir(emodb_dir):
        if file.endswith('.wav'):
            emo_code = file[5]
            if emo_code in emotion_map:
                data.append({
                    'filepath': os.path.join(emodb_dir, file),
                    'emotion': emotion_map[emo_code],
                    'dataset': 'EMODB'
                })
    return pd.DataFrame(data)
def parse_ravdess(ravdess_dir):
    data = []
    emotion_map = {
        '01': 'Neutral', '02': 'Calm', '03': 'Happiness', '04': 'Sadness',
        '05': 'Anger', '06': 'Fear', '07': 'Disgust', '08': 'Surprise'
    }
    for file in os.listdir(ravdess_dir):
        if file.endswith('.wav'):
            parts = file.split('-')
            if len(parts) >= 3:
                emotion_code = parts[2]
                if emotion_code in emotion_map:
                    data.append({
                        'filepath': os.path.join(ravdess_dir, file),
                        'emotion': emotion_map[emotion_code],
                        'dataset': 'RAVDESS'
                    })
    return pd.DataFrame(data)
import os
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm
import scipy.signal


target_sr = 22050 
cutoff_freq = 3000 
n_fft = 1024
hop_length = 256
n_mels = 80
# # 🎼 Conversion en mel-spectrogramme + Z-score
def audio_to_melspectrogram(y, sr=22050):
     mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft,
                                          hop_length=hop_length, n_mels=n_mels)
     mel_db = librosa.power_to_db(mel, ref=np.max)
     mel_norm = (mel_db - np.mean(mel_db)) / np.std(mel_db)
     return mel_norm
# 📦 Fonction de réduction du bruit
def reduce_noise(y, sr):
    nyquist = 0.5 * sr
    normal_cutoff = cutoff_freq / nyquist
    b, a = scipy.signal.butter(6, normal_cutoff, btype='low', analog=False)
    return scipy.signal.filtfilt(b, a, y)


def process_dataset(dataset_name, source_dir, normalized_dir, denoised_dir, mel_dir):
    os.makedirs(normalized_dir, exist_ok=True)
    os.makedirs(denoised_dir, exist_ok=True)
    os.makedirs(mel_dir, exist_ok=True)

    print(f"\n🔁 Traitement du dataset : {dataset_name}")

    # 🔊 Normalisation
    print("📥 Normalisation des fichiers...")
    for file in tqdm(os.listdir(source_dir)):
        if file.endswith('.wav'):
            filepath = os.path.join(source_dir, file)
            try:
                y, sr = librosa.load(filepath, sr=target_sr)
                y = y / np.max(np.abs(y))  # [-1, 1]
                sf.write(os.path.join(normalized_dir, file), y, sr)
            except Exception as e:
                print(f"[Normalisation] Erreur fichier {file} : {e}")

    # 🔇 Débruitage
    print("📥 Débruitage des fichiers...")
    for file in tqdm(os.listdir(normalized_dir)):
        if file.endswith('.wav'):
            filepath = os.path.join(normalized_dir, file)
            try:
                y, sr = librosa.load(filepath, sr=None)
                y_denoised = reduce_noise(y, sr)
                sf.write(os.path.join(denoised_dir, file), y_denoised, sr)
            except Exception as e:
                print(f"[Débruitage] Erreur fichier {file} : {e}")

    print(f"✅ {dataset_name} terminé. {len(os.listdir(denoised_dir))} fichiers débruités sauvegardés.")

    # 🎼 Conversion mel-spectrogrammes + Z-score
    print("🎼 Conversion en mel-spectrogrammes + Z-score...")
    for file in tqdm(os.listdir(denoised_dir)):
        if file.endswith('.wav'):
            filepath = os.path.join(denoised_dir, file)
            try:
                y, sr = librosa.load(filepath, sr=target_sr)
               
                mel = audio_to_melspectrogram(y, sr)
                mel_path = os.path.join(mel_dir, file.replace('.wav', '.npy'))
                np.save(mel_path, mel)
            except Exception as e:
                print(f"[MelSpec] Erreur fichier {file} : {e}")

    print(f"✅ {dataset_name} terminé. {len(os.listdir(mel_dir))} spectrogrammes sauvegardés.")

    
    


emodb_source = r"C:\Users\moham\EmoDB\wav"
emodb_normalized = r"C:\Users\moham\EmoDB\normalized_emodb"
emodb_denoised = r"C:\Users\moham\EmoDB\denoised_emodb"


ravdess_source = r"C:\Users\moham\RAVDESS"  
ravdess_normalized = r"C:\Users\moham\RAVDESS\normalized_ravdess"
ravdess_denoised = r"C:\Users\moham\RAVDESS\denoised_ravdess"


def flatten_ravdess(source_dir, flat_dir):
    os.makedirs(flat_dir, exist_ok=True)
    for actor in os.listdir(source_dir):
        actor_path = os.path.join(source_dir, actor)
        if os.path.isdir(actor_path):
            for file in os.listdir(actor_path):
                if file.endswith('.wav'):
                    src = os.path.join(actor_path, file)
                    dst = os.path.join(flat_dir, f"{actor}_{file}")
                    if not os.path.exists(dst):
                        shutil.copy(src, dst)

import shutil
flat_ravdess_source = r"C:\Users\moham\RAVDESS\flat"
flatten_ravdess(ravdess_source, flat_ravdess_source)
emodb_mel = r"C:\Users\moham\EmoDB\mel_emodb"
ravdess_mel = r"C:\Users\moham\RAVDESS\mel_ravdess"

process_dataset("EMODB", emodb_source, emodb_normalized, emodb_denoised, emodb_mel)
process_dataset("RAVDESS", flat_ravdess_source, ravdess_normalized, ravdess_denoised, ravdess_mel)

import os
import librosa
import soundfile as sf
from tqdm import tqdm

def trim_silence(y):
    y_trimmed, _ = librosa.effects.trim(y, top_db=20)
    return y_trimmed

def apply_trim_to_folder(source_dir, output_dir, sr=22050):
    os.makedirs(output_dir, exist_ok=True)
    print(f"✂️ Trim silence dans : {source_dir}")

    for file in tqdm(os.listdir(source_dir)):
        if file.endswith('.wav'):
            try:
                filepath = os.path.join(source_dir, file)
                y, _ = librosa.load(filepath, sr=sr)
                y_trimmed = trim_silence(y)

                save_path = os.path.join(output_dir, file)
                sf.write(save_path, y_trimmed, sr)
            except Exception as e:
                print(f"[Trim] Erreur fichier {file} : {e}")
denoised_emodb = r"C:\Users\moham\EmoDB\denoised_emodb"
trimmed_emodb = r"C:\Users\moham\EmoDB\trimmed_emodb"

denoised_ravdess = r"C:\Users\moham\RAVDESS\denoised_ravdess"
trimmed_ravdess = r"C:\Users\moham\RAVDESS\trimmed_ravdess"

apply_trim_to_folder(denoised_emodb, trimmed_emodb)
apply_trim_to_folder(denoised_ravdess, trimmed_ravdess)


emodb_df = parse_emodb(trimmed_emodb)
ravdess_df = parse_ravdess(trimmed_ravdess)
emodb_df = parse_emodb(trimmed_emodb)
ravdess_df = parse_ravdess(trimmed_ravdess)

# Harmonisation
emotions_commun = ['Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Neutral']
emodb_df = emodb_df[emodb_df['emotion'].isin(emotions_commun)]
ravdess_df = ravdess_df[ravdess_df['emotion'].isin(emotions_commun)]

# 🔁 Mise à jour des chemins vers les spectrogrammes .npy
emodb_df['filepath'] = emodb_df['filepath'].apply(
    lambda path: path.replace('trimmed_emodb', 'mel_emodb').replace('.wav', '.npy')
)

ravdess_df['filepath'] = ravdess_df['filepath'].apply(
    lambda path: path.replace('trimmed_ravdess', 'mel_ravdess').replace('.wav', '.npy')
)

# Fusion
df = pd.concat([emodb_df, ravdess_df]).reset_index(drop=True)
