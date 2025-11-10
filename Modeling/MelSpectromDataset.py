
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from io import BytesIO
import numpy as np
from sklearn.preprocessing import LabelEncoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

from torchvision.transforms import ToPILImage

class MelSpectrogramDataset(Dataset):
    def __init__(self, df, transform=None, sr=22050, n_mels=128):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.sr = sr
        self.n_mels = n_mels
        self.label_encoder = LabelEncoder()
        self.df['label'] = self.label_encoder.fit_transform(self.df['emotion'])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filepath = self.df.loc[idx, 'filepath']
        label = self.df.loc[idx, 'label']

        try:
            y, sr = librosa.load(filepath, sr=self.sr)
            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels)
            mel_db = librosa.power_to_db(mel, ref=np.max)
        except:
            mel_db = np.zeros((self.n_mels, 300))

        # Normalisation [0, 1]
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)

        # Convertir en RGB
        mel_tensor = torch.tensor(mel_db).unsqueeze(0).repeat(3, 1, 1)  # (3, n_mels, time)

        # Resize, Normalisation via transform
        if self.transform:
            mel_tensor = self.transform(mel_tensor)

        return mel_tensor, label
    import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
# Transformer pour redimensionner les spectrogrammes à une taille fixe

transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Redimensionnement des images
    
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalisation
])

train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['emotion'], random_state=42)

train_dataset = MelSpectrogramDataset(train_df,transform=transform)
test_dataset = MelSpectrogramDataset(test_df,transform=transform)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
print(train_df['emotion'].unique())           # valeurs originales
print(np.unique(train_dataset.df['label']))   # labels encodés
print("Nombre de classes :", len(set(train_dataset.df['label'])))


