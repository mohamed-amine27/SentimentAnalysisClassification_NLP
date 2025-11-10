import torch
import librosa
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
class MelSequenceDataset(Dataset):
    def __init__(self, df, sr=22050, n_mels=128, duration=3.0):
        self.df = df.reset_index(drop=True)
        self.sr = sr
        self.n_mels = n_mels
        self.max_length = int(sr * duration)
        self.label_encoder = LabelEncoder()
        self.df['label'] = self.label_encoder.fit_transform(self.df['emotion'])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filepath = self.df.loc[idx, 'filepath']
        label = self.df.loc[idx, 'label']

        try:
            y, sr = librosa.load(filepath, sr=self.sr)
            if len(y) < self.max_length:
                y = np.pad(y, (0, self.max_length - len(y)))
            else:
                y = y[:self.max_length]

            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)
        except:
            mel_db = np.zeros((self.n_mels, 300))

        return torch.tensor(mel_db.T, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(df, stratify=df['emotion'], test_size=0.2, random_state=42)
train_dataset = MelSequenceDataset(train_df)
test_dataset = MelSequenceDataset(test_df)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

num_classes = len(train_dataset.label_encoder.classes_)
