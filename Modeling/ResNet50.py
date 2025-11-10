import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm
import matplotlib.pyplot as plt
from Modeling.MelSpectromDataset import train_dataset,test_loader
# 📌 Chargement du modèle ResNet50 préentraîné
model = models.resnet50(pretrained=True)

# 📌 Gèle tous les paramètres au début
for param in model.parameters():
    param.requires_grad = False

# ✅ On ne dégèle que la tête du modèle au départ
for param in model.fc.parameters():
    param.requires_grad = True

# 📌 Remplacement de la couche finale
num_classes = len(set(train_df['emotion']))
model.fc = nn.Sequential(
    nn.Dropout(0.7),
    nn.Linear(model.fc.in_features, num_classes)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Fonction de coût avec label smoothing
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

#  Optimiseur et scheduler doux
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=20, patience=5):
    best_acc = 0.0
    best_model_wts = model.state_dict()
    epochs_no_improve = 0

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss, running_corrects = 0.0, 0

        # 🔓 Décongélation progressive après quelques époques
        if epoch == 5:
            print("🔓 Décongélation de layer4...")
            for param in model.layer4.parameters():
                param.requires_grad = True
        if epoch == 10:
            print("🔓 Décongélation de layer3...")
            for param in model.layer3.parameters():
                param.requires_grad = True

        train_loop = tqdm(train_loader, desc=f"[Epoch {epoch+1}/{num_epochs}] Train", leave=False)
        for inputs, labels in train_loop:
            inputs, labels = inputs.to(device), labels.to(device).long()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.item())

        # Validation
        model.eval()
        val_loss, val_corrects = 0.0, 0
        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"[Epoch {epoch+1}/{num_epochs}] Valid", leave=False)
            for inputs, labels in val_loop:
                inputs, labels = inputs.to(device), labels.to(device).long()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, 1)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels)

        val_epoch_loss = val_loss / len(val_loader.dataset)
        val_epoch_acc = val_corrects.double() / len(val_loader.dataset)
        val_losses.append(val_epoch_loss)
        val_accs.append(val_epoch_acc.item())

        scheduler.step(epoch + val_epoch_acc.item())  

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f} | "
              f"Val Loss: {val_epoch_loss:.4f}, Acc: {val_epoch_acc:.4f}")

        # 📌 Early stopping
        if val_epoch_acc > best_acc + 0.001:
            best_acc = val_epoch_acc
            best_model_wts = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print("⏹️ Early stopping déclenché.")
            break

    # 📊 Affichage des courbes
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend(); plt.title("Loss Evolution")

    plt.subplot(1,2,2)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.legend(); plt.title("Accuracy Evolution")
    plt.show()

    print(f"\n✅ Meilleure précision validation : {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, recall_score
import seaborn as sns
import matplotlib.pyplot as plt

def evaluate_model(model, dataloader, label_encoder):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="🔍 Évaluation", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # ✅ Calcul des métriques
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')

    print("📊 Accuracy :", f"{acc:.4f}")
    print("📊 F1 Score :", f"{f1:.4f}")
    print("📊 Recall   :", f"{recall:.4f}")
    print("\n📋 Classification Report :")
    print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))

    # ✅ Matrice de confusion
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.xlabel("Prédictions")
    plt.ylabel("Vérités")
    plt.title("🧩 Matrice de confusion")
    plt.tight_layout()
    plt.show()

# Récupérer l’encodeur depuis le dataset
label_encoder = train_dataset.label_encoder

# Évaluation
evaluate_model(model, test_loader, label_encoder)