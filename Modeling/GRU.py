from Modeling.MelSequenceDataset import train_loader,test_loader,train_dataset,num_classes
import torch.nn as nn
class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(GRUClassifier, self).__init__()
        self.gru = nn.GRU(input_size=input_size,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True,
                          bidirectional=True)
        self.dropout = nn.Dropout(0.5)  # augmenté
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        out = gru_out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import copy

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GRUClassifier(input_size=128, hidden_size=64, num_layers=2, num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
EPOCHS = 40

# Pour suivre les métriques
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

best_val_acc = 0.0
best_model_state = copy.deepcopy(model.state_dict())  # Copie initiale

for epoch in range(EPOCHS):
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0

    for mel, label in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{EPOCHS}"):
        mel, label = mel.to(device), label.to(device).long()

        optimizer.zero_grad()
        outputs = model(mel)
        loss = criterion(outputs, label)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        train_total += label.size(0)
        train_correct += (preds == label).sum().item()

    avg_train_loss = train_loss / len(train_loader)
    train_acc = 100.0 * train_correct / train_total

    # Phase de validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for mel, label in test_loader:
            mel, label = mel.to(device), label.to(device).long()
            outputs = model(mel)
            loss = criterion(outputs, label)

            val_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            val_total += label.size(0)
            val_correct += (preds == label).sum().item()

    avg_val_loss = val_loss / len(test_loader)
    val_acc = 100.0 * val_correct / val_total

    # Enregistrer métriques
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch+1}: "
          f"Train Loss={avg_train_loss:.4f}, Train Acc={train_acc:.2f}%, "
          f"Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.2f}%")

    # Mettre à jour le meilleur modèle en mémoire
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state = copy.deepcopy(model.state_dict())
        print(f"✅ Nouveau meilleur modèle en mémoire (Val Acc = {val_acc:.2f}%)")

# Charger le meilleur modèle en mémoire
model.load_state_dict(best_model_state)
print(f"\n🔁 Meilleur modèle chargé avec Val Acc = {best_val_acc:.2f}%")

# Retourner le modèle
best_model = model
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def evaluate_model(model, loader, label_encoder):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            outputs = model(x_batch)
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(y_batch.numpy())
            y_pred.extend(preds.cpu().numpy())

    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()
evaluate_model(model, test_loader, train_dataset.label_encoder)  

