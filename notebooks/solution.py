import os
import sys
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import get_dataloaders
from model import get_model
from train import train_model

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_dir = os.path.join(base_dir, "dataset")
    batch_size = 32
    epochs = 3
    lr = 0.001

    train_loader, val_loader, test_loader, classes = get_dataloaders(data_dir, batch_size=batch_size)
    
    model = get_model(name="efficientnet", num_classes=len(classes))
    model, history = train_model(model, train_loader, val_loader, epochs, lr, device)

    models_dir = os.path.join(base_dir, "models")
    outputs_dir = os.path.join(base_dir, "outputs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    torch.save(model.state_dict(), os.path.join(models_dir, "best_model.pth"))

    plt.figure(figsize=(10, 5))
    plt.plot(history)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(os.path.join(outputs_dir, "training_curves.png"))
    
    model.eval()
    all_preds = []
    all_labels = []
    image_ids = []
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            for j in range(len(images)):
                idx = i * batch_size + j
                img_path, _ = test_loader.dataset.samples[idx]
                image_ids.append(os.path.basename(img_path))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(outputs_dir, "confusion_matrix.png"))

    f1 = f1_score(all_labels, all_preds, average='macro')
    
    report = classification_report(all_labels, all_preds, target_names=classes)
    with open(os.path.join(outputs_dir, "metrics.txt"), "w") as f:
        f.write(f"Macro F1-Score: {f1:.4f}\n\n")
        f.write(report)

    submission = pd.DataFrame({
        "ImageId": image_ids,
        "Class": [classes[p] for p in all_preds]
    })
    submission.to_csv(os.path.join(outputs_dir, "submission.csv"), index=False)

if __name__ == "__main__":
    run()
