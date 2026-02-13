import streamlit as st
import torch
import os
from model import get_model
from dataset import get_dataloaders
from train import train_model
from PIL import Image
import torchvision.transforms as transforms

st.set_page_config(page_title="Brain Tumor Trainer", layout="wide")

st.title("Brain Tumor MRI Training Studio")

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
st.write(f"Using device: {device}")

st.sidebar.header("Settings")

data_path = st.sidebar.text_input("Dataset folder path", "./dataset")
epochs = st.sidebar.slider("Epochs", 1, 20, 5)
lr = st.sidebar.number_input("Learning Rate", 0.0001, 0.01, 0.001)
model_name = st.sidebar.selectbox("Model", ["resnet18", "efficientnet"])
batch_size = st.sidebar.slider("Batch size", 8, 64, 16)

train_btn = st.sidebar.button("Start Training")

if train_btn:
    if not os.path.exists(data_path):
        st.error("Dataset path not found")
    else:
        st.info("Loading dataset...")
        train_loader, val_loader, test_loader, classes = get_dataloaders(data_path, batch_size)

        model = get_model(model_name, len(classes))

        progress_bar = st.progress(0)
        log_area = st.empty()

        def progress_callback(epoch, loss):
            progress_bar.progress(epoch / epochs)
            log_area.text(f"Epoch {epoch}/{epochs} | Loss: {loss:.4f}")
            os.makedirs("saved_models", exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_name': model_name,
                'classes': classes
            }, "saved_models/model.pt")

        model, history = train_model(
            model,
            train_loader,
            val_loader,
            epochs,
            lr,
            device,
            progress_callback
        )

        st.success("Training complete! Model saved.")

st.header("Predict MRI")

if not os.path.exists("saved_models/model.pt"):
    st.warning("No trained model found. Please train a model first.")
else:
    uploaded = st.file_uploader("Upload MRI Image")

    if uploaded:
        img = Image.open(uploaded).convert("RGB")

        transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])

        tensor = transform(img).unsqueeze(0).to(device)

        checkpoint = torch.load("saved_models/model.pt", map_location=device)
        model = get_model(checkpoint['model_name'], len(checkpoint['classes']))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        classes = checkpoint['classes']
        model.eval()

        with torch.no_grad():
            output = model(tensor)
            pred = torch.argmax(output, dim=1).item()

        st.image(img, caption="Uploaded MRI")
        st.success(f"Prediction: {classes[pred]}")
