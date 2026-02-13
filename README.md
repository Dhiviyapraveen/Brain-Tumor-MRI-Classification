# Brain Tumor MRI Classification

Deep learning solution for classifying MRI scans into 4 categories: glioma, meningioma, pituitary, and no tumor.

## Performance
- **Accuracy**: 98%
- **Macro F1-Score**: 0.9757

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Glioma | 1.00 | 0.96 | 0.98 |
| Meningioma | 0.94 | 0.96 | 0.95 |
| No Tumor | 1.00 | 1.00 | 1.00 |
| Pituitary | 0.97 | 0.99 | 0.98 |

## Approach
Used EfficientNet-B0 with Transfer Learning. Trained for 3 epochs on MPS (Apple Silicon). Data augmentation includes random rotation and horizontal flips.

## Project Structure
- `notebooks/solution.py`: Main training and evaluation script.
- `app.py`: Streamlit interface for live prediction.
- `outputs/`: Metrics, submission.csv, and plots.
- `models/`: Best trained weights.

## Usage
### 1. Training
Run from the project root:
```bash
python notebooks/solution.py
```

### 2. Live Prediction
Launch the app:
```bash
streamlit run app.py
```
Upload an MRI image to get a prediction based on the saved model.
