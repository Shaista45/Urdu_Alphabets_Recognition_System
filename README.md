# Urdu Alphabets Recognition System

This project recognizes Urdu alphabets from images using deep learning. It includes:

- A CNN pipeline based on EfficientNetB0
- A HOG feature-based DNN pipeline
- Dataset augmentation utilities
- A single-image prediction script

## Project Structure

- `Urdu_Alphabet/` - labeled dataset organized by class folder
- `train_and_evaluate.py` - trains the models and generates evaluation plots
- `augment_dataset.py` - creates additional image samples for each class
- `predict_image.py` - runs prediction on a single image
- `accuracy_comparison.png` - validation accuracy comparison plot
- `loss_comparison.png` - validation loss comparison plot
- `confusion_matrix.png` - CNN confusion matrix plot

## Requirements

Install the Python packages used by the scripts:

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn scikit-image
```

## Dataset

Place the dataset inside the `Urdu_Alphabet/` folder, with one subfolder per alphabet class.

## Training

Run the training script:

```bash
python train_and_evaluate.py
```

This will:

- Split the dataset into training and validation sets
- Train the DNN and CNN models
- Save the trained models
- Generate comparison plots and a confusion matrix

## Data Augmentation

To generate additional samples for the dataset:

```bash
python augment_dataset.py
```

## Prediction

To predict a single image:

```bash
python predict_image.py
```

The script expects the trained CNN model file `urdu_cnn_model.h5` and the test image `test_image.jpeg`.

## Notes

- Large model files are intentionally excluded from GitHub because they are over 1 MB.
- If you retrain the project locally, the model files will be created again in your workspace.
- `predict_image.py` currently uses `test_image.jpeg` as the demo image path.