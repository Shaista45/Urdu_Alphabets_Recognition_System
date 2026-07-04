import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow.keras.backend as K

# =====================================================================
# 1. DATA PREPROCESSING & DATA SPLIT ENGINE
# - Use RGB, larger image size and built-in validation split
# - Add data augmentation and prefetching for performance
# =====================================================================
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123

print("Loading dataset with 80/20 split and RGB images...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    "Urdu_Alphabet",
    labels='inferred',
    label_mode='int',
    validation_split=0.2,
    subset='training',
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='rgb'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "Urdu_Alphabet",
    labels='inferred',
    label_mode='int',
    validation_split=0.2,
    subset='validation',
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='rgb'
)

class_names = train_ds.class_names
num_classes = len(class_names)

# Performance: cache + prefetch
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


def process_pipeline_data(dataset, grayscale_for_hog=False):
    images_raw, labels_raw = [], []
    for imgs, lbls in dataset:
        images_raw.extend(imgs.numpy())
        labels_raw.extend(lbls.numpy())

    X_cnn = np.array(images_raw)
    y = np.array(labels_raw)

    # Compute HOG on grayscale conversion for DNN pipeline
    X_dnn = []
    for img in X_cnn:
        if img.ndim == 3:
            img_gray = np.dot(img[..., :3], [0.2989, 0.5870, 0.1140])
        else:
            img_gray = np.squeeze(img)
        features = hog(img_gray, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), visualize=False)
        X_dnn.append(features)

    return X_cnn, np.array(X_dnn), y

print("Extracting HOG features for the DNN pipeline (may take a moment)...")
X_train_cnn, X_train_dnn, y_train = process_pipeline_data(train_ds)
X_val_cnn, X_val_dnn, y_val = process_pipeline_data(val_ds)

# =====================================================================
# 2. MODEL SELECTED & IMPLEMENTATION ENGINE (Rubric Criterion 3)
# =====================================================================

# Model A: Structural Feature-Driven Deep Neural Network (DNN)
print("\n[1/2] Compiling and training improved HOG-DNN...")
# Standardize HOG features
scaler = StandardScaler()
X_train_dnn_scaled = scaler.fit_transform(X_train_dnn)
X_val_dnn_scaled = scaler.transform(X_val_dnn)

# Compute class weights to handle class imbalance if present
cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = dict(enumerate(cw))

dnn_model = models.Sequential([
    layers.Input(shape=(X_train_dnn_scaled.shape[1],)),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

dnn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

callbacks_dnn = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
]

dnn_history = dnn_model.fit(X_train_dnn_scaled, y_train, validation_data=(X_val_dnn_scaled, y_val),
                            epochs=30, batch_size=64, class_weight=class_weights, callbacks=callbacks_dnn, verbose=1)
dnn_model.save("urdu_dnn_model.h5")

# Model B: Convolutional Neural Network (CNN)
print("\n[2/2] Building CNN using transfer learning (EfficientNetB0) and augmentation...")
# Data augmentation layer
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.08),
    layers.RandomContrast(0.08)
])

# Prepare datasets for model.fit: use the original tf.data datasets (train_ds/val_ds)
base_model = tf.keras.applications.EfficientNetB0(include_top=False, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), weights='imagenet')
base_model.trainable = False

inputs = layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
x = data_augmentation(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)
cnn_model = tf.keras.Model(inputs, outputs)

cnn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

callbacks_cnn = [
    tf.keras.callbacks.ModelCheckpoint('best_cnn.h5', save_best_only=True, monitor='val_accuracy'),
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
]

# Prepare NumPy arrays for CNN training so we can pass class weights
print("Preparing NumPy arrays for CNN training (with class weights)...")
X_train_cnn_raw = X_train_cnn.astype('float32')
X_val_cnn_raw = X_val_cnn.astype('float32')
X_train_cnn_pre = tf.keras.applications.efficientnet.preprocess_input(X_train_cnn_raw)
X_val_cnn_pre = tf.keras.applications.efficientnet.preprocess_input(X_val_cnn_raw)

# Compute class weights for CNN training
cw_cnn = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights_cnn = dict(enumerate(cw_cnn))

def focal_loss(gamma=2., alpha=0.25):
    def loss(y_true, y_pred):
        y_true_o = tf.one_hot(tf.cast(tf.reshape(y_true, (-1,)), tf.int32), depth=num_classes)
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1.0 - K.epsilon())
        cross_entropy = -y_true_o * K.log(y_pred)
        weight = alpha * K.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return K.sum(loss, axis=1)
    return loss

cnn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=focal_loss(gamma=2.0, alpha=0.25), metrics=['accuracy'])

cnn_history = cnn_model.fit(X_train_cnn_pre, y_train, validation_data=(X_val_cnn_pre, y_val),
                           epochs=20, batch_size=32, class_weight=class_weights_cnn, callbacks=callbacks_cnn, verbose=1)

# Fine-tune: unfreeze top layers of the base model and continue training
base_model.trainable = True
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

cnn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss=focal_loss(gamma=2.0, alpha=0.25), metrics=['accuracy'])

fine_tune_history = cnn_model.fit(X_train_cnn_pre, y_train, validation_data=(X_val_cnn_pre, y_val),
                                  epochs=20, batch_size=32, class_weight=class_weights_cnn, callbacks=callbacks_cnn, verbose=1)

cnn_model.save("urdu_cnn_model.h5")

# =====================================================================
# 3. ADVANCED EVALUATION & GRAPH GENERATION (Rubric Criterion 4)
# =====================================================================
print("\nPlotting training history metrics for report...")

# Figure 1: Validation Accuracy Progression Graph
plt.figure(figsize=(9, 5))
plt.plot(dnn_history.history['val_accuracy'], label='DNN Validation Accuracy', linestyle='--', color='crimson')
plt.plot(cnn_history.history['val_accuracy'], label='CNN Validation Accuracy', linestyle='-', color='forestgreen')
plt.title('Urdu Characters Recognition - Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('accuracy_comparison.png')
plt.close()

# Figure 2: Validation Loss Progression Graph
plt.figure(figsize=(9, 5))
plt.plot(dnn_history.history['val_loss'], label='DNN Validation Loss', linestyle='--', color='crimson')
plt.plot(cnn_history.history['val_loss'], label='CNN Validation Loss', linestyle='-', color='forestgreen')
plt.title('Urdu Characters Recognition - Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss Value')
plt.legend()
plt.grid(True)
plt.savefig('loss_comparison.png')
plt.close()

# Calculating exact evaluation inferences
# Predictions: DNN uses scaled HOG features, CNN uses val dataset
y_pred_dnn = np.argmax(dnn_model.predict(X_val_dnn_scaled), axis=1)
dnn_final_acc = accuracy_score(y_val, y_pred_dnn)

# For CNN predictions, extract images and labels from val_ds (unbatched arrays already prepared)
X_val_cnn_raw = X_val_cnn.astype('float32')
X_val_cnn_pre = tf.keras.applications.efficientnet.preprocess_input(X_val_cnn_raw)
y_pred_cnn = np.argmax(cnn_model.predict(X_val_cnn_pre), axis=1)
cnn_final_acc = accuracy_score(y_val, y_pred_cnn)

unique_labels = np.unique(y_val)
present_names = [class_names[i] for i in unique_labels]

# =====================================================================
# 4. SIDE-BY-SIDE COMPARATIVE ANALYSIS REPORT (Rubric Criterion 5)
# =====================================================================
print("\n" + "="*60)
print("             FINAL OVERALL COMPARATIVE ANALYSIS")
print("="*60)
print(f"HOG-Feature Driven DNN Validation Accuracy: {dnn_final_acc*100:.2f}%")
print(f"Convolutional Neural Network (CNN) Validation Accuracy: {cnn_final_acc*100:.2f}%")
print("="*60 + "\n")

print("👉 Detailed Convolutional Network (CNN) Classification Performance:")
print(classification_report(y_val, y_pred_cnn, labels=unique_labels, target_names=present_names))

# Generating Confusion Matrix PNG
cm = confusion_matrix(y_val, y_pred_cnn, labels=unique_labels)
plt.figure(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=present_names, yticklabels=present_names)
plt.title('Urdu Alphabet Recognition - CNN Confusion Matrix')
plt.xlabel('Predicted Class')
plt.ylabel('True Class')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

print("✔ Script execution finished. All diagnostic images successfully saved to folder.")