import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. Dynamically load your class names from the dataset folder
dataset_path = "Urdu_Alphabet"
# Sorting ensures the labels match the exact order the model was trained on
class_names = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])

# 2. Load the trained CNN model
print("Loading CNN Model for Viva Demo...")
model = tf.keras.models.load_model("urdu_cnn_model.h5")

def predict_single_image(image_path):
    if not os.path.exists(image_path):
        print(f"\n❌ Error: The image '{image_path}' was not found in your folder.")
        print("Make sure you typed the exact file name and extension (e.g., .jpg or .png)!\n")
        return

    print(f"Processing image: {image_path}...")

    # 3. Load and Preprocess the Image
    # We must match the exact pipeline used during training: 64x64 resolution and Grayscale
    img = tf.keras.utils.load_img(image_path, target_size=(64, 64), color_mode="grayscale")
    
    # Convert the image to a numpy array
    img_array = tf.keras.utils.img_to_array(img)
    
    # The model expects a "batch" of images. We add a dummy dimension to make it a batch of 1.
    # Shape changes from (64, 64, 1) to (1, 64, 64, 1)
    img_batch = tf.expand_dims(img_array, 0)
    
    # 4. Make the Prediction
    predictions = model.predict(img_batch)
    
    # Get the index of the highest probability
    predicted_index = np.argmax(predictions[0])
    
    # Get the actual probability score
    confidence = np.max(predictions[0]) * 100
    
    # Map the index back to the folder name (e.g., "01_Alif")
    predicted_class = class_names[predicted_index]
    
    # 5. Display the Output
    print("\n" + "="*50)
    print("              VIVA PREDICTED RESULT")
    print("="*50)
    print(f"Predicted Alphabet : {predicted_class}")
    print(f"Confidence Score   : {confidence:.2f}%")
    print("="*50 + "\n")

    # Pop up a window showing the image and the model's guess
    plt.imshow(np.squeeze(img_array), cmap='gray')
    plt.title(f"Prediction: {predicted_class} ({confidence:.2f}%)")
    plt.axis('off')
    plt.show()

# ==============================================================
# PUT YOUR TEACHER'S IMAGE NAME HERE
# ==============================================================
test_image_name = "test_image.jpeg" 

predict_single_image(test_image_name)