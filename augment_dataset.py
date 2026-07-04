import os
import glob
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

# 1. Path to your main dataset directory inside VS Code
dataset_path = "Urdu_Alphabet"

# 2. Define the Augmentation Strategy (Safe configurations for Urdu)
datagen = ImageDataGenerator(
    rotation_range=8,       # Slightly slants the writing (±8 degrees)
    width_shift_range=0.08, # Moves the letter slightly left/right
    height_shift_range=0.08,# Moves the letter slightly up/down
    zoom_range=0.08,        # Changes camera distance slightly
    fill_mode='nearest'     # Fills any empty pixels cleanly
)

# 3. Target number of total images per folder (original + augmented)
# To get a highly robust dataset from your 300 total images, aim for 30-40 images per letter folder.
TARGET_COUNT_PER_FOLDER = 15

print("Starting batch data augmentation...\n")

# Loop through each alphabet directory (01_Alif, 02_Bay, etc.)
for folder_name in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder_name)
    
    # Process only actual directories
    if os.path.isdir(folder_path):
        # Find all images inside regardless of their names (untitled, png, jpg)
        image_paths = (glob.glob(os.path.join(folder_path, "*.png")) + 
                       glob.glob(os.path.join(folder_path, "*.jpg")) + 
                       glob.glob(os.path.join(folder_path, "*.jpeg")))
        
        current_count = len(image_paths)
        
        # Skip if folder is empty
        if current_count == 0:
            print(f"Skipping empty folder: {folder_name}")
            continue
            
        images_needed = TARGET_COUNT_PER_FOLDER - current_count
        
        if images_needed <= 0:
            print(f"✔ Folder {folder_name} already has enough images ({current_count}).")
            continue

        print(f"Processing '{folder_name}': Current count = {current_count}. Generating {images_needed} new variations...")
        
        generated = 0
        while generated < images_needed:
            for img_path in image_paths:
                if generated >= images_needed:
                    break
                
                try:
                    # Load the image
                    img = load_img(img_path)
                    x = img_to_array(img)
                    x = x.reshape((1,) + x.shape) # Reshape to match Keras expectations
                    
                    # Generate one modified version and save it into the same folder
                    for batch in datagen.flow(x, batch_size=1, 
                                              save_to_dir=folder_path, 
                                              save_prefix='augmented', 
                                              save_format='png'):
                        generated += 1
                        break # Break inner loop to alternate between original pictures
                except Exception as e:
                    print(f"Error processing image {img_path}: {e}")
                    break

print("\n🎉 Dataset successfully multiplied! Check your VS Code file explorer.")