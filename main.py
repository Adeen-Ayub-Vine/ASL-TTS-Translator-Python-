import os
import numpy as np
from train_asl_model import train_asl_model
from tensorflow.keras.models import load_model
from realtime_asl_detection import start_realtime_detection


def check_if_model_exists(ALPHA_DATA, MODEL_PATH, IMG_SIZE):
    # Create folder if not exists
    os.makedirs("model", exist_ok=True)

    # Load or train CNN model
    if not os.path.exists(MODEL_PATH):
        print("🧠 No alphabet model found. Training CNN model...")
        cnn_model, cnn_classes = train_asl_model(ALPHA_DATA, MODEL_PATH, IMG_SIZE)
    else:
        print("✅ Loading existing model...")
        cnn_model = load_model(SAVE_MODEL_PATH)
        cnn_classes = sorted(os.listdir(ALPHABET_DATASET_PATH))
        np.save("model/classes.npy", np.array(cnn_classes))

    # Start real-time detection using CNN
    start_realtime_detection(cnn_model, cnn_classes, IMG_SIZE)


if __name__ == "__main__":
    # Path to your datasets
    ALPHABET_DATASET_PATH = "dataset/ASL_Kaggle_dataset/asl_alphabet_train/asl_alphabet_train"
    SAVE_MODEL_PATH = "model/asl_model.keras"
    # Target image size (resize images for training)
    IMG_SIZE = 64

    check_if_model_exists(ALPHABET_DATASET_PATH, SAVE_MODEL_PATH, IMG_SIZE)


    
