import os
import cv2
import numpy as np
import random
from tensorflow.keras.utils import Sequence, to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Input, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# -------------------
# ASL Data Generator
# -------------------
class ASLDataGenerator(Sequence):
    def __init__(self, X_paths, Y, batch_size=32, img_size=64, n_classes=26, shuffle=True, augment=False, **kwargs):
        super().__init__(**kwargs) 
        self.X_paths = X_paths
        self.Y = Y
        self.batch_size = batch_size
        self.img_size = img_size
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.augment = augment
        self.indices = np.arange(len(self.X_paths))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        X_batch, Y_batch = [], []

        for i in batch_indices:
            img_path = self.X_paths[i]
            img = cv2.imread(img_path)
            img = cv2.resize(img, (self.img_size, self.img_size))
            if self.augment:
                img = self.apply_augmentation(img)
            X_batch.append(img)
            Y_batch.append(self.Y[i])

        X_batch = np.array(X_batch, dtype=np.float32) / 255.0
        Y_batch = to_categorical(Y_batch, num_classes=self.n_classes)
        return X_batch, Y_batch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def apply_augmentation(self, img):
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((self.img_size/2, self.img_size/2), angle, 1)
        img = cv2.warpAffine(img, M, (self.img_size, self.img_size))
        if random.random() < 0.5:
            factor = random.uniform(0.7, 1.3)
            img = np.clip(img * factor, 0, 255).astype(np.uint8)
        return img

# -------------------
# Train CNN Model
# -------------------
def train_asl_model(alphabet_dataset, save_path, IMG_SIZE=64, augment=True):
    # Load dataset
    X_paths, Y = [], []
    alphabet_folders = sorted(os.listdir(alphabet_dataset))
    for label, folder in enumerate(alphabet_folders):
        folder_path = os.path.join(alphabet_dataset, folder)
        if not os.path.isdir(folder_path):
            continue
        for img_file in os.listdir(folder_path):
            X_paths.append(os.path.join(folder_path, img_file))
            Y.append(label)

    n_classes = len(alphabet_folders)

    # Split train/validation
    X_train, X_val, Y_train, Y_val = train_test_split(X_paths, Y, test_size=0.2, random_state=42)

    train_gen = ASLDataGenerator(X_train, Y_train, batch_size=32, img_size=IMG_SIZE, n_classes=n_classes, augment=augment)
    val_gen = ASLDataGenerator(X_val, Y_val, batch_size=32, img_size=IMG_SIZE, n_classes=n_classes, augment=False)

    # Build CNN
    model = Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        Conv2D(32, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        GlobalAveragePooling2D(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    es = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
    model.fit(train_gen, validation_data=val_gen, epochs=50, callbacks=[es])
    model.save(save_path)

    classes = alphabet_folders
    os.makedirs("model", exist_ok=True)
    np.save("model/classes.npy", np.array(classes))
    print("✅ Model saved successfully!")
    return model, classes
