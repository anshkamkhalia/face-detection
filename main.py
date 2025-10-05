import tensorflow as tf
import numpy as np
import cv2 as cv
import pandas as pd
import os

from tensorflow.keras.saving import register_keras_serializable
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import CSVLogger
from tensorflow.keras.callbacks import ReduceLROnPlateau

csv_logger = CSVLogger("training_log.csv", append=True)

faces_df = pd.read_csv('archive/faces.csv') # Load labels

# Get names of the files
train_images = os.listdir('archive/images')

X_train = []
y_train = []

# Load each image in
for filename in train_images:
    # Process image
    img = cv.imread(f'archive/images/{filename}') # Read pixel values
    img = cv.resize(img, (224, 224)) # Resize to manageable width
    img = img.astype('float32') / 255.0 # Change to float 

        # Get bounding box
    x0, y0, x1, y1 = faces_df.loc[faces_df['image_name'] == filename, ["x0", "y0", "x1", "y1"]].values[0]
    orig_w, orig_h = faces_df.loc[faces_df['image_name'] == filename, ["width", "height"]].values[0]

    # Scale bbox to resized image
    x0 = x0 * (224 / orig_w)
    x1 = x1 * (224 / orig_w)
    y0 = y0 * (224 / orig_h)
    y1 = y1 * (224 / orig_h)

    # Normalize to [0,1]
    x0 /= 224
    x1 /= 224
    y0 /= 224
    y1 /= 224

    X_train.append(img)
    y_train.append(np.array([x0, y0, x1, y1]))

y_train = np.array(y_train)
X_train = np.array(X_train)

# Build model
@register_keras_serializable(package="custom_models")
class FaceDetector(tf.keras.Model):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Feature extraction
        self.conv1 = tf.keras.layers.Conv2D(filters=32, kernel_size=3, padding='valid')
        self.maxpool1 = tf.keras.layers.MaxPooling2D(pool_size=(2,2), padding='valid')

        self.conv2 = tf.keras.layers.Conv2D(filters=32, kernel_size=5, padding='valid')
        self.maxpool2 = tf.keras.layers.MaxPooling2D(pool_size=(2,2), padding='valid')

        self.conv3 = tf.keras.layers.Conv2D(filters=32, kernel_size=3, padding='valid')
        self.maxpool3 = tf.keras.layers.MaxPooling2D(pool_size=(2,2), padding='valid')

        self.conv4 = tf.keras.layers.Conv2D(filters=64, kernel_size=5, padding='valid')
        self.maxpool4 = tf.keras.layers.MaxPooling2D(pool_size=(2,2), padding='valid')

        # Flatten
        self.flatten = tf.keras.layers.GlobalAveragePooling2D()

        # Dense layers
        self.dense32 = tf.keras.layers.Dense(32, activation='relu')
        self.dense64 = tf.keras.layers.Dense(64, activation='relu')
        self.dense128 = tf.keras.layers.Dense(128, activation='relu')
        self.dense128_2 = tf.keras.layers.Dense(128, activation='relu')

        # Output
        self.bbox_output = tf.keras.layers.Dense(4, activation='sigmoid')

    def call(self, x):
            
        x = self.conv1(x)
        x = self.maxpool1(x)

        x = self.conv2(x)
        x = self.maxpool2(x)

        x = self.conv3(x)
        x = self.maxpool3(x)

        x = self.conv4(x)
        x = self.maxpool3(x)

        x = self.flatten(x)

        x = self.dense32(x)
        x = self.dense64(x)
        x = self.dense128(x)
        x = self.dense128_2(x)
        x = self.bbox_output(x)
        return x
        

model = FaceDetector()

from tensorflow.keras.optimizers import Adam

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='mse'
)

class MyCallback(Callback):

    def __init__(self):
        super().__init__()
        self.val_best_loss = float("inf")
    
    def on_epoch_end(self, epoch, logs=None):
        if logs.get('val_loss') is not None:
            if logs['val_loss'] < self.val_best_loss:
                self.val_best_loss = logs['val_loss']
                os.system("afplay /System/Library/Sounds/Tink.aiff")
            else:
                os.system("afplay /System/Library/Sounds/Sosumi.aiff")


    def on_train_end(self, logs=None):
        os.system("afplay /System/Library/Sounds/Submarine.aiff")

checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor="val_loss",
    save_best_only=True,
    mode="min"   
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    min_delta=0,
    patience=15,
    verbose=0,
    mode='auto',
    baseline=None,
    restore_best_weights=True,
    start_from_epoch=0
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',      # metric to watch
    factor=0.5,              # multiply LR by this factor when plateaued
    patience=50,              # wait this many epochs with no improvement
    verbose=1,               # print message when LR is reduced
    mode='min',              # 'min' because we want val_loss to decrease
    min_lr=1e-6              # smallest LR it can go
)


history = model.fit(
    X_train, 
    y_train,
    validation_split=0.1,
    epochs=150,
    callbacks=[checkpoint, MyCallback(), csv_logger, reduce_lr],
    verbose=1,
    batch_size=16
)

model = load_model('best_model.keras')

# Model outputs

output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

for filename in train_images:
    # Read original image
    orig_img = cv.imread(f'archive/images/{filename}')
    orig_h, orig_w = orig_img.shape[:2]

    # Preprocess for model
    img = cv.resize(orig_img, (224, 224))
    img = img.astype('float32') / 255.0
    input_t = np.expand_dims(img, axis=0)

    # Predict bounding box
    prediction = model.predict(input_t)[0]  # shape (4,)

    # Scale back to original image size
    x0 = int(prediction[0] * orig_w)
    y0 = int(prediction[1] * orig_h)
    x1 = int(prediction[2] * orig_w)
    y1 = int(prediction[3] * orig_h)

    # Make sure coordinates are valid
    x0, x1 = max(0, x0), min(orig_w - 1, x1)
    y0, y1 = max(0, y0), min(orig_h - 1, y1)

    # Draw rectangle
    color = (0, 255, 0)
    thickness = 5
    cv.rectangle(orig_img, (x0, y0), (x1, y1), color, thickness)

    # Save output
    output_path = f'outputs/{filename}_output.jpeg'
    cv.imwrite(output_path, orig_img)
