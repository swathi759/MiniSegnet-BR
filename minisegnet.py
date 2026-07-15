import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.utils import img_to_array
from tensorflow.keras import backend as K

# ---------------- PATHS ----------------
IMAGE_PATH = r"C:\Users\rswat\OneDrive\Desktop\project-segnet\archive (1)\data_road_224\training\image_2"
MASK_PATH  = r"C:\Users\rswat\OneDrive\Desktop\project-segnet\archive (1)\data_road_224\training\gt_image_2"

IMG_SIZE = (256, 256)

# ---------------- DATA LOADING ----------------
def load_data(img_folder, mask_folder, img_size):
    X, Y = [], []

    img_files = sorted(os.listdir(img_folder))
    mask_files = sorted(os.listdir(mask_folder))

    for img_file, mask_file in zip(img_files, mask_files):
        img = cv2.imread(os.path.join(img_folder, img_file))
        mask = cv2.imread(os.path.join(mask_folder, mask_file), 0)

        if img is None or mask is None:
            continue

        img = cv2.resize(img, img_size)
        mask = cv2.resize(mask, img_size, interpolation=cv2.INTER_NEAREST)

        img = img_to_array(img) / 255.0
        mask = img_to_array(mask) / 255.0
        mask = np.expand_dims(mask, axis=-1)

        X.append(img)  
        Y.append(mask)

    return np.array(X), np.array(Y)

X, Y = load_data(IMAGE_PATH, MASK_PATH, IMG_SIZE)
print("Dataset Loaded:", X.shape, Y.shape)       

# ---------------- METRICS ----------------
def dice_coef(y_true, y_pred):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(K.round(y_pred))
    intersection = K.sum(y_true * y_pred)
    return (2. * intersection + 1) / (K.sum(y_true) + K.sum(y_pred) + 1)

def iou(y_true, y_pred):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(K.round(y_pred))
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + 1) / (union + 1)

def precision(y_true, y_pred):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(K.round(y_pred))
    tp = K.sum(y_true * y_pred)
    fp = K.sum((1 - y_true) * y_pred)
    return tp / (tp + fp + 1)

def recall(y_true, y_pred):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(K.round(y_pred))
    tp = K.sum(y_true * y_pred)
    fn = K.sum(y_true * (1 - y_pred))
    return tp / (tp + fn + 1)

def f1_score(y_true, y_pred):     
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r + 1)


# ---------------- MODEL BLOCKS ----------------
def conv_block(x, filters):
    x = Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    return x

def boundary_refinement(x):
    x = Conv2D(32, 3, padding="same", activation="relu")(x)
    x = Conv2D(1, 1, activation="sigmoid")(x)
    return x

# ---------------- MINI SEGNET-BR ----------------
def MiniSegNet_BR(input_shape=(256,256,3)):
    inputs = Input(input_shape)

    c1 = conv_block(inputs, 32)
    p1 = MaxPooling2D()(c1)

    c2 = conv_block(p1, 64)
    p2 = MaxPooling2D()(c2)

    bn = conv_block(p2, 128)

    u1 = UpSampling2D()(bn)
    d1 = conv_block(u1, 64)

    u2 = UpSampling2D()(d1)
    d2 = conv_block(u2, 32)

    seg_out = Conv2D(1, 1, activation="sigmoid", name="segmentation")(d2)
    br_out  = boundary_refinement(d2)

    return Model(inputs, [seg_out, br_out])

model = MiniSegNet_BR()
model.summary()

# ---------------- COMPILE ----------------
model.compile(
    optimizer="adam",
    loss=["binary_crossentropy", "binary_crossentropy"],
    loss_weights=[1.0, 0.4],
    metrics={
        "segmentation": [
            "accuracy", 
            precision,
            recall,
            f1_score,
            dice_coef,
            iou
        ]
    }
)  

# ---------------- TRAIN ----------------
history = model.fit(
    X,
    {"segmentation": Y, "conv2d_6": Y},
    batch_size=8,
    epochs=10,
    validation_split=0.2
)

# ---------------- SAVE MODEL ----------------
model.save("MiniSegNet_BR.h5")
print("Model saved successfully")

# ---------------- VISUALIZATION ----
indices = [5, 20, 50]

for i in indices: 
    pred, br = model.predict(X[i:i+1]) 
  
    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.title("Input Image")
    plt.imshow(X[i])
    plt.axis("off")    

    plt.subplot(1,3,2)
    plt.title("Segmentation Output")
    plt.imshow(pred[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.title("Boundary Refinement")
    plt.imshow(br[0].squeeze(), cmap="gray")
    plt.axis("off")

    plt.show()
 