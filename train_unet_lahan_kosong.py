import os
import glob
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

# ==========================
# KONFIGURASI
# ==========================
IMG_HEIGHT = 256
IMG_WIDTH = 256
IMG_CHANNELS = 3

TRAIN_IMAGES_DIR = "data/train/images"
TRAIN_MASKS_DIR  = "data/train/masks"

BATCH_SIZE = 2
EPOCHS = 20
LR = 1e-4

# ==========================
# LOAD IMAGE & MASK
# ==========================
def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    return img

def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (IMG_WIDTH, IMG_HEIGHT))
    m = (m.astype("float32") / 255.0)
    m = np.expand_dims(m, -1)
    return m

def load_dataset(img_dir, mask_dir):
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*")))
    mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*")))

    print(f"Images: {len(img_paths)}, Masks: {len(mask_paths)}")

    if len(img_paths) != len(mask_paths):
        raise Exception("Jumlah gambar dan mask TIDAK sama. Cek nama file & jumlahnya!")

    X, y = [], []
    for ip, mp in zip(img_paths, mask_paths):
        X.append(load_image(ip))
        y.append(load_mask(mp))

    X = np.array(X)
    y = np.array(y)
    print("X shape:", X.shape, "y shape:", y.shape)
    return X, y

# ==========================
# MODEL U-NET
# ==========================
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x

def enc_block(x, f):
    s = conv_block(x, f)
    p = layers.MaxPooling2D((2,2))(s)
    return s, p

def dec_block(x, s, f):
    x = layers.Conv2DTranspose(f, 2, strides=2, padding="same")(x)
    x = layers.Concatenate()([x, s])
    x = conv_block(x, f)
    return x

def build_unet():
    inputs = layers.Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    s1, p1 = enc_block(inputs, 32)
    s2, p2 = enc_block(p1, 64)
    s3, p3 = enc_block(p2, 128)

    b1 = conv_block(p3, 256)

    d1 = dec_block(b1, s3, 128)
    d2 = dec_block(d1, s2, 64)
    d3 = dec_block(d2, s1, 32)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(d3)

    return models.Model(inputs, outputs)

# ==========================
# METRIC IoU (untuk training)
# ==========================
def iou_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - inter
    return (inter + smooth) / (union + smooth)

# ==========================
# MAIN TRAINING
# ==========================
print(">>> Load dataset...")
X, y = load_dataset(TRAIN_IMAGES_DIR, TRAIN_MASKS_DIR)

split = int(len(X) * 0.8)
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

print("Train:", X_train.shape, "Val:", X_val.shape)

print(">>> Build model...")
model = build_unet()

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR),
    loss="binary_crossentropy",
    metrics=["accuracy", iou_metric],
)

print(">>> Start training...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
)

# ==========================
# PLOT TRAINING: LOSS
# ==========================
plt.figure(figsize=(6,4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.title("Grafik Loss Selama Pelatihan")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.tight_layout()
plt.show()

# ==========================
# PLOT TRAINING: AKURASI
# ==========================
plt.figure(figsize=(6,4))
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.legend()
plt.title("Akurasi Selama Pelatihan")
plt.xlabel("Epoch")
plt.ylabel("Akurasi")
plt.tight_layout()
plt.show()

# ==========================
# PLOT TRAINING: IoU
# ==========================
plt.figure(figsize=(6,4))
plt.plot(history.history["iou_metric"], label="Train IoU")
plt.plot(history.history["val_iou_metric"], label="Val IoU")
plt.legend()
plt.title("IoU Selama Pelatihan")
plt.xlabel("Epoch")
plt.ylabel("IoU")
plt.tight_layout()
plt.show()

# ==========================
# EVALUASI: METRIC & CONFUSION MATRIX
# ==========================
print(">>> Evaluasi pada data validasi...")

# prediksi semua pixel di X_val
y_true = y_val.reshape(-1)
y_prob = model.predict(X_val)
y_pred_bin = (y_prob > 0.5).astype("float32")
y_pred = y_pred_bin.reshape(-1)

# binerkan ke 0/1
y_true = (y_true > 0.5).astype("int32")
y_pred = (y_pred > 0.5).astype("int32")

acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec  = recall_score(y_true, y_pred, zero_division=0)
f1   = f1_score(y_true, y_pred, zero_division=0)

# IoU per-pixel
intersection = np.logical_and(y_true == 1, y_pred == 1).sum()
union        = np.logical_or (y_true == 1, y_pred == 1).sum()
iou_val      = intersection / (union + 1e-6)

cm = confusion_matrix(y_true, y_pred, labels=[1,0])

print("\n=== METRIK EVALUASI (VALIDASI) ===")
print(f"Akurasi   : {acc * 100:.2f}%")
print(f"IoU       : {iou_val * 100:.2f}%")
print(f"Precision : {prec * 100:.2f}%")
print(f"Recall    : {rec * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")
print("\nConfusion Matrix [rows=Pred, cols=Actual] (1=Lahan Kosong, 0=Bukan Lahan):")
print(cm)

# ==========================
# PLOT CONFUSION MATRIX
# ==========================
plt.figure(figsize=(4,4))
plt.imshow(cm, cmap="gray")
plt.title("Confusion Matrix (Testing)")
plt.xlabel("Actual Class")
plt.ylabel("Predict Class")
plt.xticks([0,1], ["Lahan Kosong", "Bukan Lahan"])
plt.yticks([0,1], ["Lahan Kosong", "Bukan Lahan"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        val = cm[i, j]
        color = "white" if val > cm.max() / 2 else "black"
        plt.text(j, i, str(val), ha="center", va="center", color=color)

plt.tight_layout()
plt.show()

# ==========================
# VISUALISASI
# ==========================
N_SAMPLES = min(4, len(X_val)) 

plt.figure(figsize=(9, 3 * N_SAMPLES)) 

for idx in range(N_SAMPLES):
    img = X_val[idx]
    gt  = y_val[idx]
    pred = model.predict(img[None, ...])[0]
    pred_bin = (pred > 0.5).astype("float32")

    row = idx

    # citra asli
    plt.subplot(N_SAMPLES, 3, row*3 + 1)
    plt.imshow(img)
    plt.title(f"Citra Asli {idx+1}")
    plt.axis("off")

    # ground truth
    plt.subplot(N_SAMPLES, 3, row*3 + 2)
    plt.imshow(gt[...,0], cmap="gray")
    plt.title("Mask Ground Truth")
    plt.axis("off")

    # prediksi
    plt.subplot(N_SAMPLES, 3, row*3 + 3)
    plt.imshow(pred_bin[...,0], cmap="gray")
    plt.title("Prediksi CNN")
    plt.axis("off")

plt.tight_layout()
plt.show()

print(">>> Selesai.")
