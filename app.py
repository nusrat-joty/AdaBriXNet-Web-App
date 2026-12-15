import io
import os

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageDraw
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D,
    BatchNormalization, Flatten, Dense
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = (256, 256)

CLASS_NAMES = {0: "Normal", 1: "Stroke"}
CLASS_INDICES = {"Normal": 0, "Stroke": 1}

CONFIDENCE_THRESHOLD = 0.80

BASE_WEIGHTS = "AdaBriXNet_base.weights.h5"
ADAPTED_WEIGHTS = "AdaBriXNet_adapted.weights.h5"
FEEDBACK_FILE = "feedback_replay.npz"
PENDING_FILE = "pending_review.npz"

LEARNING_RATE = 1e-5
AUGMENTED_COPIES = 8
REPLAY_LIMIT = 96
MAX_TRAINING_ROUNDS = 15
PENDING_LIMIT = 200


# ============================================================
# ADMIN AUTHENTICATION (NO DEMO PASSWORD)
# ============================================================

def get_admin_password():
    try:
        if "ADMIN_PASSWORD" in st.secrets:
            val = str(st.secrets["ADMIN_PASSWORD"]).strip()
            if val:
                return val
    except Exception:
        pass

    env_val = os.environ.get("ADMIN_PASSWORD", "").strip()
    if env_val:
        return env_val

    return None


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_adabrixnet():

    model = tf.keras.Sequential([
        Input(shape=(256, 256, 3)),

        Conv2D(8, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),

        Conv2D(32, (3, 3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    return model


@st.cache_resource
def load_model():

    model = build_adabrixnet()

    if os.path.exists(ADAPTED_WEIGHTS):
        model.load_weights(ADAPTED_WEIGHTS)
        name = "Adapted"

    elif os.path.exists(BASE_WEIGHTS):
        model.load_weights(BASE_WEIGHTS)
        name = "Base"

    else:
        raise FileNotFoundError(
            f"Cannot find {BASE_WEIGHTS} or {ADAPTED_WEIGHTS}. "
            "Put at least one weight file beside app.py."
        )

    return model, name


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_bytes):

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)

    array = np.asarray(image, dtype=np.float32) / 255.0

    return image, array


# ============================================================
# PREDICTION
# ============================================================

def predict_image(model, image_array):

    probability_stroke = float(
        model.predict(
            np.expand_dims(image_array, axis=0),
            verbose=0
        ).ravel()[0]
    )

    predicted_index = 1 if probability_stroke >= 0.5 else 0

    confidence = (
        probability_stroke
        if predicted_index == 1
        else 1.0 - probability_stroke
    )

    return {
        "label": CLASS_NAMES[predicted_index],
        "confidence": confidence,
        "stroke_probability": probability_stroke,
        "normal_probability": 1.0 - probability_stroke
    }


# ============================================================
# XAI REPORT (ROCK-SOLID GRAD-CAM + SALIENCY)
# ============================================================

def _apply_jet_colormap(heatmap):

    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)

    return np.stack([r, g, b], axis=-1)


def generate_gradcam_and_saliency(model, image_array, predicted_index):

    img_tensor = tf.convert_to_tensor(
        np.expand_dims(image_array, axis=0),
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)

        x = img_tensor
        last_conv_output = None
        last_conv_name = "conv2d"

        for layer in model.layers:
            x = layer(x, training=False)
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_output = x
                last_conv_name = layer.name

        predictions = x

        if predicted_index == 1:
            class_score = predictions[:, 0]
        else:
            class_score = 1.0 - predictions[:, 0]

    grads = tape.gradient(class_score, [last_conv_output, img_tensor])
    conv_grads = grads[0]
    input_grads = grads[1][0]

    # Grad-CAM
    if conv_grads is not None and last_conv_output is not None:
        pooled_grads = tf.reduce_mean(conv_grads, axis=(0, 1, 2))
        conv_out = last_conv_output[0]
        heatmap = conv_out @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap).numpy()

        heatmap = np.maximum(heatmap, 0.0)
        max_val = float(np.max(heatmap))

        if max_val > 1e-12:
            heatmap = heatmap / max_val
        else:
            heatmap = np.abs(heatmap) / (np.max(np.abs(heatmap)) + 1e-12)

        heatmap_tensor = tf.convert_to_tensor(heatmap[..., np.newaxis])
        heatmap_resized = tf.image.resize(
            heatmap_tensor, IMG_SIZE
        ).numpy().squeeze()

        heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    else:
        heatmap_resized = np.zeros(IMG_SIZE, dtype=np.float32)

    # Saliency
    if input_grads is not None:
        saliency = tf.reduce_max(tf.abs(input_grads), axis=-1).numpy()
        max_sal = float(np.max(saliency))

        if max_sal > 1e-12:
            saliency = saliency / max_sal
        else:
            saliency = np.abs(saliency) / (np.max(np.abs(saliency)) + 1e-12)
    else:
        saliency = np.zeros(IMG_SIZE, dtype=np.float32)

    return heatmap_resized, np.clip(saliency, 0.0, 1.0), last_conv_name


def describe_peak_region(heatmap):

    h, w = heatmap.shape
    total = float(np.sum(heatmap)) + 1e-12

    yy, xx = np.mgrid[0:h, 0:w]
    cy = float(np.sum(yy * heatmap) / total) / h
    cx = float(np.sum(xx * heatmap) / total) / w

    if 0.35 <= cy <= 0.65 and 0.35 <= cx <= 0.65:
        return "Central Core Region"

    vertical = "Upper" if cy < 0.35 else ("Lower" if cy > 0.65 else "Mid")
    horizontal = "Left" if cx < 0.35 else ("Right" if cx > 0.65 else "Central")

    if vertical == "Mid" and horizontal == "Left":
        return "Left Hemisphere"
    if vertical == "Mid" and horizontal == "Right":
        return "Right Hemisphere"
    if horizontal == "Central":
        return f"{vertical} Central Region"
    return f"{vertical} {horizontal} Region"


def build_xai_report(model, image_array, result):

    predicted_index = CLASS_INDICES[result["label"]]

    gradcam, saliency, last_conv_name = generate_gradcam_and_saliency(
        model, image_array, predicted_index
    )

    # Grad-CAM overlay
    jet = _apply_jet_colormap(gradcam)
    overlay = np.clip(0.55 * image_array + 0.45 * jet, 0.0, 1.0)
    overlay_pil = Image.fromarray((overlay * 255).astype(np.uint8))

    # Saliency colormap
    sal_jet = _apply_jet_colormap(saliency)
    saliency_pil = Image.fromarray((sal_jet * 255).astype(np.uint8))

    # Metrics
    high_focus_mask = gradcam >= 0.5
    focus_percentage = float(np.mean(high_focus_mask) * 100.0)
    peak_value = float(np.max(gradcam))
    mean_activation = float(np.mean(gradcam))
    peak_region = describe_peak_region(gradcam)

    peak_idx = np.unravel_index(np.argmax(gradcam), gradcam.shape)
    peak_y_pct = (peak_idx[0] / gradcam.shape[0]) * 100.0
    peak_x_pct = (peak_idx[1] / gradcam.shape[1]) * 100.0

    if result["label"] == "Stroke":
        summary = (
            f"The model identified Stroke patterns with "
            f"{result['confidence']:.1%} confidence. "
            f"Grad-CAM highlights maximum activation in the {peak_region} "
            f"(approx. {peak_x_pct:.0f}% horizontal, {peak_y_pct:.0f}% vertical). "
            f"High-focus activation covers {focus_percentage:.1f}% of the image."
        )
    else:
        summary = (
            f"The model identified Normal brain CT patterns with "
            f"{result['confidence']:.1%} confidence. "
            f"Grad-CAM highlights decision focus in the {peak_region} "
            f"(approx. {peak_x_pct:.0f}% horizontal, {peak_y_pct:.0f}% vertical). "
            f"High-focus activation covers {focus_percentage:.1f}% of the image."
        )

    return {
        "gradcam_overlay": overlay_pil,
        "saliency_map": saliency_pil,
        "last_conv_layer": last_conv_name,
        "focus_percentage": focus_percentage,
        "peak_value": peak_value,
        "mean_activation": mean_activation,
        "peak_region": peak_region,
        "peak_x_pct": peak_x_pct,
        "peak_y_pct": peak_y_pct,
        "summary": summary
    }


def create_downloadable_xai_image(original_img, xai_data, result):

    w, h = 256, 256
    canvas = Image.new("RGB", (w * 2 + 30, h + 90), (10, 26, 50))
    draw = ImageDraw.Draw(canvas)

    canvas.paste(original_img.resize((w, h)), (10, 40))
    canvas.paste(xai_data["gradcam_overlay"].resize((w, h)), (w + 20, 40))

    draw.text(
        (10, 10),
        f"Original CT | Pred: {result['label']} ({result['confidence']:.1%})",
        fill=(240, 246, 255)
    )
    draw.text(
        (10, h + 50),
        f"Peak Region: {xai_data['peak_region']} | High Focus: {xai_data['focus_percentage']:.1f}%",
        fill=(197, 214, 235)
    )
    draw.text(
        (10, h + 68),
        "Grad-CAM XAI Report - AdaBriXNet",
        fill=(117, 192, 255)
    )

    return canvas


# ============================================================
# APPROVED FEEDBACK STORAGE (REPLAY BUFFER)
# ============================================================

def load_feedback():

    if not os.path.exists(FEEDBACK_FILE):
        return (
            np.empty((0, 256, 256, 3), dtype=np.float32),
            np.empty((0,), dtype=np.float32)
        )

    data = np.load(FEEDBACK_FILE)

    return (
        data["images"].astype(np.float32),
        data["labels"].astype(np.float32)
    )


def save_feedback(images, labels):

    np.savez_compressed(
        FEEDBACK_FILE,
        images=images.astype(np.float32),
        labels=labels.astype(np.float32)
    )


# ============================================================
# PENDING ADMIN REVIEW STORAGE
# ============================================================

def load_pending():

    if not os.path.exists(PENDING_FILE):
        return (
            np.empty((0, 256, 256, 3), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32)
        )

    data = np.load(PENDING_FILE)

    return (
        data["images"].astype(np.float32),
        data["labels"].astype(np.float32),
        data["pred_labels"].astype(np.float32),
        data["pred_confidences"].astype(np.float32)
    )


def save_pending(images, labels, pred_labels, pred_confidences):

    np.savez_compressed(
        PENDING_FILE,
        images=images.astype(np.float32),
        labels=labels.astype(np.float32),
        pred_labels=pred_labels.astype(np.float32),
        pred_confidences=pred_confidences.astype(np.float32)
    )


def add_pending(image_array, true_label, result):

    old_images, old_labels, old_preds, old_confs = load_pending()

    y_index = CLASS_INDICES[true_label]
    pred_index = CLASS_INDICES[result["label"]]

    all_images = np.concatenate(
        [old_images, image_array[None, ...]], axis=0
    )
    all_labels = np.concatenate(
        [old_labels, np.array([y_index], dtype=np.float32)], axis=0
    )
    all_preds = np.concatenate(
        [old_preds, np.array([pred_index], dtype=np.float32)], axis=0
    )
    all_confs = np.concatenate(
        [old_confs, np.array([result["confidence"]], dtype=np.float32)], axis=0
    )

    save_pending(
        all_images[-PENDING_LIMIT:],
        all_labels[-PENDING_LIMIT:],
        all_preds[-PENDING_LIMIT:],
        all_confs[-PENDING_LIMIT:]
    )


def remove_pending(index):

    images, labels, preds, confs = load_pending()

    if len(images) == 0 or index >= len(images):
        return

    mask = np.ones(len(images), dtype=bool)
    mask[index] = False

    save_pending(images[mask], labels[mask], preds[mask], confs[mask])


# ============================================================
# ADAPTIVE LEARNING (ONLY AFTER ADMIN APPROVAL)
# ============================================================

def adapt_model(model, image_array, true_label):

    y_index = CLASS_INDICES[true_label]

    old_images, old_labels = load_feedback()

    augmenter = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.05
    )

    new_images = np.stack(
        [
            augmenter.random_transform(image_array)
            for _ in range(AUGMENTED_COPIES)
        ] + [image_array]
    )

    new_labels = np.full(len(new_images), y_index, dtype=np.float32)

    if len(old_images) > REPLAY_LIMIT:
        selected = np.random.choice(
            len(old_images), REPLAY_LIMIT, replace=False
        )
        replay_images = old_images[selected]
        replay_labels = old_labels[selected]
    else:
        replay_images = old_images
        replay_labels = old_labels

    train_x = np.concatenate([new_images, replay_images], axis=0)
    train_y = np.concatenate([new_labels, replay_labels], axis=0)

    for layer in model.layers:
        if isinstance(layer, BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    for _ in range(1, MAX_TRAINING_ROUNDS + 1):
        model.fit(
            train_x,
            train_y,
            epochs=1,
            batch_size=min(32, len(train_x)),
            shuffle=True,
            verbose=0
        )

        result = predict_image(model, image_array)

        if (
            result["label"] == true_label
            and result["confidence"] >= CONFIDENCE_THRESHOLD
        ):
            break

    all_images = np.concatenate([old_images, image_array[None, ...]], axis=0)
    all_labels = np.concatenate(
        [old_labels, np.array([y_index], dtype=np.float32)], axis=0
    )

    save_feedback(all_images[-500:], all_labels[-500:])
    model.save_weights(ADAPTED_WEIGHTS)

    return predict_image(model, image_array)


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AdaBriXNet | Brain Stroke Detection",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ============================================================
# DARK NAVY GRADIENT UI
# ============================================================

st.html("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800;900&display=swap'
);

:root {
    --primary: #4B9BEF;
    --primary-dark: #2563EB;
    --primary-light: #75C0FF;
    --heading: #F0F6FF;
    --body: #C5D6EB;
    --muted: #8299B8;
    --border: #1B3558;
    --surface: #0F2138;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(75, 155, 239, 0.16), transparent 40%),
        radial-gradient(ellipse at 100% 30%, rgba(37, 99, 235, 0.14), transparent 40%),
        linear-gradient(180deg, #060E1C 0%, #0A1A32 50%, #060E1C 100%);
    font-family: 'Plus Jakarta Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.block-container {
    max-width: 940px;
    padding: 2.5rem 2rem 3.5rem;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.stApp p {
    color: var(--body) !important;
    font-size: 14px;
    font-weight: 500;
    line-height: 1.85;
}

.stApp label {
    color: #D3E2F5 !important;
    font-weight: 700 !important;
}

.stApp small {
    color: #8FA5C1 !important;
    font-weight: 600 !important;
}

.stMarkdown p {
    color: var(--body) !important;
    line-height: 1.9 !important;
    margin-bottom: 0.7rem;
}

.stCaption {
    color: var(--muted) !important;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    line-height: 1.8 !important;
}

/* BRAND HEADER */
.brand-container {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 40px;
}

.brand-left {
    display: flex;
    align-items: center;
    gap: 14px;
}

.brand-logo {
    width: 55px;
    height: 55px;
    min-width: 55px;
    border-radius: 17px;
    background: linear-gradient(135deg, #1E4D9C, #2F7FE8, #5EB6FA);
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 28px;
    box-shadow: 0 8px 24px rgba(75, 155, 239, 0.35);
}

.brand-name {
    font-family: 'Outfit', sans-serif;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.7px;
    background: linear-gradient(90deg, #4B9BEF, #75C0FF, #A8DCFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-caption {
    color: #8299B8 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    margin-top: 5px;
}

/* NAV BUTTON */
.stButton > button[kind="secondary"] {
    background: rgba(75, 155, 239, 0.12) !important;
    color: #75C0FF !important;
    border: 1px solid rgba(75, 155, 239, 0.35) !important;
    border-radius: 30px !important;
    min-height: 40px !important;
    font-size: 12px !important;
    font-weight: 800 !important;
    padding: 0.4rem 1rem !important;
}

.stButton > button[kind="secondary"]:hover {
    background: rgba(75, 155, 239, 0.22) !important;
    border-color: #4B9BEF !important;
}

/* HERO */
.hero {
    padding: 12px 0 38px;
}

.hero-eyebrow {
    display: inline-block;
    color: #75C0FF;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 17px;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(38px, 6vw, 55px);
    font-weight: 900;
    line-height: 1.16;
    letter-spacing: -2px;
    color: #F0F6FF;
    margin: 0 0 19px 0;
}

.hero-gradient {
    background: linear-gradient(100deg, #4B9BEF 0%, #75C0FF 45%, #A8DCFF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    color: #C5D6EB !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    line-height: 2 !important;
    max-width: 650px;
    margin: 0 !important;
}

/* SECTION HEADINGS */
.section-heading {
    font-family: 'Outfit', sans-serif;
    color: #F0F6FF;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.5px;
    line-height: 1.4;
    margin-bottom: 9px;
}

.section-description {
    color: #8299B8 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    line-height: 1.9 !important;
    margin: 0 0 21px 0 !important;
}

.section-number {
    display: inline-flex;
    width: 31px;
    height: 31px;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    color: white;
    font-size: 12px;
    font-weight: 800;
    background: linear-gradient(135deg, #2563EB, #4B9BEF);
    margin-right: 10px;
    vertical-align: middle;
}

/* UPLOAD CARD */
.upload-card {
    background: linear-gradient(145deg, #0F2138, #0C1B30);
    border: 1px solid #1B3558;
    border-radius: 19px;
    padding: 25px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.4);
    margin-bottom: 17px;
}

.upload-title {
    font-family: 'Outfit', sans-serif;
    font-size: 21px;
    font-weight: 800;
    color: #F0F6FF !important;
    letter-spacing: -0.4px;
    line-height: 1.4;
    margin-bottom: 9px;
}

.upload-subtitle {
    color: #8299B8 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    line-height: 1.9 !important;
    margin: 0 !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: rgba(15, 33, 56, 0.6);
    border: 1.5px dashed #2D5182;
    border-radius: 15px;
    padding: 15px;
    transition: all .25s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #4B9BEF;
    background: rgba(75, 155, 239, 0.08);
}

[data-testid="stFileUploader"] label {
    color: #D3E2F5 !important;
    font-weight: 800 !important;
    font-size: 13px !important;
}

[data-testid="stFileUploader"] section {
    border: none !important;
    background: transparent !important;
}

[data-testid="stFileUploader"] small {
    color: #8FA5C1 !important;
    font-size: 11px !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] button {
    border-radius: 9px;
    font-weight: 700;
    background: rgba(75, 155, 239, 0.15) !important;
    color: #75C0FF !important;
    border: 1px solid rgba(75, 155, 239, 0.3) !important;
}

[data-testid="stFileUploader"] button:hover {
    background: rgba(75, 155, 239, 0.25) !important;
    border-color: #4B9BEF !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
}

[data-testid="stFileUploaderDropzone"] span {
    color: #C5D6EB !important;
}

/* IMAGE PREVIEW */
[data-testid="stImage"] {
    background: #0F2138;
    padding: 10px;
    border-radius: 17px;
    border: 1px solid #1B3558;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
}

[data-testid="stImage"] img {
    border-radius: 11px;
}

[data-testid="stImage"] figcaption {
    color: #8FA5C1 !important;
    font-size: 12px !important;
    font-weight: 800 !important;
    line-height: 1.7 !important;
    padding-top: 9px;
}

/* BUTTONS */
.stButton > button {
    min-height: 49px;
    border-radius: 12px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 0.2px;
    transition: all .25s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #2563EB, #4B9BEF, #75C0FF);
    color: #FFFFFF !important;
    border: none;
    box-shadow: 0 7px 20px rgba(75, 155, 239, 0.35);
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(100deg, #1D4FD8, #3B82F6, #5EB6FA);
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(75, 155, 239, 0.5);
}

.stButton > button p {
    color: inherit !important;
    font-weight: 800 !important;
}

/* RESULT CARD */
.result-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #0F2138 0%, #122A47 100%);
    border: 1px solid #1B3558;
    border-radius: 19px;
    padding: 28px;
    box-shadow: 0 9px 28px rgba(0, 0, 0, 0.45);
    margin: 15px 0 19px;
}

.result-card:before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    height: 4px;
    width: 100%;
    background: linear-gradient(90deg, #2563EB, #4B9BEF, #75C0FF);
}

.result-eyebrow {
    color: #8FA5C1 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.result-title {
    font-family: 'Outfit', sans-serif;
    font-size: 39px;
    font-weight: 900;
    letter-spacing: -1.2px;
    line-height: 1.3;
    background: linear-gradient(100deg, #4B9BEF, #75C0FF, #A8DCFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.result-confidence-label {
    color: #8FA5C1 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin-top: 21px;
    margin-bottom: 7px;
}

.result-confidence {
    font-family: 'Outfit', sans-serif;
    font-size: 31px;
    font-weight: 900;
    color: #75C0FF;
    line-height: 1.4;
}

/* METRICS */
[data-testid="stMetric"] {
    background: #0F2138;
    border: 1px solid #1B3558;
    border-radius: 14px;
    padding: 17px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
}

[data-testid="stMetricLabel"] {
    color: #8FA5C1 !important;
    font-size: 12px !important;
    font-weight: 800 !important;
    line-height: 1.7 !important;
}

[data-testid="stMetricValue"] {
    color: #75C0FF !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 800 !important;
}

/* STATUS */
.status-good {
    background: linear-gradient(110deg, rgba(37, 99, 235, 0.15), rgba(75, 155, 239, 0.06));
    border: 1px solid rgba(75, 155, 239, 0.3);
    border-left: 4px solid #4B9BEF;
    border-radius: 13px;
    padding: 20px;
    color: #C5D6EB !important;
    font-size: 13px !important;
    line-height: 2 !important;
    font-weight: 600 !important;
    margin: 19px 0;
}

.status-warning {
    background: linear-gradient(110deg, rgba(227, 163, 51, 0.15), rgba(227, 163, 51, 0.05));
    border: 1px solid rgba(227, 163, 51, 0.3);
    border-left: 4px solid #E3A333;
    border-radius: 13px;
    padding: 20px;
    color: #F0DFC4 !important;
    font-size: 13px !important;
    line-height: 2 !important;
    font-weight: 600 !important;
    margin: 19px 0;
}

.status-pending {
    background: linear-gradient(110deg, rgba(139, 92, 246, 0.18), rgba(139, 92, 246, 0.05));
    border: 1px solid rgba(139, 92, 246, 0.4);
    border-left: 4px solid #8B5CF6;
    border-radius: 13px;
    padding: 20px;
    color: #DDD6FE !important;
    font-size: 13px !important;
    line-height: 2 !important;
    font-weight: 600 !important;
    margin: 19px 0;
}

.status-xai {
    background: linear-gradient(110deg, rgba(14, 165, 233, 0.16), rgba(56, 189, 248, 0.05));
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-left: 4px solid #38BDF8;
    border-radius: 13px;
    padding: 20px;
    color: #BAE6FD !important;
    font-size: 13px !important;
    line-height: 2 !important;
    font-weight: 600 !important;
    margin: 19px 0;
}

.status-heading {
    font-family: 'Outfit', sans-serif;
    font-size: 16px;
    font-weight: 800;
    line-height: 1.5;
    margin-bottom: 9px;
    color: #F0F6FF;
}

.status-good strong,
.status-warning strong,
.status-pending strong,
.status-xai strong {
    color: #FFFFFF;
    font-weight: 800;
}

/* ADMIN CARD */
.admin-login-card {
    background: linear-gradient(135deg, #0F2138 0%, #122A47 100%);
    border: 1px solid #1B3558;
    border-radius: 19px;
    padding: 32px;
    box-shadow: 0 9px 28px rgba(0, 0, 0, 0.45);
    margin: 20px 0;
}

.admin-panel-card {
    background: #0F2138;
    border: 1px solid #1B3558;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 16px;
}

/* SELECTBOX */
.stSelectbox {
    margin-top: 10px;
    margin-bottom: 14px;
}

.stSelectbox label {
    color: #D3E2F5 !important;
    font-weight: 800 !important;
    font-size: 13px !important;
    margin-bottom: 8px;
}

.stSelectbox [data-baseweb="select"] > div {
    background: #0F2138;
    border-color: #2D5182;
    border-radius: 11px;
    color: #EAF2FB !important;
    min-height: 45px;
}

[data-baseweb="select"] * {
    color: #EAF2FB;
    font-weight: 600;
}

[data-baseweb="popover"] {
    background: #0F2138 !important;
}

[data-baseweb="popover"] li {
    background: #0F2138 !important;
    color: #EAF2FB !important;
}

[data-baseweb="popover"] li:hover {
    background: #1B3558 !important;
}

/* TEXT INPUT */
.stTextInput label {
    color: #D3E2F5 !important;
    font-weight: 800 !important;
    font-size: 13px !important;
}

.stTextInput input {
    background: #0A1A32 !important;
    color: #EAF2FB !important;
    border: 1px solid #2D5182 !important;
    border-radius: 11px !important;
}

/* EXPANDER */
[data-testid="stExpander"] {
    background: #0F2138;
    border: 1px solid #1B3558;
    border-radius: 13px;
    overflow: hidden;
    margin-top: 12px;
    margin-bottom: 12px;
}

[data-testid="stExpander"] summary {
    color: #D3E2F5 !important;
    font-size: 13px;
    font-weight: 800 !important;
    padding: 12px;
}

[data-testid="stExpander"] summary p {
    color: #D3E2F5 !important;
    font-weight: 800 !important;
}

[data-testid="stExpander"] p {
    color: #C5D6EB !important;
    font-weight: 600 !important;
    line-height: 1.9 !important;
}

hr {
    border-color: #1B3558 !important;
    margin-top: 31px !important;
    margin-bottom: 31px !important;
}

[data-testid="stVerticalBlock"] {
    gap: 0.85rem;
}

/* TOASTS + SPINNER */
[data-testid="stToast"] {
    background: #122A47 !important;
    color: #EAF2FB !important;
    border: 1px solid #2D5182 !important;
}

[data-testid="stToast"] p {
    color: #EAF2FB !important;
}

[data-testid="stSpinner"] p {
    color: #C5D6EB !important;
}

[data-testid="stAlert"] p {
    color: inherit !important;
}

/* FOOTER */
.footer {
    text-align: center;
    padding: 30px 10px 8px;
    margin-top: 35px;
    border-top: 1px solid #1B3558;
    color: #8299B8 !important;
    font-size: 12px;
    font-weight: 700;
    line-height: 2.1;
}

.footer-brand {
    font-family: 'Outfit', sans-serif;
    font-size: 17px;
    font-weight: 800;
    margin-bottom: 7px;
    background: linear-gradient(90deg, #4B9BEF, #75C0FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

</style>
""")


# ============================================================
# LOAD MODEL & PAGE STATE
# ============================================================

try:
    model, checkpoint = load_model()
except Exception as error:
    st.error(str(error))
    st.stop()

if "page" not in st.session_state:
    st.session_state["page"] = "home"

if "admin_authenticated" not in st.session_state:
    st.session_state["admin_authenticated"] = False


# ============================================================
# TOP HEADER + NAVIGATION
# ============================================================

head_left, head_right = st.columns([3, 1], vertical_alignment="center")

with head_left:
    st.html("""
    <div class="brand-left" style="margin-bottom: 30px;">
        <div class="brand-logo">🧠</div>
        <div>
            <div class="brand-name">AdaBriXNet</div>
            <div class="brand-caption">Brain Stroke Detection</div>
        </div>
    </div>
    """)

with head_right:
    if st.session_state["page"] == "home":
        if st.button("🔐 Admin Review", key="go_admin_btn", use_container_width=True):
            st.session_state["page"] = "admin"
            st.rerun()
    else:
        if st.button("🏠 Home", key="go_home_btn", use_container_width=True):
            st.session_state["page"] = "home"
            st.rerun()


# ============================================================
# PAGE 1: ADMIN REVIEW LOGIN & DASHBOARD
# ============================================================

if st.session_state["page"] == "admin":

    admin_password = get_admin_password()

    if not st.session_state["admin_authenticated"]:

        st.html("""
        <div class="section-heading" style="margin-top: 10px;">
            <span class="section-number">🔐</span>
            Admin Review Login
        </div>
        <div class="section-description">
            Only administrators can review user-submitted labels before model adaptation.
        </div>
        """)

        st.html('<div class="admin-login-card">')

        if admin_password is None:
            st.warning(
                "Admin password is not configured. Set `ADMIN_PASSWORD` "
                "in Streamlit Secrets or environment variables first."
            )
        else:
            admin_pw = st.text_input(
                "Enter Admin Password",
                type="password",
                key="admin_pw_field",
                placeholder="Enter password..."
            )

            if st.button(
                "Login to Admin Review",
                type="primary",
                key="admin_login_btn",
                use_container_width=True
            ):
                if admin_pw == admin_password:
                    st.session_state["admin_authenticated"] = True
                    st.toast("Admin logged in successfully", icon="🔓")
                    st.rerun()
                else:
                    st.error("❌ Incorrect password. Please try again.")

        st.html('</div>')

    else:

        p_images, p_labels, p_preds, p_confs = load_pending()

        top_c1, top_c2 = st.columns([3, 1], vertical_alignment="center")

        with top_c1:
            st.html("""
            <div class="section-heading">
                <span class="section-number">🛡️</span>
                Admin Review Dashboard
            </div>
            <div class="section-description">
                Review pending user labels. Model training runs only after admin approval.
            </div>
            """)

        with top_c2:
            if st.button("Logout", key="admin_logout_btn", use_container_width=True):
                st.session_state["admin_authenticated"] = False
                st.rerun()

        st.divider()

        if len(p_images) == 0:
            st.info("✅ No pending submissions for review right now.")
        else:
            for i in range(len(p_images) - 1, -1, -1):

                requested_label = CLASS_NAMES[int(p_labels[i])]
                prev_pred_label = CLASS_NAMES[int(p_preds[i])]
                prev_conf = float(p_confs[i])

                st.html('<div class="admin-panel-card">')

                c_img, c_info = st.columns([1, 2], gap="medium")

                with c_img:
                    st.image(p_images[i], caption=f"Review #{i + 1}", width=180)

                with c_info:
                    st.markdown(
                        f"**Previous Model Prediction:** `{prev_pred_label}` ({prev_conf:.1%})"
                    )
                    st.markdown(
                        f"**Submitted Label:** `{requested_label}`"
                    )

                    st.write("")

                    btn1, btn2 = st.columns(2)

                    with btn1:
                        if st.button(
                            "✅ Approve & Train",
                            key=f"approve_{i}",
                            type="primary",
                            use_container_width=True
                        ):
                            with st.spinner("Training model on approved sample..."):
                                adapt_model(model, p_images[i], requested_label)
                            remove_pending(i)
                            st.toast("Reviewed, approved & model updated", icon="✅")
                            st.rerun()

                    with btn2:
                        if st.button(
                            "❌ Reject",
                            key=f"reject_{i}",
                            use_container_width=True
                        ):
                            remove_pending(i)
                            st.toast("Submission rejected", icon="🗑️")
                            st.rerun()

                st.html('</div>')


# ============================================================
# PAGE 2: HOME PAGE
# ============================================================

else:

    st.html("""
    <div class="hero">
        <div class="hero-eyebrow">
            INTELLIGENT MEDICAL IMAGE ANALYSIS
        </div>
        <div class="hero-title">
            Brain Stroke<br>
            <span class="hero-gradient">
                Detection.
            </span>
        </div>
        <div class="hero-description">
            Upload a brain CT image and let AdaBriXNet
            analyze it. The model will classify the image
            as Normal or Stroke based on its learned patterns.
        </div>
    </div>
    """)

    st.html("""
    <div class="upload-card">
        <div class="upload-title">
            Upload Your CT Image
        </div>
        <div class="upload-subtitle">
            Choose a brain CT scan image from your device
            to begin the analysis.
        </div>
    </div>
    """)

    uploaded_file = st.file_uploader(
        "Choose a brain CT image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        try:
            preview, image_array = preprocess_image(image_bytes)
        except Exception as error:
            st.error(f"Could not read this image: {error}")
            st.stop()

        st.html("""
        <div class="section-heading">
            <span class="section-number">01</span>
            Image Preview
        </div>
        <div class="section-description">
            Review your uploaded CT image before analysis.
        </div>
        """)

        col_img, col_btn = st.columns([1.15, 0.85], gap="large")

        with col_img:
            st.image(preview, caption="Uploaded CT Image", width=320)

        with col_btn:
            st.html("""
            <div style="padding-top:25px;">
                <div style="
                    font-family:'Outfit',sans-serif;
                    font-size:20px;
                    font-weight:800;
                    color:#75C0FF;
                    margin-bottom:12px;
                    line-height:1.5;
                ">
                    Ready to analyze?
                </div>
                <div style="
                    font-size:13px;
                    line-height:1.9;
                    color:#B8CCE4;
                    font-weight:600;
                    margin-bottom:18px;
                ">
                    Your image is ready.
                    Click below to get the model prediction and XAI report.
                </div>
            </div>
            """)

            if st.button(
                "🔍  Analyze Image",
                type="primary",
                use_container_width=True,
                key="analyze_btn"
            ):
                result = predict_image(model, image_array)
                st.session_state["last_image_bytes"] = image_bytes
                st.session_state["last_prediction"] = result
                st.session_state["pending_submitted"] = False

                with st.spinner("Generating Prediction and XAI Report..."):
                    st.session_state["xai_report"] = build_xai_report(
                        model, image_array, result
                    )
                st.rerun()

        result = st.session_state.get("last_prediction")

        if (
            result is not None
            and st.session_state.get("last_image_bytes") == image_bytes
        ):
            st.divider()

            # ====================================================
            # 02: PREDICTION RESULT
            # ====================================================

            st.html("""
            <div class="section-heading">
                <span class="section-number">02</span>
                Prediction Result
            </div>
            <div class="section-description">
                AdaBriXNet classification output for the uploaded image.
            </div>
            """)

            st.html(f"""
            <div class="result-card">
                <div class="result-eyebrow">MODEL PREDICTION</div>
                <div class="result-title">{result["label"]}</div>
                <div class="result-confidence-label">MODEL CONFIDENCE</div>
                <div class="result-confidence">{result["confidence"]:.1%}</div>
            </div>
            """)

            st.html(
                f"<div style='color:#8FA5C1; font-size:12px; font-weight:800; line-height:1.8; margin-top:6px;'>Confidence score: {result['confidence']:.1%}</div>"
            )

            with st.expander("View detailed class probabilities"):
                p1, p2 = st.columns(2)
                p1.metric("Normal", f"{result['normal_probability']:.1%}")
                p2.metric("Stroke", f"{result['stroke_probability']:.1%}")

            # ====================================================
            # 03: XAI REPORT (ALWAYS VISIBLE, AUTO-GENERATED)
            # ====================================================

            st.divider()

            st.html("""
            <div class="section-heading">
                <span class="section-number">03</span>
                XAI Report
            </div>
            <div class="section-description">
                Explainable AI analysis showing which regions influenced the prediction.
            </div>
            """)

            xai_data = st.session_state.get("xai_report")

            if xai_data is not None:

                st.html(f"""
                <div class="status-xai">
                    <div class="status-heading">🧠 XAI Interpretation Summary</div>
                    {xai_data["summary"]}
                </div>
                """)

                xcol1, xcol2 = st.columns(2)

                with xcol1:
                    st.image(
                        xai_data["gradcam_overlay"],
                        caption="Grad-CAM Heatmap Overlay",
                        width=320
                    )

                with xcol2:
                    st.image(
                        xai_data["saliency_map"],
                        caption="Saliency Attribution Map",
                        width=320
                    )

                xm1, xm2, xm3 = st.columns(3)
                xm1.metric("Peak Region", xai_data["peak_region"])
                xm2.metric("High Focus Area", f"{xai_data['focus_percentage']:.1f}%")
                xm3.metric(
                    "Peak Coordinate",
                    f"{xai_data['peak_x_pct']:.0f}%, {xai_data['peak_y_pct']:.0f}%"
                )

                st.caption(
                    f"Target convolutional layer: `{xai_data['last_conv_layer']}` | "
                    f"Mean Activation: `{xai_data['mean_activation']:.3f}` | "
                    f"Peak Activation: `{xai_data['peak_value']:.3f}`"
                )

                xai_img = create_downloadable_xai_image(preview, xai_data, result)
                buf = io.BytesIO()
                xai_img.save(buf, format="PNG")

                st.download_button(
                    label="⬇️ Download XAI Report Image",
                    data=buf.getvalue(),
                    file_name=f"AdaBriXNet_XAI_Report_{result['label']}.png",
                    mime="image/png",
                    key="download_xai_btn",
                    use_container_width=True
                )

            # ====================================================
            # 04: FEEDBACK / ADMIN REVIEW SUBMISSION
            # ====================================================

            st.divider()

            st.html("""
            <div class="section-heading">
                <span class="section-number">04</span>
                Feedback & Review
            </div>
            <div class="section-description">
                Submit verified labels for administrator review before model adaptation.
            </div>
            """)

            if result["confidence"] >= CONFIDENCE_THRESHOLD:

                st.html(f"""
                <div class="status-good">
                    <div class="status-heading">✓ Confident Prediction</div>
                    The model predicted <strong>{result["label"]}</strong>
                    with {result["confidence"]:.1%} confidence.
                    If this prediction is incorrect, submit the verified label for admin review.
                </div>
                """)

                with st.expander("Report an incorrect prediction"):
                    correction = st.selectbox(
                        "Select the verified label",
                        ["Normal", "Stroke"],
                        key="correction_label"
                    )

                    if st.button(
                        "Submit for Admin Review",
                        type="primary",
                        key="submit_correction_btn",
                        use_container_width=True
                    ):
                        add_pending(image_array, correction, result)
                        st.session_state["pending_submitted"] = True
                        st.toast("Submitted for admin review", icon="📩")
                        st.rerun()

            else:

                st.html(f"""
                <div class="status-warning">
                    <div class="status-heading">⚠ Low Confidence Prediction</div>
                    The model confidence is <strong>{result["confidence"]:.1%}</strong>,
                    which is below the required <strong>{CONFIDENCE_THRESHOLD:.0%}</strong> threshold.
                    Please provide the verified label for admin review.
                </div>
                """)

                verified_label = st.selectbox(
                    "Select the correct label",
                    ["Normal", "Stroke"],
                    key="verified_label"
                )

                if st.button(
                    "Submit Label for Admin Review",
                    type="primary",
                    key="submit_low_btn",
                    use_container_width=True
                ):
                    add_pending(image_array, verified_label, result)
                    st.session_state["pending_submitted"] = True
                    st.toast("Submitted for admin review", icon="📩")
                    st.rerun()

            if st.session_state.get("pending_submitted"):
                st.html("""
                <div class="status-pending">
                    <div class="status-heading">📩 Submitted for Admin Review</div>
                    Your verified label has been sent for admin review.
                    The model will only be trained after the administrator approves it.
                </div>
                """)


# ============================================================
# FOOTER
# ============================================================

st.html("""
<div class="footer">
    <div class="footer-brand">AdaBriXNet</div>
    Brain Stroke Detection
    <br>
    Research and educational prototype only.
    Not intended for clinical diagnosis.
</div>
""")