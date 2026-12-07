"""
Handwritten Digit Recognition: HOG + SVM  vs  CNN
Streamlit app: pipeline walkthrough (What / Why / Expected output) + live prediction.

Run locally:   streamlit run app.py
On first launch the app trains both models (about 10-30 s on CPU) and saves them
to ./models, so later launches are instant.
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn import datasets, metrics, svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

st.set_page_config(page_title="Digit Recognition: HOG+SVM vs CNN", page_icon="🔢", layout="wide")

SEED = 42
MODEL_DIR = "models"
SVM_PATH = f"{MODEL_DIR}/svm_model.pkl"
SCALER_PATH = f"{MODEL_DIR}/scaler.pkl"
CNN_PATH = f"{MODEL_DIR}/cnn_model.pth"
META_PATH = f"{MODEL_DIR}/meta.pkl"


# ----------------------------------------------------------------------
# Model definition (identical to your notebook)
# ----------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Linear(32 * 2 * 2, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def extract_hog(images):
    return np.array([
        hog(img, orientations=8, pixels_per_cell=(2, 2), cells_per_block=(1, 1), visualize=False)
        for img in images
    ])


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ----------------------------------------------------------------------
# Data + training / loading (cached so it runs once per server)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and models (first run trains them, ~30 s)...")
def get_pipeline():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    digits = datasets.load_digits()
    images, labels = digits.images, digits.target
    X_train_img, X_test_img, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    X_train_hog = extract_hog(X_train_img)
    X_test_hog = extract_hog(X_test_img)

    cnn = SimpleCNN()
    loss_history = []

    if all(os.path.exists(p) for p in (SVM_PATH, SCALER_PATH, CNN_PATH)):
        # Fast path: load saved models
        svm_clf = joblib.load(SVM_PATH)
        scaler = joblib.load(SCALER_PATH)
        cnn.load_state_dict(torch.load(CNN_PATH, map_location="cpu"))
        if os.path.exists(META_PATH):
            loss_history = joblib.load(META_PATH).get("loss_history", [])
    else:
        # Train from scratch (same hyper-parameters as your notebook)
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train_hog)
        svm_clf = svm.SVC(kernel="rbf", C=1.0, random_state=SEED)
        svm_clf.fit(Xtr, y_train)

        X_tr = torch.tensor(X_train_img, dtype=torch.float32).unsqueeze(1) / 16.0
        y_tr = torch.tensor(y_train, dtype=torch.long)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(cnn.parameters(), lr=0.005)
        cnn.train()
        for _ in range(15):
            running, n = 0.0, 0
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(cnn(bx), by)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(bx)
                n += len(bx)
            loss_history.append(running / n)

        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(svm_clf, SVM_PATH)
        joblib.dump(scaler, SCALER_PATH)
        torch.save(cnn.state_dict(), CNN_PATH)
        joblib.dump({"loss_history": loss_history}, META_PATH)

    cnn.eval()

    # Real evaluation on the held-out test set
    svm_preds = svm_clf.predict(scaler.transform(X_test_hog))
    with torch.no_grad():
        X_te = torch.tensor(X_test_img, dtype=torch.float32).unsqueeze(1) / 16.0
        cnn_preds = torch.argmax(cnn(X_te), dim=1).numpy()

    return dict(
        images=images, labels=labels,
        X_train_img=X_train_img, X_test_img=X_test_img, y_train=y_train, y_test=y_test,
        X_train_hog=X_train_hog, svm=svm_clf, scaler=scaler, cnn=cnn,
        svm_preds=svm_preds, cnn_preds=cnn_preds, loss_history=loss_history,
        svm_acc=metrics.accuracy_score(y_test, svm_preds),
        cnn_acc=metrics.accuracy_score(y_test, cnn_preds),
    )


# ----------------------------------------------------------------------
# Prediction helpers (used by the live prediction page)
# ----------------------------------------------------------------------
def predict_svm(P, img8):
    feats = hog(img8, orientations=8, pixels_per_cell=(2, 2), cells_per_block=(1, 1)).reshape(1, -1)
    scores = P["svm"].decision_function(P["scaler"].transform(feats))[0]
    probs = softmax(scores)  # pseudo-confidence (SVM has no true probabilities)
    return int(np.argmax(scores)), probs


def predict_cnn(P, img8):
    x = torch.tensor(img8, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 16.0
    with torch.no_grad():
        probs = torch.softmax(P["cnn"](x), dim=1).numpy()[0]
    return int(np.argmax(probs)), probs


def preprocess_upload(img, background="Auto-detect"):
    """Photo/scan -> 8x8 array in the 0-16 range, ink = bright (like the digits dataset)."""
    g = np.array(ImageOps.grayscale(img), dtype=np.float32)

    if background == "Auto-detect":
        border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]]).mean()
        light_bg = border > 127
    else:
        light_bg = background == "Light background (dark ink)"
    if light_bg:
        g = 255.0 - g

    g = (g - g.min()) / (g.max() - g.min() + 1e-9)

    # Crop to the digit, pad to a square with a margin, then shrink to 8x8
    ys, xs = np.where(g > 0.3)
    if len(ys):
        g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = g.shape
    side = int(max(h, w) * 1.4) + 2
    canvas = np.zeros((side, side), dtype=np.float32)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = g

    small = Image.fromarray((canvas * 255).astype(np.uint8)).resize((8, 8), Image.Resampling.LANCZOS)
    arr = np.array(small, dtype=np.float32)
    if arr.max() > 0:
        arr = arr / arr.max() * 16.0
    return arr


def show_digit(img8, title="", size=(2, 2)):
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(img8, cmap="gray_r")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def prob_chart(probs, pred):
    fig, ax = plt.subplots(figsize=(5, 2.6))
    colors = ["#2ca02c" if i == pred else "#b0b0b0" for i in range(10)]
    ax.bar(range(10), probs * 100, color=colors)
    ax.set_xticks(range(10))
    ax.set_ylim(0, 105)
    ax.set_ylabel("Confidence (%)")
    ax.set_xlabel("Digit")
    plt.tight_layout()
    return fig


def step_box(num, title, what, why, expected):
    """Two-column layout: explanation on the left, live output on the right."""
    st.markdown("---")
    st.subheader(f"Step {num}: {title}")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(f"**🔹 What:** {what}")
        st.markdown(f"**🔹 Why:** {why}")
        st.markdown(f"**🔹 Expected output:** {expected}")
    return right


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
P = get_pipeline()

st.sidebar.title("🔢 Digit Recognition")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🧭 Pipeline Walkthrough", "📊 Model Comparison", "✍️ Live Prediction"],
)
st.sidebar.markdown("---")
st.sidebar.metric("HOG + SVM accuracy", f"{P['svm_acc'] * 100:.2f}%")
st.sidebar.metric("CNN accuracy", f"{P['cnn_acc'] * 100:.2f}%")
st.sidebar.caption("Measured live on the 360-image test set.")


# ======================================================================
# HOME
# ======================================================================
if page == "🏠 Home":
    st.title("🏠 Handwritten Digit Classifier")
    st.markdown(
        """
This app compares two ways of teaching a computer to read handwritten digits (0-9):

1. **Handcrafted features + classical ML (HOG + SVM):** we hand-design the features
   (edge directions) and let a Support Vector Machine learn the decision boundary.
2. **Automatic features + deep learning (CNN):** a convolutional neural network learns
   its own features directly from pixels.

**Where to go next (sidebar):**
- **Pipeline Walkthrough:** every step of the code with *What / Why / Expected output* beside the live result.
- **Model Comparison:** accuracy, precision, recall, F1 and confusion matrices.
- **Live Prediction:** pick a test digit or upload your own image and get a prediction instantly.
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Total images", f"{len(P['images']):,}")
    c2.metric("Image size", "8 x 8 px")
    c3.metric("Classes", "10 (0-9)")


# ======================================================================
# PIPELINE WALKTHROUGH
# ======================================================================
elif page == "🧭 Pipeline Walkthrough":
    st.title("🧭 Pipeline Walkthrough")
    st.caption("Left: what the step does, why it is needed and what you should see. Right: the real output.")

    # ---- Step 1
    with step_box(
        1, "Load the dataset",
        "Load scikit-learn's Digits dataset: 1,797 grayscale images of handwritten digits, each 8x8 pixels.",
        "A model can only learn from examples. This small dataset trains in seconds, so it is ideal for comparing two approaches fairly.",
        "Shape `(1797, 8, 8)` for images and `(1797,)` for labels, plus a grid of sample digits.",
    ):
        st.code(f"images.shape = {P['images'].shape}\nlabels.shape = {P['labels'].shape}")
        fig, axes = plt.subplots(2, 8, figsize=(8, 2.3))
        for ax, img, lab in zip(axes.ravel(), P["images"][:16], P["labels"][:16]):
            ax.imshow(img, cmap="gray_r")
            ax.set_title(str(lab), fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)

    # ---- Step 2
    X_raw = P["images"]
    flat = X_raw.reshape(len(X_raw), -1)
    n_dup = len(flat) - len(np.unique(flat, axis=0))
    with step_box(
        2, "Inspect and validate the data",
        "Check shapes, missing values, duplicate images, image size and the pixel value range.",
        "Bad data (NaNs, duplicates that leak between train and test, wrong scale) silently hurts accuracy. Pixel range tells us how to normalise for the CNN.",
        "0 missing values, a small number of duplicates (if any), 8x8 images, pixel values from 0 to 16.",
    ):
        st.dataframe(pd.DataFrame({
            "Check": ["Dataset shape", "Missing values", "Duplicate images", "Image dimensions", "Raw pixel range", "CNN input range (÷16)"],
            "Result": [str(X_raw.shape), int(np.isnan(X_raw).sum()), n_dup,
                       f"{X_raw.shape[1]} x {X_raw.shape[2]}",
                       f"{X_raw.min():.0f} to {X_raw.max():.0f}",
                       f"{X_raw.min() / 16:.2f} to {X_raw.max() / 16:.2f}"],
        }), hide_index=True, use_container_width=True)
        counts = pd.Series(P["labels"]).value_counts().sort_index()
        st.bar_chart(counts, height=200)
        st.caption("Class balance: roughly 180 images per digit, so accuracy is a fair metric.")

    # ---- Step 3
    with step_box(
        3, "Train / test split",
        "Split the data 80% training / 20% testing, stratified by digit, with a fixed random seed (42).",
        "The test set must be images the model has never seen, otherwise accuracy would be over-optimistic. Stratifying keeps all digits equally represented in both sets; the seed makes results reproducible.",
        f"{len(P['X_train_img'])} training images and {len(P['X_test_img'])} test images.",
    ):
        c1, c2 = st.columns(2)
        c1.metric("Training images", len(P["X_train_img"]))
        c2.metric("Test images", len(P["X_test_img"]))

    # ---- Step 4
    idx = 0
    _, hog_img = hog(P["X_train_img"][idx], orientations=8, pixels_per_cell=(2, 2),
                     cells_per_block=(1, 1), visualize=True)
    with step_box(
        4, "Approach 1: extract HOG features",
        "Histogram of Oriented Gradients splits the image into 2x2-pixel cells and records, for each cell, how strongly edges point in 8 directions.",
        "Digits are defined by their strokes. HOG converts raw pixels into edge-direction descriptors that are robust to small brightness changes.",
        f"Each image becomes a vector of {P['X_train_hog'].shape[1]} numbers (4x4 cells x 8 orientations = 128). The picture shows the detected edge directions.",
    ):
        c1, c2 = st.columns(2)
        c1.pyplot(show_digit(P["X_train_img"][idx], "Original 8x8", (2.5, 2.5)))
        c2.pyplot(show_digit(hog_img, "HOG edge directions", (2.5, 2.5)))
        st.code(f"X_train_hog.shape = {P['X_train_hog'].shape}")

    # ---- Step 5
    with step_box(
        5, "Approach 1: scale features and train the SVM",
        "StandardScaler makes every feature mean 0 and variance 1 (fitted on training data only). Then an RBF-kernel SVM (C=1.0) learns to separate the 10 digits.",
        "SVMs are distance-based, so features on different scales would dominate unfairly. The RBF kernel lets the SVM draw curved decision boundaries.",
        f"A trained classifier with test accuracy **{P['svm_acc'] * 100:.2f}%**.",
    ):
        st.metric("HOG + SVM test accuracy", f"{P['svm_acc'] * 100:.2f}%")
        st.caption(f"Support vectors used: {int(P['svm'].n_support_.sum())} of {len(P['y_train'])} training images.")

    # ---- Step 6
    with step_box(
        6, "Approach 2: train the CNN",
        "Pixels are divided by 16 (range 0-1) and fed into a small CNN: 2 x (Conv -> ReLU -> MaxPool) then a Linear layer. Trained 15 epochs with Adam (lr=0.005) and cross-entropy loss.",
        "The convolution filters learn which patterns matter on their own, so no manual feature design is needed.",
        f"Training loss falling each epoch, and test accuracy **{P['cnn_acc'] * 100:.2f}%**.",
    ):
        st.metric("CNN test accuracy", f"{P['cnn_acc'] * 100:.2f}%")
        if P["loss_history"]:
            st.line_chart(pd.DataFrame({"Training loss": P["loss_history"]}, index=range(1, len(P["loss_history"]) + 1)), height=200)
            st.caption("Epoch vs. loss (lower is better).")
        else:
            st.caption("Loss curve is available after a fresh training run (delete the `models/` folder to retrain).")
        n_params = sum(p.numel() for p in P["cnn"].parameters())
        st.caption(f"Trainable parameters: {n_params:,}")

    # ---- Step 7
    with step_box(
        7, "Evaluate both models",
        "Predict the held-out test images and compare with true labels using accuracy, precision, recall, F1 and confusion matrices.",
        "Accuracy alone hides which digits get confused. Per-class metrics and confusion matrices show exactly where each model fails.",
        "CNN is usually a little better than HOG + SVM; most mistakes are between look-alike digits (e.g. 8 vs 1, 7 vs 9).",
    ):
        st.info(f"HOG + SVM: **{P['svm_acc'] * 100:.2f}%**   |   CNN: **{P['cnn_acc'] * 100:.2f}%**. Full tables on the *Model Comparison* page.")

    # ---- Step 8
    with step_box(
        8, "Save models and serve them in Streamlit",
        "The SVM, scaler and CNN weights are saved to the `models/` folder (joblib / torch.save) and loaded with `st.cache_resource`.",
        "Training only happens once. After that the web app starts instantly and predicts in milliseconds.",
        "Files `svm_model.pkl`, `scaler.pkl`, `cnn_model.pth` in `models/`, and a working Live Prediction page.",
    ):
        for p in (SVM_PATH, SCALER_PATH, CNN_PATH):
            ok = os.path.exists(p)
            st.write(("✅ " if ok else "❌ ") + p + (f"  ({os.path.getsize(p) / 1024:.1f} KB)" if ok else ""))


# ======================================================================
# MODEL COMPARISON  (all numbers are computed, not hard-coded)
# ======================================================================
elif page == "📊 Model Comparison":
    st.title("📊 Model Comparison")
    y_test = P["y_test"]

    def summary(preds):
        return {
            "Accuracy": metrics.accuracy_score(y_test, preds),
            "Macro Precision": metrics.precision_score(y_test, preds, average="macro"),
            "Macro Recall": metrics.recall_score(y_test, preds, average="macro"),
            "Macro F1": metrics.f1_score(y_test, preds, average="macro"),
        }

    s1, s2 = summary(P["svm_preds"]), summary(P["cnn_preds"])
    table = pd.DataFrame({
        "Metric": list(s1.keys()),
        "HOG + SVM": [f"{v * 100:.2f}%" for v in s1.values()],
        "CNN": [f"{v * 100:.2f}%" for v in s2.values()],
    })
    st.subheader("🎯 Overall metrics")
    st.dataframe(table, hide_index=True, use_container_width=True)

    st.subheader("🧩 Confusion matrices (rows = true digit, columns = predicted)")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    metrics.ConfusionMatrixDisplay.from_predictions(y_test, P["svm_preds"], ax=ax1, cmap="Blues", colorbar=False)
    ax1.set_title(f"HOG + SVM ({P['svm_acc'] * 100:.2f}%)")
    metrics.ConfusionMatrixDisplay.from_predictions(y_test, P["cnn_preds"], ax=ax2, cmap="Purples", colorbar=False)
    ax2.set_title(f"CNN ({P['cnn_acc'] * 100:.2f}%)")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("📋 Per-class report")
    t1, t2 = st.tabs(["HOG + SVM", "CNN"])
    for tab, preds in ((t1, P["svm_preds"]), (t2, P["cnn_preds"])):
        rep = pd.DataFrame(metrics.classification_report(y_test, preds, output_dict=True, digits=4)).T
        tab.dataframe(rep.round(4), use_container_width=True)

    st.subheader("❌ Misclassified test images")
    wrong = np.where((P["svm_preds"] != y_test) | (P["cnn_preds"] != y_test))[0][:12]
    if len(wrong):
        fig, axes = plt.subplots(2, 6, figsize=(10, 4))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), wrong):
            ax.imshow(P["X_test_img"][i], cmap="gray_r")
            ax.set_title(f"True {y_test[i]}\nSVM {P['svm_preds'][i]} | CNN {P['cnn_preds'][i]}", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.success("No mistakes on the test set.")


# ======================================================================
# LIVE PREDICTION
# ======================================================================
elif page == "✍️ Live Prediction":
    st.title("✍️ Live Prediction")
    engine = st.radio("Model", ["Both (side by side)", "HOG + SVM", "CNN"], horizontal=True)

    def render(img8):
        cols = st.columns(2 if engine.startswith("Both") else 1)
        jobs = []
        if engine in ("Both (side by side)", "HOG + SVM"):
            jobs.append(("HOG + SVM", predict_svm))
        if engine in ("Both (side by side)", "CNN"):
            jobs.append(("CNN", predict_cnn))
        for col, (name, fn) in zip(cols, jobs):
            pred, probs = fn(P, img8)
            with col:
                st.markdown(f"#### {name}")
                st.metric("Predicted digit", pred)
                st.caption(f"Confidence: {probs[pred] * 100:.1f}%"
                           + ("  (softmax of SVM scores, a relative score)" if name == "HOG + SVM" else ""))
                st.pyplot(prob_chart(probs, pred))

    tab_sample, tab_upload = st.tabs(["🎲 Test-set sample", "📤 Upload your own image"])

    with tab_sample:
        st.write("Move the slider: the prediction updates instantly. These images were never used for training.")
        i = st.slider("Test image index", 0, len(P["X_test_img"]) - 1, 0)
        img8 = P["X_test_img"][i]
        left, right = st.columns([1, 3], gap="large")
        with left:
            st.pyplot(show_digit(img8, "Input (8x8)", (2.5, 2.5)))
            st.metric("True label", int(P["y_test"][i]))
        with right:
            render(img8)

    with tab_upload:
        st.markdown(
            "**Tips for good results:** one digit, thick dark pen on plain paper (or white on black), "
            "centred, no other marks. The image is shrunk to **8x8 pixels**, so fine detail is lost."
        )
        bg = st.radio("Background", ["Auto-detect", "Light background (dark ink)", "Dark background (light ink)"], horizontal=True)
        up = st.file_uploader("Choose a digit image", type=["png", "jpg", "jpeg"])
        if up is not None:
            try:
                raw = Image.open(up)
                img8 = preprocess_upload(raw, bg)
                left, right = st.columns([1, 3], gap="large")
                with left:
                    st.image(raw, caption="Original upload", use_container_width=True)
                    st.pyplot(show_digit(img8, "What the models see (8x8)", (2.5, 2.5)))
                with right:
                    render(img8)
            except Exception as e:
                st.error(f"Could not read that image. Please upload a clear PNG/JPG of one digit. ({e})")
        else:
            st.info("Upload an image to see a prediction.")
