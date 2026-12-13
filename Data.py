"""
Controls
- Click a pixel -> then press a class key to label it:
    w = Water
    v = Vegetation
    b = Buildings
    r = Road/Pavement
- t : train + classify full image
- c : confusion matrix
- u : undo last labeled point
- x : clear all labeled points (also deletes file)
- s : save outputs (classified image + training data)
- q : quit (also saves)

Put your image in the same folder and set IMAGE_PATH below.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score


# ------------------------
# SETTINGS
# ------------------------
IMAGE_PATH = "Screenshot 2026-01-02 144748.jpg"  # <-- image filename

# Key -> (class_id, class_name)
CLASSES = {
    "w": (0, "Water"),
    "v": (1, "Vegetation"),
    "b": (2, "Buildings"),
    "r": (3, "Road/Pavement"),
}

RF_N_ESTIMATORS = 250
RANDOM_STATE = 0

# Post smoothing of class labels (odd number: 1,3,5,...). 1 disables smoothing.
SMOOTH_KERNEL = 5


# ------------------------
# SAVE/LOAD (always next to script)
# ------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_FILE = os.path.join(SCRIPT_DIR, "training_data.npz")

def save_training(clicked_xy, clicked_y):
    np.savez(
        SAVE_FILE,
        xy=np.array(clicked_xy, dtype=int),
        y=np.array(clicked_y, dtype=int),
    )
    print(f"[OK] Saved {len(clicked_y)} points -> {SAVE_FILE}")

def load_training():
    if not os.path.exists(SAVE_FILE):
        print(f"[INFO] No saved training file found at: {SAVE_FILE}")
        return [], []
    data = np.load(SAVE_FILE)
    xy = data["xy"].tolist()
    y = data["y"].tolist()
    print(f"[OK] Loaded {len(y)} points <- {SAVE_FILE}")
    return xy, y

def delete_training_file():
    if os.path.exists(SAVE_FILE):
        os.remove(SAVE_FILE)
        print(f"[OK] Deleted training file: {SAVE_FILE}")


# ------------------------
# FEATURES
# ------------------------
def make_features(img_rgb: np.ndarray) -> np.ndarray:
    """
    Per-pixel features (H*W, F).
    Using RGB + HSV + normalized RGB to reduce lighting issues.
    """
    img = img_rgb.astype(np.float32)
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    denom = (R + G + B + 1e-6)
    r = R / denom
    g = G / denom
    b = B / denom

    feats = np.stack([R, G, B, H, S, V, r, g, b], axis=-1)
    return feats.reshape((-1, feats.shape[-1]))


# ------------------------
# MAIN
# ------------------------
def main():
    # Load image
    img_path = IMAGE_PATH
    if not os.path.isabs(img_path):
        img_path = os.path.join(SCRIPT_DIR, img_path)

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Could not find image: {img_path}")

    bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W, _ = img_rgb.shape

    # Precompute features for full image
    X_all = make_features(img_rgb)

    # Load training points (if any)
    clicked_xy, clicked_y = load_training()
    pending_point = {"xy": None}  # last clicked point waiting for label

    clf = None
    classified_map = None
    classified_smooth = None

    # Plot setup
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(img_rgb)
    ax.axis("off")

    ax.set_title(
        "Click pixel then press class key: "
        + ", ".join([f"{k}={v[1]}" for k, v in CLASSES.items()])
        + " | t=train | c=cm | u=undo | x=clear | s=save | q=quit"
    )

    class_colors = {
        0: "deepskyblue",
        1: "lime",
        2: "orange",
        3: "magenta",
    }

    scatters = {}
    for k, (cid, cname) in CLASSES.items():
        scatters[cid] = ax.scatter(
            [], [], s=35,
            c=class_colors.get(cid, "white"),
            edgecolors="black", linewidths=0.6,
            label=cname
        )
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)

    status_text = ax.text(
        0.01, 0.99, "", transform=ax.transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        fontsize=10
    )

    def update_status(msg=""):
        counts = {cid: 0 for _, (cid, _) in CLASSES.items()}
        for lab in clicked_y:
            counts[int(lab)] += 1

        counts_str = " | ".join([f"{CLASSES[k][1]}:{counts[CLASSES[k][0]]}" for k in CLASSES.keys()])
        pending = "YES" if pending_point["xy"] is not None else "NO"
        status_text.set_text(
            f"{msg}\n"
            f"Samples: {len(clicked_y)} | Pending click: {pending}\n"
            f"{counts_str}\n"
            f"Save file: {SAVE_FILE}"
        )
        fig.canvas.draw_idle()

    def redraw_points():
        pts = {cid: [] for _, (cid, _) in CLASSES.items()}
        for (x, y), lab in zip(clicked_xy, clicked_y):
            pts[int(lab)].append((x, y))

        for _, (cid, _) in CLASSES.items():
            arr = np.array(pts[cid], dtype=float)
            if arr.size == 0:
                scatters[cid].set_offsets(np.empty((0, 2)))
            else:
                scatters[cid].set_offsets(arr)
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        x = int(np.clip(round(event.xdata), 0, W - 1))
        y = int(np.clip(round(event.ydata), 0, H - 1))
        pending_point["xy"] = (x, y)
        update_status(f"Clicked (x={x}, y={y}). Now press a class key to label.")

    def train_and_classify():
        nonlocal clf, classified_map, classified_smooth
        if len(clicked_y) < 20:
            update_status("Need more labeled points (>=20 total; ideally 30–100 per class).")
            return

        idx = [yy * W + xx for (xx, yy) in clicked_xy]
        X_train = X_all[idx]
        y_train = np.array(clicked_y, dtype=int)

        clf = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        clf.fit(X_train, y_train)

        y_pred_all = clf.predict(X_all).astype(np.uint8)
        classified_map = y_pred_all.reshape((H, W))

        if SMOOTH_KERNEL >= 3 and SMOOTH_KERNEL % 2 == 1:
            classified_smooth = cv2.medianBlur(classified_map, SMOOTH_KERNEL)
        else:
            classified_smooth = classified_map.copy()

        # Show results
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ax1.imshow(img_rgb)
        ax1.set_title("Input Image")
        ax1.axis("off")

        im = ax2.imshow(classified_smooth, cmap="tab10", vmin=0, vmax=len(CLASSES) - 1)
        ax2.set_title("Classified")
        ax2.axis("off")
        fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.show()

        update_status("Trained + classified. Press 'c' for confusion matrix, 's' to save outputs.")

    def show_confusion_matrix():
        if len(clicked_y) < 30:
            update_status("Insufficient data points to evaluate.")
            return

        idx = [yy * W + xx for (xx, yy) in clicked_xy]
        X_samples = X_all[idx]
        y_samples = np.array(clicked_y, dtype=int)

        # stratify only if every class has at least 2 samples
        can_stratify = all(np.sum(y_samples == CLASSES[k][0]) >= 2 for k in CLASSES.keys())

        Xtr, Xte, ytr, yte = train_test_split(
            X_samples, y_samples,
            test_size=0.3,
            random_state=RANDOM_STATE,
            stratify=y_samples if can_stratify else None
        )

        clf_eval = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        clf_eval.fit(Xtr, ytr)
        yhat = clf_eval.predict(Xte)

        labels_sorted = [CLASSES[k][0] for k in CLASSES.keys()]
        names_sorted = [CLASSES[k][1] for k in CLASSES.keys()]

        cm = confusion_matrix(yte, yhat, labels=labels_sorted)
        acc = accuracy_score(yte, yhat)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=names_sorted)
        disp.plot(cmap="Blues", xticks_rotation=45)
        plt.title(f"Confusion Matrix (clicked samples) | Accuracy={acc:.3f}")
        plt.tight_layout()
        plt.show()

        update_status(f"Confusion matrix shown. Accuracy={acc:.3f}")

    def save_outputs():
        nonlocal classified_smooth
        # Always save training too
        save_training(clicked_xy, clicked_y)

        if classified_smooth is None:
            update_status("Saved training points. No classified map yet—press 't' to train/classify.")
            return

        # Save a colorized classified image for easy viewing
        import matplotlib.cm as cm
        cmap = cm.get_cmap("tab10", len(CLASSES))
        rgba = cmap(classified_smooth / max(1, (len(CLASSES) - 1)))
        rgb_out = (rgba[:, :, :3] * 255).astype(np.uint8)

        out_png = os.path.join(SCRIPT_DIR, "classified_smoothed.png")
        cv2.imwrite(out_png, cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))

        out_npy = os.path.join(SCRIPT_DIR, "classified_labels.npy")
        np.save(out_npy, classified_smooth)

        update_status(f"Saved outputs:\n- {out_png}\n- {out_npy}\n- {SAVE_FILE}")

    def undo_last():
        if len(clicked_y) == 0:
            update_status("Nothing to undo.")
            return
        clicked_xy.pop()
        clicked_y.pop()
        save_training(clicked_xy, clicked_y)
        redraw_points()
        update_status("Undid last labeled point (and saved).")

    def clear_all():
        clicked_xy.clear()
        clicked_y.clear()
        pending_point["xy"] = None
        delete_training_file()
        redraw_points()
        update_status("Cleared all points and deleted save file.")

    def on_key(event):
        key = (event.key or "").lower()

        if key == "q":
            save_training(clicked_xy, clicked_y)
            plt.close(fig)
            return

        if key in CLASSES:
            if pending_point["xy"] is None:
                update_status("No pending click. Click a point first.")
                return

            cid, cname = CLASSES[key]
            x, y = pending_point["xy"]
            pending_point["xy"] = None

            clicked_xy.append((x, y))
            clicked_y.append(cid)

            # AUTO-SAVE after each label (this is what prevents losing points)
            save_training(clicked_xy, clicked_y)

            redraw_points()
            update_status(f"Labeled point as {cname} (auto-saved).")
            return

        if key == "t":
            train_and_classify()
            return

        if key == "c":
            show_confusion_matrix()
            return

        if key == "s":
            save_outputs()
            return

        if key == "u":
            undo_last()
            return

        if key == "x":
            clear_all()
            return

        update_status("Key not recognized. Use class keys, or t/c/u/x/s/q.")

    def on_close(event):
        # Runs when you close the window with the X button
        try:
            save_training(clicked_xy, clicked_y)
        except Exception as e:
            print("[ERROR] Failed to save on close:", e)

    # Connect events
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)

    redraw_points()
    update_status("Ready. Click then press class key to label. Existing points (if any) loaded.")
    plt.show()


if __name__ == "__main__":
    main()
