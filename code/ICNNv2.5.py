##Distinguish directional structures from irregular textures.
#The Sobel gradient magnitude tells the algorithm how strong an edge is. However, it does not tell the algorithm whether surrounding edges follow a consistent direction.
#Structure sensor J = [Jxx Jxy: Jyx Jyy]. Where Jxx = E[Gx^2], Jyy = E[Gy^2], Jxy = Jyx = E[GxGy] and E represents avereging within a local neighborhood
## Taking the two values of the structure tensor granting lambda(1,2). By lambda(1,2) = (Jxx+Jyy+-sqrt((Jxx-Jyy)^2+4Jxy^2))/2
##with the finding of lambda Coherance can be calculated with C = lambda1 - lambda2 / lambda1 + lambda2 + error
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time 
import joblib
import sklearn

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import ndimage as ndi
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score) 

COHERENCE_KERNEL = 3
COHERENCE_WEIGHT = 0.1

INTENSITY_WEIGHT = 1

SOBEL_KERNEL = 3
GRAD_WEIGHT = 1 #gradient weight

TEXTURE_KERNEL_SMALL = 3
TEXTURE_KERNEL_LARGE = 15
TEXTURE_KERNEL = 7
TEXTURE_WEIGHT = 2
MULTISCALE_WEIGHT = 0.5


IMAGE_PATH = "images/Screenshot 2026-12-13 152248.jpg"
RANDOM_STATE = 0
SPATIAL_WEIGHT = 1
SMOOTH_KERNEL = 1           # odd number; 1 disables
MIN_REGION_SIZE = 0       

AUTO_SELECT_K = False
N_CLUSTERS = 4
K_RANGE = range(2,9)
SILHOUETTE_SAMPLE_SIZE = 5000


USE_PCA = False
PCA_VARIANCE = 0.8
def calculate_local_std(gray, kernel_size):

    mean = cv2.blur(
        gray,
        (kernel_size, kernel_size)
    )

    mean_squared = cv2.blur(
        gray ** 2,
        (kernel_size, kernel_size)
    )
    variance = mean_squared - mean ** 2
    return np.sqrt(np.maximum(variance, 0))
# FEATURE EXTRACTION
def make_features(img_rgb):
    """
    Build per-pixel feature vectors.
    Returns array of shape (H*W, F)
    """
    H, W, _ = img_rgb.shape
    img = img_rgb.astype(np.float32)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # RGB
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    # HSV
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    Hh, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hue_angle = Hh * (2* np.pi / 180.0)
    H_sin = np.sin(hue_angle)
    H_cos = np.cos(hue_angle)
    saturation = S / 255.0
    H_sin = saturation*np.sin(hue_angle) # Accounts for low saturation of H_sin
    H_cos = saturation*np.cos(hue_angle) # Accounts for low saturation of H_cos

    #Sobel gradient mag
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=SOBEL_KERNEL)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=SOBEL_KERNEL)
    grad = cv2.magnitude(gx,gy)

    #Brightness mean
    local_mean = cv2.blur(gray, (TEXTURE_KERNEL, TEXTURE_KERNEL))

    ##Multi-scale texture
    texture_small = calculate_local_std(gray, TEXTURE_KERNEL_SMALL)
    texture_large = calculate_local_std(gray, TEXTURE_KERNEL_LARGE)

    #Gradient orientation coherence 
    Jxx = cv2.blur(gx ** 2, (COHERENCE_KERNEL, COHERENCE_KERNEL))
    Jyy = cv2.blur(gx ** 2, (COHERENCE_KERNEL, COHERENCE_KERNEL))
    Jxy = cv2.blur(gx ** 2, (COHERENCE_KERNEL, COHERENCE_KERNEL))
    num = np.sqrt((Jxx - Jyy) ** 2+4 * Jxy**2)
    denom1 = Jxx + Jyy + 1e-6
    coherence = num/denom1
    coherence = np.clip(coherence, 0,1) ##Coherence measures directional consistency without depending on the absolute orientation of the structure.
    # Normalized RGB
    denom = R + G + B + 1e-6
    r = R / denom
    g = G / denom
    b = B / denom

    # Spatial coordinates (normalized)
    xx, yy = np.meshgrid(
    np.arange(W, dtype=np.float32) / W, #keeps the data type as 32 bit float instead of converting it to 64bit float array after division. 
    np.arange(H, dtype=np.float32) / H
)

    # Texture feature extraction
    gray = cv2.cvtColor(
        img_rgb,
    cv2.COLOR_RGB2GRAY
    ).astype(np.float32) / 255.0

    local_mean = cv2.blur(
        gray,
    (TEXTURE_KERNEL, TEXTURE_KERNEL)
    )

    local_mean_squared = cv2.blur(
        gray ** 2,
    (TEXTURE_KERNEL, TEXTURE_KERNEL)
    )

    local_variance = (
        local_mean_squared - local_mean ** 2
    )

    local_std = np.sqrt(
        np.maximum(local_variance, 0)
    )
    plt.figure(figsize=(12, 6))
    plt.imshow(local_std, cmap="inferno")
    plt.colorbar(label="Local standard deviation")
    plt.title("Local Texture Feature Map")
    plt.figure(figsize=(12, 6))
    plt.imshow(grad, cmap="inferno")
    plt.colorbar(label="Gradient magnitude")
    plt.title("Sobel Gradient Feature Map")
    plt.axis("off")
    plt.figure(figsize=(12, 6))
    plt.imshow(local_mean, cmap="gray")
    plt.colorbar(label="Neighborhood intensity")
    plt.title("Local Mean Intensity Feature Map")
    plt.figure(figsize=(12, 6))
    plt.imshow(coherence, cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(label="Orientation coherence")
    plt.title("Gradient Orientation Coherence Map")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    vmax = max(
        texture_small.max(),
        local_std.max(),
        texture_large.max()
    )

    if vmax == 0:
        vmax = 1

    for ax, feature, kernel in zip(
        axes,
        [texture_small, local_std, texture_large],
        [TEXTURE_KERNEL_SMALL, TEXTURE_KERNEL, TEXTURE_KERNEL_LARGE]
    ):
        im = ax.imshow(
            feature,
            cmap="inferno",
            vmin=0,
            vmax=vmax
        )

        ax.set_title(f"Texture: {kernel}x{kernel}")
        ax.axis("off")

    fig.colorbar(im, ax=axes, label="Local standard deviation")
    plt.show()

    features = np.stack(
        [R, G, B, H_sin, H_cos, S, V, r, g, b, local_std, grad, local_mean, texture_small, texture_large, coherence,xx, yy],
        axis=-1
    )

    return features.reshape((-1, features.shape[-1])).astype(np.float32, copy=False)

#Majority Filter
def majority_filter(label_img, kernel_size):

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd")

    if kernel_size == 1:
        return label_img.copy()

    classes = np.unique(label_img)

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.int32
    )

    votes = []

    for cid in classes:

        mask = (label_img == cid).astype(np.int32) ##binary mask fro specific culseter

        count = ndi.convolve(mask, kernel, mode="nearest") ##counts how many pixels belong to the cluster within the neighborhood

        votes.append(count)

    votes = np.stack(votes, axis=-1)

    winner = classes[np.argmax(votes, axis=-1)] ##np.argmax id's the cluster with the highest number of occurances. If cluster X = cluster Y in occurance value, the original pixel is preserved 

    ties = np.sum(
        votes == votes.max(axis=-1, keepdims=True),
        axis=-1
    ) > 1

    winner[ties] = label_img[ties]

    return winner

# Small regions remove
def remove_small_regions(label_img, min_size):

    cleaned = label_img.copy()

    H, W = label_img.shape

    structure = np.ones((3, 3), dtype=int)

    for lbl in np.unique(label_img):

        mask = label_img == lbl

        labeled, ncomp = ndi.label(
            mask,
            structure=structure
        )

        sizes = np.bincount(labeled.ravel()) ##Calculate all connected-component sizes at once

        objects = ndi.find_objects(labeled) #	Find bounding boxes of connected components

        for i, obj in enumerate(objects, start=1):

            if obj is None or sizes[i] >= min_size:
                continue

            ys, xs = obj

            y0 = max(0, ys.start - 1)
            y1 = min(H, ys.stop + 1)

            x0 = max(0, xs.start - 1)
            x1 = min(W, xs.stop + 1)

            local_labels = labeled[y0:y1, x0:x1]

            local_img = label_img[y0:y1, x0:x1] #extract only the loacla region

            region = local_labels == i

            dilated = ndi.binary_dilation(region, structure=structure) #Identify surrounding pixels locally

            neighbors = local_img[dilated & ~region]

            neighbors = neighbors[neighbors != lbl]

            if neighbors.size > 0:

                values, counts = np.unique(
                    neighbors,
                    return_counts=True
                )

                replacement = values[np.argmax(counts)]

                local_cleaned = cleaned[y0:y1, x0:x1]

                local_cleaned[region] = replacement

    return cleaned
def choose_best_k(X_scaled, k_list=K_RANGE, sample_size=SILHOUETTE_SAMPLE_SIZE, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    n = X_scaled.shape[0]
    idx = rng.choice(n, size=min(sample_size, n), replace=False)
    Xs = X_scaled[idx]

    best_k, best_score = None, -1
    for k in k_list:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(Xs)
        score = silhouette_score(Xs, labels)
        print(f"K={k} silhouette={score:.4f}")
        if score > best_score:
            best_k, best_score = k, score
    print(f"[BEST] K={best_k} (silhouette={best_score:.4f})")
    return best_k

def evaluate_clustering(
    X,
    labels,
    sample_size=5000
):

    rng = np.random.default_rng(RANDOM_STATE)

    idx = rng.choice(
        len(X),
        size=min(sample_size, len(X)),
        replace=False
    )

    X_sample = X[idx]

    labels_sample = labels[idx]

    n_labels = len(np.unique(labels_sample))

    if not 2 <= n_labels < len(X_sample):
        print("Insufficient clusters for evaluation")
        return

    silhouette = silhouette_score(
        X_sample,
        labels_sample
    )

    db_score = davies_bouldin_score(
        X_sample,
        labels_sample
    )

    ch_score = calinski_harabasz_score(
        X_sample,
        labels_sample
    )

    print("\n--- CLUSTER EVALUATION ---")
    print(f"Silhouette: {silhouette:.4f}")
    print(f"Davies-Bouldin: {db_score:.4f}")
    print(f"Calinski-Harabasz: {ch_score:.4f}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = IMAGE_PATH
    if not os.path.isabs(img_path):
        img_path = os.path.join(script_dir, img_path)

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    # Load image
    bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W, _ = img_rgb.shape

    # Feature extraction
    X = make_features(img_rgb)
    print(f"Feature shape: {X.shape}")
    print(f"Data type: {X.dtype}")
    print(
        f"Memory usage: "
        f"{X.nbytes / 1024**2:.2f} MiB"
    )
    corr = np.corrcoef(X, rowvar=False)
    FEATURE_NAMES = ["R","G","B","H_sin","H_cos","S","V","r","g","b","Local_STD", "Gradient", "Local_mean", "Texture_Small","Texture_Large","Coherence", "x","y"]
    plt.figure(figsize=(9, 7))
    plt.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
    plt.colorbar(label="Correlation")
    plt.title("Feature Correlation Matrix")
    plt.xticks(
        range(len(FEATURE_NAMES)),
        FEATURE_NAMES,
        rotation=45
    )

    plt.yticks(
        range(len(FEATURE_NAMES)),
        FEATURE_NAMES
    )
    plt.tight_layout()
    plt.show()
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    MULTISCALE_scale = MULTISCALE_WEIGHT / np.sqrt(2)
    feature_weights = {"Local_STD": TEXTURE_WEIGHT, 
                      "Gradient": GRAD_WEIGHT,
                      "Local_mean": INTENSITY_WEIGHT,
                      "Texture_Small": MULTISCALE_scale/np.sqrt(2),
                      "Texture_Large":MULTISCALE_scale/np.sqrt(2),
                      "Coherence":COHERENCE_WEIGHT}
    for name, weight in feature_weights.items():
        index = FEATURE_NAMES.index(name)
        X_scaled[:, index] *= weight
    X_color = X_scaled[:,:-2]
    X_spacial = X_scaled[:,-2:] * SPATIAL_WEIGHT
    pca = None 
    if USE_PCA:
        pca = PCA(n_components=PCA_VARIANCE, svd_solver="full")

        X_color = pca.fit_transform(X_color)

        print(f"PCA components: " f"{pca.n_components_}")

    X_scaled = np.column_stack((X_color, X_spacial))
    start = time.perf_counter()
    if AUTO_SELECT_K:
        n_clusters = choose_best_k(X_scaled)
    else:
        n_clusters = N_CLUSTERS

    kmeans = MiniBatchKMeans(
    n_clusters=n_clusters,
    batch_size=4096,
    n_init=10,
    random_state=RANDOM_STATE
    )
    labels = kmeans.fit_predict(X_scaled)
    print("\nRAW CLUSTERING")
    evaluate_clustering(X_scaled, labels)
    label_img = labels.reshape((H, W)).astype(np.uint8)

    # Median filter (noise reduction)
    #if SMOOTH_KERNEL >= 3 and SMOOTH_KERNEL % 2 == 1:
        #label_img = cv2.medianBlur(label_img, SMOOTH_KERNEL)
    label_img = majority_filter (label_img, SMOOTH_KERNEL) #
    # Remove small regions
    label_img = remove_small_regions(label_img, MIN_REGION_SIZE)
    print("\nPOST-PROCESSED CLUSTERING")
    evaluate_clustering(X_scaled,label_img.ravel())
    
    # Mean-RGB visualization
    cluster_rgb = np.zeros_like(img_rgb)
    for k in range(n_clusters):
        mask = label_img == k
        if np.any(mask):
            cluster_rgb[mask] = img_rgb[mask].mean(axis=0)

    #model export
    model_data = {

        "kmeans": kmeans,
        "scaler": scaler,
        "pca": pca,
        "use_pca": USE_PCA,
        "n_clusters": n_clusters,
        "spatial_weight": SPATIAL_WEIGHT,
        "feature_names": FEATURE_NAMES,
        "smooth_kernel": SMOOTH_KERNEL,
        "min_region_size": MIN_REGION_SIZE,
        "texture_kernel": TEXTURE_KERNEL,
        "sobel_kernel": SOBEL_KERNEL,
        "texture_kernel_small": TEXTURE_KERNEL_SMALL,
        "texture_kernel_large": TEXTURE_KERNEL_LARGE,
        "coherence_kernel": COHERENCE_KERNEL,
        "feature_weights": feature_weights,
        "sklearn_version": sklearn.__version__
    }

    model_path = os.path.join(
        script_dir,
        "unsupervised_model.joblib"
    )   
    joblib.dump(model_data, model_path)

    print(f"[OK] Model saved: {model_path}")
    # Display results
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img_rgb)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    im = axes[1].imshow(label_img, cmap="tab10", vmin=0, vmax=n_clusters - 1)
    axes[1].set_title("Cluster Labels")
    axes[1].axis("off")

    axes[2].imshow(cluster_rgb)
    axes[2].set_title("Clusters (Mean RGB)")
    axes[2].axis("off")

    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()
    
    np.save(os.path.join(script_dir, "unsupervised_labels.npy"), label_img)
    cv2.imwrite(
        os.path.join(script_dir, "unsupervised_meanRGB.png"),
        cv2.cvtColor(cluster_rgb, cv2.COLOR_RGB2BGR)
    )
    print("[OK] Outputs saved:")
    print(" - unsupervised_labels.npy")
    print(" - unsupervised_meanRGB.png")
    print("Feature matrix:", X_scaled.shape)
    print("Centroid matrix:", kmeans.cluster_centers_.shape)
    print("Centroid parameters:", kmeans.cluster_centers_.size)
    


if __name__ == "__main__":
    main()
