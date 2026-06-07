# %% [markdown]
# ## K means clustering

# %% [markdown]
# ### Opdracht 1
# 
# - een gemiddelde representatie van een aantal waarden in een categorie.
# - Omdat je niet alle trainingsbeelden bewaart, maar alleen een klein aantal prototypes.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from sklearn.cluster import KMeans

def load_mnist(scale=True):
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.reshape(len(x_train), -1).astype(np.float32)
    x_test = x_test.reshape(len(x_test), -1).astype(np.float32)

    if scale:
        x_train /= 255.0
        x_test /= 255.0

    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    return x_train, y_train, x_test, y_test

# %% [markdown]
# ### Stap 2: Prototypes maken

# %%
def make_prototype(X_train, y_train, k=3, max_iter=15, random_state=42):
    prototypes = []
    labels = []

    for digit in range(10):
        # get samples for `digit`
        X_digit = X_train[y_train == digit]
        if len(X_digit) == 0:
            continue

        # cluster the digit's samples
        km = KMeans(n_clusters=k, random_state=random_state + digit, n_init="auto")
        km.fit(X_digit)

        # centers are the average, aka "prototypes"
        cluster_prototypes = km.cluster_centers_.astype(np.float32)
        prototypes.append(cluster_prototypes)

        # this adds an array containing `len(cluster_prototypes)` instances of `digit`
        labels.extend([digit] * len(cluster_prototypes)) 

    prototypes = np.vstack(prototypes) # flatten
    labels = np.array(labels, dtype=np.int64) # convert
    return {"prototypes": prototypes, "labels": labels}

# %%
x_train, y_train, x_test, y_test = load_mnist(scale=True)

x_train_small = x_train[:12000]
y_train_small = y_train[:12000]

model = make_prototype(x_train_small, y_train_small, k=3)

prototypes = model["prototypes"]
labels = model["labels"]

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for digit in range(10):
    idxs = np.where(labels == digit)[0]
    if len(idxs) == 0:
        axes.flat[digit].axis("off")
        continue

    proto = prototypes[idxs[0]].reshape(28, 28)
    axes.flat[digit].imshow(proto)
    axes.flat[digit].set_title(f"digit {digit}")
    axes.flat[digit].axis("off")

plt.tight_layout()

# %% [markdown]
# ### Stap 3 – Cijfers voorspellen

# %%
def get_distance(image1, image2):
    image1 = np.asarray(image1, dtype=np.float32).ravel()
    image2 = np.asarray(image2, dtype=np.float32).ravel()
    return float(np.sum(np.abs(image1 - image2)))

# %%
def predict(images, model):
    prototypes = model["prototypes"]
    labels = model["labels"]

    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 1:
        images = images.reshape(1, -1)

    distances = np.sum(np.abs(images[:, None, :] - prototypes[None, :, :]), axis=2)
    best_idx = np.argmin(distances, axis=1)
    return labels[best_idx]

# %% [markdown]
# - het totale verschil in pixelwaardes tussen twee afbeeldingen
# 
# - kleinste afstand lijkt het meest op dat prototype

# %%
rng = np.random.default_rng()
rand_test_idx = int(rng.integers(0, len(x_test)))

prediction = predict(x_test[rand_test_idx], model)[0]

plt.imshow(x_test[rand_test_idx].reshape(28, 28))
plt.title(f"true = {y_test[rand_test_idx]}, pred = {prediction}")

# %% [markdown]
# ### Stap 4 – Experimenteren

# %%
test_subset_size = 2000
x_test_subset = x_test[:test_subset_size]
y_test_subset = y_test[:test_subset_size]

test_clusters = [1, 3, 5, 10, 15, 25]
test_results = []

for k in test_clusters:
    experiment_model = make_prototype(x_train_small, y_train_small, k=k, max_iter=12)

    prediction = predict(x_test_subset, experiment_model)

    accuracy = np.mean(prediction == y_test_subset)
    memory_bytes = experiment_model["prototypes"].nbytes + experiment_model["labels"].nbytes

    test_results.append((k, accuracy, memory_bytes))

    print(f"clusters = {k}\t| accuracy = {accuracy:.2%}\t| geheugen = {memory_bytes / 1024:.1f} KB\t| acc/KB = {accuracy / (memory_bytes / 1024):.4f}\t| ")




# %% [markdown]
# ### Korte observatie
# 
# - de accuracy gaat omhoog
# - het geheugen groeit zo goed als linear mee met k
# - optimaal in:
#   - accuracy: `k =` *zo groot mogelijk*
#   - memory efficiency: `k = 1`


