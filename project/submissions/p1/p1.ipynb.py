# %% [markdown]
# ### Load training and testing data
# - `x_train` contains traning data
# - `y_train` contains traning labels
# - `x_test` contains testing data
# - `y_test` contains testing labels

# %%
import tensorflow as tf

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# %% [markdown]
# ## 1. Verwerking

# %% [markdown]
# ### Hoeveel afbeeldingen bevat de dataset MNIST

# %%
print(len(x_train))

# %% [markdown]
# ### Hoeveel afbeeldingen per label

# %%
count_dict = {}

for id in range(len(y_train)):
    label = y_train[id]

    if label not in count_dict:
        count_dict[label] = 0

    count_dict[label] += 1

# %%
for label, count in count_dict.items():
    print(f"{label}: {count}")

# %% [markdown]
# ### Is de dataset gebalanceerd

# %% [markdown]
# A: Ik vind de dataset persoonlijk redelijk gebalanceerd

# %% [markdown]
# ### Welk cijfer komt het meest voor

# %%
most_freq_key = max(count_dict, key=count_dict.get)
print(f"{most_freq_key} ({count_dict[most_freq_key]})")

# %% [markdown]
# ### Welk cijfer het minst

# %%
least_freq_key = min(count_dict, key=count_dict.get)
print(f"{least_freq_key} ({count_dict[least_freq_key]})")

# %% [markdown]
# ### Hoe groot is 1 afbeelding

# %%
w, h = x_train[0].shape

print(f"type: {type(x_train[0])}")
print(f"size: w: {h} h: {w}")
print(f"pixel type: {type(x_train[0][0][0])}")

# %% [markdown]
# ## 2. Visuele analyse

# %%
import matplotlib.pyplot as plt
import numpy as np

# %%
def show(img, label):
    plt.figure(figsize=(3, 3))
    plt.imshow(img)
    plt.title(label)
    plt.axis("off")
    plt.show()

def show_multiple(images, labels=None, cols=5):
    n = len(images)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, ax in enumerate(axes):
        if idx < n:
            ax.imshow(images[idx])
            if labels is not None:
                ax.set_title(str(labels[idx]))
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# %% [markdown]
# ### 5 Willekeurige voorbeelden

# %%
for target_label in range(10):
    images = []
    labels = []

    for id in range(len(y_train)):
        label = y_train[id]
        if label != target_label:
            continue

        images.append(x_train[id])
        labels.append(f"label: {label}")

        if len(images) >= 5:
            break

    show_multiple(images, labels)

# %% [markdown]
# ### Wat valt op

# %% [markdown]
# A: Veel verschillen in schrijfstijl

# %% [markdown]
# ### Cijfers die visueel op elkaar lijken

# %% [markdown]
# A: Ik vind 0, 5, 8 & 9 het meest consistent in schrijfstijl

# %% [markdown]
# ### Cijfers die slordiger zijn, Vergelijk bijv. 4 en 9, of 1 en 7

# %% [markdown]
# A: Er zijn zeker uitstekers in de slordigheid van de data, deze komen onder elk label voor 

# %% [markdown]
# ## 3. Pixelstatistieken (eerste stap richting features)

# %%
print(x_train.mean())

# %%
digit = 3
print(x_train[y_train == digit].mean())

# %%
mean_img = x_train.mean(axis=0)
print("Lichtste pixel:", np.unravel_index(mean_img.argmax(), mean_img.shape))
print("Donkerste pixel:", np.unravel_index(mean_img.argmin(), mean_img.shape))

# %%
digit = 9
mean_img = x_train[y_train == digit].mean(axis=0)
plt.imshow(mean_img)
plt.title(digit)
plt.axis('off')
plt.show()

# %% [markdown]
# ## 4. Reflectievragen

# %% [markdown]
# - Patroonherkenning
# - alle visuele informatie
# - ja, dat is ook alles wat wij zien
# - entry-level ml project

# %% [markdown]
# ## 5. Data-kwaliteit & moeilijkheid

# %% [markdown]
# - nee

# %%
poor_ids = [6572, 6576]

for id in poor_ids:
    plt.figure(figsize=(1.5, 1.5))
    plt.imshow(x_test[id])
    plt.show()

# %% [markdown]
# - vooral 4, omdat die soms wel en soms geen closed-circle heeft. daar naast ook 3 en 5 omdat mensen die ook wat gevarieerder schrijven


