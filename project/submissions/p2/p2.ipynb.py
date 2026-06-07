# %%
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# %%
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# %% [markdown]
# ## Taak 1: Visualisatie van een enkele afbeelding

# %%
img = x_train[0]

# %%
print(type(img))

# %%
plt.imshow(img)
plt.show()

# %%
rot_img = np.rot90(img)
plt.imshow(rot_img)
plt.show()

# %% [markdown]
# ## Taak 2: Batchstatistieken

# %%
print(f"avg: {x_train.mean()} - std: {x_train.std()}\n")

# %%
for digit in range(10):
    subset = x_train[y_train == digit] # uses np masking
    print(f"{digit}: avg: {subset.mean()} - std: {subset.std()}")

# %% [markdown]
# - de gemiddelde pixelwaarde van alle pixels in een image (28 x 28), deze waarden gaan van 0-1, dat hebben we aan het begin gedaan met: `.astype('float32') / 255.0`
# - hele donkere of lichte getallen herkennen, bij: 8 = donker & 1 = licht

# %% [markdown]
# ## Taak 3: Verschillende datastructuren onderzoek

# %%
mnist_list = list(zip(x_train, y_train))

# %%
mnist_queue = deque(zip(x_train, y_train))

# %%
mnist_dict = {}
for img, label in zip(x_train, y_train):
    mnist_dict.setdefault(int(label), []).append(img)

# %%
first_five = mnist_dict[5][0]

# %%
mnist_dict['w'] = [np.rot90(img) for img in mnist_dict[3]]

# %% [markdown]
# #### moeilijke feature:
# - bereken voor elke afbeelding hele 'dure' statistieken (`std`, `mean` & `percentile`) en gebruik die om te filteren

# %%
%time
result_list = [(img, label) for img, label in mnist_list if img.std() > 0.3 and img.mean() > 0.1 and np.percentile(img, 75) > 0.2]

# %%
%time
result_queue = [(img, label) for img, label in mnist_queue if img.std() > 0.3 and img.mean() > 0.1 and np.percentile(img, 75) > 0.2]

# %%
%time
result_dict = [
    img
    for label in [1, 3, 5, 7, 9]
    for img in mnist_dict[label]
    if img.std() > 0.3 and img.mean() > 0.1 and np.percentile(img, 75) > 0.2
]

# %% [markdown]
# ## Taak 4 Linear vs Non-Linear Data Structures Oefening (MNIST)

# %% [markdown]
# - linear: matrix - een afbeelding is een 28×28 grid van pixelwaarden, dat komt overeen met een 2d matrix
# - linear: array - een lijst van waarden die je snel kan aanroepen bij zijn index, geen lijst want hij hoeft niet te veranderen van lengte
# - non-linear: dictionary - dan kun je voor de key (label) snel de waarde selecteren en aanpassen
# - non-linear: dictionary - dan kun je voor de key (label) snel de lijst selecteren en aanpassen
# - non-linear: tree - omdat het een tree is, spreek voor zich


