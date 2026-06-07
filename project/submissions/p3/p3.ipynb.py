# %% [markdown]
# ## Small decision tree

# %%
import tensorflow as tf
(training_data, training_labels), (test_data, test_labels) = tf.keras.datasets.mnist.load_data()

# %%
import numpy as np
import random

# %% [markdown]
# ### Part 1, 5 analyzation techniques

# %%
def color_mean(img):
    return np.mean(img)

# %%
# returns arr of matrices, rows, then cols
def subdivide_matrix(matrix, nRows, nCols):
    h, w = matrix.shape
    assert h % nRows == 0
    assert w % nCols == 0

    row_step = h // nRows
    col_step = w // nCols

    return [
        matrix[r * row_step : (r + 1) * row_step, c * col_step : (c + 1) * col_step]
        for r in range(nRows)
        for c in range(nCols)
    ]

def get_subzones(img, p = 16):
    nRows, nCols = int(np.sqrt(p)), int(np.sqrt(p))
    return subdivide_matrix(img, nRows, nCols)

def get_subzone_means(subzones):
    return [color_mean(zone) for zone in subzones]

# %% [markdown]
# Ik heb de volgende features gekozen:
# 1. gemiddelde kleurwaarde
#    - Om contrast te maken tussen nummers met veel en weinig donkere pixels, bijv: 8 en 1
# 2. gemiddelde kleurwaarde van 16 subzones
#    - Om dat zelfde contrast te maken tussen verschillende *delen* van de nummers

# %% [markdown]
# ### Part 2, combining the results

# %%
def extract_features(img):
    return [
        color_mean(img),
        *get_subzone_means(get_subzones(img, 16)), # 16 features using spread operator
    ]

# %%
test_images = 10
image_features = [extract_features(training_data[i]) for i in range(test_images)]

for i_i in range(len(image_features)):
    print(f"----- image {i_i + 1}, label {training_labels[i_i]} -----")
    for f_i in range(len(image_features[i_i])):
        print(f"{f_i + 1}:\t{image_features[i_i][f_i]}")

# %% [markdown]
# 1. 10
#    - Omdat ik bij meer fotos snel het overzicht kwijt raakte
# 2. Een hard-coded object met: feature, threshold, under & over properties, in elke under/over kan een leaf of nog een splitsing staan
#    - Dit leek mij logisch

# %% [markdown]
# ### Part 3, decision tree

# %%
decision_tree = {
    "feature": 0,
    "threshold": 20.0,
    "under": {
        "feature": 3,
        "threshold": 10.0,
        "under": {"leaf": 1},
        "over": {"leaf": 7},
    },
    "over": {
        "feature": 12,
        "threshold": 30.0,
        "under": {
            "feature": 8,
            "threshold": 50.0,
            "under": {"leaf": 4},
            "over": {
                "feature": 5,
                "threshold": 25.0,
                "under": {"leaf": 2},
                "over": {"leaf": 9},
            },
        },
        "over": {
            "feature": 6,
            "threshold": 80.0,
            "under": {
                "feature": 14,
                "threshold": 40.0,
                "under": {"leaf": 5},
                "over": {"leaf": 3},
            },
            "over": {
                "feature": 1,
                "threshold": 40.0,
                "under": {
                    "feature": 13,
                    "threshold": 50.0,
                    "under": {"leaf": 6},
                    "over": {"leaf": 0},
                },
                "over": {"leaf": 8},
            },
        },
    },
}

# %%
def predict(features, tree=decision_tree):
    if "leaf" in tree:
        return tree["leaf"]
    if features[tree["feature"]] <= tree["threshold"]:
        return predict(features, tree["under"])
    else:
        return predict(features, tree["over"])

# %% [markdown]
# ## 4 Test

# %%
test_images = 10

rand_indices = random.sample(range(len(test_data)), test_images)
image_predictions = [predict(extract_features(test_data[i])) for i in rand_indices]

for i in range(len(image_predictions)):
    print(f"image {i + 1}: label {test_labels[i]}, prediction {image_predictions[i]} {('v' if image_predictions[i] == test_labels[i] else 'x')}")

# %% [markdown]
# Het valt me op dat de accuracy laag is

# %% [markdown]
# ## 5 Embedded

# %% [markdown]
# Mijn programma zou hier op kunnen runnen. Als python + libraries te veel overhead zouden brengen zou het herschreven kunnen worden in een lower level programmeertaal en de tree als bijv. json kunnen worden opgelsagen 


