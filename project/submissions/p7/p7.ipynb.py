# %% [markdown]
# ## Decision tree met Gini

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.datasets import mnist
from sklearn import tree

# %%
(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train_flat = X_train.reshape(-1, 784).astype(np.float64)
X_test_flat = X_test.reshape(-1, 784).astype(np.float64)

# %% [markdown]
# - Als we overtrainen krijgen we een model die overfit is voor specifiek de traingsdata, en niet voor "echte" data. De `max_depth` helpt hier bij door te limiteren hoe specifiek we kunnen trainen
#   

# %%
dt = DecisionTreeClassifier(
    criterion='gini',
    max_depth=20,
    random_state=42,
)

dt.fit(X_train_flat, y_train)

# %% [markdown]
# ## Voorspellingen + precisie

# %%
y_pred = dt.predict(X_test_flat)

acc = accuracy_score(y_test, y_pred)
print(f"Decision tree accuracy on raw pixels: {acc * 100:.2f}%")

print('\nClassification Report:')
print(classification_report(y_test, y_pred))

# %% [markdown]
# - betekenis
#   - precision:  deel van model preditctions voor label die kloppen
#   - recall:     hoeveel test items van het label juist
#   - f1-score:   gecombineerde score ( $2 * precision * recall / (precision + recall)$ )
#   - support:    hoeveelheid items in test set
# 
# - Ja, ~0.87 vs ~0.80. Ik denk dat het vooral komt omdat mijn features niet enorm relevant en samenvattend waren. Daar naast wordt hier op meer data en dieper getraint.

# %%
plt.figure(figsize=(20, 10))
klein_getal = 2
tree.plot_tree(dt, max_depth=klein_getal, filled=True)
plt.show()

# %%
# CODE VAN P3


def color_mean(img):
    return np.mean(img)


# returns arr of matrices, rows, then cols
def subdivide_matrix(matrix, nRows, nCols):
    h, w = matrix.shape

    row_step = h // nRows
    col_step = w // nCols

    return [
        matrix[r * row_step : (r + 1) * row_step, c * col_step : (c + 1) * col_step]
        for r in range(nRows)
        for c in range(nCols)
    ]


def get_subzones(img, p=16):
    nRows, nCols = int(np.sqrt(p)), int(np.sqrt(p))
    return subdivide_matrix(img, nRows, nCols)


def get_subzone_means(subzones):
    return [color_mean(zone) for zone in subzones]


def extract_features(img):
    return [
        color_mean(img),
        *get_subzone_means(get_subzones(img, 16)),  # 16 features using spread operator
    ]

# %%
def extract_features_batch(X):
    feature_list = []
    for img in X:
        feature_list.append(extract_features(img))
    return np.array(feature_list, dtype=np.float32)

# %%
X_train_own = extract_features_batch(X_train)
X_test_own = extract_features_batch(X_test)

print('own feature matrix:', X_train_own.shape)

# %%
X_train_c = np.hstack([X_train_flat, X_train_own])
X_test_c = np.hstack([X_test_flat,  X_test_own])

dt_combined = DecisionTreeClassifier(criterion='gini', max_depth=20, random_state=42,)
dt_combined.fit(X_train_c, y_train)

y_pred_c = dt_combined.predict(X_test_c)

acc_combined = accuracy_score(y_test, y_pred_c)
print(f"Combined accuracy: {acc_combined * 100:.2f}%")

print('\nClassification Report (combined):')
print(classification_report(y_test, y_pred_c))

# %% [markdown]
# - Ik heb nu een kleine verbetering in resultaten, meestal niet veel, + 0.5-2%.

# %%
dt_own = DecisionTreeClassifier(criterion='gini', max_depth=20, random_state=42,)
dt_own.fit(X_train_own, y_train)

y_pred_own = dt_own.predict(X_test_own)

acc_own = accuracy_score(y_test, y_pred_own)
print(f"Own accuracy: {acc_own * 100:.2f}%")

print('\nClassification Report (own features):')
print(classification_report(y_test, y_pred_own))

# %% [markdown]
# - Gemiddeld zo rond de 75%


