# %% [markdown]
# ## MNIST met Linear Regression

# %% [markdown]
# ### Laden MNIST

# %%
from tensorflow.keras.datasets import mnist
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

# %%
def load_mnist():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    return (x_train, y_train), (x_test, y_test)

# %%
def flatten(X):
    return X.reshape(X.shape[0], -1)

# %% [markdown]
# - modellen werken goed met waarden van 0 tot 1
# - 784 (pixels)

# %% [markdown]
# ### Labels geschikt maken voor regressie

# %% [markdown]
# - het zoekt patronen in de getallen, dus als je 1, 2 en 3 hebt ziet linear regression dan 3 groter is dan 1 en 2 (dit is voor mnist niet het geval, van daar de one-vs-rest)

# %%
# make_binary_labels([1, 2, 3, 4], 3) -> [0, 0, 1, 0]
def make_binary_labels(labels, digit):
    return (labels == digit).astype(int)

# %% [markdown]
# - we willen connectie tussen numerieke waarden zoals we ze kennen vermijden (dus 3 is dichter bij 1 dan bij 9, of 9 is 4.5 keer groter dan 2)
# (zie vorige antwoord)
# - 0.8 betekent dat het model 80% zeker weet dat het een bepaald getal is

# %% [markdown]
# ### Lineair model trainen

# %%
def train_linear_model(X_train, y_binary):
    model = LinearRegression()
    model.fit(X_train, y_binary)
    return model

# %% [markdown]
# - X_train is de trainingsdata zoals we het kennen 
# - Y_binary is de output van `make_binary_labels`
# - een gewicht bepaalt hoe belangrijk een (pixel)waarde is voor de voorspelling
# - 784 gewichten
# - `model.intercept_` is de bias

# %% [markdown]
# ### Model trainen voor 1 cijfer
# 

# %%
def single_experiment(digit, loaded_mnist):
    (x_train, y_train), _ = loaded_mnist
    x_train = flatten(x_train)

    y_binary = make_binary_labels(y_train, digit)
    return train_linear_model(x_train, y_binary)

# %% [markdown]
# ### Een cijfer die we getraind hebben voorspellen

# %%
def predict_num(model, image, actual_image_label):
    score = model.predict([image.flatten()])[0]
    prediction = score > 0

    print(f"Image is {actual_image_label}, model predicts: {'yes' if prediction else 'no'} (score: {score:.4f})")
    return score, prediction

# %% [markdown]
# - waarom de inputs
#   - we hebben het model nodig om te gebruiken
#   - we hebben de image nodig om in het model te stoppen
#   - we hebben de digit nodig om het resultaat te verifieren
#   - BELANGRIJK: we hebben oon een `model_target_digit` nodig om te kunnen weten wat de `score` voorspelt
# - we gebruiken `model.predict([image])[0]` omdat het model werkt met een array van inputs en een array van outputs, je ziet ook dat we voor de input `image` wrappen in `[]`

# %% [markdown]
# ### Experimenteren op een echt getal

# %%
def train_and_test(digit, mnist):
    five_model = single_experiment(digit, mnist)

    _, (x_test, y_test) = mnist
    random_idx = np.random.randint(0, len(x_test))
    random_image = x_test[random_idx]
    random_label = y_test[random_idx]

    score, prediction = predict_num(five_model, random_image, random_label)

    plt.imshow(random_image)
    plt.title(f"voorspelling: {'wel een' if prediction else 'geen'} {digit} (score: {score:.4f})")
    plt.show()


# %%
digit = 5
train_and_test(digit, load_mnist())

# %% [markdown]
# ### Modellen trainen voor alle cijfers
# 

# %%
def train_models(mnist):
    models = {}
    for digit in range(10):
        models[digit] = single_experiment(digit, mnist)
    
    return models

# %% [markdown]
# ### Voorspellen

# %%
def predict_case(image, models):
    scores = {}
    for digit in range(10):
        score = models[digit].predict([image.flatten()])[0]
        scores[digit] = score

    return max(scores, key=scores.get)

# %% [markdown]
# - hogere score betekent hogere zekerheid van het model
# - we willen de uitkomst kiezen waar het model het meest zeker is

# %%
def test_models(models, mnist):
    _, (x_test, y_test) = mnist
    random_idx = np.random.randint(0, len(x_test))
    random_image = x_test[random_idx]
    random_label = y_test[random_idx]

    result = predict_case(random_image, models)
    print(f"voorspelling: {result} - echt: {random_label}")

# %% [markdown]
# ### Gebruik nu je eigen features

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
mnist = load_mnist()
models = train_models(mnist)

# %%
(x_train, y_train), (x_test, y_test) = mnist

x_train_features = np.array([extract_features(img) for img in x_train])
x_test_features = np.array([extract_features(img) for img in x_test])

own_features_mnist = ((x_train_features, y_train), (x_test_features, y_test))
own_features_models = train_models(own_features_mnist)

# %%
def test_models_accuracy(models, mnist, test_count):
    _, (x_test, y_test) = mnist

    results = []
    for i in range(test_count):
        random_idx = np.random.randint(0, len(x_test))
        random_image = x_test[random_idx]
        random_label = y_test[random_idx]

        result = predict_case(random_image, models)
        results.append(result == random_label)

    return sum(results) / len(results)

# %%
test_count = 1090

accuracy_pixels = test_models_accuracy(models, mnist, test_count)
print(f"Accuracy op pixels: {accuracy_pixels*100:.2f}%")

accuracy_own_features = test_models_accuracy(own_features_models, own_features_mnist, test_count)
print(f"Accuracy op features: {accuracy_own_features*100:.2f}%")


