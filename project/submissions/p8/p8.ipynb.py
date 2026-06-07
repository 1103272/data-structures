# %% [markdown]
# ### Importeer de dataset

# %%
# from sklearn import tree
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras.datasets import mnist
# import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# %%
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# %% [markdown]
# ### Labels representatie

# %% [markdown]
# - getallen van 0-9, dus min: 0, max: 9
# - het is niet numeriek omdat 1 niet dichter bij de 2 zit dan bij de 9 - het zijn categorieen
# - om te voorkomen dat het neurale netwerk deze relatie of ordening tussen nummers herkent

# %% [markdown]
# - Ja, hier kun je OneHotEncoder voor gebruiken

# %%
y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
y_test = tf.keras.utils.to_categorical(y_test,  num_classes=10)

# %% [markdown]
# ### Split test /training set

# %% [markdown]
# - `tensorflow`'s `mnist.load_data()` doet dit automatisch
# - ik ga ze encoden als 0 of 1, voor wel- of geen tekst

# %%
X_train = X_train.reshape(-1, 784) / 255.0
X_test = X_test.reshape(-1, 784) / 255.0

# %% [markdown]
# ### Simple NN: Layers opzet, architectuur

# %% [markdown]
# - Ik voeg 784 layers toe omdat dat de hoeveelheid pixels (features) per image is
# - ik kies voor 196 nodes want dat is 1 node per 4 pxels, hier zit geen verdere technische motivatie achter
# - bijvoorbeeld relu is om negatieve waarden uit te filteren
# - ik kies er voor om totaal 2 hidden layers te gebruiken, want er past na de eerste nog ongeveer 1 deling door 4 in
# - ik kies 10 output nodes omdat we 10 klassen hebben
# - softmax converteert de output van de vorige laag naar een kansverdeling die optelt tot 1

# %%
model = tf.keras.Sequential([
    tf.keras.Input(shape=(784,)),
    tf.keras.layers.Dense(196, activation='relu'),
    tf.keras.layers.Dense(49,  activation='relu'),
    tf.keras.layers.Dense(10,  activation='softmax')
])

model.summary()

# %% [markdown]
# ### Compileer je model

# %% [markdown]
# - accuracy is het percentage juiste predictions
# - er zijn best een hoop metrics, bijvoorbeeld: accuracy, preciscion en auc

# %%
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# %% [markdown]
# ### Model trainen

# %% [markdown]
# - epochs: hoe vaak het model door heel de dataset heen gaat
# - batch size: op hoeveel voorbeelden het model per keer traint

# %%
model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    verbose=1
)

# %%
loss, acc = model.evaluate(X_test, y_test)

print(f"{acc * 100:.2f}% accuracy")

# %% [markdown]
# ### Maak voorspellingen

# %%
rand_test_i = np.random.randint(0, len(X_test))
prediction = model.predict(X_test[rand_test_i:rand_test_i+1])

predicted_class = np.argmax(prediction)
actual_class = np.argmax(y_test[rand_test_i:rand_test_i+1])

for rand_test_i, probability in enumerate(prediction[0]):
    print(f"{rand_test_i}:\t{probability * 100:.2f}%")

print(f"predicted: {predicted_class} vs actual: {actual_class}")

# %% [markdown]
# ### Experimenteer en onderzoek

# %%
def lang_vs_breed():
    # lang
    model_lang = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(392, activation='relu'),
        tf.keras.layers.Dense(196, activation='relu'),
        tf.keras.layers.Dense(98, activation='relu'),
        tf.keras.layers.Dense(49, activation='relu'),
        tf.keras.layers.Dense(24, activation='relu'),
        tf.keras.layers.Dense(12, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model_lang.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model_lang.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        verbose=1
    )

    loss_lang, acc_lang = model_lang.evaluate(X_test, y_test)

    # breed
    model_breed = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(784, activation='relu'),
        tf.keras.layers.Dense(392,  activation='relu'),
        tf.keras.layers.Dense(10,  activation='softmax')
    ])

    model_breed.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model_breed.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        verbose=1
    )

    loss_breed, acc_breed = model_breed.evaluate(X_test, y_test)

    print(f"lang: {acc_lang * 100:.2f}% - breed: {acc_breed * 100:.2f}%")

# %%
def snel_vs_traag():
    # snel
    model_snel = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(196, activation='relu'),
        tf.keras.layers.Dense(49,  activation='relu'),
        tf.keras.layers.Dense(10,  activation='softmax')
    ])

    model_snel.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model_snel.fit(
        X_train, y_train,
        epochs=3,
        batch_size=64,
        verbose=1
    )

    loss_snel, acc_snel = model_snel.evaluate(X_test, y_test)

    # b
    model_traag = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(196, activation='relu'),
        tf.keras.layers.Dense(49,  activation='relu'),
        tf.keras.layers.Dense(10,  activation='softmax')
    ])

    model_traag.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model_traag.fit(
        X_train, y_train,
        epochs=15,
        batch_size=16,
        verbose=1
    )

    loss_traag, acc_traag = model_traag.evaluate(X_test, y_test)

    print(f"snel: {acc_snel * 100:.2f}% - traag: {acc_traag * 100:.2f}%")

# %%
def simple_vs_complex():
    # simple
    model_simple = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(588, activation='relu'),
        tf.keras.layers.Dense(10,  activation='softmax')
    ])

    model_simple.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model_simple.fit(
        X_train, y_train,
        epochs=3,
        batch_size=32,
        verbose=1
    )

    loss_simple, acc_simple = model_simple.evaluate(X_test, y_test)

    # b
    model_complex = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(784, activation='relu'),
        tf.keras.layers.Dense(588, activation='relu'),
        tf.keras.layers.Dense(392,  activation='relu'),
        tf.keras.layers.Dense(10,  activation='softmax')
    ])

    model_complex.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model_complex.fit(
        X_train, y_train,
        epochs=25,
        batch_size=32,
        verbose=1
    )

    loss_complex, acc_complex = model_complex.evaluate(X_test, y_test)

    print(f"simple: {acc_simple * 100:.2f}% - complex: {acc_complex * 100:.2f}%")

# %%
lang_vs_breed()
snel_vs_traag()
simple_vs_complex()


