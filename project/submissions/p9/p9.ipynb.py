# %% [markdown]
# #### Pre-Activation

# %%
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist

# %%
def pre_activation(x, w, b):
    return np.dot(w, x) + b

# %%
# inputs
x = np.array([0.5, 1.2, -0.3])
# weights
w = np.array([0.8, -0.4, 1.0])
# bias
b = 0.1

z = pre_activation(x, w, b)
print(f"pre_activation: {z:.4f}")

# %% [markdown]
# - Dit is de uitgerekende som van de inputs, gewichten en de bias
# - Het is geen output neuron van de neuron omdat de activatiefunctie nog moet berekenen wat er met de waarde gebeurt

# %% [markdown]
# ### Activatiefuncties zelf maken

# %%
def print_readable(value):
    value = np.array(value, dtype=float)
    if value.ndim == 0:
        print(f"{float(value):.8f}")
    else:
        print(np.array2string(value, formatter={"float_kind": lambda x: f"{x:.8f}"}))

# %%
def relu(z):
    return tf.maximum(0.0, z)

# %%
print_readable(relu(-5))
print_readable(relu(0))
print_readable(relu(3.7))
print_readable(relu(np.array([-2, -1, 0, 1, 4])))

# %%
def sigmoid(z):
    return 1 / (1 + tf.exp(-z))

# %%
print_readable(sigmoid(-100.0))
print_readable(sigmoid(-2.0))
print_readable(sigmoid(0.0))
print_readable(sigmoid(2.0))
print_readable(sigmoid(100.0))

# %% [markdown]
# - richting 0 bij grote negatieve waarden
# - richting 1 bij grote positieve waarden
# - output van 0.5 is gelijk aan een input van 0

# %%
def softmax(z):
    z = tf.cast(z, tf.float32)
    e_z = tf.exp(z - tf.reduce_max(z))
    return e_z / tf.reduce_sum(e_z)

# %%
print_readable(softmax([1, 2, 3]))
print_readable(softmax([0, 0, 0]))
print_readable(softmax([10, 1, 1]))
print_readable(tf.reduce_sum(softmax([1, 2, 3])))

# %% [markdown]
# - Handig bij multi-class klassificatie omdat het direct duidelijk is welke class het hoogste scoort

# %% [markdown]
# #### Je eigen Activatiefuncties gebruiken in het netwerk

# %%
(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.reshape(-1, 784) / 255.0
X_test = X_test.reshape(-1, 784) / 255.0

y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
y_test_cat = tf.keras.utils.to_categorical(y_test, 10)

# %%
def get_no_activation_model():
    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(784,)),
            tf.keras.layers.Dense(588),
            tf.keras.layers.Dense(10),
        ]
    )

# %% [markdown]
# - zonder activatiefuncties zijn de output van de hidden layers gewoon het result van de pre-activatie functie
# - het stelt niet heel erg veel voor, de outputs zullen linear blijven versterken

# %%
def train_classification_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(588, activation=relu),
        tf.keras.layers.Dense(10, activation=softmax),
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(X_train, y_train_cat, epochs=3, batch_size=32, verbose=1)

    loss, acc = model.evaluate(X_test, y_test_cat)
    print(f"accuracy: {acc:.2%}")

    return model

# %%
def train_binary_model(target = 5):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(588, activation=relu),
        tf.keras.layers.Dense(1, activation=sigmoid),  # 1 output neuron
    ])

    model.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])

    y_train_bin = (y_train == target).astype("float32")
    y_test_bin  = (y_test  == target).astype("float32")

    model.fit(X_train, y_train_bin, epochs=3, batch_size=32, verbose=1)

    loss, acc = model.evaluate(X_test, y_test_bin)
    print(f"Binary accuracy (cijfer {target} vs rest): {acc:.2%}%")

    return model

# %%
print("sigmoid single-class model:")
binary_model = train_binary_model(target=3)

# %%
print("softmax multi-class model:")
classification_model = train_classification_model()

# %% [markdown]
# - je kunt dit in mnist gebruiken om:
#   - met softmax: een klassificatie model -> welk nummer is dit plaatje?
#   - met sigmoid: een binair model -> is dit een 5?
# - binaire/single-class model doet t beter, ik denk dat binary classificatie minder foutgevoelig is omdat er 

# %%
def train_mini_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(784,)),
        tf.keras.layers.Dense(12, activation=relu),
        tf.keras.layers.Dense(10, activation=softmax),
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(X_train, y_train_cat, epochs=3, batch_size=32, verbose=1)

    model.summary()

    loss, acc = model.evaluate(X_test, y_test_cat)
    print(f"accuracy: {acc:.2%}")

    return model

# %%
bytes_per_parameter = 4 # for a float32

def model_footprint(model):
    total_params = model.count_params()
    model_bytes = total_params * bytes_per_parameter

    print(f"----- Model analysis -----")
    print(f"Parameters:        {total_params:,}")
    print(f"Model size:        {model_bytes / 1024:.1f} KB")

# %%
model_footprint(binary_model)
model_footprint(classification_model)

mini_model = train_mini_model()
model_footprint(mini_model)

# %% [markdown]
# - 37.3 KB past in ram op het mystery device


