# %% [markdown]
# ### Data laden

# %%
import numpy as np
from tensorflow.keras.datasets import mnist

# %%
# make seed consistent for reproducibility
np.random.seed(42)

# %%
(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train = X_train.reshape(X_train.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)

# %%
def one_hot(y, num_classes=10):                 # y is (num_samples,)
    oh_y = np.zeros((y.shape[0], num_classes))  # create matrix of: (num_samples, num_classes)
    indices = np.arange(y.shape[0])             # arrange a list of indices from 0 to num_samples-1
    oh_y[indices, y] = 1                        # for each index in indices, set the correct column to 1
    return oh_y

# %%
y_train_oh = one_hot(y_train)
y_test_oh = one_hot(y_test)

# %% [markdown]
# ### Activatie functies

# %%
# from p9, translated from tf to np

def relu(z):
    return np.maximum(0.0, z)

# %%
# from p9, translated from tf to np

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# %% [markdown]
# ### Cross entropy loss

# %%
def cross_entropy(y_true, y_predicted):
    # clip y_predicted between `1e-9` and `1.0` to avoid log(0)
    y_predicted = np.clip(y_predicted, 1e-9, 1.0)

    # calculate the log values, note that predictions are 0-1 sp logs values will be negative
    log_probs = np.log(y_predicted)

    # we use y_true as a mask because it is one-hot encoded
    # -> every column thats 1 is kept because `value * 1 = value`
    # -> every column thats 0 is discarded because `value * 0 = 0
    masked_log_probs = y_true * log_probs
    
    # we now sum each of these rows which basically just ignores all zeroes
    sample_losses = np.sum(masked_log_probs, axis=1)

    # take the average and make it positive again
    return -np.mean(sample_losses)

# %% [markdown]
# ### Initialiseer je NN 

# %%
INPUT_SIZE  = X_train.shape[1]      # 784
OUTPUT_SIZE = y_train_oh.shape[1]   # 10
HIDDEN_SIZE = 784                   # experimentation in P8 taught me that a single wide hidden layer performs well on mnist

# %%
# input layer
# X is the input layer so we dont need to initialize it

# %%
# hidden layer 1
W1 = np.random.randn(INPUT_SIZE,  HIDDEN_SIZE) * 0.01
b1 = np.zeros((1, HIDDEN_SIZE))

# %%
# # output layer
W2 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.01
b2 = np.zeros((1, OUTPUT_SIZE))

# %% [markdown]
# ### Forward pass

# %%
def forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = softmax(Z2)

    cache = (X, Z1, A1, Z2, A2)
    return A2, cache

# %% [markdown]
# ### Backward pass

# %%
def compute_output_gradient(final_prediction, correct_answers):
    # divide by number of samples to get the average gradient per sample
    return (final_prediction - correct_answers) / correct_answers.shape[0]

# %%
def compute_output_gradients(hidden_output, output_gradient):
    dW_output = hidden_output.T @ output_gradient
    db_output = np.sum(output_gradient, axis=0, keepdims=True)
    return dW_output, db_output

# %%
def compute_hidden_gradient(output_gradient, hidden_to_output_weights):
    return output_gradient @ hidden_to_output_weights.T

# %%
def relu_derivative(x):
    return (x > 0).astype(float)

# %%
def compute_hidden_gradients(hidden_gradient, hidden_raw_gradient, input_data):
    active_hidden_signal = hidden_gradient * relu_derivative(hidden_raw_gradient)
    dW1 = input_data.T @ active_hidden_signal
    db1 = np.sum(active_hidden_signal, axis=0, keepdims=True)
    return dW1, db1

# %%
def backward(y_true, cache, W2):
    X, Z1, A1, Z2, A2 = cache

    # output gradient
    dZ2 = compute_output_gradient(A2, y_true)
    
    # output gradients (voor gewichten en bias)
    dW2, db2 = compute_output_gradients(A1, dZ2)
    
    # hidden gradient
    dA1 = compute_hidden_gradient(dZ2, W2)
    
    # hidden gradients (voor gewichten en bias)
    dW1, db1 = compute_hidden_gradients(dA1, Z1, X)

    return dW1, db1, dW2, db2

# %% [markdown]
# ### De training loop. 

# %%
# for plotting progress

import matplotlib.pyplot as plt
from matplotlib import ticker
from IPython.display import display, clear_output

progress = []
fig = ax1 = ax2 = None

# %%
def init_progress():
    global fig, ax1, ax2
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()

# %%
def update_progress(iteration, loss, acc):
    global fig, ax1, ax2, progress

    progress.append((loss, acc))
    loss_history, acc_history = zip(*progress)

    ax1.clear()
    ax2.clear()
    ax1.plot(loss_history, color='tab:red', label='Loss')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax2.plot(acc_history, color='tab:blue', label='Accuracy')
    ax2.set_ylabel('Accuracy', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    fig.suptitle(f'Iteration {iteration + 1} — Loss: {loss:.4f} | Acc: {acc:.3f}')
    fig.tight_layout()

    clear_output(wait=True)
    display(fig)
    plt.close()


# %%
def training_loop(X_train, y_train_oh, W1, b1, W2, b2, lr, epochs):
    for epoch in range(epochs):
        prediction, cache = forward(X_train, W1, b1, W2, b2)

        # https://cad-comic.com/comic/loss/
        loss = cross_entropy(y_train_oh, prediction)
        dW1, db1, dW2, db2 = backward(y_train_oh, cache, W2)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        preds = np.argmax(prediction, axis=1)
        acc = np.mean(preds == y_train)
        update_progress(epoch, loss, acc)

# %% [markdown]
# #### Experiment: Batched training

# %%
UPDATES_PER_EPOCH = 25

def update_batched_progress(epoch, step, loss, acc):
    global fig, ax1, ax2, progress

    progress.append((loss, acc))
    loss_history, acc_history = zip(*progress)

    n = len(progress)
    x = [i / UPDATES_PER_EPOCH for i in range(n)]

    ax1.clear()
    ax2.clear()
    ax1.plot(x, loss_history, color='tab:red', label='Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax2.plot(x, acc_history, color='tab:blue', label='Accuracy')
    ax2.set_ylabel('Accuracy', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    fig.suptitle(f'Epoch {epoch + 1}/{epochs} — Loss: {loss:.4f} | Acc: {acc:.3f}')
    fig.tight_layout()

    clear_output(wait=True)
    display(fig)
    plt.close()

# %%
def training_loop_batched(X_train, y_train_oh, W1, b1, W2, b2, lr, epochs, batch_size):
    for epoch in range(epochs):
        idx = np.random.permutation(X_train.shape[0])
        X_s, y_s = X_train[idx], y_train_oh[idx]

        batches = list(range(0, X_train.shape[0], batch_size))
        total_batches = len(batches)
        update_every = max(1, total_batches // UPDATES_PER_EPOCH)

        for step, i in enumerate(batches):
            Xb = X_s[i:i+batch_size]
            yb = y_s[i:i+batch_size]

            pred, cache = forward(Xb, W1, b1, W2, b2)
            dW1, db1, dW2, db2 = backward(yb, cache, W2)

            W1 -= lr * dW1
            b1 -= lr * db1
            W2 -= lr * dW2
            b2 -= lr * db2

            if (step + 1) % update_every == 0 or step == total_batches - 1:
                prediction, _ = forward(X_train, W1, b1, W2, b2)
                loss = cross_entropy(y_train_oh, prediction)
                acc = np.mean(np.argmax(prediction, axis=1) == y_train)
                update_batched_progress(epoch, step, loss, acc)

# %%
lr = 0.05
epochs = 25
train_batched = True

init_progress()

if not train_batched:
    training_loop(X_train, y_train_oh, W1, b1, W2, b2, lr, epochs)
else:
    batch_size = 128
    training_loop_batched(X_train, y_train_oh, W1, b1, W2, b2, lr, epochs, batch_size)

test_pred, _ = forward(X_test, W1, b1, W2, b2)
test_acc = np.mean(np.argmax(test_pred, axis=1) == y_test)
print(f"\nTest accuracy result: {test_acc*100:.2f}%")


