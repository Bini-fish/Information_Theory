import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

# Custom Cross-Entropy Loss for model training
def custom_cross_entropy(y_true, y_pred):
    epsilon = 1e-9
    y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
    return -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)

# data preparation and training data
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss=custom_cross_entropy, metrics=['accuracy'])

print("Training model...")
model.fit(x_train, y_train_cat, epochs=5, batch_size=64, validation_split=0.1)

# Get predictions
predictions = model.predict(x_test)
y_pred_classes = np.argmax(predictions, axis=1)

# Step 2: Compute Entropy
def compute_entropy(probs):
    epsilon = 1e-9
    probs = np.clip(probs, epsilon, 1.0)
    return -np.sum(probs * np.log(probs), axis=1)

entropies = compute_entropy(predictions)

# Step 3: Compute Cross-Entropy Loss for evaluation
def compute_cross_entropy(y_true_cat, probs):
    epsilon = 1e-9
    probs = np.clip(probs, epsilon, 1.0)
    return -np.sum(y_true_cat * np.log(probs), axis=1)

ce_losses = compute_cross_entropy(y_test_cat, predictions)

# Analyze correct vs incorrect
correct_mask = y_pred_classes == y_test
incorrect_mask = ~correct_mask

entropy_correct = entropies[correct_mask]
entropy_incorrect = entropies[incorrect_mask]
ce_correct = ce_losses[correct_mask]
ce_incorrect = ce_losses[incorrect_mask]

print(f"Average Entropy (Correct): {np.mean(entropy_correct):.4f}")
print(f"Average Entropy (Incorrect): {np.mean(entropy_incorrect):.4f}")
print(f"Average CE Loss (Correct): {np.mean(ce_correct):.4f}")
print(f"Average CE Loss (Incorrect): {np.mean(ce_incorrect):.4f}")

# Step 4: Visualizations
plt.figure(figsize=(8, 6))
plt.hist(entropies, bins=50, alpha=0.7, color='blue', edgecolor='black')
plt.title('Histogram of Entropy Values (Test Set)')
plt.xlabel('Entropy')
plt.ylabel('Frequency')
plt.savefig('entropy_histogram.png')
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].boxplot([entropy_correct, entropy_incorrect], labels=['Correct', 'Incorrect'])
axes[0].set_title('Entropy: Correct vs Incorrect Predictions')
axes[0].set_ylabel('Entropy')

axes[1].boxplot([ce_correct, ce_incorrect], labels=['Correct', 'Incorrect'])
axes[1].set_title('Cross-Entropy Loss: Correct vs Incorrect Predictions')
axes[1].set_ylabel('Loss')
plt.savefig('boxplots.png')
plt.close()

# Step 5: High and Low Entropy Examples
sorted_indices = np.argsort(entropies)
low_entropy_idx = sorted_indices[:5]
high_entropy_idx = sorted_indices[-5:]

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, idx in enumerate(low_entropy_idx):
    axes[0, i].imshow(x_test[idx], cmap='gray')
    axes[0, i].set_title(f"H: {entropies[idx]:.2f}\nP: {y_pred_classes[idx]}\nT: {y_test[idx]}")
    axes[0, i].axis('off')
    
for i, idx in enumerate(high_entropy_idx):
    axes[1, i].imshow(x_test[idx], cmap='gray')
    axes[1, i].set_title(f"H: {entropies[idx]:.2f}\nP: {y_pred_classes[idx]}\nT: {y_test[idx]}")
    axes[1, i].axis('off')
plt.suptitle('Top: Low Entropy (Confident), Bottom: High Entropy (Uncertain)')
plt.tight_layout()
plt.savefig('examples.png')
plt.close()
