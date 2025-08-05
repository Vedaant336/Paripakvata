# train_chatbot.py
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder

# Load dataset
with open('data/pregnancy_dataset.json') as file:
    data = json.load(file)

# Prepare training data
training_sentences = []
training_labels = []
labels = []
responses = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        training_sentences.append(pattern)
        training_labels.append(intent['tag'])
    responses.append(intent['responses'])
    
    if intent['tag'] not in labels:
        labels.append(intent['tag'])

# Parameters
vocab_size = 1000
embedding_dim = 16
max_len = 20
oov_token = "<OOV>"

# Tokenize text
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(training_sentences)
word_index = tokenizer.word_index
sequences = tokenizer.texts_to_sequences(training_sentences)
padded_sequences = pad_sequences(sequences, truncating='post', maxlen=max_len)

# Encode labels
label_encoder = LabelEncoder()
label_encoder.fit(training_labels)
training_labels = label_encoder.transform(training_labels)

# Convert to categorical for neural network
num_classes = len(labels)
training_labels = tf.keras.utils.to_categorical(training_labels, num_classes=num_classes)

# Build model
model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_len),
    GlobalAveragePooling1D(),
    Dense(16, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(loss='categorical_crossentropy', 
              optimizer=Adam(learning_rate=0.01),
              metrics=['accuracy'])

model.summary()

# Train model
print("Starting model training...")
try:
    epochs = 50  # Reduced for faster training
    print(f"Training with {len(training_sentences)} examples for {epochs} epochs")
    history = model.fit(padded_sequences, training_labels, epochs=epochs, verbose=1)
    print("Training completed successfully")
except Exception as e:
    print(f"Error during training: {e}")
    raise

print("\nSaving model and artifacts...")
try:
    # Create models directory if it doesn't exist
    import os
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model_path = os.path.join('models', 'pregnancy_chatbot_model.h5')
    model.save(model_path)
    print(f"Model saved successfully to {model_path}")
except Exception as e:
    print(f"Error saving model: {e}")
    raise

import pickle

# Save artifacts
try:
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save tokenizer
    tokenizer_path = os.path.join('models', 'tokenizer.pickle')
    with open(tokenizer_path, 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Tokenizer saved to {tokenizer_path}")

    # Save label encoder
    encoder_path = os.path.join('models', 'label_encoder.pickle')
    with open(encoder_path, 'wb') as ecn_file:
        pickle.dump(label_encoder, ecn_file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Label encoder saved to {encoder_path}")

    # Save responses
    responses_path = os.path.join('models', 'responses.json')
    with open(responses_path, 'w') as resp_file:
        json.dump(responses, resp_file)
    print(f"Responses saved to {responses_path}")

    print("Training complete. All model artifacts saved successfully.")
except Exception as e:
    print(f"Error saving artifacts: {e}")
    raise