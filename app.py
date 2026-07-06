import os
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Configuration

TEXT_FILE = "tiny-shakespeare.txt"
MODEL_FILE = "char_rnn.keras"
CHAR_FILE = "char_mapping.pkl"
SEQ_LENGTH = 40
EPOCHS = 10

# Train Model

def train_model():
    print("Reading dataset...")
    with open(TEXT_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    # Use only first 100000 characters
    text = text[:200000]
    print("Total characters:", len(text))
    chars = sorted(list(set(text)))
    print("Unique characters:", len(chars))
    char_to_index = {
        c:i for i,c in enumerate(chars)
    }
    index_to_char = {
        i:c for i,c in enumerate(chars)
    }
    with open(CHAR_FILE,"wb") as f:
        pickle.dump(
            (
                char_to_index,
                index_to_char
            ),
            f
        )
    sequences = []
    next_chars = []
    for i in range(
        len(text)-SEQ_LENGTH
    ):
        sequences.append(
            [
                char_to_index[c]
                for c in text[i:i+SEQ_LENGTH]
            ]
        )
        next_chars.append(
            char_to_index[
                text[i+SEQ_LENGTH]
            ]
        )
    X = np.array(sequences)
    y = tf.keras.utils.to_categorical(
        next_chars,
        num_classes=len(chars)
    )
    print(X.shape)
    print(y.shape)
    model = Sequential()
    model.add(
        Embedding(
            input_dim=len(chars),
            output_dim=64,
            input_shape=(SEQ_LENGTH,)
        )
    )
    model.add(
        SimpleRNN(
            128,
            activation="tanh"
        )
    )
    model.add(
        Dense(
            128,
            activation="relu"
        )
    )
    model.add(
        Dense(
            len(chars),
            activation="softmax"
        )
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    model.fit(
        X,
        y,
        epochs=EPOCHS,
        batch_size=512
    )
    model.save(
        MODEL_FILE,
        save_format="keras"
    )
    print("Model Saved Successfully")

# Generate Text

def generate_text(start_text, length=300):

    # Load model
    @st.cache_resource
    def load_saved_model():
        return load_model(MODEL_FILE)
    model = load_saved_model()

    # Load character mappings
    with open(CHAR_FILE, "rb") as f:
        char_to_index, index_to_char = pickle.load(f)

    text = start_text

    # Make sure input is at least SEQ_LENGTH characters
    if len(text) < SEQ_LENGTH:
        text = " " * (SEQ_LENGTH - len(text)) + text

    for _ in range(length):

        # Take last SEQ_LENGTH characters
        input_text = text[-SEQ_LENGTH:]

        sequence = [
            char_to_index.get(c, 0)
            for c in input_text
        ]

        sequence = np.array(sequence).reshape(1, SEQ_LENGTH)

        prediction = model.predict(
            sequence,
            verbose=0
        )[0]

        # Choose the most probable character
        prediction = prediction / np.sum(prediction)
        predicted_index = np.random.choice(
            len(prediction),
            p=prediction
        )

        predicted_char = index_to_char[predicted_index]

        text += predicted_char

    return text

# Train

if not os.path.exists(MODEL_FILE):
    train_model()


# Streamlit UI

st.set_page_config(page_title="One-to-Many RNN", page_icon="📖")

st.title("One-to-Many RNN Text Generator")

st.write(
    "Generate Shakespeare-style text using a Simple RNN."
)

start = st.text_input(
    "Enter starting text",
    value="To"
)

length = st.slider(
    "Number of characters",
    100,
    1000,
    300
)

if st.button("Generate"):

    with st.spinner("Generating..."):

        output = generate_text(start, length)

    st.subheader("Generated Text")

    st.write(output)