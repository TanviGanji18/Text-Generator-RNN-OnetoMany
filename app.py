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


# ======================================================
# Streamlit UI
# ======================================================

st.set_page_config(
    page_title="Shakespeare Text Generator",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CSS ----------------

st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#111827,#1e293b);
    color:white;
}

.block-container{
    padding-top:2rem;
    max-width:1050px;
}

.title{
    text-align:center;
    font-size:62px;
    font-weight:800;
    color:white;
}

.subtitle{
    text-align:center;
    font-size:22px;
    color:#cbd5e1;
    margin-bottom:25px;
}

.card{
    background:#1f2937;
    border-radius:18px;
    padding:25px;
    border:1px solid #334155;
    box-shadow:0px 8px 25px rgba(0,0,0,0.45);
}

textarea{
    font-size:18px !important;
}

.stTextInput input{
    background:#111827;
    color:white;
    border-radius:10px;
}

.stTextArea textarea{
    background:#111827;
    color:white;
    border-radius:10px;
}

.stSlider label{
    color:white;
}

.stButton>button{
    width:100%;
    height:60px;
    font-size:22px;
    font-weight:bold;
    color:white;
    border:none;
    border-radius:14px;
    background:linear-gradient(90deg,#2563eb,#7c3aed);
}

.stButton>button:hover{
    background:linear-gradient(90deg,#1d4ed8,#6d28d9);
    color:white;
}

.output-box{
    background:#0f172a;
    border-left:8px solid #38bdf8;
    border-radius:15px;
    padding:25px;
    font-size:20px;
    color:#f8fafc;
    line-height:1.8;
}

.footer{
    text-align:center;
    color:#94a3b8;
    margin-top:35px;
    font-size:15px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- Header ----------------

st.markdown(
    "<div class='title'>📖 Shakespeare Text Generator</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>One-to-Many Simple RNN Character-Level Text Generation</div>",
    unsafe_allow_html=True
)

st.info(
    "✨ Enter a few starting characters and let the trained SimpleRNN generate Shakespeare-style text."
)

# ---------------- Sidebar ----------------

with st.sidebar:

    st.title("📊 Model Information")

    st.markdown("""
**🧠 Model:** SimpleRNN

**🎯 Task:** Character-Level Text Generation

**📂 Dataset:** Tiny Shakespeare

**📝 Input:** Starting Text

**📖 Output:** Generated Shakespeare Text

**⚙️ Framework:** TensorFlow + Keras

**💻 Frontend:** Streamlit
""")

    st.divider()

    st.success("💡 Tip: Start with words like 'To', 'The', 'Love', 'King', or 'Romeo'.")

# ---------------- Main Card ----------------


start = st.text_input(
    "✍️ Enter Starting Text",
    value="To"
)

length = st.slider(
    "📏 Number of Characters",
    100,
    1000,
    300
)

if st.button("✨ Generate Shakespeare Text"):

    with st.spinner("Generating..."):

        output = generate_text(start, length)

    st.success("Text Generated Successfully!")

    st.markdown(
        f"""
        <div class='output-box'>
        {output}
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------- Sample Prompts ----------------

with st.expander("📌 Sample Starting Text"):

    st.code("""
To
The
Love
King
Romeo
Juliet
Thou
My Lord
""")

# ---------------- Footer ----------------

st.markdown("---")

st.markdown(
"""
<div class='footer'>
❤️ Built with TensorFlow • Keras • SimpleRNN • Streamlit
</div>
""",
unsafe_allow_html=True)