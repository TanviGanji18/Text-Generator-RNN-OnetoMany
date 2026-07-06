# One-to-Many RNN Text Generator using SimpleRNN

## Overview

This project demonstrates a **One-to-Many Recurrent Neural Network (RNN)** using **TensorFlow/Keras** and **Streamlit**. The model is trained on the **Tiny Shakespeare** dataset to generate text character by character based on a user-provided starting word or phrase.

The application learns character patterns from Shakespeare's writings and predicts the next character repeatedly to generate meaningful text sequences.

---

## Features

- One-to-Many RNN architecture
- Character-level text generation
- Built using TensorFlow/Keras
- Interactive Streamlit web application
- Automatic model training (if not already trained)
- Model and character mapping saved for future predictions

---

## Dataset

**Dataset:** Tiny Shakespeare (`tiny-shakespeare.txt`)

The dataset contains Shakespeare's plays and dialogues in plain text format. The model learns character sequences and predicts the next character to generate new text.

---

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pickle

---

## Project Structure

```
OneToMany_RNN/
│
├── app.py                  # Main application
├── tiny-shakespeare.txt    # Training dataset
├── char_rnn.keras          # Trained RNN model
├── char_mapping.pkl        # Character mappings
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
```

Move to the project folder:

```bash
cd OneToMany_RNN
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open automatically in your default web browser.

---

## How It Works

1. Reads the Tiny Shakespeare dataset.
2. Creates character-to-index and index-to-character mappings.
3. Generates fixed-length character sequences for training.
4. Trains a SimpleRNN model.
5. Saves the trained model and character mappings.
6. Accepts a starting text from the user.
7. Generates text one character at a time until the specified length is reached.

---

## Example

### Input

```
love
```

### Generated Output

```
love is more than words can tell...
```

> **Note:** Since text is generated probabilistically, the output will vary each time the model is run.

---

## Future Improvements

- Replace SimpleRNN with LSTM or GRU for improved text generation.
- Implement temperature-based sampling for more diverse outputs.
- Train on larger datasets for better language modeling.
- Deploy the application using Streamlit Community Cloud.

---

## Author

**One-to-Many RNN Text Generator**  
Developed as a Deep Learning practical project using **SimpleRNN**, **TensorFlow**, and **Streamlit**.