# Important Libraries
import pandas as pd
import numpy as np
import re
import pickle
import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords')


# Loading Data
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real])
data = data.sample(frac = 1).reset_index(drop = True)


# Cleaning the Data
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-z  A-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data["text"] = data["text"].apply(clean_text)


# Features
x = data["text"]
y = data["label"]


# Tokenization
tokenizer = Tokenizer(num_words = 10000)
tokenizer.fit_on_texts(x)

x_seq = tokenizer.texts_to_sequences(x)
x_pad = pad_sequences(x_seq, maxlen = 300)


# Spliting Data
x_train, x_test, y_train, y_test = train_test_split(
    x_pad, y, test_size = 0.2, random_state = 42
)

# Model (LSTM)
model = Sequential()
model.add(Embedding(10000, 128, input_length = 300))
model.add(LSTM(128))
model.add(Dense(64, activation = 'relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation = 'sigmoid'))

model.compile(loss = 'binary_crossentropy', optimizer = 'adam', metrics = ['accuracy'])


# Train
history = model.fit(
    x_train, y_train,
    epochs = 3,
    batch_size = 64,
    validation_data = (x_test, y_test)
)


# Evaluation
y_pred = model.predict(x_test)
y_pred = (y_pred > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot = True, fmt = 'd')
plt.title("Confusion Matrix")
plt.show()


# Saving Model
model.save("model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Model Saved")

