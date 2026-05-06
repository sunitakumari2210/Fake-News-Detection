import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from utils import get_news, clean_text

# Load model
model = load_model("model.h5", compile = False)
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

# Background
st.markdown("""
<style>
.stApp {
    background-image: url("https://images.unsplash.com/photo-1677442136019-21780ecad995");
    background-size: cover;
}
</style>
""", unsafe_allow_html = True)

st.title("Fake News Detection AI")


# Live News
if st.button("Load Latest News"):
    news = get_news()
    
    for article in news[:5]:
        st.write("###", article)

        seq = tokenizer.texts_to_sequences([clean_text(article)])
        padded = pad_sequences(seq, maxlen = 300)

        pred = model.predict(padded)[0][0]

        if pred > 0.5:
            st.success(f"Real ({pred:.2f})")
        else:
            st.error(f"Fake ({1-pred:.2f})")


# User Input
st.subheader("Check Your Own News")

user_input = st.text_area("Enter News Text")

if st.button("Predict"):
    seq = tokenizer.texts_to_sequences([clean_text(user_input)])
    padded = pad_sequences(seq, maxlen = 300)

    pred = model.predict(padded)[0][0]

    if pred > 0.5:
        st.success(f"Real News ({pred:.2f})")
    else:
        st.error(f"Fake News ({1-pred:.2f})")