"""Emotion detection app. The model is loaded from Hugging Face."""
import re

import altair as alt
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "judy19/emotion-distilbert"
MAX_CHARACTERS = 500
EMOJI = {"sadness": "\U0001F622", "joy": "\U0001F604", "love": "\u2764\ufe0f",
         "anger": "\U0001F620", "fear": "\U0001F628", "surprise": "\U0001F632"}
EXAMPLES = [
    "I feel so happy and proud of my results today",
    "I am scared about what will happen tomorrow",
    "I feel so angry when people are rude to me",
]

st.set_page_config(page_title="Emotion Detector", page_icon="\U0001F4AC")


@st.cache_resource(show_spinner="Loading the model. The first time can take a minute...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    return tokenizer, model.eval()


def prepare(text):
    """Write the text like the training data: lowercase, with no punctuation."""
    text = re.sub(r"['\u2019]", "", text.lower())
    return re.sub(r"[^a-z0-9\s]", " ", text).strip()


def predict(text):
    tokenizer, model = load_model()
    inputs = tokenizer(prepare(text), truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        probabilities = model(**inputs).logits.softmax(-1)[0].tolist()
    return pd.DataFrame({"emotion": [model.config.id2label[i] for i in range(len(probabilities))],
                         "confidence": probabilities}).sort_values("confidence", ascending=False, ignore_index=True)


def use_example(sentence):
    st.session_state["text"] = sentence


st.title("Emotion Detector")
st.write("Write a sentence in English and the model will guess the emotion behind it.")

st.caption("Try an example:")
for number, sentence in enumerate(EXAMPLES):
    st.button(sentence, key=f"example_{number}", on_click=use_example, args=(sentence,))

text = st.text_area("Your sentence", key="text", max_chars=MAX_CHARACTERS, placeholder="I feel ...")

if st.button("Detect emotion", type="primary"):
    if not text.strip():
        st.warning("Please write a sentence first.")
    elif not re.search(r"[a-z]", prepare(text)):
        st.warning("This model only understands English. Please write an English sentence.")
    else:
        try:
            result = predict(text)
        except Exception as error:
            st.error("The model could not be loaded or used. Please try again in a minute.")
            st.caption(f"Model: {MODEL_ID}. Details: {type(error).__name__}")
        else:
            top = result.iloc[0]
            st.subheader(f"{EMOJI.get(top.emotion, '')} {top.emotion.capitalize()}")
            st.write(f"Confidence: **{top.confidence:.0%}**")
            if top.confidence < 0.5:
                st.info("The model is not sure about this one.")
            base = alt.Chart(result).encode(
                x=alt.X("confidence:Q", title="Confidence", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("emotion:N", title=None, sort=None),
                tooltip=["emotion", alt.Tooltip("confidence:Q", format=".1%")],
            )
            st.altair_chart(base.mark_bar(color="#2F6DB5").properties(height=230))

with st.expander("About this app"):
    st.markdown(f"""
This is a training project. It uses **DistilBERT**, fine-tuned on the public **dair-ai/emotion** dataset.
Model: [{MODEL_ID}](https://huggingface.co/{MODEL_ID})

**Limitations**
- It understands English only.
- It always chooses one of 6 emotions, even when the text is neutral.
- It learned from short Twitter messages, so it can be wrong on long or formal text, and on sarcasm.
- It can repeat biases found in its training data.

For education only. Do not use it to judge people or for medical or psychological decisions.
Please do not enter private information.
""")
