import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="ML Анализ текста", page_icon="🤖")


@st.cache_resource
def load_sentiment_model():
    return pipeline(
        "text-classification",
        model="Facececersek/bedrock-sentiment-tiny"
    )


@st.cache_resource
def load_toxicity_model():
    return pipeline(
        "text-classification",
        model="martin-ha/toxic-comment-model"
    )


st.title("🤖 Анализ текста (ML)")
st.write("Введите текст на английском языке и выберите тип анализа:")

text = st.text_area("Текст:", height=120, placeholder="Например: this mod is sooo good")

col1, col2 = st.columns(2)

with col1:
    if st.button("Анализ тональности", use_container_width=True):
        if text:
            with st.spinner("Анализирую..."):
                model = load_sentiment_model()
                result = model(text)[0]
                label = result["label"]
                score = result["score"]

                if label == "POSITIVE":
                    st.success(f"**Результат:** {label}")
                else:
                    st.error(f"**Результат:** {label}")
                st.metric("Уверенность", f"{score:.2%}")
        else:
            st.warning("Введите текст")

with col2:
    if st.button("Анализ токсичности", use_container_width=True):
        if text:
            with st.spinner("Анализирую..."):
                model = load_toxicity_model()
                result = model(text)[0]
                raw_label = result["label"].lower()
                label = "TOXIC" if raw_label == "toxic" else "NON-TOXIC"
                score = result["score"]

                if label == "TOXIC":
                    st.error(f"**Результат:** {label}")
                else:
                    st.success(f"**Результат:** {label}")
                st.metric("Уверенность", f"{score:.2%}")
        else:
            st.warning("Введите текст")