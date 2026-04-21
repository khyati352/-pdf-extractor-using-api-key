import streamlit as st
import pdfplumber
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from openai import OpenAI
from dotenv import load_dotenv
import os

# load env
load_dotenv()

# OpenAI client
client = OpenAI(api_key=os.getenv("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"))

st.set_page_config(page_title="Ask My PDF Bot", layout="wide")
st.title("📄 Ask My PDF Bot (ChatGPT)")

uploaded_files = st.file_uploader(
    "Upload PDF files", type=["pdf"], accept_multiple_files=True
)


def extract_text(files):
    text = ""
    for file in files:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    return text


def split_chunks(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks


def search_chunks(query, chunks):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(chunks + [query])
    similarity = cosine_similarity(vectors[-1], vectors[:-1])
    index = similarity.argmax()
    return chunks[index]


if uploaded_files:

    raw_text = extract_text(uploaded_files)
    chunks = split_chunks(raw_text)

    question = st.text_input("Ask a question from the PDF")

    if question:

        context = search_chunks(question, chunks)

        prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{question}
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You answer questions from PDF documents."},
                {"role": "user", "content": prompt}
            ]
        )

        answer = response.choices[0].message.content

        st.subheader("Answer")
        st.write(answer)