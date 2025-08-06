import os
import streamlit as st
from pypdf import PdfReader
import numpy as np
import google.generativeai as genai
import faiss

# --- SETUP GEMINI API ---
os.environ["GEMINI_API_KEY"] = "AIzaSyCUuivt32amL78EwxqZQefecclYXHfdjCo"
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

# --- FUNCTIONS ---

@st.cache_data
def read_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + "\n"
    return text

def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def get_embedding(text):
    embed = genai.embed_content(model="models/embedding-001", content=text)
    return embed["embedding"]

def create_faiss_index(chunks):
    embeddings = np.array([get_embedding(chunk) for chunk in chunks]).astype("float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings

def search(index, embeddings, chunks, query, k=3):
    query_vector = np.array([get_embedding(query)]).astype("float32")
    D, I = index.search(query_vector, k)
    return [chunks[i] for i in I[0]]

def answer_question(index, embeddings, chunks, query):
    context = "\n".join(search(index, embeddings, chunks, query))
    prompt = f"Use this context to answer:\n\n{context}\n\nQuestion: {query}\n Answer:"
    response = genai.GenerativeModel("gemini-2.5-flash").generate_content(prompt)
    return response.text

# --- STREAMLIT UI ---
st.title("📄 RAG Based Q&A ChatBot using Gemini + FAISS ")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file and "index" not in st.session_state:
    with st.spinner("Reading and indexing PDF..."):
        text = read_pdf(uploaded_file)
        chunks = chunk_text(text)
        index, embeddings = create_faiss_index(chunks)

        # Store in session
        st.session_state["chunks"] = chunks
        st.session_state["index"] = index
        st.session_state["embeddings"] = embeddings

    st.success("✅ PDF processed and indexed!")

# Ask question after processing
if "index" in st.session_state:
    query = st.text_input("Ask a question from the PDF:")

    if query:
        with st.spinner("Thinking..."):
            answer = answer_question(
                st.session_state["index"],
                st.session_state["embeddings"],
                st.session_state["chunks"],
                query,
            )
        st.markdown("### ✨ Answer:")
        st.write(answer)
