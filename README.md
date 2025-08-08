# 📄 PDF Question-Answering App (RAG + FAISS)

A **Streamlit**-based application that allows users to upload any PDF and ask natural language questions about its content.  
The app uses **Retrieval-Augmented Generation (RAG)** with **FAISS** for document search and the **Google Gemini API** for answer generation.

---

## 🚀 Features
- 📂 Upload any PDF and instantly query its contents  
- 📖 Extracts and chunks PDF text for efficient retrieval  
- 🔍 **FAISS** vector store for fast semantic search  
- 🤖 **Google Gemini API** for human-like, contextual answers  
- ⚡ PDF processed only once — faster response for multiple queries  
- 🖥️ Simple web interface powered by **Streamlit**

---

## 🛠 Tech Stack
- **Frontend**: Streamlit  
- **Backend**: Python, LangChain  
- **Search Engine**: FAISS  
- **Text Extraction**: PyMuPDF  
- **AI Model**: Google Gemini API

---

## 📷 Demo Screenshot
*(Add a screenshot of your app here)*

---

## 📜 How It Works
1. **Upload PDF** → Extract text using **PyMuPDF**  
2. **Chunk Text** → Split into overlapping segments for better context  
3. **Create Embeddings** → Generate vector representations of each chunk  
4. **Store in FAISS Index** → Enables fast semantic similarity search  
5. **Ask a Question** → Retrieve top chunks from FAISS index  
6. **Generate Answer** → **Gemini API** formulates a final, human-like response

---

## ⚡ Installation & Usage
```bash
# Clone the repository
git clone https://github.com/YOUR_GITHUB_USERNAME/pdf-qa-rag.git
cd pdf-qa-rag

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
