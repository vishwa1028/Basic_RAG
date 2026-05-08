# 📚 Basic RAG PDF Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) project that allows users to upload PDF documents and chat with them using AI.

This project combines document retrieval, vector search, NLP analysis, and Gemini-powered responses into a simple Streamlit application.

---

## ✨ What This Project Does

This application lets users:

- Upload PDF documents
- Convert documents into embeddings
- Store embeddings in Qdrant vector database
- Ask questions about uploaded PDFs
- Retrieve relevant chunks using semantic search
- Generate answers using Gemini AI
- Perform NLP analysis such as:
  - Sentiment Analysis
  - Keyword Extraction

The goal of this project was to understand how modern RAG systems work end-to-end using real AI tooling.

---

## 🚀 Features

- 📄 PDF Upload & Processing
- 🧠 Embedding Generation with HuggingFace
- 🔍 Semantic Search using Qdrant
- 🤖 Gemini-powered Responses
- 😊 Sentiment Analysis with NLTK
- 🔑 Keyword Extraction
- 📚 Retrieved Chunk Visualization
- 🎨 Interactive Streamlit Interface

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| Streamlit | Frontend UI |
| LangChain | RAG Pipeline |
| Google Gemini | LLM Responses |
| Qdrant | Vector Database |
| HuggingFace Embeddings | Text Embeddings |
| NLTK | NLP Analysis |
| PyMuPDF | PDF Processing |

---

## 📂 Project Structure

```bash
Basic_RAG/
│
├── app.py
├── Rag.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── docs/
├── markdown_docs/
└── venv/
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/vishwa1028/Basic_RAG.git
cd Basic_RAG
```

---

### 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

#### Windows

```bash
venv\Scripts\activate
```

#### Mac/Linux

```bash
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Add Your API Key

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_api_key
```

---

## ▶️ Running the Application

```bash
streamlit run app.py
```

Once the app starts:

1. Upload PDFs
2. Click **Process Documents**
3. Ask questions about the uploaded files
4. View NLP insights and retrieved chunks

---

## 🧠 How the RAG Pipeline Works

```text
PDF Upload
   ↓
Text Extraction
   ↓
Chunking
   ↓
Embeddings
   ↓
Qdrant Vector Store
   ↓
Semantic Retrieval
   ↓
Gemini Response Generation
```

---

## 📸 Screenshots

You can add screenshots here later to showcase:
- Upload interface
- Chat UI
- NLP analysis
- Retrieved chunks

---

## 🔮 Future Improvements

Some improvements planned for future versions:

- Persistent Qdrant storage
- Chat history memory
- Better UI/UX
- Citation highlighting
- Multi-document comparison
- Docker support
- Cloud deployment
- Authentication system

---

## 📖 Learning Outcome

This project helped in understanding:

- RAG architecture
- Vector databases
- Embedding workflows
- Semantic search
- NLP preprocessing
- LLM integration
- Streamlit app development

---

## 👨‍💻 Author

Yelakanti Neeha

Built as a learning project to explore RAG systems and AI application development.

---

## 📄 License

This project is intended for educational and learning purposes.
