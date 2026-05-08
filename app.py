import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import pymupdf
import pymupdf4llm

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from collections import Counter


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📚",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #0e1117;
    }

    .stApp {
        background-color: #0e1117;
        color: white;
    }

    .title {
        font-size: 42px;
        font-weight: 700;
        color: white;
        text-align: center;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        color: #b0b0b0;
        margin-bottom: 30px;
    }

    .small-box {
        background-color: #161b22;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #30363d;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# ENV VARIABLES
# =========================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY not found inside .env file")
    st.stop()


# =========================================================
# DIRECTORIES
# =========================================================

DOCS_DIR = "docs"
MARKDOWN_DIR = "markdown_docs"
COLLECTION_NAME = "rag_collection"

Path(DOCS_DIR).mkdir(exist_ok=True)
Path(MARKDOWN_DIR).mkdir(exist_ok=True)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("vader_lexicon")


# =========================================================
# SESSION STATE
# =========================================================

if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False

# Initialize NLP tools
sia = SentimentIntensityAnalyzer()

stop_words = set(stopwords.words("english"))


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="title">📚 RAG PDF Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload PDFs • Generate Embeddings • Chat with Documents</div>',
    unsafe_allow_html=True
)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    return llm, embedding_model


llm, embedding_model = load_models()


# =========================================================
# QDRANT SETUP
# =========================================================

@st.cache_resource
def create_vector_store():

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=len(embedding_model.embed_query("test")),
            distance=Distance.COSINE
        )
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )

    return vector_store


vector_store = create_vector_store()


# =========================================================
# PDF TO MARKDOWN
# =========================================================

def pdf_to_markdown(pdf_path: Path):

    doc = pymupdf.open(pdf_path)

    markdown_text = pymupdf4llm.to_markdown(doc)

    output_path = Path(MARKDOWN_DIR) / f"{pdf_path.stem}.md"

    output_path.write_text(markdown_text, encoding="utf-8")


# =========================================================
# INDEX DOCUMENTS
# =========================================================

def index_documents():

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    documents = []

    md_files = list(Path(MARKDOWN_DIR).glob("*.md"))

    for md_file in md_files:

        text = md_file.read_text(encoding="utf-8")

        chunks = splitter.split_text(text)

        for chunk in chunks:

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": md_file.name
                    }
                )
            )

    vector_store.add_documents(documents)

    return documents

# =========================================================
# NLP FUNCTIONS
# =========================================================

def analyze_sentiment(text):

    scores = sia.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return sentiment, scores


def extract_keywords(text, top_n=10):

    words = word_tokenize(text.lower())

    filtered_words = [
        word for word in words
        if word.isalnum()
        and word not in stop_words
    ]

    word_freq = Counter(filtered_words)

    return word_freq.most_common(top_n)
# =========================================================
# RETRIEVAL
# =========================================================

def retrieve(query, k=5):

    results = vector_store.similarity_search(
        query,
        k=k
    )

    print(f"Retrieved {len(results)} chunks")

    return results



# =========================================================
# RAG PIPELINE
# =========================================================

def rag_pipeline(question):

    retrieved_docs = retrieve(question)

    if not retrieved_docs:
        return "No relevant context found.", []

    context = "\n\n".join(
        [doc.page_content for doc in retrieved_docs]
    )

    prompt = f"""
You are an AI assistant.

Answer ONLY from the provided context.

If answer is unavailable,
say:
'I could not find the answer in the uploaded documents.'

====================
CONTEXT
====================

{context}

====================
QUESTION
====================

{question}
"""

    response = llm.invoke(prompt)

    return response.content, retrieved_docs


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Controls")

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            save_path = Path(DOCS_DIR) / uploaded_file.name

            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        st.success(f"✅ Uploaded {len(uploaded_files)} PDF(s)")

        st.info("Now click 'Process Documents'")


    if st.button("🚀 Process Documents", use_container_width=True):

        with st.spinner("📄 Converting PDFs..."):

            pdfs = list(Path(DOCS_DIR).glob("*.pdf"))

            for pdf in pdfs:
                pdf_to_markdown(pdf)

        with st.spinner("🧠 Creating embeddings..."):

            documents = index_documents()

        st.session_state.documents_processed = True

        st.success(f"✅ Indexed {len(documents)} chunks successfully")


# =========================================================
# DASHBOARD
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        f"""
        <div class="small-box">
        <h2>{len(list(Path(DOCS_DIR).glob("*.pdf")))}</h2>
        <p>PDF Files</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        """
        <div class="small-box">
        <h2>Qdrant</h2>
        <p>Vector Database</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        """
        <div class="small-box">
        <h2>Gemini</h2>
        <p>LLM Connected</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# QUESTION INPUT
# =========================================================

st.markdown("---")

question = None

if st.session_state.documents_processed:

    question = st.chat_input(
        "Ask something about your documents..."
    )

else:

    st.warning("⚠️ Upload and process documents first.")


# =========================================================
# CHAT RESPONSE
# =========================================================

if question:

    with st.chat_message("user"):
        st.write(question)

    with st.spinner("🤖 Thinking..."):

        answer, retrieved_docs = rag_pipeline(question)

    with st.chat_message("assistant"):
        st.write(answer)


    # =========================================================
    # RAG VISUALIZATION
    # =========================================================

    st.markdown("---")

    st.subheader("🔍 How RAG Worked")

    step1, step2, step3, step4 = st.columns(4)

    with step1:
        st.info("1️⃣ PDF Uploaded")

    with step2:
        st.info("2️⃣ Chunks Retrieved")

    with step3:
        st.info("3️⃣ Context Sent to Gemini")

    with step4:
        st.info("4️⃣ Final Answer Generated")

# =========================================================
# NLP ANALYSIS
# =========================================================
# =========================================================
# NLP ANALYSIS
# =========================================================

st.markdown("---")

# Only run NLP if an answer exists
if question and answer:

    st.subheader("🧠 NLP Analysis")

    # Sentiment Analysis
    sentiment, sentiment_scores = analyze_sentiment(answer)

    # Keyword Extraction
    keywords = extract_keywords(answer)

    # Layout
    nlp_col1, nlp_col2 = st.columns(2)

    # =========================================================
    # SENTIMENT
    # =========================================================

    with nlp_col1:

        st.markdown("### 😊 Sentiment")

        st.write(f"Detected Sentiment: {sentiment}")

        st.json(sentiment_scores)

    # =========================================================
    # KEYWORDS
    # =========================================================

    with nlp_col2:

        st.markdown("### 🔑 Top Keywords")

        for keyword, count in keywords:

            st.write(f"- {keyword} ({count})")

    # =========================================================
    # RETRIEVED CHUNKS
    # =========================================================

    st.subheader("📄 Retrieved Chunks")

    for i, doc in enumerate(retrieved_docs):

        with st.expander(
            f"Chunk {i+1} • Source: {doc.metadata['source']}"
        ):

            st.write(doc.page_content)
# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Built with Streamlit • LangChain • Qdrant • Gemini"
)