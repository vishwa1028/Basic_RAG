# =========================================================
# COMPLETE LOCAL RAG PIPELINE
# VS CODE VERSION
# =========================================================

import os
from pathlib import Path
from dotenv import load_dotenv

import pymupdf
import pymupdf4llm

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# =========================================================
# CONFIGURATION
# =========================================================

DOCS_DIR = "docs"
MARKDOWN_DIR = "markdown_docs"
COLLECTION_NAME = "rag_collection"

# Create folders automatically
Path(DOCS_DIR).mkdir(exist_ok=True)
Path(MARKDOWN_DIR).mkdir(exist_ok=True)

# Show PDFs inside docs folder
print("\n📂 PDFs Found:")
print(list(Path(DOCS_DIR).glob("*.pdf")))


# =========================================================
# GOOGLE API KEY
# =========================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_kEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found")


# =========================================================
# LOAD GEMINI MODEL
# =========================================================

print("\n🤖 Loading Gemini model...")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)
# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

print("🔄 Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)


# =========================================================
# CREATE QDRANT VECTOR DATABASE
# =========================================================

print("📦 Initializing Qdrant Vector DB...")

client = QdrantClient(":memory:")

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=qmodels.VectorParams(
        size=len(embedding_model.embed_query("test")),
        distance=qmodels.Distance.COSINE
    )
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embedding_model
)

print("✅ Qdrant initialized successfully")


# =========================================================
# PDF TO MARKDOWN
# =========================================================

def pdf_to_markdown(pdf_path: Path):

    print(f"\n📄 Reading PDF: {pdf_path.name}")

    doc = pymupdf.open(pdf_path)

    markdown_text = pymupdf4llm.to_markdown(doc)

    output_path = Path(MARKDOWN_DIR) / f"{pdf_path.stem}.md"

    output_path.write_text(markdown_text, encoding="utf-8")

    print(f"✅ Markdown saved: {output_path.name}")


def convert_all_pdfs():

    docs_path = Path(DOCS_DIR)

    pdfs = [
        f for f in docs_path.iterdir()
        if f.suffix.lower() == ".pdf"
    ]

    if len(pdfs) == 0:
        raise ValueError("❌ No PDFs found")

    print(f"\n📚 Found {len(pdfs)} PDF(s)\n")

    for pdf in pdfs:
        pdf_to_markdown(pdf)

    print("\n✅ All PDFs converted successfully")


# =========================================================
# CHUNK + INDEX DOCUMENTS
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

        print(f"📄 {md_file.name} → {len(chunks)} chunks")

        for chunk in chunks:

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": md_file.name}
                )
            )

    vector_store.add_documents(documents)

    print(f"\n✅ Indexed {len(documents)} chunks")


# =========================================================
# RETRIEVAL
# =========================================================

def retrieve(query: str, k: int = 5):

    results = vector_store.similarity_search(query, k=k)

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    return context


# =========================================================
# RAG PIPELINE
# =========================================================

def rag_pipeline(question: str):

    print("\n🔎 Retrieving relevant context...\n")

    context = retrieve(question)

    prompt = f"""
You are an AI assistant.

Answer ONLY from the provided context.

CONTEXT:
{context}

QUESTION:
{question}
"""

    print("🤖 Generating answer...\n")

    response = llm.invoke(prompt)

    return response.content


# =========================================================
# START PIPELINE
# =========================================================

print("\n🚀 STARTING RAG PIPELINE\n")

convert_all_pdfs()

index_documents()

print("\n✅ RAG SYSTEM READY\n")


# =========================================================
# CHAT LOOP
# =========================================================

while True:

    question = input("You: ")

    if question.lower() in ["exit", "quit"]:
        print("\n👋 Exiting")
        break

    answer = rag_pipeline(question)

    print("\n🤖 Answer:\n")

    print(answer)

    print("\n" + "=" * 60 + "\n")