import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ----------------------------
# LOAD ALL PDFs
# ----------------------------

all_documents = []

pdf_folder = "data"

for file in os.listdir(pdf_folder):

    if file.endswith(".pdf"):

        pdf_path = os.path.join(pdf_folder, file)

        print(f"Loading: {file}")

        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        all_documents.extend(documents)

print(f"\nLoaded {len(all_documents)} total pages")

# ----------------------------
# SPLIT INTO CHUNKS
# ----------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(all_documents)

print(f"Created {len(chunks)} chunks")

# ----------------------------
# EMBEDDING MODEL
# ----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# CREATE VECTOR DATABASE
# ----------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

# ----------------------------
# SAVE DATABASE
# ----------------------------

vectorstore.save_local("faiss_index")

print("\nMulti-PDF vector database created successfully!")