
# 📄 Dynamic PDF RAG Chatbot

> **A document-grounded AI assistant that lets users have contextual conversations with any uploaded PDF using Retrieval-Augmented Generation (RAG).**

A dynamic **Retrieval-Augmented Generation (RAG)** application built with **Streamlit, LangChain, FAISS, HuggingFace Embeddings, Llama 3.1, and the Groq API**.

The system allows users to upload a PDF and ask questions about its contents through a conversational interface. Instead of relying solely on the language model's general knowledge, the application retrieves the most relevant sections of the uploaded document and provides them to the LLM as contextual grounding.

The application also supports **general-purpose conversation when no PDF is uploaded**, allowing the LLM to respond using its general knowledge.

---

## ✨ Features

### 📑 Dynamic PDF Upload

Upload any supported PDF directly through the Streamlit interface. When a new document is uploaded, the previous document's vector store and conversation context are automatically reset.

This prevents information from multiple documents from accidentally mixing together.

### 🔍 Semantic Document Retrieval

The application converts document chunks into vector embeddings and stores them in a **FAISS** index.

When the user asks a question, the system performs semantic similarity search and retrieves the **top 4 most relevant chunks** from the document.

### 🧠 Context-Aware LLM Responses

The retrieved document content is injected into the LLM prompt as grounding context before the response is generated.

This allows the assistant to answer questions based on the uploaded document rather than simply relying on its pretrained knowledge.

### 💬 Multi-Turn Conversations

The chatbot maintains conversational context across multiple questions, allowing users to ask follow-up questions naturally.

A **sliding-window memory** keeps the system prompt and the most recent 10 messages to prevent excessive context growth.

### ⚡ Streaming Responses

Responses are streamed token-by-token using LangChain's streaming interface.

Instead of waiting for the complete response to be generated, users can see the answer appear progressively.

### 🔄 Dynamic Document Switching

Uploading another PDF automatically:

* Clears the previous vector store
* Resets the conversation history
* Processes the new document
* Creates a new embedding index

This creates a clean context for every document.

### 🌐 General AI Fallback

If no PDF is uploaded, the application automatically operates as a general-purpose AI chatbot using **Llama 3.1**.

The application therefore remains functional even when there is no document to retrieve information from.

### 🛡️ Robust PDF Processing

The application includes a defensive text-processing pipeline designed to handle problematic PDFs, including documents containing:

* Mathematical notation
* Unicode symbols
* Special formatting characters
* Invisible characters
* Non-printable characters
* Corrupted extraction artifacts

---

# 🏗️ Architecture

The application follows a standard **Retrieval-Augmented Generation pipeline**:

```text
                 ┌─────────────────┐
                 │   PDF Upload    │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │  PDF Parsing    │
                 │     pypdf       │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Text Cleaning   │
                 │ Unicode / Noise │
                 │    Removal      │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │    Chunking     │
                 │ 600 chars / 100 │
                 │    overlap      │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │   Embeddings    │
                 │ MiniLM-L6-v2    │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │   FAISS Index   │
                 └────────┬────────┘
                          │
                 User Question
                          │
                          ▼
                 ┌─────────────────┐
                 │ Semantic Search │
                 │    Top-K = 4    │
                 └────────┬────────┘
                          │
                          ▼
              ┌─────────────────────────┐
              │ Context + Conversation  │
              │       History           │
              └────────────┬────────────┘
                           │
                           ▼
                 ┌─────────────────┐
                 │   Llama 3.1     │
                 │    8B Instant   │
                 │   via Groq API  │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Streaming Answer│
                 └─────────────────┘
```

---

# 🔬 RAG Pipeline

## 1. PDF Upload & Parsing

The user uploads a PDF through the Streamlit sidebar.

`pypdf.PdfReader` extracts text from each page individually.

Per-page processing allows the application to handle extraction problems without necessarily failing the entire document.

---

## 2. Deep Text Cleaning

Extracted PDF text can contain hidden or invalid characters that are not obvious when viewing the document normally.

The application performs multiple cleaning operations:

* Null-byte removal
* Unicode NFC normalization
* Non-printable character filtering
* Whitespace normalization
* Empty-content removal

Example:

```python
def deep_clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if c.isprintable())
    text = " ".join(text.split())
    return text.strip()
```

---

## 3. Text Chunking

After cleaning, the document is divided into smaller overlapping chunks.

The current configuration uses:

```text
Chunk size:       600 characters
Chunk overlap:    100 characters
```

The overlap helps preserve context when an important sentence or concept crosses a chunk boundary.

The application uses LangChain's:

```text
RecursiveCharacterTextSplitter
```

---

## 4. Embedding & Indexing

Each valid chunk is converted into a dense vector representation using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

These vectors are then stored in an **in-memory FAISS vector index**.

FAISS enables fast similarity search over the document embeddings.

---

## 5. Semantic Retrieval

When the user asks a question, the question is embedded using the same embedding model.

The application compares the query vector against the document vectors and retrieves the most semantically relevant chunks.

Current configuration:

```text
Top-K retrieved chunks: 4
```

---

## 6. LLM Generation

The retrieved chunks are added to the prompt as contextual information.

The resulting prompt is sent to:

```text
Llama 3.1 8B Instant
        │
        ▼
     Groq API
```

The response is then streamed back to the Streamlit interface.

---

# 🧰 Technology Stack

| Technology                         | Purpose                               |
| ---------------------------------- | ------------------------------------- |
| **Python 3.11+**                   | Core programming language             |
| **Streamlit**                      | Web interface and session management  |
| **LangChain**                      | RAG orchestration and LLM integration |
| **FAISS**                          | Vector similarity search              |
| **Llama 3.1 8B**                   | Large language model                  |
| **Groq API**                       | Fast cloud-based LLM inference        |
| **HuggingFace Embeddings**         | Semantic document/query embeddings    |
| **pypdf**                          | PDF text extraction                   |
| **RecursiveCharacterTextSplitter** | Document chunking                     |

---

# 🧠 Technical Challenge: PDF Tokenization Failure

One of the most interesting engineering challenges in this project occurred while processing a **mathematics assessment PDF** containing dense mathematical notation.

The application initially failed during the embedding stage with a tokenizer error:

```text
TypeError:
TextEncodeInput must be Union[
    TextInputSequence,
    Tuple[InputSequence, InputSequence]
]
```

The error originated inside the HuggingFace/Transformers tokenization pipeline.

### Why?

The PDF contained content such as:

```text
√   ∑   ∈   π
𝒛   𝒊   𝒂
superscripts
subscripts
tables
special Unicode characters
```

PDF extraction can produce strings that appear visually harmless but contain hidden control characters, formatting codepoints, null bytes, or other problematic Unicode data.

A simple check such as:

```python
len(chunk) > 5
```

was therefore not sufficient.

A chunk could technically contain characters while still being unsuitable for the tokenizer.

---

# 🛠️ The Solution

I implemented a **defense-in-depth text validation pipeline**.

### Layer 1 — Deep Cleaning

```python
def deep_clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if c.isprintable())
    text = " ".join(text.split())
    return text.strip()
```

### Layer 2 — Semantic Chunk Validation

A second validation function checks that a chunk:

* Is actually a string
* Meets a minimum length
* Contains a minimum number of ASCII alphabetic characters

```python
def is_valid_chunk(text: str, min_len: int = 20) -> bool:
    if not isinstance(text, str):
        return False

    if len(text) < min_len:
        return False

    ascii_letter_count = sum(
        1 for c in text
        if c.isascii() and c.isalpha()
    )

    return ascii_letter_count >= 5
```

This prevents symbol-only, corrupted, or otherwise unusable chunks from reaching the embedding model.

---

# 💡 Key Engineering Lesson

> **Robust preprocessing is a critical part of production RAG systems.**

Real-world PDFs are rarely as clean as plain text.

Technical documents, mathematical papers, scanned documents and PDFs generated by different software can contain extraction artifacts that silently break downstream NLP pipelines.

This project reinforced the importance of validating data **before it reaches the embedding model or tokenizer**, rather than assuming that extracted text is automatically clean.

---

# 🔄 Session & Conversation Management

The application uses Streamlit session state to maintain:

* Current vector store
* Chat history
* Uploaded document state
* Conversation context
* UI interaction state

When a new document is uploaded, the application resets the relevant state to prevent **cross-document context contamination**.

---

# 🧩 Memory Management

The chatbot uses a sliding conversation window.

Instead of continuously passing the entire conversation history to the LLM, the system retains:

```text
System Prompt
      +
Most Recent 10 Messages
```

This helps control context size while maintaining enough conversational history for coherent follow-up questions.

---

# ⚡ Streaming Architecture

The LLM response is streamed using LangChain's `.stream()` interface.

Conceptually:

```text
User Question
      ↓
Retrieve Context
      ↓
Build Prompt
      ↓
Groq API
      ↓
Llama 3.1
      ↓
Token Stream
      ↓
Streamlit UI
```

This significantly improves perceived responsiveness compared with waiting for the entire completion before displaying anything.

---

# 🔐 API & Deployment Note

The application uses **cloud-based AI APIs**, including the Groq API, which requires API credentials.

For security reasons, the API credentials are **not included in this repository**.

Additionally, a public live demo is not currently provided because the application depends on external cloud API credentials and usage limits. Exposing a shared deployment without appropriate credential isolation would not be responsible.

> **Therefore, this repository contains the project implementation and architecture, but does not provide a public live-demo link.**

Anyone interested in the project can inspect the source code and reproduce the application using their own API credentials.

---

# 🚀 Running Locally

## 1. Clone the repository

```bash
git clone https://github.com/AimanWajid-1/<repository-name>.git
cd <repository-name>
```

## 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure your API key

Create an environment variable containing your own Groq API key.

For example:

```text
GROQ_API_KEY=your_api_key_here
```

**Never commit API keys or other secrets to GitHub.**

---

## 5. Run the application

```bash
streamlit run app.py
```

The application will start locally and provide a Streamlit interface for uploading PDFs and interacting with the RAG chatbot.

---

# 📁 Project Structure

```text
PDF-RAG-Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── ...
```

---

# 🎯 What This Project Demonstrates

This project demonstrates practical experience with:

* Retrieval-Augmented Generation
* Large Language Models
* Semantic search
* Vector databases
* Document processing
* Text embeddings
* NLP pipelines
* Prompt construction
* Conversational memory
* Streaming inference
* Cloud AI APIs
* Data validation
* Unicode handling
* Error analysis and debugging
* AI application development

More importantly, it demonstrates the ability to move beyond simply calling an LLM API and build the **supporting architecture required to create a useful AI application**.

---

# 🔮 Potential Future Improvements

Possible future improvements include:

* Persistent vector databases
* OCR support for scanned PDFs
* Table-aware document extraction
* Multi-document conversations
* Source citations for retrieved passages
* Page-number references in responses
* Hybrid keyword + semantic retrieval
* Reranking retrieved chunks
* Advanced document parsing
* Authentication and user accounts
* Production deployment with secure secret management

---

# 📌 Project Status

**Status:** Completed / Functional

The core RAG pipeline, dynamic PDF processing, semantic retrieval, conversational interaction, streaming responses and fallback general-chat mode have been implemented.

---

## 👩‍💻 Author

**Aiman Wajid**

Artificial Intelligence Student
Aspiring AI Engineer

**GitHub:** https://github.com/AimanWajid-1

**LinkedIn:** https://www.linkedin.com/in/aiman-wajid-ab2a8b3b8/

---

## ⭐ If You Found This Project Interesting

Feel free to explore the repository and examine how the RAG pipeline, document processing, vector retrieval and LLM generation components work together.

> **Built as part of my journey toward becoming an AI Engineer.**
