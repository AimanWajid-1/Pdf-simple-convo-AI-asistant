import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from dotenv import load_dotenv
import os
import unicodedata

load_dotenv()

# --- Page Configuration ---
st.set_page_config(page_title="Dynamic PDF RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 Chat with Your Own PDF")
st.caption("Upload any PDF document in the sidebar to inject custom knowledge into Llama 3.1.")


# --- Helper: Deep clean a text string ---
def deep_clean(text: str) -> str:
    """
    Aggressively clean extracted PDF text to ensure it is safe
    for HuggingFace tokenizers. Handles math PDFs with special
    Unicode symbols, null bytes, and non-printable characters.
    """
    if not isinstance(text, str):
        return ""

    # Remove null bytes
    text = text.replace("\x00", "").replace("\u0000", "")

    # Normalize unicode (NFC form keeps most readable characters intact)
    text = unicodedata.normalize("NFC", text)

    # Keep only printable characters (drops control chars, surrogates, etc.)
    text = "".join(c for c in text if c.isprintable())

    # Collapse excessive whitespace
    text = " ".join(text.split())

    return text.strip()


def is_valid_chunk(text: str, min_len: int = 20) -> bool:
    """
    Returns True only if the chunk is a genuine, tokenizer-safe string.
    """
    if not isinstance(text, str):
        return False
    if len(text) < min_len:
        return False
    # Must contain at least a few ASCII letters (not just symbols/numbers)
    ascii_letter_count = sum(1 for c in text if c.isascii() and c.isalpha())
    if ascii_letter_count < 5:
        return False
    return True


# --- Initialize Core Embeddings & LLM Models ---
@st.cache_resource
def load_base_models():
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return llm, embeddings


llm, embeddings = load_base_models()

# --- Structural Prompts & Memory States ---
system_prompt = """
You are a helpful AI assistant.
Use the provided context from documents when available to accurately answer the user's questions.
If the context is not relevant to the question, answer normally using your general knowledge.
Keep responses clear, structured, and concise.
"""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [SystemMessage(content=system_prompt)]

if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []

# --- SIDEBAR: Handle Dynamic File Uploads ---
with st.sidebar:
    st.header("📄 Document Control Panel")
    uploaded_file = st.file_uploader("Upload a new PDF document", type=["pdf"])

    if uploaded_file:
        if "current_file" not in st.session_state or st.session_state.current_file != uploaded_file.name:
            st.session_state.current_file = uploaded_file.name
            st.session_state.chat_history = [SystemMessage(content=system_prompt)]
            st.session_state.ui_messages = []

            with st.status("Processing uploaded PDF...", expanded=True) as status:
                try:
                    pdf_reader = PdfReader(uploaded_file)
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=600,
                        chunk_overlap=100
                    )

                    clean_string_list = []

                    for page_idx, page in enumerate(pdf_reader.pages):
                        try:
                            raw_text = page.extract_text()
                            if not raw_text:
                                continue

                            # Deep clean the page text
                            page_text = deep_clean(raw_text)

                            if len(page_text) < 20:
                                continue

                            # Split into chunks
                            page_chunks = text_splitter.split_text(page_text)

                            for chunk in page_chunks:
                                cleaned_chunk = deep_clean(chunk)
                                if is_valid_chunk(cleaned_chunk):
                                    clean_string_list.append(cleaned_chunk)

                        except Exception as e:
                            st.warning(f"Skipped page {page_idx + 1}: {e}")
                            continue

                    if clean_string_list:
                        # One final safety pass — ensure every item is a native str
                        final_texts = [str(t) for t in clean_string_list if is_valid_chunk(str(t))]

                        if final_texts:
                            st.info(f"Indexing {len(final_texts)} text chunks...")
                            st.session_state.vectorstore = FAISS.from_texts(
                                texts=final_texts,
                                embedding=embeddings
                            )
                            status.update(
                                label=f"✅ Indexed {len(final_texts)} chunks successfully!",
                                state="complete"
                            )
                        else:
                            status.update(
                                label="❌ All chunks were filtered out. Try a different PDF.",
                                state="error"
                            )
                    else:
                        status.update(
                            label="❌ Failed to extract readable text from this PDF.",
                            state="error"
                        )
                        st.error("This PDF may be scanned or image-based with no text layer.")

                except Exception as e:
                    status.update(label=f"❌ Error processing PDF: {e}", state="error")
                    st.exception(e)
    else:
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.info("💡 Upload a PDF to begin. Without a file, the chatbot uses general knowledge only.")

# --- MAIN DISPLAY: Render Existing Chat Thread ---
for msg in st.session_state.ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- CORE LOGIC: Handle Incoming Queries ---
if user_input := st.chat_input("Ask a question..."):

    # 1. Render user query immediately
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.ui_messages.append({"role": "user", "content": user_input})

    # 2. Extract context from PDF vector store if available
    pdf_context = ""
    if "vectorstore" in st.session_state:
        with st.spinner("Scanning document chunks..."):
            try:
                retriever = st.session_state.vectorstore.as_retriever(
                    search_kwargs={"k": 4}
                )
                docs = retriever.invoke(user_input)
                pdf_context = "\n\n".join([doc.page_content for doc in docs])
            except Exception as e:
                st.warning(f"Could not retrieve context: {e}")

    # 3. Append user input to conversation history
    st.session_state.chat_history.append(HumanMessage(content=user_input))

    # Sliding window: keep system prompt + last 10 messages
    st.session_state.chat_history = (
        [st.session_state.chat_history[0]] +
        st.session_state.chat_history[-10:]
    )

    # 4. Build payload with optional PDF context injected
    payload_messages = st.session_state.chat_history.copy()
    if pdf_context:
        payload_messages[-1] = HumanMessage(
            content=f"Context from uploaded PDF:\n{pdf_context}\n\nUser question:\n{user_input}"
        )

    # 5. Stream response from LLM
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        try:
            for chunk in llm.stream(payload_messages):
                full_response += chunk.content
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"⚠️ Error generating response: {e}"
            response_placeholder.markdown(full_response)

    # 6. Save to session state
    st.session_state.ui_messages.append({"role": "assistant", "content": full_response})
    st.session_state.chat_history.append(AIMessage(content=full_response))