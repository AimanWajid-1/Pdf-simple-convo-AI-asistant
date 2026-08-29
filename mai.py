from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
import time  # Moved import to the top

load_dotenv()

# ----------------------------
# 1. LOAD LLM (GROQ)
# ----------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# ----------------------------
# 2. SYSTEM PROMPT
# ----------------------------
system_prompt = """
You are a helpful AI assistant.
Use the provided context from documents when available.
If context is not relevant, answer normally.
Keep responses clear and concise.
"""

# ----------------------------
# 3. MEMORY
# ----------------------------
chat_history = [
    SystemMessage(content=system_prompt)
]

# ----------------------------
# 4. EMBEDDINGS (must match rag.py)
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# 5. LOAD VECTOR DATABASE (IMPORTANT)
# ----------------------------
vectorstore = FAISS.load_local(
    "faiss_index",   # folder created in rag.py
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ----------------------------
# 6. CHAT LOOP
# ----------------------------
print("Chatbot initialized! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    # ---- STEP 1: Retrieve PDF context ----
    docs = retriever.invoke(user_input)
    context = "\n\n".join([doc.page_content for doc in docs])

    # ---- STEP 2: Build final prompt ----
    final_prompt = f"""
Context from PDF:
{context}

User question:
{user_input}
"""

    # ---- STEP 3: Add to memory ----
    chat_history.append(HumanMessage(content=final_prompt))

    # keep memory small (keeps system prompt + last 10 messages)
    chat_history = [chat_history[0]] + chat_history[-10:]

    # ---- STEP 4: Stream the AI Response (NOW INSIDE THE LOOP) ----
    print("AI: ", end="", flush=True)
    full_response = ""

    for chunk in llm.stream(chat_history):
        content = chunk.content
        
        # Artificial typewriter delay per character
        for char in content:
            print(char, end="", flush=True)
            time.sleep(0.01)  # Dropped from 0.03 to 0.01 so it feels snappier!

        full_response += content

    print("\n")  # Print a new line after the AI finishes speaking

    # ---- STEP 5: Save AI response to history ----
    chat_history.append(AIMessage(content=full_response))