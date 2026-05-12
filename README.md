# 🧠 Memory in LangChain — Conversational RAG with Chat History

> **Building an AI chatbot that actually remembers what you said earlier in the conversation.**

---

## What Is This Project?

This is a **Jupyter Notebook** that builds a **conversational AI chatbot** with memory. The chatbot:

- Reads and understands **PDF research papers**
- Answers questions about them using **RAG** (Retrieval-Augmented Generation)
- **Remembers the entire conversation** — so follow-up questions are understood in context
- Supports **multiple users simultaneously** via unique session IDs

It demonstrates two approaches to memory — manual and automated — and shows how LangChain's built-in tools make it easy to build production-grade conversational AI.

---

## Why Does This Project Exist?

### The Real-World Problem

Imagine you're building a customer support chatbot. A user says:

```
User: "What is YOLO?"
AI:   "YOLO is a real-time object detection algorithm..."

User: "What tasks can it be used in?"
AI:   "I'm sorry, what is 'it'? I don't have context."   ← ❌ Bad experience
```

Without memory, every message is treated as a **brand new conversation**. The AI has no idea that "it" refers to YOLO. This is the default behavior of all LLMs — they are **stateless by nature**.

This project solves exactly that.

```
User: "What is YOLO?"
AI:   "YOLO is a real-time object detection algorithm..."

User: "What tasks can it be used in?"
AI:   "YOLO can be used for object detection, image       ← ✅ Great experience
       classification, and real-time video analysis..."
```

---

## The Core Problem: LLMs Have No Memory

This is the most important concept to understand before diving in.

```
┌──────────────────────────────────────────────────────────────────────┐
│              HOW LLMs WORK BY DEFAULT (Stateless)                    │
│                                                                      │
│  Turn 1:                                                             │
│  ┌──────────────────┐     ┌─────────────────┐                       │
│  │  "What is YOLO?" │────►│   LLM processes │────► Answers YOLO     │
│  └──────────────────┘     └─────────────────┘                       │
│                                                                      │
│  Turn 2:  ← LLM has NO memory of Turn 1                             │
│  ┌──────────────────────────┐     ┌─────────────────┐               │
│  │  "What tasks can it do?" │────►│   LLM processes │────► "What    │
│  └──────────────────────────┘     └─────────────────┘      is it?"  │
│                                                                      │
│  ❌ "it" has no reference — conversation broken                      │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│              WITH MEMORY (This Project's Approach)                   │
│                                                                      │
│  Turn 1:                                                             │
│  ┌──────────────────┐     ┌─────────────────┐                       │
│  │  "What is YOLO?" │────►│   LLM processes │────► Answers YOLO     │
│  └──────────────────┘     └─────────────────┘           │           │
│                                                          ▼           │
│                                               Saved to chat_history  │
│                                                          │           │
│  Turn 2:                                                 │           │
│  ┌──────────────────────────┐                            │           │
│  │  "What tasks can it do?" │◄──── chat_history injected │           │
│  └──────────────┬───────────┘                                        │
│                 │                                                     │
│                 ▼                                                     │
│         LLM now knows "it" = YOLO ────► Answers correctly ✅         │
└──────────────────────────────────────────────────────────────────────┘
```

**The fix is simple in concept**: attach the previous conversation to every new message, so the LLM always has full context.

---

## How Memory Works in This Project

The notebook implements memory in **two stages**, from simple to production-ready:

### Stage 1 — Manual Memory
You manually maintain a `chat_history` list and append each question/answer pair yourself.

### Stage 2 — Automated Memory with Sessions
`RunnableWithMessageHistory` handles all history management automatically, keyed by a `session_id` per user.

---

## Key Concepts Explained

### 1. Chat History

A `chat_history` is just a list of past messages, alternating between the human and the AI:

```python
chat_history = [
    HumanMessage(content="What is YOLO?"),
    AIMessage(content="YOLO is a real-time object detection algorithm..."),
    HumanMessage(content="What tasks can it be used in?"),
    AIMessage(content="It can be used for object detection, tracking..."),
]
```

Every time you call the chain, you pass this list along with the new question. The LLM sees the whole conversation.

---

### 2. History-Aware Retriever

This is one of the most important components. Here's the problem it solves:

```
Chat history:
  User: "What is YOLO?"
  AI:   "YOLO is a real-time object detection system."

New question: "What tasks can it be used in?"
```

If you directly search the vector database for *"What tasks can it be used in?"*, the search will fail — because *"it"* has no meaning to a search engine.

The **History-Aware Retriever** fixes this by first asking the LLM to **rewrite the question** using context from history:

```
┌────────────────────────────────────────────────────────────────────┐
│               HISTORY-AWARE RETRIEVER FLOW                         │
│                                                                    │
│  chat_history + new question                                       │
│          │                                                         │
│          ▼                                                         │
│  ┌───────────────────────────────────────┐                         │
│  │              LLM                      │                         │
│  │  "Reformulate this into a standalone  │                         │
│  │   question using the chat history"    │                         │
│  └───────────────────┬───────────────────┘                         │
│                      │                                             │
│   "What tasks can    │    Reformulated:                            │
│    it be used in?"   │   "What tasks can YOLO be used in?"         │
│                      │                                             │
│                      ▼                                             │
│          Vector DB (ChromaDB) search                               │
│                      │                                             │
│                      ▼                                             │
│          Relevant document chunks returned ✅                      │
└────────────────────────────────────────────────────────────────────┘
```

**Without this step**: vague follow-up questions retrieve garbage from the vector DB.
**With this step**: every question is self-contained and retrieval works perfectly.

---

### 3. RAG Chain

The RAG chain is the full pipeline that goes from a question to a final answer. It is built by combining two sub-chains:

```
┌────────────────────────────────────────────────────────────────────┐
│                    RAG CHAIN BREAKDOWN                             │
│                                                                    │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  create_history_aware_retriever                              │  │
│  │                                                              │  │
│  │  Input:  { input, chat_history }                            │  │
│  │  Output: Relevant document chunks                           │  │
│  └──────────────────────────────┬───────────────────────────────┘  │
│                                 │                                  │
│                                 ▼                                  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  create_stuff_documents_chain                                │  │
│  │                                                              │  │
│  │  Input:  { input, context (chunks from above) }             │  │
│  │  Output: Final answer string                                │  │
│  └──────────────────────────────┬───────────────────────────────┘  │
│                                 │                                  │
│                                 ▼                                  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  create_retrieval_chain  (combines both above)               │  │
│  │                                                              │  │
│  │  Input:  { input, chat_history }                            │  │
│  │  Output: { input, chat_history, context, answer }           │  │
│  └──────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────┘
```

**`create_stuff_documents_chain`**: Takes a list of retrieved document chunks and *stuffs* them all into the prompt as `{context}`. The LLM then reads these chunks and formulates the answer.

**`create_retrieval_chain`**: A wrapper that connects the retriever and the QA chain end-to-end. You call it once and it handles the full flow.

---

### 4. Session-Based Memory

When you have multiple users, each needs their own conversation history. This is handled with `RunnableWithMessageHistory`:

```
┌────────────────────────────────────────────────────────────────────┐
│               SESSION-BASED MEMORY FLOW                            │
│                                                                    │
│  store = {                                                         │
│    "User_1": [msg1, msg2, msg3, ...],   ← User 1's history        │
│    "User_2": [msg1, msg2, ...],         ← User 2's history        │
│    "User_3": [],                        ← User 3 (just started)   │
│  }                                                                 │
│                                                                    │
│  User_1 sends: "Transformers vs YOLO"                              │
│       │                                                            │
│       ▼                                                            │
│  get_session_history("User_1")                                     │
│       │                                                            │
│       ▼                                                            │
│  Retrieves User_1's full history from store                        │
│       │                                                            │
│       ▼                                                            │
│  Injects history into RAG chain                                    │
│       │                                                            │
│       ▼                                                            │
│  AI answers with full context of User_1's past questions           │
│       │                                                            │
│       ▼                                                            │
│  New message appended to User_1's history automatically ✅         │
└────────────────────────────────────────────────────────────────────┘
```

No manual `.append()` needed — `RunnableWithMessageHistory` handles reading and writing history automatically.

---

## Full Project Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                    FULL SYSTEM ARCHITECTURE                          │
│                                                                      │
│  ╔══════════════════════════════════════════════════════════════╗    │
│  ║                   OFFLINE / SETUP PHASE                      ║    │
│  ║                                                              ║    │
│  ║  PDF Files                                                   ║    │
│  ║  (Transformers + YOLO papers)                                ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  pdfminer  ──►  raw text                                     ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  clean text (remove \n)                                      ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  RecursiveCharacterTextSplitter                              ║    │
│  ║  (chunk_size=2048, overlap=512)                              ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  CohereEmbeddings  ──►  vectors                              ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  ChromaDB (saved to disk)                                    ║    │
│  ╚══════════════════════════════════════════════════════════════╝    │
│                                                                      │
│  ╔══════════════════════════════════════════════════════════════╗    │
│  ║                   ONLINE / QUERY PHASE                       ║    │
│  ║                                                              ║    │
│  ║  User Question + Session ID                                  ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  RunnableWithMessageHistory                                  ║    │
│  ║  (loads session's chat_history)                              ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  History-Aware Retriever                                     ║    │
│  ║  (LLM reformulates vague question)                           ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  ChromaDB similarity search                                  ║    │
│  ║  (top-K relevant chunks)                                     ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  create_stuff_documents_chain                                ║    │
│  ║  (LLM reads chunks + generates answer)                       ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Answer returned to user                                     ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  History updated in store[session_id]  ◄── automatic        ║    │
│  ╚══════════════════════════════════════════════════════════════╝    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Code Walkthrough

### Step 1 — VectorDB Setup

```python
persist_directory = "/content/chroma_db"

embedding = CohereEmbeddings(
    model="embed-english-v3.0",
    user_agent="langchain"
)
```

Sets up the location to store the vector database and initializes the embedding model that will convert text into vectors. `user_agent="langchain"` tells Cohere's API that the request is coming from a LangChain integration.

---

### Step 2 — PDF Processing & Ingestion

```python
for pdf_name in ["/content/1706.03762v7.pdf", "/content/1506.02640v5.pdf"]:
    with open(pdf_name, 'rb') as f:
        text = extract_text_pdf_miner(f)
    cleaned_text = " ".join(text.split("\n"))
    splitter = RecursiveCharacterTextSplitter(chunk_size=2048, chunk_overlap=512)
    for chunk in splitter.split_text(cleaned_text):
        docs.append(Document(page_content=chunk, metadata={"source": pdf_name}))
    Chroma.from_documents(documents=docs, persist_directory=persist_directory, embedding=embedding)
```

Loops through both PDFs, extracts and cleans text, splits into overlapping chunks, and stores them in ChromaDB as vectors. The `metadata` tag records which PDF each chunk came from.

---

### Step 3 — LLM Initialization

```python
llm = ChatCohere(model="command-r", temperature=0)
```

`command-r` is Cohere's model optimized for RAG (retrieval-augmented) tasks. `temperature=0` makes responses **deterministic** — the same question always gets the same answer, which is ideal for factual Q&A.

| Temperature | Behavior |
|---|---|
| `0` | Fully deterministic, consistent, factual |
| `0.5` | Some creativity, slight variation |
| `1.0` | Highly creative, unpredictable |

---

### Step 4 — History-Aware Retriever

```python
prompt_str = """Given a chat history and the latest user question which might reference
context in the chat history, formulate a standalone question which can be understood
without the chat history. Do NOT answer the question, just reformulate it if needed."""

prompt_history_aware = ChatPromptTemplate.from_messages([
    ("system", prompt_str),
    MessagesPlaceholder(variable_name="chat_history"),  # ← injects full history here
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm, vectordb.as_retriever(), prompt_history_aware
)
```

**`MessagesPlaceholder`** is a slot in the prompt template that gets filled with the actual list of past messages at runtime. Think of it like a template variable, but for an entire conversation rather than a single string.

The retriever's job is **only to reformulate the question** — not to answer it. It outputs a clean, self-contained question that's sent to ChromaDB for search.

---

### Step 5 — QA Chain

```python
system_prompt = """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, say that you don't know.
Use three sentences maximum and keep the answer concise.

{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
```

`{context}` gets replaced with the actual retrieved chunks at runtime. The system prompt instructs the LLM to stay within the provided context and admit uncertainty rather than hallucinate.

---

### Step 6 — Manual Memory (Simple Approach)

```python
chat_history = []

question = "What is YOLO?"
response = rag_chain.invoke({"input": question, "chat_history": chat_history})

chat_history.extend([
    HumanMessage(content=question),
    AIMessage(content=response["answer"]),
])
```

You manually maintain the `chat_history` list. After each exchange, you append both the human question and the AI answer so the next call has full context.

```
chat_history after Turn 1:
[
  HumanMessage("What is YOLO?"),
  AIMessage("YOLO stands for You Only Look Once...")
]

Turn 2 call includes this history → AI understands "it" = YOLO ✅
```

---

### Step 7 — Automated Memory with Sessions

```python
store = {}   # Global dictionary: session_id → ChatMessageHistory

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()   # new user = empty history
    return store[session_id]

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)
```

`RunnableWithMessageHistory` wraps the entire RAG chain and:
1. **Before** each call: loads the session's history and injects it into the chain
2. **After** each call: automatically appends the new Q&A pair to the session's history

No manual `.extend()` or `.append()` needed.

```python
# User 1 asks their first question
conversational_rag_chain.invoke(
    {"input": "What is Transformers?"},
    config={"configurable": {"session_id": "User_1"}}
)

# User 1 asks a follow-up — history is automatically loaded
conversational_rag_chain.invoke(
    {"input": "Transformers vs YOLO"},
    config={"configurable": {"session_id": "User_1"}}
)
```

---

### Step 8 — Inspecting Conversation History

```python
for message in store["User_1"].messages:
    prefix = "AI" if isinstance(message, AIMessage) else "User"
    print(f"{prefix}: {message.content}\n")
```

This lets you print the full conversation log for any session — useful for debugging, auditing, or showing users their history.

---

## Knowledge Base (PDFs Used)

| Paper | arXiv ID | What It's About |
|---|---|---|
| **Attention Is All You Need** | `1706.03762` | The original Transformer architecture — foundation of GPT, BERT, etc. |
| **YOLO** — You Only Look Once | `1506.02640` | Real-time computer vision object detection algorithm |

These are used as sample documents. You can replace them with any PDFs — company docs, manuals, research papers, etc.

---

## Tools & Libraries

### Core Framework

| Library | Purpose |
|---|---|
| `langchain` | The orchestration framework — connects LLM, retriever, memory, and prompts |
| `langchain-core` | Foundational primitives — messages, prompts, runnables |
| `langchain-community` | Community components including `ChatMessageHistory` |

### AI Models (via Cohere API)

| Model | Type | Used For |
|---|---|---|
| `embed-english-v3.0` | Embedding | Converting text chunks to vectors for storage and search |
| `command-r` | Chat LLM | Question reformulation and answer generation |

### Memory Components

| Component | Purpose |
|---|---|
| `ChatMessageHistory` | Stores a list of messages for one session |
| `BaseChatMessageHistory` | Abstract interface — lets you swap to Redis/DB backed storage |
| `RunnableWithMessageHistory` | Wraps a chain to automatically manage history per session |
| `MessagesPlaceholder` | A prompt slot that gets filled with the full message history at runtime |

### Chain Builders

| Function | Purpose |
|---|---|
| `create_history_aware_retriever` | Retriever that reformulates questions using chat history |
| `create_stuff_documents_chain` | Passes retrieved chunks into the LLM prompt as context |
| `create_retrieval_chain` | End-to-end chain combining retriever + QA chain |

### Storage & Retrieval

| Library | Purpose |
|---|---|
| `chromadb` | Local vector database for storing and searching embeddings |

### Document Processing

| Library | Purpose |
|---|---|
| `pdfminer.six` | Extracts text from PDF files |
| `RecursiveCharacterTextSplitter` | Splits text into overlapping chunks |

---

## Setup & Installation

### Prerequisites

- **Google Colab** account (free) — this notebook is built for Colab
- **Cohere API key** — free trial at [dashboard.cohere.com](https://dashboard.cohere.com)

### Step 1 — Get Cohere API Key

1. Sign up at [https://dashboard.cohere.com](https://dashboard.cohere.com)
2. Go to **API Keys** and create a new key
3. Copy the key

### Step 2 — Add Key to Colab Secrets

1. Open notebook in Google Colab
2. Click the 🔑 **Secrets** icon in the left sidebar
3. Add:
   - **Name:** `COHERE_KEY`
   - **Value:** your API key

### Step 3 — Install Dependencies

```bash
!pip install langchain-cohere langchain pdfminer.six chromadb pydantic==1.10.8
```

> ⚠️ **Note:** `pydantic==1.10.8` is pinned deliberately — newer versions of Pydantic (v2+) have breaking changes that affect some LangChain components used here.

---

## How to Run

### Running the Full Notebook

Run all cells top to bottom. The notebook is self-contained and will:
1. Install dependencies
2. Set up the vector database
3. Process and index the PDFs
4. Run a manual 2-turn conversation
5. Run an automated multi-turn conversation with session tracking

### Try Your Own Questions

**Manual memory approach:**
```python
chat_history = []

question = "Your question here"
response = rag_chain.invoke({"input": question, "chat_history": chat_history})
chat_history.extend([
    HumanMessage(content=question),
    AIMessage(content=response["answer"]),
])
print(response["answer"])
```

**Automated session approach:**
```python
conversational_rag_chain.invoke(
    {"input": "Your question here"},
    config={"configurable": {"session_id": "your_user_id"}}
)["answer"]
```

### Use Your Own PDFs

Replace the file paths in the PDF processing loop:

```python
# Replace:
for pdf_name in ["/content/1706.03762v7.pdf", "/content/1506.02640v5.pdf"]:

# With:
for pdf_name in ["/content/your_doc1.pdf", "/content/your_doc2.pdf"]:
```

---

## Manual vs Automated Memory — Comparison

| Feature | Manual (`chat_history` list) | Automated (`RunnableWithMessageHistory`) |
|---|---|---|
| **Who manages history?** | You — manually append each turn | LangChain — fully automatic |
| **Multi-user support** | No — one shared list | Yes — isolated per `session_id` |
| **Code complexity** | More boilerplate | Cleaner, less code |
| **Best for** | Learning, prototyping | Production applications |
| **History persistence** | In-memory only | Swappable to Redis, DB, etc. |

---

## Multi-User Support with Session IDs

One of the most production-relevant features is handling multiple users simultaneously. Each user gets a unique `session_id`:

```
store = {
    "User_1": [Q1, A1, Q2, A2, Q3, A3],     ← separate full history
    "User_2": [Q1, A1],                       ← separate full history
    "User_3": [],                             ← just joined
}
```

```
User_1: "What is YOLO?"           → gets YOLO context
User_2: "What is Transformers?"   → gets Transformers context
User_1: "How fast is it?"         → "it" correctly resolved as YOLO ✅
User_2: "How many layers does it use?" → "it" correctly resolved as Transformers ✅
```

Users never interfere with each other's conversations.

> In production, the in-memory `store` dict can be swapped for Redis, PostgreSQL, or any persistent store to survive server restarts.

---

## Glossary for Beginners

| Term | Plain English Explanation |
|---|---|
| **RAG** | Giving AI real documents to read before answering — prevents hallucination |
| **Memory / Chat History** | A list of past Q&A pairs attached to every new LLM call so it has context |
| **Stateless** | Default LLM behavior — each request is treated as completely fresh with no memory of previous turns |
| **Embedding** | Converting text into a list of numbers that captures meaning |
| **Vector DB** | A database that stores embeddings and searches by meaning similarity |
| **ChromaDB** | The local vector database used here — runs entirely on your machine |
| **Chunk** | A small piece of a larger document, sized to fit in the LLM's context window |
| **Chunk Overlap** | Shared text between adjacent chunks to prevent context from being cut off |
| **LLM** | Large Language Model — the AI that reads and generates text (here: Cohere's Command-R) |
| **Temperature** | Controls randomness. `0` = always the same answer. `1` = creative and varied |
| **Retriever** | A component that finds and returns relevant document chunks for a query |
| **History-Aware Retriever** | A retriever that reformulates the query using chat history before searching |
| **MessagesPlaceholder** | A slot in a prompt template that gets filled with the full chat history at runtime |
| **create_stuff_documents_chain** | Combines retrieved chunks into a single `{context}` block in the LLM prompt |
| **create_retrieval_chain** | End-to-end wrapper combining the retriever and QA chain |
| **RunnableWithMessageHistory** | Wraps a chain to auto-manage reading and writing chat history per session |
| **Session ID** | A unique identifier for one user's conversation — keeps histories separate |
| **BaseChatMessageHistory** | An abstract interface that lets you swap the history storage backend |
| **ChatMessageHistory** | In-memory implementation of BaseChatMessageHistory |
| **HumanMessage** | A LangChain message type representing a user's input |
| **AIMessage** | A LangChain message type representing the AI's response |
| **Standalone Question** | A question that makes full sense without needing to read the chat history |
| **Context Window** | The maximum amount of text an LLM can process in one call |
| **Hallucination** | When an AI confidently makes up facts that aren't real |
