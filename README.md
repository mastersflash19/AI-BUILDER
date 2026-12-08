# 🍖 Event Planner RAG Bot

An AI-powered document assistant that allows users to upload event plans (like a Braai shopping list) and ask questions about costs, quantities, and supplies. The bot provides grounded answers with direct citations to the original text.

## 🚀 Features
* **Document Q&A:** Upload any `.txt` file and chat with its contents.
* **Source Citations:** Every answer includes the exact text chunks used to generate it, proving the AI isn't hallucinating.
* **Lightning Fast:** Powered by Groq's LPU hardware and Meta's Llama 3 model.
* **Local Embeddings:** Uses `sentence-transformers` locally for zero-cost vectorization.
* **Chat History:** Keeps track of past conversations in a sidebar.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **LLM:** Llama 3 (via Groq API)
* **Embeddings:** HuggingFace `all-MiniLM-L6-v2`
* **Vector Database:** ChromaDB
* **Backend:** Python

## 📸 Screenshot
*(Drag and drop your screenshot right here!)*

## ⚙️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/mastersflash19/AI-BUILDER.git
