
# 🍖 Event Planner RAG Bot

**🚀 [Try the Live App Here](https://ai-builder-bz2q8mevqgrpyiwgf5pebyk.streamlit.app/)**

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

<img width="1920" height="1020" alt="Screenshot 2026-12-08 131638" src="https://github.com/user-attachments/assets/559143df-f02e-483a-b156-5a88711acbaa" />


## ⚙️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/mastersflash19/AI-BUILDER.git
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
3. Create a .env file in the root directory and add your Groq API key:
   ```bash
   GROQ_API_KEY=your_api_key_here
1. Run the Streamlit app:
   ```bash
   streamlit run gui.py
   
## ⚠️ Limitations & Future Improvements
While this bot is highly effective for answering questions, it has a few architectural limitations:
* **Text-Only Support:** The current pipeline only supports `.txt` and `.md` files. It cannot natively parse PDFs, Word documents, or images.
* **Context Window Limits:** If an uploaded document is massive, the LLM might be restricted by the token limit of the Groq API. 
* **No Persistent Memory (Vector Store):** The ChromaDB vector store is currently stored in a local folder (`./chroma_db`). If deployed to a serverless platform (like Streamlit Cloud), the database resets when the app sleeps.
* **No Conversation History in Prompting:** The bot answers each question based *only* on the document. It doesn't remember previous questions in the chat history (e.g., if you ask "How much is the meat?", and then ask "And the charcoal?", it might lose context of the conversation).
