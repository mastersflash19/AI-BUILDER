"""
gui.py

Streamlit interface for the RAG system. Upload a document, ask questions
about it, see both the answer and the exact chunks it was grounded in.

Run with: streamlit run gui.py
"""

import streamlit as st
from chunking import chunk_by_paragraph
from vector_store import VectorStore
from llm_client import LLMClient
from rag_pipeline import RAGPipeline

RELEVANCE_THRESHOLD = 1.5

# --- CHANGED: Updated page title and icon ---
st.set_page_config(page_title="Event Planner Bot", page_icon="🍖")

st.markdown("""
<style>
/* Background -- confirmed exact testids via browser DevTools inspection */
html, body,
section[data-testid="stMain"],
div[data-testid="stMainBlockContainer"],
div[data-testid="stBottom"] {
    background-color: #2b2f38 !important;
}
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: #363b46 !important;
}

/* Single unified box: border + green focus lives on the OUTER chat input
   container (the pill shape). The inner textarea gets NO border of its
   own, so we don't end up with a box-inside-a-box look. */
div[data-testid="stChatInput"] {
    border: 1px solid #3a3f4b !important;
    border-radius: 10px !important;
    background-color: #2b2f38 !important;
}
div[data-testid="stChatInput"]:focus-within {
    border: 1px solid #2ecc71 !important;
    box-shadow: 0 0 0 1px #2ecc71 !important;
}
div[data-testid="stChatInput"] textarea {
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    background: transparent !important;
}
div[data-testid="stBottom"] *:focus-within {
    border-color: transparent !important;
    box-shadow: none !important;
}
div[data-testid="stChatInput"]:focus-within {
    border: 1px solid #2ecc71 !important;
    box-shadow: 0 0 0 1px #2ecc71 !important;
}
</style>
""", unsafe_allow_html=True)

# --- CHANGED: Main headers ---
st.title("🍖 Event Planner Bot")
st.caption("Upload your event details (like a Braai or party plan) and I will help you organize it, calculate costs, and check your supplies.")

# --- Initialize pipeline ---
if "pipeline" not in st.session_state:
    with st.spinner("Loading embedding model..."):
        store = VectorStore(persist_dir="./chroma_db")
        llm = LLMClient()
        st.session_state.pipeline = RAGPipeline(store, llm)
        st.session_state.indexed_files = set()

pipeline = st.session_state.pipeline

# --- Conversation state ---
if "conversations" not in st.session_state:
    st.session_state.conversations = []
if "current_messages" not in st.session_state:
    st.session_state.current_messages = []
if "active_id" not in st.session_state:
    st.session_state.active_id = None
if "next_id" not in st.session_state:
    st.session_state.next_id = 1
if "activity_counter" not in st.session_state:
    st.session_state.activity_counter = 0


def touch(convo: dict):
    """Mark a conversation as just-used, so it rises to the top of History."""
    st.session_state.activity_counter += 1
    convo["last_active"] = st.session_state.activity_counter


def get_active_conversation():
    """Find the conversations-list entry matching the current active_id, if any."""
    for convo in st.session_state.conversations:
        if convo["id"] == st.session_state.active_id:
            return convo
    return None


def save_if_unsaved():
    """
    Push current_messages into history, but only if it's a fresh
    conversation (active_id is None). A conversation already loaded from
    history keeps its id and is mutated in place, so it's already saved
    and never gets re-appended -- this is what prevents duplicates.
    """
    if st.session_state.active_id is None and st.session_state.current_messages:
        first_question = next(
            (m["content"] for m in st.session_state.current_messages if m["role"] == "user"),
            "Untitled chat",
        )
        new_id = st.session_state.next_id
        st.session_state.next_id += 1
        new_convo = {
            "id": new_id,
            "title": first_question[:40] + ("..." if len(first_question) > 40 else ""),
            "messages": st.session_state.current_messages,
        }
        touch(new_convo)
        st.session_state.conversations.append(new_convo)
        st.session_state.active_id = new_id


# --- Sidebar ---
with st.sidebar:
    # --- CHANGED: Sidebar header and uploader text ---
    st.header("Event Files")
    uploaded_file = st.file_uploader("Upload your event plan (.txt)", type=["txt", "md"])

    if uploaded_file is not None and uploaded_file.name not in st.session_state.indexed_files:
        with st.spinner(f"Chunking and indexing {uploaded_file.name}..."):
            text = uploaded_file.read().decode("utf-8")
            chunks = chunk_by_paragraph(text, max_chunk_size=500)
            pipeline.store.add_chunks(chunks, source_name=uploaded_file.name)
            st.session_state.indexed_files.add(uploaded_file.name)
        st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}")

    if st.session_state.indexed_files:
        st.info("Indexed: " + ", ".join(st.session_state.indexed_files))

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.current_messages = []
            st.session_state.active_id = None
            st.rerun()
    with col2:
        if st.button("➕ New Chat", use_container_width=True):
            save_if_unsaved()
            st.session_state.current_messages = []
            st.session_state.active_id = None
            st.rerun()

    st.divider()
    st.subheader("History")
    if not st.session_state.conversations:
        st.caption("No past conversations yet.")
    else:
        sorted_convos = sorted(
            st.session_state.conversations,
            key=lambda c: c["last_active"],
            reverse=True,
        )
        for convo in sorted_convos:
            if st.button(convo["title"], key=f"history_{convo['id']}", use_container_width=True):
                save_if_unsaved()
                st.session_state.current_messages = convo["messages"]
                st.session_state.active_id = convo["id"]
                st.rerun()

# --- Render existing conversation ---
for msg in st.session_state.current_messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"Show {len(msg['sources'])} relevant source chunk(s)"):
                for i, source in enumerate(msg["sources"]):
                    st.markdown(f"**Chunk {i}** -- from `{source['source']}` (distance: {source['distance']:.4f})")
                    st.text(source["text"])
                    st.divider()
        elif msg["role"] == "assistant":
            st.caption("No strongly relevant source chunks found.")

# --- CHANGED: Chat input placeholder ---
question = st.chat_input("Ask me about your event (e.g., 'How much will the meat cost?')...")

if question:
    if pipeline.store.count() == 0:
        st.warning("Upload a document first.")
    else:
        st.session_state.current_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving relevant chunks and generating answer..."):
                    result = pipeline.answer(question)
            except Exception as e:
                st.session_state.current_messages.pop()
                st.error(f"Something went wrong generating the answer: {e}")
                st.stop()

            relevant_sources = [s for s in result["sources"] if s["distance"] <= RELEVANCE_THRESHOLD]
            st.write(result["answer"])
            if relevant_sources:
                with st.expander(f"Show {len(relevant_sources)} relevant source chunk(s)"):
                    for i, source in enumerate(relevant_sources):
                        st.markdown(f"**Chunk {i}** -- from `{source['source']}` (distance: {source['distance']:.4f})")
                        st.text(source["text"])
                        st.divider()
            else:
                st.caption("No strongly relevant source chunks found.")

        st.session_state.current_messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": relevant_sources,
        })

        active_convo = get_active_conversation()
        if active_convo is not None:
            touch(active_convo)