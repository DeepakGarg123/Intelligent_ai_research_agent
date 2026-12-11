import sys
import tempfile
import shutil
from pathlib import Path

import streamlit as st

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.document_loader import load_document
from backend.chunker import split_documents
from backend.vector_store import create_vector_store
from backend.rag_chain import generate_answer
from backend.sources import extract_document_sources
from backend.bm25_retriever import create_bm25_retriever
from backend.hybrid_retriever import reciprocal_rank_fusion
from backend.question_router import route_question
from backend.full_document_search import search_entire_document


# ---------------------------------------------------------
# PAGE CONFIG + UI THEME
# ---------------------------------------------------------

st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --app-bg: #0b1020;
        --panel-bg: #111a2e;
        --panel-soft: #17233b;
        --border: rgba(148, 163, 184, 0.18);
        --muted: #9aa8bf;
        --accent: #8b7cff;
        --accent-soft: rgba(139, 124, 255, 0.14);
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(91, 75, 190, 0.16), transparent 28%),
            radial-gradient(circle at 90% 8%, rgba(36, 117, 173, 0.10), transparent 24%),
            var(--app-bg);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, 0.72);
    }

    [data-testid="stSidebar"] {
        background: #0e1729;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    .hero {
        padding: 1.35rem 1.5rem;
        border: 1px solid var(--border);
        border-radius: 18px;
        background: linear-gradient(120deg, rgba(139,124,255,.16), rgba(23,35,59,.82));
        margin-bottom: 1.2rem;
    }

    .hero-kicker {
        color: #b8afff;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .72rem;
        font-weight: 700;
        margin-bottom: .45rem;
    }

    .hero-title {
        color: #f4f6ff;
        font-size: 1.85rem;
        line-height: 1.2;
        font-weight: 750;
        margin: 0;
    }

    .hero-subtitle {
        color: #aebbd0;
        margin-top: .5rem;
        font-size: .95rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(17, 26, 46, .82);
        border: 1px solid var(--border);
        padding: 14px 16px;
        border-radius: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #aebbd0;
    }

    div[data-testid="stMetricValue"] {
        color: #f4f6ff;
    }

    .section-label {
        color: #b8afff;
        font-size: .75rem;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-weight: 700;
        margin-bottom: .35rem;
    }

    .small-muted {
        color: var(--muted);
        font-size: .86rem;
    }

    .file-chip {
        background: rgba(139, 124, 255, .10);
        border: 1px solid rgba(139, 124, 255, .22);
        padding: .55rem .7rem;
        border-radius: 10px;
        margin: .35rem 0;
        color: #e7e8ff;
        font-size: .88rem;
        overflow-wrap: anywhere;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7565e8, #927fff);
        border: 0;
        color: white;
        border-radius: 10px;
        font-weight: 650;
    }

    .stButton > button {
        border-radius: 10px;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: .8rem 1rem;
        background: rgba(17, 26, 46, .68);
    }

    [data-testid="stChatInput"] {
        border-color: rgba(139, 124, 255, .42);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: .5rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: .45rem .8rem;
    }

    hr {
        border-color: var(--border);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "upload_dir" not in st.session_state:
    st.session_state.upload_dir = tempfile.mkdtemp(prefix="hybrid_rag_")

if "index_build_count" not in st.session_state:
    st.session_state.index_build_count = 0

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


# ---------------------------------------------------------
# SIDEBAR: DOCUMENT WORKSPACE
# ---------------------------------------------------------

with st.sidebar:
    st.markdown("## 📚 Hybrid RAG")
    st.caption("Document intelligence workspace")
    st.divider()

    st.markdown('<div class="section-label">DOCUMENT WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown("**Upload documents**")
    st.caption("Add files, then build the search indexes.")

    uploaded_files = st.file_uploader(
        "Drag and drop or browse",
        type=["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, PPTX, XLSX, CSV, TXT and MD.",
    )

    if uploaded_files:
        st.success(f"{len(uploaded_files)} file(s) selected")
        with st.expander("View selected files", expanded=True):
            for uploaded_file in uploaded_files:
                st.markdown(
                    f'<div class="file-chip">📄 {uploaded_file.name}</div>',
                    unsafe_allow_html=True,
                )

    process_clicked = st.button(
        "⚡ Process Documents",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if process_clicked:
        try:
            if Path(st.session_state.upload_dir).exists():
                shutil.rmtree(st.session_state.upload_dir)

            Path(st.session_state.upload_dir).mkdir(
                parents=True,
                exist_ok=True,
            )

            all_documents = []

            processing_stats = {
                "total_pages": 0,
                "text_only_pages": 0,
                "vision_triggered": 0,
                "vision_success": 0,
                "vision_failed": 0,
            }

            with st.status("Processing your documents...", expanded=True) as status:
                st.write("Extracting document content...")
                for index, uploaded_file in enumerate(uploaded_files):
                    file_path = (
                        Path(st.session_state.upload_dir)
                        / f"{index}_{Path(uploaded_file.name).name}"
                    )

                    file_path.write_bytes(uploaded_file.getvalue())

                    documents = load_document(
                        str(file_path),
                        stats=processing_stats,
                    )

                    for document in documents:
                        document.metadata["source"] = uploaded_file.name

                    all_documents.extend(documents)

                if not all_documents:
                    status.update(
                        label="No readable content found",
                        state="error",
                    )
                    st.error("No readable content found in the uploaded documents.")
                else:
                    st.write("Splitting content into chunks...")
                    chunks = split_documents(all_documents)

                    if not chunks:
                        status.update(
                            label="No text chunks could be created",
                            state="error",
                        )
                        st.error("No text chunks could be created.")
                    else:
                        st.write("Building FAISS vector index...")
                        vector_store = create_vector_store(chunks)

                        st.write("Building BM25 keyword index...")
                        bm25_retriever = create_bm25_retriever(
                            chunks,
                            k=20,
                        )

                        # Preserve the existing indexing workflow and session data.
                        st.session_state.vector_store = vector_store
                        st.session_state.bm25_retriever = bm25_retriever
                        st.session_state.chunks = chunks
                        st.session_state.processed_files = [
                            file.name for file in uploaded_files
                        ]
                        st.session_state.chunk_count = len(chunks)
                        st.session_state.processing_stats = processing_stats
                        st.session_state.index_build_count += 1

                        # A new document index means start a fresh conversation.
                        st.session_state.chat_history = []

                        status.update(
                            label="Documents indexed successfully",
                            state="complete",
                        )
                        st.success("Your documents are ready for questions!")

        except Exception as error:
            st.error(f"Processing failed: {error}")
            st.exception(error)

    st.divider()
    st.markdown('<div class="section-label">INDEX STATUS</div>', unsafe_allow_html=True)

    is_indexed = "vector_store" in st.session_state

    if is_indexed:
        st.success("Knowledge base ready")
        st.caption(f"{len(st.session_state.processed_files)} document(s) indexed")
        st.caption(f"{st.session_state.chunk_count:,} chunks available")
    else:
        st.info("Upload and process documents to start chatting.")

    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("Your chat history is kept for this active Streamlit session.")


# ---------------------------------------------------------
# MAIN DASHBOARD HEADER
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI document intelligence</div>
        <div class="hero-title">Hybrid RAG Assistant</div>
        <div class="hero-subtitle">
            Upload your knowledge base, retrieve relevant information,
            and ask questions in a continuous chat.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

is_indexed = "vector_store" in st.session_state

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

metric_col1.metric(
    "Documents",
    len(st.session_state.processed_files) if is_indexed else 0,
)
metric_col2.metric(
    "Total chunks",
    f"{st.session_state.chunk_count:,}" if is_indexed else "0",
)
metric_col3.metric(
    "Index builds",
    st.session_state.index_build_count,
)
metric_col4.metric(
    "Chat messages",
    len(st.session_state.chat_history),
)

st.divider()


# ---------------------------------------------------------
# MAIN CONTENT: CHAT + KNOWLEDGE BASE DETAILS
# ---------------------------------------------------------

chat_tab, files_tab, diagnostics_tab = st.tabs(
    ["💬 Ask your documents", "📁 Knowledge base", "🔎 Extraction diagnostics"]
)

with chat_tab:
    st.markdown("### Chat with your documents")
    st.caption(
        "Ask follow-up questions naturally. The input clears after every submission."
    )

    if not is_indexed:
        st.info(
            "Your document workspace is empty. Upload documents in the sidebar "
            "and click **Process Documents** to begin."
        )

    # Render all previous messages on each Streamlit rerun.
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("strategy"):
                st.caption(f"Retrieval strategy: {message['strategy']}")

            if message.get("sources"):
                with st.expander("📄 Document sources"):
                    for source in message["sources"]:
                        st.write(source)

    # st.chat_input clears itself after submission, so users do not need
    # to manually delete the previous question before asking another one.
    question = st.chat_input(
        "Ask a question about your uploaded documents...",
        disabled=not is_indexed,
    )

    if question and question.strip():
        question = question.strip()

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        answer = None
        strategy = None
        source_lines = []

        with st.chat_message("assistant"):
            try:
                with st.spinner("Understanding your question..."):
                    route = route_question(question)
                strategy = route

                if route == "hybrid":
                    with st.spinner("Searching your document indexes..."):
                        vector_store = st.session_state.vector_store
                        bm25_retriever = st.session_state.bm25_retriever

                        faiss_results = vector_store.similarity_search(
                            question,
                            k=20,
                        )

                        bm25_results = bm25_retriever.invoke(question)

                        results = reciprocal_rank_fusion(
                            faiss_results=faiss_results,
                            bm25_results=bm25_results,
                            k=10,
                        )

                    if not results:
                        answer = (
                            "I couldn't find relevant information in the "
                            "uploaded documents for this question."
                        )
                    else:
                        context = "\n\n".join(
                            document.page_content
                            for document, score in results
                        )

                        with st.spinner("Generating your answer..."):
                            answer = generate_answer(question, context)

                        sources = extract_document_sources(results)
                        source_lines = [
                            f"📄 {source['file']} | Page: {source['page']}"
                            for source in sources
                        ]

                elif route == "full_document":
                    with st.spinner("Searching the entire document..."):
                        results = search_entire_document(
                            st.session_state.chunks,
                            question,
                        )

                    if not results:
                        answer = (
                            "I couldn't find relevant information in the "
                            "uploaded documents for this question."
                        )
                    else:
                        answer = (
                            "Here are the relevant items found in your documents:\n\n"
                        )

                        for index, item in enumerate(results, start=1):
                            answer += (
                                f"**{index}. {item.get('name', 'Unnamed item')}**\n\n"
                                f"{item.get('description', '')}\n\n"
                                f"Source: {item.get('source', 'Unknown')}\n\n"
                                f"Pages: {', '.join(map(str, item.get('pages', ['Unknown'])))}\n\n"
                                "---\n\n"
                            )

                        seen_sources = set()

                        for item in results:
                            source = item.get("source", "Unknown")

                            for page in item.get("pages", ["Unknown"]):
                                source_info = (source, page)

                                if source_info not in seen_sources:
                                    seen_sources.add(source_info)
                                    source_lines.append(
                                        f"📄 {source} | Page: {page}"
                                    )

                else:
                    answer = (
                        "Unknown retrieval strategy. Please try the question again."
                    )

                st.markdown(answer)

                if strategy:
                    st.caption(f"Retrieval strategy: {strategy}")

                if source_lines:
                    with st.expander("📄 Document sources"):
                        for source_line in source_lines:
                            st.write(source_line)

                # Save assistant response so it remains visible after rerun.
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "strategy": strategy,
                        "sources": source_lines,
                    }
                )

            except Exception as error:
                error_message = f"Question processing failed: {error}"
                st.error(error_message)
                st.exception(error)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "strategy": strategy,
                        "sources": [],
                    }
                )


with files_tab:
    st.markdown("### Indexed documents")

    if is_indexed:
        for file_name in st.session_state.processed_files:
            st.markdown(
                f'<div class="file-chip">✅ {file_name}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### Index summary")
        summary_col1, summary_col2 = st.columns(2)
        summary_col1.metric("Documents indexed", len(st.session_state.processed_files))
        summary_col2.metric("Chunks created", f"{st.session_state.chunk_count:,}")
    else:
        st.info("No documents have been indexed yet.")


with diagnostics_tab:
    st.markdown("### PDF vision extraction summary")
    st.caption(
        "These metrics are populated by the document loader during PDF processing."
    )

    if is_indexed and "processing_stats" in st.session_state:
        stats = st.session_state.processing_stats

        vision_col1, vision_col2, vision_col3, vision_col4, vision_col5 = st.columns(5)

        vision_col1.metric("Total PDF pages", stats.get("total_pages", 0))
        vision_col2.metric("Text-only pages", stats.get("text_only_pages", 0))
        vision_col3.metric("Vision triggered", stats.get("vision_triggered", 0))
        vision_col4.metric("Vision successful", stats.get("vision_success", 0))
        vision_col5.metric("Vision failed", stats.get("vision_failed", 0))

        if stats.get("vision_failed", 0) > 0:
            st.warning(
                "Some pages could not be processed by Vision. Check the extraction "
                "logs and verify the relevant document content."
            )
    else:
        st.info("Process a document set to view extraction diagnostics.")


st.divider()
st.markdown(
    '<div class="small-muted">Hybrid RAG · FAISS vector search · BM25 keyword search · '
    'Reciprocal Rank Fusion · Full-document retrieval</div>',
    unsafe_allow_html=True,
)
