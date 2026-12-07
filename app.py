
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import faiss

from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai


# =====================================================
# 1. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DocuMind",
    page_icon="📚",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_FOLDER = BASE_DIR / "documents"
DOCUMENT_FOLDER.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env", override=True)

try:
    GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
    GEMINI_MODEL = st.secrets.get(
        "GEMINI_MODEL",
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    )
except Exception:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

if not GEMINI_API_KEY:
    st.error("Gemini API key not found. Configure GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=GEMINI_API_KEY)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5


# =====================================================
# 2. LOAD EMBEDDING MODEL
# =====================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


with st.spinner("Loading DocuMind AI model..."):
    embedding_model = load_embedding_model()


# =====================================================
# 3. GLOBAL INDEX VARIABLES
# =====================================================

master_page_chunks = []
master_vectors = None
master_index = None
master_bm25 = None
master_tokenized_corpus = []


# =====================================================
# 4. TOKENIZATION
# =====================================================

def tokenize_text(text):
    return re.findall(r"\b\w+\b", text.lower())


# =====================================================
# 5. PDF TEXT EXTRACTION
# =====================================================

def extract_pdf_text(pdf_path):

    extracted_pages = []

    reader = PdfReader(str(pdf_path))

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            extracted_pages.append({
                "content": text.strip(),
                "page": page_number,
                "filename": Path(pdf_path).name
            })

    return extracted_pages


# =====================================================
# 6. TEXT CHUNKING
# =====================================================

def create_chunks(pages):

    chunks = []

    for page in pages:

        text = page["content"]
        start = 0

        while start < len(text):

            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "content": chunk_text,
                    "page": page["page"],
                    "filename": page["filename"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# =====================================================
# 7. REBUILD FAISS AND BM25 INDEXES
# =====================================================

def rebuild_master_indexes():

    global master_vectors
    global master_index
    global master_bm25
    global master_tokenized_corpus

    if not master_page_chunks:

        master_vectors = None
        master_index = None
        master_bm25 = None
        master_tokenized_corpus = []

        return

    all_texts = [
        chunk["content"]
        for chunk in master_page_chunks
    ]

    embeddings = embedding_model.encode(
        all_texts,
        show_progress_bar=False
    )

    master_vectors = np.asarray(
        embeddings,
        dtype="float32"
    )

    faiss.normalize_L2(master_vectors)

    master_index = faiss.IndexFlatIP(
        master_vectors.shape[1]
    )

    master_index.add(master_vectors)

    master_tokenized_corpus = [
        tokenize_text(text)
        for text in all_texts
    ]

    master_bm25 = BM25Okapi(
        master_tokenized_corpus
    )


# =====================================================
# 8. LOAD EXISTING DOCUMENTS
# =====================================================

def load_existing_documents():

    global master_page_chunks

    master_page_chunks = []

    for pdf_path in sorted(DOCUMENT_FOLDER.glob("*.pdf")):

        try:

            pages = extract_pdf_text(pdf_path)
            chunks = create_chunks(pages)

            master_page_chunks.extend(chunks)

            print(
                pdf_path.name,
                "loaded:",
                len(chunks),
                "chunks"
            )

        except Exception as error:

            print(
                "Document loading error:",
                pdf_path.name,
                error
            )

    rebuild_master_indexes()


# =====================================================
# 9. CONVERSATION HISTORY
# =====================================================

def format_history(history):

    history_text = ""

    if not history:
        return history_text

    for item in history[-10:]:

        if isinstance(item, dict):

            role = item.get("role", "user")
            content = item.get("content", "")

            if isinstance(content, str):

                history_text += (
                    f"\n{role.upper()}: {content}"
                )

        elif isinstance(item, (list, tuple)):

            if len(item) == 2:

                history_text += (
                    f"\nUSER: {item[0]}"
                    f"\nASSISTANT: {item[1]}"
                )

    return history_text


# =====================================================
# 10. QUERY REWRITING
# =====================================================

def rewrite_query(query, history):

    if not history:
        return query

    history_text = format_history(history)

    if not history_text.strip():
        return query

    prompt = f"""
You are a search query rewriting assistant.

Convert the latest user question into a
standalone question suitable for searching
PDF documents.

Use conversation history to understand
references such as it, this, that and they.

Rules:
1. Preserve the original meaning.
2. Do not answer the question.
3. Do not add unsupported information.
4. Return only the rewritten question.
5. If already clear, return it unchanged.

CONVERSATION HISTORY:
{history_text}

LATEST QUESTION:
{query}

REWRITTEN QUESTION:
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        rewritten = (
            response.text.strip()
            if response.text
            else query
        )

        rewritten = rewritten.strip('"').strip("'")

        return rewritten or query

    except Exception as error:

        print("Query rewriting error:", error)
        return query


# =====================================================
# 11. DOCUMENT FILTERING
# =====================================================

def get_pdf_names():

    return sorted([
        path.name
        for path in DOCUMENT_FOLDER.glob("*.pdf")
    ])


def get_document_filter(query):

    normalized_query = " ".join(
        tokenize_text(query)
    )

    matching_files = []

    for filename in get_pdf_names():

        stem = Path(filename).stem

        normalized_stem = " ".join(
            tokenize_text(stem)
        )

        if (
            normalized_stem
            and normalized_stem in normalized_query
        ):

            matching_files.append(filename)

    return matching_files or None


# =====================================================
# 12. HYBRID SEARCH
# =====================================================

def master_hybrid_search(query):

    if master_index is None or master_bm25 is None:
        return []

    total_chunks = len(master_page_chunks)

    selected_documents = get_document_filter(query)

    if selected_documents:

        candidate_indices = [
            i
            for i, chunk in enumerate(master_page_chunks)
            if chunk["filename"] in selected_documents
        ]

    else:

        candidate_indices = list(range(total_chunks))

    if not candidate_indices:
        return []

    # FAISS semantic search

    query_embedding = embedding_model.encode([query])

    query_vector = np.asarray(
        query_embedding,
        dtype="float32"
    )

    faiss.normalize_L2(query_vector)

    search_count = min(
        total_chunks,
        max(TOP_K * 10, TOP_K)
    )

    distances, indices = master_index.search(
        query_vector,
        search_count
    )

    candidate_set = set(candidate_indices)

    vector_results = [
        int(index)
        for index in indices[0]
        if index >= 0 and int(index) in candidate_set
    ]

    # BM25 keyword search

    tokenized_query = tokenize_text(query)

    bm25_scores = master_bm25.get_scores(
        tokenized_query
    )

    bm25_results = sorted(
        candidate_indices,
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:TOP_K]

    # Reciprocal Rank Fusion

    combined_scores = {}

    for rank, index in enumerate(vector_results):

        combined_scores[index] = (
            combined_scores.get(index, 0)
            + 1 / (60 + rank + 1)
        )

    for rank, index in enumerate(bm25_results):

        combined_scores[index] = (
            combined_scores.get(index, 0)
            + 1 / (60 + rank + 1)
        )

    ranked_indices = sorted(
        combined_scores,
        key=combined_scores.get,
        reverse=True
    )

    results = [
        master_page_chunks[index]
        for index in ranked_indices[:TOP_K]
    ]

    return results


# =====================================================
# 13. GEMINI ANSWER GENERATION
# =====================================================

def generate_master_answer(
    query,
    retrieved_chunks,
    history
):

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the uploaded documents."
        )

    context_parts = []

    for chunk in retrieved_chunks:

        context_parts.append(
            f"""
Document: {chunk['filename']}
Page: {chunk['page']}
Content:
{chunk['content']}
"""
        )

    context = "\n".join(context_parts)

    history_text = format_history(history)

    prompt = f"""
You are DocuMind, an enterprise document
intelligence assistant.

Answer questions using the uploaded PDF context.

IMPORTANT RULES:

1. Use only the provided document context
   for factual document answers.
2. Do not invent facts or citations.
3. If the answer is unavailable, say so.
4. Use conversation history for follow-up questions.
5. Give clear explanations.
6. Do not confuse different documents.

CONVERSATION HISTORY:
{history_text}

RETRIEVED DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    answer = response.text or (
        "Sorry, I could not generate an answer."
    )

    citations = sorted({
        f"{chunk['filename']} - Page {chunk['page']}"
        for chunk in retrieved_chunks
    })

    answer += "\n\n**Sources:**\n"

    for citation in citations:
        answer += f"- {citation}\n"

    return answer


# =====================================================
# 14. MAIN CHAT FUNCTION
# =====================================================

def master_chat(message, history):

    if not message or not message.strip():
        return "Please enter a question."

    if not master_page_chunks:

        return (
            "No documents are available. "
            "Please upload a PDF first."
        )

    history = history or []

    try:

        search_query = rewrite_query(
            message,
            history
        )

        retrieved_chunks = master_hybrid_search(
            search_query
        )

        answer = generate_master_answer(
            message,
            retrieved_chunks,
            history
        )

        return answer

    except Exception as error:

        print("Chat error:", error)

        return (
            "An error occurred while processing "
            f"your question: {error}"
        )


# =====================================================
# 15. DOCUMENT INFORMATION
# =====================================================

def get_pdf_count():
    return len(get_pdf_names())


def get_document_list():

    names = get_pdf_names()

    if not names:
        return "No PDFs uploaded."

    return "\n".join(names)


def get_document_table():

    rows = []

    for filename in get_pdf_names():

        count = sum(
            1
            for chunk in master_page_chunks
            if chunk["filename"] == filename
        )

        rows.append({
            "PDF Name": filename,
            "Total Chunks": count
        })

    return pd.DataFrame(
        rows,
        columns=["PDF Name", "Total Chunks"]
    )


# =====================================================
# 16. PDF UPLOAD FUNCTION
# =====================================================

def upload_and_refresh_dashboard(files):

    global master_page_chunks

    if not files:
        return "Please select at least one PDF."

    messages = []
    successful_uploads = 0

    for uploaded_file in files:

        filename = Path(uploaded_file.name).name

        if not filename.lower().endswith(".pdf"):

            messages.append(
                f"❌ {filename}: Not a PDF file."
            )
            continue

        destination_path = DOCUMENT_FOLDER / filename

        temporary_path = DOCUMENT_FOLDER / (
            filename + ".uploading"
        )

        try:

            # Save Streamlit uploaded bytes

            temporary_path.write_bytes(
                uploaded_file.getvalue()
            )

            # Extract PDF text before replacing
            # any existing document

            pages = extract_pdf_text(temporary_path)

            if not pages:

                messages.append(
                    f"❌ {filename}: No readable text found."
                )

                temporary_path.unlink(missing_ok=True)
                continue

            chunks = create_chunks(pages)

            if not chunks:

                messages.append(
                    f"❌ {filename}: No chunks created."
                )

                temporary_path.unlink(missing_ok=True)
                continue

            # Replace old PDF only after successful extraction

            os.replace(
                temporary_path,
                destination_path
            )

            # Remove old chunks for this document

            master_page_chunks = [
                chunk
                for chunk in master_page_chunks
                if chunk["filename"] != filename
            ]

            # Add new chunks

            master_page_chunks.extend(chunks)

            successful_uploads += 1

            messages.append(
                f"✅ {filename}: Successfully uploaded "
                f"({len(chunks)} chunks)."
            )

        except Exception as error:

            temporary_path.unlink(missing_ok=True)

            messages.append(
                f"❌ {filename}: Upload failed - {error}"
            )

    # Rebuild indexes after processing all PDFs

    rebuild_master_indexes()

    status = (
        f"Upload completed: {successful_uploads} "
        f"successful file(s).\n\n"
        + "\n".join(messages)
        + f"\n\nTotal PDFs: {get_pdf_count()}"
        + f"\nTotal searchable chunks: {len(master_page_chunks)}"
    )

    return status


# =====================================================
# 17. PDF DELETE FUNCTION
# =====================================================

def delete_document(filename):

    global master_page_chunks

    if not filename:
        return "Please select a PDF to delete."

    file_path = DOCUMENT_FOLDER / filename

    try:

        if not file_path.exists():
            return "Document does not exist."

        file_path.unlink()

        master_page_chunks = [
            chunk
            for chunk in master_page_chunks
            if chunk["filename"] != filename
        ]

        rebuild_master_indexes()

        return f"Successfully deleted: {filename}"

    except Exception as error:

        return f"Delete failed: {error}"


# =====================================================
# 18. LOAD DOCUMENTS AT STARTUP
# =====================================================

with st.spinner("Loading existing PDF documents..."):
    load_existing_documents()


# =====================================================
# 19. STREAMLIT DASHBOARD
# =====================================================

st.title("📚 DocuMind")

st.caption(
    "Enterprise Retrieval-Augmented Document Intelligence Assistant"
)

st.divider()


# =====================================================
# 20. SIDEBAR - DOCUMENT MANAGEMENT
# =====================================================

st.sidebar.title("📁 Document Management")

st.sidebar.subheader("📤 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_upload"
)

if st.sidebar.button(
    "📤 Upload PDFs",
    use_container_width=True
):

    if uploaded_files:

        with st.spinner("Processing PDF documents..."):

            upload_result = upload_and_refresh_dashboard(
                uploaded_files
            )

            st.session_state["upload_status"] = upload_result

        st.rerun()

    else:

        st.sidebar.warning(
            "Please select PDF files first."
        )


# =====================================================
# 21. SIDEBAR - DELETE PDF
# =====================================================

st.sidebar.divider()

st.sidebar.subheader("🗑️ Delete PDF")

pdf_names = get_pdf_names()

if pdf_names:

    selected_pdf = st.sidebar.selectbox(
        "Select document",
        pdf_names,
        key="delete_pdf"
    )

    if st.sidebar.button(
        "🗑️ Delete Selected PDF",
        use_container_width=True
    ):

        delete_result = delete_document(selected_pdf)

        st.session_state["delete_status"] = delete_result

        st.rerun()

else:

    st.sidebar.info("No PDF documents available.")


# =====================================================
# 22. DASHBOARD METRICS
# =====================================================

st.subheader("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total PDF Documents",
        get_pdf_count()
    )

with col2:

    st.metric(
        "Total Searchable Chunks",
        len(master_page_chunks)
    )

with col3:

    st.metric(
        "Search Engine",
        "FAISS + BM25"
    )


# =====================================================
# 23. UPLOAD STATUS
# =====================================================

st.divider()

st.subheader("📤 Upload Status")

if "upload_status" not in st.session_state:

    st.session_state["upload_status"] = (
        "No documents uploaded yet."
    )

st.info(st.session_state["upload_status"])


# =====================================================
# 24. DELETE STATUS
# =====================================================

if "delete_status" in st.session_state:

    st.subheader("🗑️ Delete Status")

    st.info(st.session_state["delete_status"])


# =====================================================
# 25. DOCUMENT INFORMATION
# =====================================================

st.divider()

st.subheader("📚 Document Information")

if master_page_chunks:

    document_table = get_document_table()

    st.dataframe(
        document_table,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No PDF documents uploaded yet.")


# =====================================================
# 26. CHATBOT
# =====================================================

st.divider()

st.header("💬 Ask Questions")

st.write(
    "Ask questions about your uploaded PDF documents."
)

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat input

user_question = st.chat_input(
    "Ask a question about your documents..."
)


if user_question:

    # Save user message

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            history = st.session_state.messages[:-1]

            answer = master_chat(
                user_question,
                history
            )

            st.markdown(answer)

    # Save assistant message

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# =====================================================
# 27. CLEAR CHAT
# =====================================================

if st.session_state.messages:

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# =====================================================
# 28. FOOTER
# =====================================================

st.divider()

st.caption(
    "DocuMind | AI-Powered Document Intelligence | "
    "Powered by Gemini, FAISS and BM25"
)
