
import os
import re
import shutil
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
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_FOLDER = BASE_DIR / "documents"
DOCUMENT_FOLDER.mkdir(exist_ok=True)

env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path, override=True)

GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5

print("DocuMind configuration loaded.")
print("API key loaded:", bool(GEMINI_API_KEY))


# =====================================================
# 2. LOAD EMBEDDING MODEL
# =====================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# =====================================================
# 3. GLOBAL VARIABLES
# =====================================================

master_page_chunks = []

master_vectors = None
master_index = None
master_bm25 = None
master_tokenized_corpus = []


# =====================================================
# 4. TEXT TOKENIZATION
# =====================================================

def tokenize_text(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# =====================================================
# 5. PDF TEXT EXTRACTION
# =====================================================

def extract_pdf_text(pdf_path):

    extracted_pages = []

    reader = PdfReader(str(pdf_path))

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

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
# 7. REBUILD FAISS AND BM25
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

        print("No documents available.")

        return

    print("Rebuilding FAISS and BM25 indexes...")

    all_texts = [
        chunk["content"]
        for chunk in master_page_chunks
    ]

    embeddings = embedding_model.encode(
        all_texts,
        show_progress_bar=True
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

    print("Indexes rebuilt successfully!")
    print("FAISS chunks:", master_index.ntotal)
    print("BM25 chunks:", len(master_tokenized_corpus))


# =====================================================
# 8. LOAD EXISTING DOCUMENTS
# =====================================================

def load_existing_documents():

    global master_page_chunks

    master_page_chunks = []

    for filename in sorted(os.listdir(DOCUMENT_FOLDER)):

        if filename.lower().endswith(".pdf"):

            pdf_path = DOCUMENT_FOLDER / filename

            try:

                pages = extract_pdf_text(pdf_path)

                chunks = create_chunks(pages)

                master_page_chunks.extend(chunks)

                print(
                    filename,
                    "loaded:",
                    len(chunks),
                    "chunks"
                )

            except Exception as error:

                print(
                    "Document loading error:",
                    filename,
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
references such as:
- it
- its
- this
- that
- they
- those
- the second concept

Rules:
1. Preserve the original meaning.
2. Do not answer the question.
3. Do not add unsupported information.
4. Return only the rewritten question.
5. If the question is already clear,
   return it unchanged.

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

        if not rewritten:
            return query

        print("Original query:", query)
        print("Rewritten query:", rewritten)

        return rewritten

    except Exception as error:

        print("Query rewriting error:", error)

        return query


# =====================================================
# 11. DOCUMENT SOURCE FILTERING
# =====================================================

def get_document_filter(query):

    """
    If the user explicitly mentions an uploaded
    PDF name, restrict retrieval to that document.

    Otherwise, search across all uploaded PDFs.
    """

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

    if matching_files:

        return matching_files

    return None


# =====================================================
# 12. HYBRID SEARCH
# =====================================================

def master_hybrid_search(query):

    if master_index is None or master_bm25 is None:

        return []

    total_chunks = len(master_page_chunks)

    # Optional document filtering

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

    query_embedding = embedding_model.encode(
        [query]
    )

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

    print("Retrieved chunks:", len(results))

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

    # Build document context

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

Your job is to answer questions using
the uploaded PDF document context.

IMPORTANT RULES:

1. Use ONLY the provided document context
   for factual document answers.

2. Do not invent facts or citations.

3. If the answer is unavailable in the
   context, clearly say that it is not
   available in the retrieved documents.

4. Use conversation history to understand
   follow-up questions.

5. Resolve words such as "it", "its",
   "this", "that" and "they" using history.

6. Give clear explanations.

7. Use simple examples when requested.

8. Do not confuse different documents.

9. Do not claim information comes from a
   document if it is not in the context.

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

    # Add citations from retrieved documents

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

        # Step 1: Rewrite follow-up question

        search_query = rewrite_query(
            message,
            history
        )

        # Step 2: Retrieve relevant chunks

        retrieved_chunks = master_hybrid_search(
            search_query
        )

        # Step 3: Generate answer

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

def get_pdf_names():

    return sorted([
        filename
        for filename in os.listdir(DOCUMENT_FOLDER)
        if filename.lower().endswith(".pdf")
    ])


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
            "Chunks": count
        })

    return pd.DataFrame(
        rows,
        columns=["PDF Name", "Chunks"]
    )


# =====================================================
# 16. PDF UPLOAD FUNCTION
# =====================================================

def upload_and_refresh_dashboard(files):

    global master_page_chunks

    if not files:

        return (
            "Please select a PDF file.",
            get_document_list(),
            len(master_page_chunks),
            get_pdf_count(),
            gr.update(choices=get_pdf_names()),
            get_document_table()
        )

    added_files = 0
    new_chunks = 0
    messages = []

    for file in files:

        source_path = (
            file
            if isinstance(file, str)
            else file.name
        )

        filename = os.path.basename(source_path)

        destination_path = DOCUMENT_FOLDER / filename

        try:

            # Copy PDF into document folder

            if os.path.abspath(source_path) != os.path.abspath(
                str(destination_path)
            ):

                shutil.copy2(
                    source_path,
                    destination_path
                )

            # Extract text

            pages = extract_pdf_text(
                destination_path
            )

            if not pages:

                messages.append(
                    f"{filename}: No readable text found."
                )

                # Do not overwrite an existing indexed
                # document with an unreadable PDF.
                if not any(
                    c["filename"] == filename
                    for c in master_page_chunks
                ):
                    destination_path.unlink(missing_ok=True)

                continue

            chunks = create_chunks(pages)

            if not chunks:

                messages.append(
                    f"{filename}: No chunks created."
                )

                continue

            # Prevent duplicate indexing.
            # Re-uploading replaces the old indexed version.

            master_page_chunks = [
                chunk
                for chunk in master_page_chunks
                if chunk["filename"] != filename
            ]

            master_page_chunks.extend(chunks)

            added_files += 1
            new_chunks += len(chunks)

            messages.append(
                f"{filename}: Added {len(chunks)} chunks."
            )

        except Exception as error:

            messages.append(
                f"{filename}: Error - {error}"
            )

    # Rebuild both indexes

    rebuild_master_indexes()

    status = (
        f"Processed {added_files} PDF file(s).\n"
        f"New chunks: {new_chunks}\n"
        f"Total searchable chunks: {len(master_page_chunks)}\n\n"
        + "\n".join(messages)
    )

    return (
        status,
        get_document_list(),
        len(master_page_chunks),
        get_pdf_count(),
        gr.update(choices=get_pdf_names()),
        get_document_table()
    )


# =====================================================
# 17. PDF DELETE FUNCTION
# =====================================================

def delete_and_refresh_dashboard(filename):

    global master_page_chunks

    if not filename:

        return (
            "Please select a PDF to delete.",
            get_document_list(),
            len(master_page_chunks),
            get_pdf_count(),
            gr.update(choices=get_pdf_names()),
            get_document_table()
        )

    file_path = DOCUMENT_FOLDER / filename

    try:

        if file_path.exists():

            file_path.unlink()

        master_page_chunks = [
            chunk
            for chunk in master_page_chunks
            if chunk["filename"] != filename
        ]

        rebuild_master_indexes()

        status = f"Successfully deleted: {filename}"

    except Exception as error:

        status = f"Delete error: {error}"

    return (
        status,
        get_document_list(),
        len(master_page_chunks),
        get_pdf_count(),
        gr.update(choices=get_pdf_names()),
        get_document_table()
    )


# =====================================================
# 18. LOAD DOCUMENTS AT STARTUP
# =====================================================

print("Loading existing documents...")

load_existing_documents()

print("DocuMind initialization completed!")
# =====================================================
# CHAT RESPONSE FUNCTION
# =====================================================

def respond(message, history):

    if not message or not message.strip():
        return history or [], ""

    history = history or []

    # Send conversation history to master_chat
    answer = master_chat(message, history)

    # Gradio 6 message format
    updated_history = history + [
        {
            "role": "user",
            "content": message
        },
        {
            "role": "assistant",
            "content": str(answer)
        }
    ]

    return updated_history, ""



# =====================================================
# 19. GRADIO DASHBOARD
# =====================================================

with gr.Blocks(
    title="DocuMind - Enterprise Document Intelligence"
) as demo:

    gr.Markdown(
        """
        # 📚 DocuMind

        ### Enterprise Retrieval-Augmented
        ### Document Intelligence Assistant

        Upload your PDF documents and ask questions
        using AI-powered document intelligence.

        **Powered by Gemini | FAISS | BM25 | Gradio**
        """
    )

    # -------------------------------------------------
    # UPLOAD TAB
    # -------------------------------------------------

    with gr.Tab("📤 Upload PDFs"):

        gr.Markdown("## Upload Documents")

        pdf_upload = gr.File(
            label="Select PDF files",
            file_types=[".pdf"],
            file_count="multiple",
            type="filepath"
        )

        upload_button = gr.Button(
            "Upload PDFs",
            variant="primary"
        )

        upload_status = gr.Textbox(
            label="Upload Status",
            lines=6,
            interactive=False
        )

    # -------------------------------------------------
    # DELETE TAB
    # -------------------------------------------------

    with gr.Tab("🗑️ Delete PDF"):

        gr.Markdown("## Manage Documents")

        delete_dropdown = gr.Dropdown(
            choices=get_pdf_names(),
            label="Select PDF to delete"
        )

        delete_button = gr.Button(
            "Delete PDF",
            variant="stop"
        )

        delete_status = gr.Textbox(
            label="Delete Status",
            interactive=False
        )
    # -------------------------------------------------
    # DOCUMENT INFORMATION TAB
    # -------------------------------------------------

    with gr.Tab("📚 Document Information"):

        gr.Markdown("## Document Dashboard")

        document_list = gr.Textbox(
            label="Uploaded Documents",
            value=get_document_list(),
            lines=6,
            interactive=False
        )

        with gr.Row():

            total_chunks = gr.Number(
                label="Total Searchable Chunks",
                value=len(master_page_chunks),
                interactive=False
            )

            total_files = gr.Number(
                label="Total PDF Files",
                value=get_pdf_count(),
                interactive=False
            )

        document_table = gr.Dataframe(
            value=get_document_table(),
            label="Document Details",
            interactive=False
        )
    # -------------------------------------------------
    # CONNECT UPLOAD BUTTON
    # -------------------------------------------------

    upload_button.click(
        fn=upload_and_refresh_dashboard,
        inputs=[pdf_upload],
        outputs=[
            upload_status,
            document_list,
            total_chunks,
            total_files,
            delete_dropdown,
            document_table
        ]
    )
    delete_button.click(
        fn=delete_and_refresh_dashboard,
        inputs=[delete_dropdown],
        outputs=[
            delete_status,
            document_list,
            total_chunks,
            total_files,
            delete_dropdown,
            document_table
        ]
    )
    # -------------------------------------------------
    # ASK QUESTIONS TAB
    # -------------------------------------------------
    with gr.Tab("💬 Ask Questions"):

        chatbot = gr.Chatbot(
            label="Conversation",
            height=500
        )

        message = gr.Textbox(
            placeholder="Ask a question about your documents...",
            label="Your Question"
        )

        with gr.Row():

            send_btn = gr.Button(
                "Send",
                variant="primary"
            )

            clear_btn = gr.Button("Clear Chat")

        send_btn.click(
            fn=respond,
            inputs=[message, chatbot],
            outputs=[chatbot, message]
        )

        message.submit(
            fn=respond,
            inputs=[message, chatbot],
            outputs=[chatbot, message]
        )

        clear_btn.click(
            fn=lambda: ([], ""),
            inputs=None,
            outputs=[chatbot, message]
        )


demo.launch()
