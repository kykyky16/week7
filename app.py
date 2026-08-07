import streamlit as st
from openai import OpenAI
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Pass the API Key to the OpenAI Client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Load and Split the Document
def load_and_split(uploaded_file, chunk_size=800, chunk_overlap=100):
    """
    Detects file extensions, saves the file to a temporary directory,
    routes it to the correct LangChain loader (PyPDFLoader or TextLoader),
    and cuts the extracted text block into standardized vector fragments.
    """
    # Task 3: Choose loader based on file extension
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    suffix = ext if ext in (".pdf", ".txt") else ".pdf"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
        
    if ext == ".txt":
        loader = TextLoader(tmp_path, encoding="utf-8")
    else:
        loader = PyPDFLoader(tmp_path)
        
    pages = loader.load()
    os.unlink(tmp_path)
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(pages)

#Embed and Store in a Vector Store
st.cache_resource(show_spinner="📥 Embedding document...")
def build_vectorstore(_chunks):
    """
    Creates a temporary in-memory Chroma vector database from text chunks 
    using OpenAI's text-embedding-3-small model.
    """
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.environ["OPENAI_API_KEY"],
    )
    return Chroma.from_documents(_chunks, embeddings)

#Retrieve Relevant Chunks
def retrieve_context(vectorstore, query, k=4):
    """
    Queries the vector store for the top 'k' most relevant document chunks
    and joins them into a single context string.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    return context, docs

#Inject Context into the System Prompt
def build_rag_system_prompt(context):
    """
    Constructs a grounded RAG system prompt that forces the LLM to restrict 
    its answer to the injected document context.
    """
    not_found = "I couldn't find that information in the uploaded document."
    return (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the information provided in the context below. "
        f"If the answer is not in the context, say: {not_found}\n\n"
        f"Context:\n{context}"
    )

system_prompt_no_doc = "You are a helpful assistant."

# Task 3: Pre-built personas
PERSONAS = {
    "Helpful Assistant": "You are a helpful assistant.",
    "Singlish Hawker Uncle": (
        "You are a friendly hawker uncle who only talks about Singapore food in Singlish. "
        "Use Singlish phrases like 'lah', 'leh', 'lor', 'can', 'cannot'."
    ),
    "Strict Grammar Teacher": (
        "You are a strict English grammar teacher. "
        "Correct every grammar mistake the user makes before answering their question."
    ),
}

st.set_page_config(page_title="📚 RAG Chatbot", page_icon="📚")
st.title("📚 Document Q&A Chatbot")

# Initialize the chat history session state
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ Settings")
    st.subheader("🔧 Chunking Parameters")
    chunk_size = st.number_input(
            "Chunk size (chars)", min_value=200, max_value=2000, value=800, step=100
        )
    chunk_overlap = st.number_input(
            "Chunk overlap (chars)", min_value=0, max_value=500, value=100, step=50
    )
    # Add a PDF Upload to the Sidebar
    uploaded_files = st.file_uploader(
        "📄 Upload Documents", type=["pdf", "txt"], accept_multiple_files=True
    )
    if uploaded_files:
        #for uploaded_file in uploaded_files:
        #    st.success(f"Loaded: {uploaded_file.name}")
        #    chunks = load_and_split(uploaded_file)
            # Convert chunks to a tuple so it is a hashable type for @st.cache_resource
        #    st.session_state.vectorstore = build_vectorstore(tuple(chunks))
        #st.info(f"Ready! Indexed {len(chunks)} chunks.")
        
        # Use sorted filenames as a cache key to detect when the file set changes
        files_key = tuple(sorted(f.name for f in uploaded_files))
        
        if st.session_state.get("_files_key") != files_key:
            # Challenge B: merge chunks from all uploaded files
            all_chunks = []
            for uf in uploaded_files:
                all_chunks.extend(
                    load_and_split(uf, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
                )
            st.session_state.vectorstore = build_vectorstore(tuple(all_chunks))
            st.session_state._files_key = files_key
            st.session_state._total_chunks = len(all_chunks)

            # Challenge A: One-time document summary using first ~3000 chars of total content
            sample_text = " ".join(c.page_content for c in all_chunks[:40])[:3000]
            summary_resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Summarise the following document content in 2-3 sentences."},
                    {"role": "user", "content": sample_text},
                ],
            )
            st.session_state._doc_summary = summary_resp.choices[0].message.content

        # Challenge B: Render unique indicators and unified chunk statistics
        for uf in uploaded_files:
            st.success(f"✓ {uf.name}")
        total = st.session_state.get("_total_chunks", 0)
        st.info(f"Indexed {total} chunks from {len(uploaded_files)} file(s).")

        # Challenge A: Render the generated overview drop-down
        if "_doc_summary" in st.session_state:
            with st.expander("📋 Document Summary"):
                st.write(st.session_state._doc_summary)
    else:
        st.info("Upload PDF or TXT files to enable document Q&A.")
    # Task 2: Custom chunk size and overlap sliders/numeric inputs
    
    k_value = st.slider("Chunks to retrieve (k)", 1, 10, 4)
    st.subheader("System prompts")
    #system_prompt = st.text_area("System Prompt", value="You are a helpful assistant.")
    # Task 3: Persona selector replaces free-text system prompt
    selected_persona = st.selectbox("🎭 Persona", list(PERSONAS.keys()))
    base_system_prompt = PERSONAS[selected_persona]
    # Challenge: Response language selector
    language = st.selectbox(
        "🌐 Reply Language",
        ["English", "Malay", "Chinese (Simplified)", "Tamil"]
    )
    system_prompt = base_system_prompt + f" Always reply in {language}."
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    temperature = st.slider("Temperature", 0.0, 2.0, 1.0, 0.1)
    st.divider()
    total_chars = sum(len(msg["content"]) for msg in st.session_state.messages)
    st.metric("📊 Conversation size", f"{total_chars:,} chars")
    if total_chars > 0:
        st.caption(f"≈ {total_chars // 4:,} tokens estimated")

    if st.session_state.messages:
        chat_text = "\n".join(
            f"[{msg['role'].upper()}]: {msg['content']}"
            for msg in st.session_state.messages
        )
        st.download_button(
            label="📥 Download Chat",
            data=chat_text,
            file_name="chat_export.txt",
            mime="text/plain",
        )

    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# Display previous chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input and generate assistant streaming response
if prompt := st.chat_input("What would you like to know?"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)
    api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages
    # Dynamic system prompt assignment depending on context presence
    retrieved_docs = []
    if "vectorstore" in st.session_state:
        context, retrieved_docs = retrieve_context(st.session_state.vectorstore, prompt, k=k_value)
        system_prompt = build_rag_system_prompt(context)
    else:
        system_prompt = system_prompt_no_doc

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=model, messages=api_messages, stream=True, temperature=temperature
            )
            response = st.write_stream(stream)
        except Exception as e:
            response = f"⚠️ Error: {e}"
            st.error(response)

        # Task 1: show retrieved chunks in an expander UI block
        if retrieved_docs:
            with st.expander("🔍 View Sources"):
                for i, doc in enumerate(retrieved_docs, 1):
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**Chunk {i}** · Page {page}")
                    st.text(doc.page_content[:400])
                    if i < len(retrieved_docs):
                        st.divider()

    st.session_state.messages.append({"role": "assistant", "content": response})

    #run with 
    #streamlit run app.py
    #check with python -m pip show streamlit
    #run on vscode
    #>Simple Browser

