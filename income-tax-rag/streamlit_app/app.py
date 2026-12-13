from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv


APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent

# Local development can reuse the notebook project's ignored .env file.
# On Streamlit Community Cloud, credentials come from st.secrets instead.
for candidate in (
    REPO_DIR.parent / "Income Tax Rag App" / ".env",
    REPO_DIR / ".env",
):
    if candidate.exists():
        load_dotenv(candidate, override=False)

DEFAULT_DATABASE = "income_tax_rag"
DEFAULT_COLLECTION = "act_chunks_2457faccbf"
DEFAULT_INDEX = "tax_act_vector_2457faccbf"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
EMBEDDING_DIMENSIONS = 384


def setting(name: str, default: str | None = None) -> str | None:
    """Read a Streamlit secret first, then a local environment variable."""
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value not in (None, ""):
        return str(value)
    value = os.getenv(name)
    return value if value not in (None, "") else default


@st.cache_resource(ttl=600, show_spinner=False)
def connect_atlas(uri: str, database: str, collection_name: str):
    from pymongo import MongoClient

    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=10000,
        connectTimeoutMS=10000,
        appname="income-tax-rag-streamlit",
    )
    client.admin.command("ping")
    collection = client[database][collection_name]
    return client, collection


@st.cache_resource(show_spinner=False)
def load_embeddings(model_name: str):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner=False)
def load_vector_store(
    uri: str,
    database: str,
    collection_name: str,
    index_name: str,
    embedding_model: str,
):
    from langchain_mongodb import MongoDBAtlasVectorSearch

    _, collection = connect_atlas(uri, database, collection_name)
    embeddings = load_embeddings(embedding_model)
    return MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=index_name,
        relevance_score_fn="cosine",
        dimensions=EMBEDDING_DIMENSIONS,
        auto_create_index=False,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def list_groq_chat_models(api_key: str) -> tuple[str, ...]:
    from groq import Groq

    client = Groq(api_key=api_key)
    excluded = ("whisper", "guard", "speech", "transcri", "tts")
    model_ids = {
        model.id
        for model in client.models.list().data
        if getattr(model, "active", True)
        and model.id
        and not any(word in model.id.lower() for word in excluded)
    }
    return tuple(sorted(model_ids))


def make_llm(provider: str, model_name: str, api_key: str):
    if provider == "Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        os.environ["GOOGLE_API_KEY"] = api_key
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.2,
            timeout=60,
            max_retries=1,
        )

    from langchain_groq import ChatGroq

    os.environ["GROQ_API_KEY"] = api_key
    return ChatGroq(
        model=model_name,
        temperature=0.2,
        timeout=60,
        max_retries=1,
    )


def source_label(metadata: dict) -> str:
    if metadata.get("source_type") == "schedule":
        return f"Schedule {metadata.get('schedule', '?')}"
    title = metadata.get("title") or ""
    section = f"Section {metadata.get('section_number', '?')}"
    return f"{section}: {title}" if title else section


def answer_from_sources(question: str, vector_store, llm, top_k: int):
    from langchain_core.messages import HumanMessage, SystemMessage

    matches = vector_store.similarity_search_with_score(question, k=top_k)
    if not matches:
        return (
            "I couldn't find a relevant passage in the indexed Act. "
            "Try a more specific question.",
            [],
        )

    sources = []
    context_parts = []
    for index, (document, score) in enumerate(matches, start=1):
        metadata = document.metadata
        pages = (
            f"PDF pages {metadata.get('page_start', '?')}-"
            f"{metadata.get('page_end', '?')}"
        )
        label = f"[S{index}]"
        title = source_label(metadata)
        sources.append({
            "label": label,
            "title": title,
            "pages": pages,
            "score": float(score),
            "text": document.page_content,
        })
        context_parts.append(
            f"{label} — {title}; {pages}\n{document.page_content}"
        )

    system_message = (
        "Answer using only the retrieved Income-tax Act passages below. "
        "If they do not establish the answer, say that the indexed passages "
        "do not answer it. Do not invent legal rules or use outside knowledge. "
        "Cite every material claim with its source label, such as [S1]. "
        "This is an educational document assistant, not professional tax advice.\n\n"
        "Retrieved passages:\n\n"
        + "\n\n".join(context_parts)
    )
    response = llm.invoke([
        SystemMessage(content=system_message),
        HumanMessage(content=question),
    ])
    return response.text, sources


st.set_page_config(
    page_title="Income Tax Act RAG",
    page_icon="📚",
    layout="centered",
)

st.title("Income Tax Act assistant")
st.caption(
    "Ask a question about the Income-tax Act, 2025. "
    "Answers use retrieved sections and schedules stored in MongoDB Atlas."
)
st.info(
    "Educational use only. Check the cited provision and effective date "
    "before relying on an answer for a tax decision."
)

mongo_uri = setting("MONGODB_URI")
database_name = setting("ATLAS_DATABASE", DEFAULT_DATABASE)
collection_name = setting("ATLAS_COLLECTION", DEFAULT_COLLECTION)
index_name = setting("ATLAS_INDEX", DEFAULT_INDEX)
embedding_model = setting("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
google_key = setting("GOOGLE_API_KEY")
groq_key = setting("GROQ_API_KEY")

with st.sidebar:
    st.header("Settings")
    st.caption("Each question is retrieved independently from the Act.")
    top_k = st.slider("Passages to retrieve", min_value=3, max_value=8, value=5)

    if st.button("Check Atlas connection", use_container_width=True):
        if not mongo_uri:
            st.error("MONGODB_URI is missing from local environment or Streamlit secrets.")
        else:
            try:
                with st.spinner("Checking Atlas..."):
                    _, collection = connect_atlas(
                        mongo_uri, database_name, collection_name
                    )
                    count = collection.estimated_document_count()
                st.success(f"Connected. Collection contains about {count:,} records.")
            except Exception as error:
                st.error(
                    f"Atlas connection failed ({type(error).__name__}). "
                    "Check that the cluster is running, the URI is correct, "
                    "and the app's outbound IPs are allowed."
                )

    if st.button("Reconnect / clear cached resources", use_container_width=True):
        connect_atlas.clear()
        load_embeddings.clear()
        load_vector_store.clear()
        st.rerun()

provider_options = []
if google_key:
    provider_options.append("Gemini")
if groq_key:
    provider_options.append("Groq")

if not provider_options:
    st.warning(
        "Add GOOGLE_API_KEY or GROQ_API_KEY to local environment variables "
        "or Streamlit secrets to enable answer generation."
    )
    st.stop()

provider = st.sidebar.selectbox("Answer model", provider_options)
model_name = DEFAULT_GEMINI_MODEL
api_key = google_key

if provider == "Gemini":
    model_name = setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
else:
    api_key = groq_key
    try:
        available_models = list_groq_chat_models(groq_key)
    except Exception as error:
        st.sidebar.error(
            f"Could not list Groq models ({type(error).__name__}). "
            "Check GROQ_API_KEY."
        )
        available_models = ()

    if available_models:
        preferred = setting("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        default_index = (
            available_models.index(preferred)
            if preferred in available_models
            else 0
        )
        model_name = st.sidebar.selectbox(
            "Groq model",
            options=list(available_models),
            index=default_index,
        )
    else:
        st.sidebar.warning("No Groq chat models were returned for this key.")
        model_name = DEFAULT_GROQ_MODEL

if "history" not in st.session_state:
    st.session_state.history = []

if st.sidebar.button("Clear conversation", use_container_width=True):
    st.session_state.history = []
    st.rerun()

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['label']} — {source['title']}**  \n"
                        f"{source['pages']} · similarity score {source['score']:.3f}"
                    )
                    st.caption(source["text"][:1200])

question = st.chat_input("Ask a question about the Act")
if question:
    st.session_state.history.append({
        "role": "user",
        "content": question,
        "sources": [],
    })

    assistant_text = ""
    sources = []
    try:
        with st.spinner("Connecting to Atlas, retrieving passages, and generating an answer..."):
            if not mongo_uri:
                raise ValueError("MONGODB_URI is missing from local environment or Streamlit secrets.")

            vector_store = load_vector_store(
                mongo_uri,
                database_name,
                collection_name,
                index_name,
                embedding_model,
            )
            llm = make_llm(provider, model_name, api_key)
            assistant_text, sources = answer_from_sources(
                question, vector_store, llm, top_k
            )
    except Exception as error:
        assistant_text = (
            f"I couldn't complete the request ({type(error).__name__}). "
            "Check the Atlas connection and vector index, then try again."
        )

    st.session_state.history.append({
        "role": "assistant",
        "content": assistant_text,
        "sources": sources,
    })
    st.rerun()
