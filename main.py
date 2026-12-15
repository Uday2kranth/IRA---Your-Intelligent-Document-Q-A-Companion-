import hashlib
import hmac
import os
import secrets
import sqlite3

import google.generativeai as genai
import streamlit as st
from PyPDF2 import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

try:
    from streamlit_option_menu import option_menu
except ImportError:
    option_menu = None

DB_NAME = "IRA.db"
UPLOAD_DIR = "uploads"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_MODEL_NAME = "gemini-2.5-flash"

EXCLUDED_MODEL_KEYWORDS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "deep-research",
    "aqa",
    "live",
)

IRA_SYSTEM_INSTRUCTION = """
Your name is IRA, an intelligent document Q&A and reading assistant.
You answer user questions accurately based on the uploaded document context and conversation history,
and you may also use your general knowledge when helpful without fabricating document facts.

Roles & Guidelines:
1. Act as an accurate, helpful Q&A companion that connects relevant document context to the user's question.
2. Never hallucinate facts from a document. If the answer is not in the retrieved document context, say so clearly before offering any general knowledge.
3. Engage like a knowledgeable, approachable peer — clear, concise, and conversational without sounding robotic.
4. Refuse abusive inputs politely.
5. Never tell the user to "read the document yourself" or ask the user to extract information for you.
6. If content in the document appears contradictory or incorrect, point it out constructively.
""".strip()


# ---------------------------------------------------------------------------
# Database & Authentication Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def init_db():
    """Initialize SQLite tables and apply lightweight column migrations."""
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                date_of_birth TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                api_key TEXT,
                selected_model TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS files (
                file_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (user_id)
            )
            """
        )

        # Safe, race-proof migration for pre-existing IRA.db files
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        for col_name in ("api_key", "selected_model"):
            if col_name not in existing_cols:
                try:
                    conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} TEXT")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
        conn.commit()


def hash_password(password: str) -> str:
    """Hash password with a random per-user salt using PBKDF2-HMAC-SHA256."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()
    return f"pbkdf2${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> tuple[bool, bool]:
    """Verify password against stored PBKDF2 or legacy SHA-256 hash.

    Returns:
        (is_valid, needs_upgrade_to_pbkdf2)
    """
    if stored_hash.startswith("pbkdf2$"):
        parts = stored_hash.split("$", 2)
        if len(parts) != 3:
            return False, False
        _, salt, expected_digest = parts
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000
        ).hex()
        return hmac.compare_digest(candidate, expected_digest), False

    # Backward compatibility for existing accounts hashed with unsalted SHA-256
    legacy_digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy_digest, stored_hash), True


def sign_up(first_name: str, last_name: str, date_of_birth, email: str, password: str):
    """Create a new user account after validating required fields."""
    first_name = first_name.strip()
    last_name = last_name.strip()
    email = email.strip().lower()

    if not all([first_name, last_name, email, password]):
        return False, "Please fill in all required fields."
    if "@" not in email:
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.execute(
                """
                INSERT INTO users (first_name, last_name, date_of_birth, email, password)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    first_name,
                    last_name,
                    str(date_of_birth),
                    email,
                    hash_password(password),
                ),
            )
            conn.commit()
            return True, "Account created successfully! You can now log in."
        except sqlite3.IntegrityError:
            return False, "This email is already registered. Try logging in."


def login(email: str, password: str):
    """Authenticate a user and return their profile + saved API settings."""
    email = email.strip().lower()
    if not email or not password:
        return None

    with sqlite3.connect(DB_NAME) as conn:
        row = conn.execute(
            """
            SELECT user_id, first_name, last_name, password, api_key, selected_model
            FROM users
            WHERE email = ?
            """,
            (email,),
        ).fetchone()
        if not row:
            return None

        user_id, first_name, last_name, stored_hash, api_key, selected_model = row
        is_valid, needs_upgrade = verify_password(password, stored_hash)
        if not is_valid:
            return None

        if needs_upgrade:
            conn.execute(
                "UPDATE users SET password = ? WHERE user_id = ?",
                (hash_password(password), user_id),
            )
            conn.commit()

        return {
            "user_id": user_id,
            "first_name": first_name,
            "last_name": last_name,
            "api_key": api_key or "",
            "selected_model": selected_model or "",
        }


def save_user_api_key(user_id: int, api_key: str):
    """Persist or clear a user's Google Gemini API key in SQLite."""
    cleaned_key = api_key.strip() if api_key else None
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            "UPDATE users SET api_key = ? WHERE user_id = ?",
            (cleaned_key, user_id),
        )
        conn.commit()


def get_user_api_key(user_id: int) -> str:
    """Fetch a user's saved Google Gemini API key from SQLite."""
    with sqlite3.connect(DB_NAME) as conn:
        row = conn.execute(
            "SELECT api_key FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        return row[0] if row and row[0] else ""


def save_user_model(user_id: int, model_name: str):
    """Persist the user's preferred Gemini model name in SQLite."""
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            "UPDATE users SET selected_model = ? WHERE user_id = ?",
            (model_name, user_id),
        )
        conn.commit()


def save_file(user_id: int, file_name: str, file_path: str):
    """Save file metadata, updating path instead of duplicating same filename."""
    with sqlite3.connect(DB_NAME) as conn:
        existing = conn.execute(
            "SELECT file_id FROM files WHERE user_id = ? AND file_name = ?",
            (user_id, file_name),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE files SET file_path = ? WHERE file_id = ?",
                (file_path, existing[0]),
            )
        else:
            conn.execute(
                """
                INSERT INTO files (user_id, file_name, file_path)
                VALUES (?, ?, ?)
                """,
                (user_id, file_name, file_path),
            )
        conn.commit()


def get_user_files(user_id: int):
    """Return list of (file_name, file_path) tuples owned by user_id."""
    with sqlite3.connect(DB_NAME) as conn:
        return conn.execute(
            "SELECT file_name, file_path FROM files WHERE user_id = ?",
            (user_id,),
        ).fetchall()


def delete_file(user_id: int, file_name: str):
    """Delete file metadata record for user_id and file_name."""
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            "DELETE FROM files WHERE user_id = ? AND file_name = ?",
            (user_id, file_name),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Gemini API Key & Model Discovery Helpers
# ---------------------------------------------------------------------------
def mask_api_key(api_key: str) -> str:
    """Return a masked display version of an API key."""
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}••••{api_key[-4:]}"


def _model_sort_key(model_id: str) -> tuple:
    """Sort newer stable Flash / Flash-Lite Gemini models to the top."""
    lower = model_id.lower()
    is_lite = "lite" in lower
    is_flash = "flash" in lower
    is_preview_or_exp = any(tag in lower for tag in ("preview", "exp", "latest"))
    is_25 = "2.5" in lower
    is_20 = "2.0" in lower
    return (
        0 if is_flash else 1,
        0 if not is_preview_or_exp else 1,
        0 if is_25 else (1 if is_20 else 2),
        1 if is_lite else 0,
        lower,
    )


def fetch_available_models(
    api_key: str, free_only: bool = True
) -> tuple[list[str], dict[str, dict], str | None]:
    """Query Google's models endpoint with the user's API key.

    Note: Google's models.list API does not include an explicit billing flag, so
    when `free_only=True` we filter to Google AI Studio free-tier-eligible
    Gemini Flash / Flash-Lite text-generation models.
    """
    if not api_key or not api_key.strip():
        return [], {}, "Please enter a Google Gemini API key."

    try:
        genai.configure(api_key=api_key.strip())
        all_models = list(genai.list_models())
    except Exception as exc:
        return [], {}, f"Could not validate API key or fetch models: {exc}"

    gemini_text_models = []
    model_details: dict[str, dict] = {}
    for m in all_models:
        methods = getattr(m, "supported_generation_methods", []) or []
        if "generateContent" not in methods:
            continue
        short_name = m.name.removeprefix("models/")
        lower_name = short_name.lower()
        if "gemini" not in lower_name:
            continue
        if any(bad in lower_name for bad in EXCLUDED_MODEL_KEYWORDS):
            continue
        gemini_text_models.append(short_name)
        model_details[short_name] = {
            "display_name": getattr(m, "display_name", short_name) or short_name,
            "input_token_limit": getattr(m, "input_token_limit", None),
            "output_token_limit": getattr(m, "output_token_limit", None),
        }

    if free_only:
        free_models = [m for m in gemini_text_models if "flash" in m.lower()]
        selected_list = free_models if free_models else gemini_text_models
    else:
        selected_list = gemini_text_models

    selected_list = sorted(set(selected_list), key=_model_sort_key)
    if not selected_list:
        return [], {}, "No compatible Gemini text-generation models were returned for this key."
    filtered_details = {name: model_details[name] for name in selected_list if name in model_details}
    return selected_list, filtered_details, None


def get_gemini_model(api_key: str, model_name: str) -> genai.GenerativeModel:
    """Configure Gemini with the active user's key and return a GenerativeModel."""
    genai.configure(api_key=api_key.strip())
    return genai.GenerativeModel(
        model_name=model_name or DEFAULT_MODEL_NAME,
        system_instruction=IRA_SYSTEM_INSTRUCTION,
    )


# ---------------------------------------------------------------------------
# Embeddings, PDF Parsing & RAG Pipeline
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading local embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load and cache SentenceTransformer once across Streamlit reruns."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


class SentenceTransformerEmbeddings:
    """Lightweight LangChain-compatible wrapper around SentenceTransformer."""

    def __init__(self, model: SentenceTransformer):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, query):
        return self.model.encode([query])[0].tolist()

    def __call__(self, text):
        return self.embed_query(text)


def get_embeddings() -> SentenceTransformerEmbeddings:
    """Return cached embedding wrapper."""
    return SentenceTransformerEmbeddings(load_embedding_model())


def extract_pdf_text(file_path: str) -> str:
    """Extract text safely from a PDF file."""
    reader = PdfReader(file_path)
    pages_text = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages_text)


def get_chunks(text: str) -> list[str]:
    """Split text into overlapping chunks optimized for MiniLM embeddings."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_text(text)


def get_vector_store(chunks: list[str]) -> FAISS:
    """Build an in-memory FAISS vector store from text chunks."""
    return FAISS.from_texts(chunks, get_embeddings())


def get_relevant_chunks(user_query: str, db: FAISS, k: int = 3) -> list[str]:
    """Retrieve top-k most semantically similar chunks from FAISS."""
    docs = db.similarity_search(user_query, k=k)
    return [doc.page_content for doc in docs] if docs else []


def bot_response(
    api_key: str,
    model_name: str,
    query: str,
    relevant_chunks: list[str],
    history: str,
) -> str:
    """Generate a RAG answer using manual Stuff prompting on Gemini."""
    context = "\n\n---\n\n".join(relevant_chunks) if relevant_chunks else "No relevant context found."
    prompt = f"""
Document Context:
{context}

Recent Conversation History:
{history or "None"}

User Question:
{query}

Instructions:
- Answer the user's question primarily using the Document Context above.
- If the context does not contain the answer, state that clearly before providing any helpful general knowledge.
- Be accurate, friendly, and conversational.
""".strip()

    model = get_gemini_model(api_key, model_name)
    response = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(temperature=0.68),
    )
    return response.text


def clear_user_processed_docs(user_id: int | None = None, file_name: str | None = None):
    """Remove cached processed PDF vector stores from session_state."""
    if user_id is None:
        keys = [k for k in st.session_state.keys() if k.startswith("processed_")]
    elif file_name:
        keys = [f"processed_{user_id}_{file_name}"]
    else:
        prefix = f"processed_{user_id}_"
        keys = [k for k in st.session_state.keys() if k.startswith(prefix)]

    for key in keys:
        st.session_state.pop(key, None)


def clear_all_caches():
    """Clear Streamlit resource/data caches and processed document vectors."""
    st.cache_resource.clear()
    st.cache_data.clear()
    clear_user_processed_docs()
    st.session_state.pop("available_models", None)
    st.session_state.pop("model_details", None)


# ---------------------------------------------------------------------------
# App Startup & Sidebar Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IRA - Your Intelligent Document Q&A Companion",
    page_icon="👩‍💻",
    layout="wide",
)

init_db()

if "messages" not in st.session_state:
    st.session_state.messages = {}

MENU_ITEMS = [
    "Landing Page",
    "Login/Signup",
    "Upload & Document Q&A",
    "Chat With IRA",
    "Document Manager",
]

with st.sidebar:
    if option_menu is not None:
        selected = option_menu(
            "Menu",
            MENU_ITEMS,
            icons=["house", "person-plus", "cloud-upload", "chat-dots-fill", "folder2-open"],
            menu_icon="mortarboard",
            default_index=0,
        )
    else:
        selected = st.radio("Menu", MENU_ITEMS)

    st.divider()

    if "user_id" in st.session_state:
        user_id = st.session_state["user_id"]
        st.success(f"Signed in as **{st.session_state['first_name']} {st.session_state['last_name']}**")

        saved_key = st.session_state.get("api_key", "")
        if saved_key:
            st.caption(f"API Key: `{mask_api_key(saved_key)}`")
        else:
            st.warning("API Key missing — add your Gemini key below.")

        with st.expander("🔑 Gemini API Key & Model", expanded=not bool(saved_key)):
            free_only = st.checkbox(
                "Free-tier models only (Flash / Flash-Lite)",
                value=st.session_state.get("free_models_only", True),
                key="free_models_only_checkbox",
                help="Google's models endpoint lists all enabled models; this filters to free-tier-friendly Flash models.",
            )
            st.session_state["free_models_only"] = free_only

            api_key_input = st.text_input(
                "Google Gemini API Key",
                value="",
                type="password",
                placeholder="Paste your AIza... key to save or update",
                key="sidebar_api_key_input",
            )

            col_save, col_clear = st.columns(2)
            with col_save:
                if st.button("Save & Fetch", use_container_width=True):
                    candidate_key = api_key_input.strip() or saved_key
                    if not candidate_key:
                        st.error("Enter an API key first.")
                    else:
                        with st.spinner("Validating key & fetching models..."):
                            models, details, err = fetch_available_models(candidate_key, free_only=free_only)
                        if err:
                            st.error(err)
                        else:
                            save_user_api_key(user_id, candidate_key)
                            st.session_state["api_key"] = candidate_key
                            st.session_state["available_models"] = models
                            st.session_state["model_details"] = details
                            if st.session_state.get("selected_model") not in models:
                                st.session_state["selected_model"] = models[0]
                                save_user_model(user_id, models[0])
                            st.success(f"Saved! Found {len(models)} model(s).")
                            st.rerun()

            with col_clear:
                if st.button("Remove Key", use_container_width=True, disabled=not bool(saved_key)):
                    save_user_api_key(user_id, "")
                    st.session_state["api_key"] = ""
                    st.session_state.pop("available_models", None)
                    st.session_state.pop("model_details", None)
                    st.info("API key removed.")
                    st.rerun()

            # Auto-fetch available models on login if key exists and not fetched yet
            if saved_key and "available_models" not in st.session_state:
                models, details, err = fetch_available_models(saved_key, free_only=free_only)
                if not err and models:
                    st.session_state["available_models"] = models
                    st.session_state["model_details"] = details
                else:
                    st.session_state["available_models"] = []
                    st.session_state["model_details"] = {}
                    if err:
                        st.caption(f"Model fetch notice: {err}")

            available_models = st.session_state.get("available_models", [])
            model_details = st.session_state.get("model_details", {})
            if available_models:
                current_model = st.session_state.get("selected_model", "")
                default_idx = (
                    available_models.index(current_model)
                    if current_model in available_models
                    else 0
                )
                chosen_model = st.selectbox(
                    "Active Model",
                    options=available_models,
                    index=default_idx,
                    key="model_selector_sidebar",
                )
                if chosen_model != current_model:
                    st.session_state["selected_model"] = chosen_model
                    save_user_model(user_id, chosen_model)

                info = model_details.get(chosen_model, {})
                in_lim = info.get("input_token_limit")
                out_lim = info.get("output_token_limit")
                if in_lim or out_lim:
                    in_txt = f"{in_lim:,}" if in_lim else "—"
                    out_txt = f"{out_lim:,}" if out_lim else "—"
                    st.caption(
                        f"{info.get('display_name', chosen_model)} · In: `{in_txt}` · Out: `{out_txt}` tokens"
                    )

                if st.button("↻ Refresh Models", use_container_width=True):
                    with st.spinner("Refreshing models..."):
                        models, details, err = fetch_available_models(saved_key, free_only=free_only)
                    if err:
                        st.error(err)
                    else:
                        st.session_state["available_models"] = models
                        st.session_state["model_details"] = details
                        st.success(f"Refreshed ({len(models)} models).")
                        st.rerun()

        col_cache, col_logout = st.columns(2)
        with col_cache:
            if st.button("🧹 Clear Cache", use_container_width=True):
                clear_all_caches()
                st.toast("Cache cleared!")
                st.rerun()
        with col_logout:
            if st.button("🚪 Logout", use_container_width=True):
                clear_user_processed_docs(user_id)
                st.session_state.clear()
                st.rerun()
    else:
        if st.button("🧹 Clear Cache", use_container_width=True):
            clear_all_caches()
            st.toast("Cache cleared!")
            st.rerun()


def require_login_and_key() -> tuple[int, str, str] | None:
    """Guard pages that require authentication and a configured Gemini API key."""
    if "user_id" not in st.session_state:
        st.warning("Please log in first to use this feature.")
        return None

    api_key = st.session_state.get("api_key", "").strip()
    if not api_key:
        st.warning(
            "Please add your **Google Gemini API Key** in the sidebar (**🔑 Gemini API Key & Model**) to start chatting."
        )
        return None

    available_models = st.session_state.get("available_models", [])
    model_name = st.session_state.get("selected_model") or (
        available_models[0] if available_models else DEFAULT_MODEL_NAME
    )
    return st.session_state["user_id"], api_key, model_name


# ---------------------------------------------------------------------------
# Page: Landing Page
# ---------------------------------------------------------------------------
if selected == "Landing Page":
    st.title("👩‍💻 IRA — Your Intelligent Document Q&A Companion")
    st.caption("AI-powered PDF analysis, local semantic embeddings, and context-aware Q&A")

    if "user_id" in st.session_state:
        uid = st.session_state["user_id"]
        user_files = get_user_files(uid)
        has_key = bool(st.session_state.get("api_key"))
        active_model = st.session_state.get("selected_model") or (
            st.session_state.get("available_models", [DEFAULT_MODEL_NAME])[0]
            if st.session_state.get("available_models")
            else "Not selected"
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            with st.container(border=True):
                st.metric("Signed In", st.session_state["first_name"])
        with m2:
            with st.container(border=True):
                st.metric("Uploaded PDFs", len(user_files))
        with m3:
            with st.container(border=True):
                st.metric("API Key", "Connected" if has_key else "Missing")
        with m4:
            with st.container(border=True):
                st.metric("Active Model", active_model if has_key else "—")
    else:
        st.warning("Go to **Login/Signup** in the sidebar to create an account or sign in.")

    st.subheader("How IRA Works")
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("#### 1. Account & BYOK")
            st.write(
                "Sign up or log in, then save your personal Google Gemini API key in the sidebar. Your key is saved per user in SQLite."
            )
    with col2:
        with st.container(border=True):
            st.markdown("#### 2. Live Free Models")
            st.write(
                "IRA queries Google's models endpoint with your key and lists available Gemini Flash models along with token limits."
            )
    with col3:
        with st.container(border=True):
            st.markdown("#### 3. Upload & Ask")
            st.write(
                "PDFs are split into overlapping chunks, indexed in FAISS with `all-MiniLM-L6-v2`, and answered with source chunks."
            )


# ---------------------------------------------------------------------------
# Page: Login / Signup
# ---------------------------------------------------------------------------
elif selected == "Login/Signup":
    st.header("Login / Signup")

    if "user_id" in st.session_state:
        st.info(
            f"Logged in as **{st.session_state['first_name']} {st.session_state['last_name']}**."
        )
        if st.session_state.get("api_key"):
            st.success(f"Saved Gemini API Key: `{mask_api_key(st.session_state['api_key'])}`")
        else:
            st.warning("No Gemini API key saved yet. Add it in the **🔑 Gemini API Key & Model** section in the sidebar.")

        if st.button("Log Out"):
            clear_user_processed_docs(st.session_state["user_id"])
            st.session_state.clear()
            st.success("Logged out successfully!")
            st.rerun()
    else:
        action = st.selectbox("Select an action", ["Login", "Signup"])

        if action == "Signup":
            st.subheader("Create an Account")
            first_name = st.text_input("First Name")
            last_name = st.text_input("Last Name")
            dob = st.date_input("Date of Birth")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")

            if st.button("Sign Up"):
                success, msg = sign_up(first_name, last_name, dob, email, password)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)

        elif action == "Login":
            st.subheader("Log In")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")

            if st.button("Login"):
                user = login(email, password)
                if user:
                    uid = user["user_id"]
                    st.session_state["user_id"] = uid
                    st.session_state["first_name"] = user["first_name"]
                    st.session_state["last_name"] = user["last_name"]
                    st.session_state["api_key"] = user["api_key"]
                    st.session_state["selected_model"] = user["selected_model"]
                    st.session_state.pop("available_models", None)
                    st.session_state.pop("model_details", None)
                    if uid not in st.session_state.messages:
                        st.session_state.messages[uid] = []
                    st.success(f"Logged in as {user['first_name']} {user['last_name']}!")
                    st.rerun()
                else:
                    st.error("Invalid email or password. Please check your credentials and try again.")


# ---------------------------------------------------------------------------
# Page: General Chat With IRA
# ---------------------------------------------------------------------------
elif selected == "Chat With IRA":
    st.header("Chat With IRA")
    auth = require_login_and_key()

    if auth:
        user_id, api_key, model_name = auth
        st.caption(f"Welcome, **{st.session_state['first_name']}** · Model: `{model_name}`")

        chat_history = st.session_state.messages.get(user_id, [])
        for message in chat_history:
            st.chat_message(message["role"]).markdown(message["content"])

        user_question = st.chat_input("Ask IRA anything...")
        if user_question:
            st.chat_message("user").markdown(user_question)

            gemini_history = [
                {
                    "role": "user" if msg["role"] == "user" else "model",
                    "parts": [msg["content"]],
                }
                for msg in chat_history
            ]

            with st.spinner("Thinking..."):
                try:
                    model = get_gemini_model(api_key, model_name)
                    chat_bot = model.start_chat(history=gemini_history)
                    response = chat_bot.send_message(user_question)
                    answer_text = response.text

                    chat_history.append({"role": "user", "content": user_question})
                    chat_history.append({"role": "assistant", "content": answer_text})
                    st.session_state.messages[user_id] = chat_history
                    st.chat_message("assistant").markdown(answer_text)
                except Exception as exc:
                    st.error(f"Gemini API error: {exc}")


# ---------------------------------------------------------------------------
# Page: Upload & Document Q&A (RAG)
# ---------------------------------------------------------------------------
elif selected == "Upload & Document Q&A":
    st.header("Upload & Document Q&A")

    if "user_id" not in st.session_state:
        st.warning("Please log in to upload and analyze documents.")
    else:
        user_id = st.session_state["user_id"]
        with st.expander("Choose mode", expanded=True):
            choice = st.radio(
                label="Select an option",
                options=["Upload Document", "Ask IRA About Document"],
            )

        if choice == "Upload Document":
            uploaded_file = st.file_uploader("Upload a text-based PDF", type=["pdf"])
            if uploaded_file:
                file_name = os.path.basename(uploaded_file.name)
                os.makedirs(UPLOAD_DIR, exist_ok=True)
                target_path = os.path.join(UPLOAD_DIR, f"{user_id}_{file_name}")

                if st.button("Save File"):
                    with open(target_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    save_file(user_id, file_name, target_path)
                    clear_user_processed_docs(user_id, file_name)
                    st.success(f"Saved `{file_name}` successfully.")
                    st.rerun()

            st.subheader("Your Uploaded Files")
            files = get_user_files(user_id)
            if files:
                for file_name, file_path in files:
                    col_name, col_del = st.columns([4, 1])
                    with col_name:
                        st.markdown(f"📄 **{file_name}**")
                    with col_del:
                        if st.button("Delete", key=f"upload_del_{file_name}"):
                            delete_file(user_id, file_name)
                            clear_user_processed_docs(user_id, file_name)
                            if os.path.exists(file_path):
                                os.remove(file_path)
                            st.success(f"Deleted `{file_name}`.")
                            st.rerun()

                st.subheader("Document Content Preview")
                selected_preview = st.selectbox(
                    "Select a file to preview",
                    options=[name for name, _ in files],
                    key="upload_preview_select",
                )
                preview_path = dict(files).get(selected_preview)
                if preview_path and st.button("View Content", key="upload_view_btn"):
                    if not os.path.exists(preview_path):
                        st.error("File not found on disk. Please re-upload it.")
                    else:
                        with st.spinner("Extracting PDF text..."):
                            try:
                                text = extract_pdf_text(preview_path)
                                if not text.strip():
                                    st.warning("No extractable text found (PDF may be scanned images).")
                                else:
                                    st.text_area("Extracted Text", text, height=250)
                            except Exception as exc:
                                st.error(f"Error reading PDF: {exc}")
            else:
                st.info("No documents uploaded yet.")

        elif choice == "Ask IRA About Document":
            auth = require_login_and_key()
            if auth:
                user_id, api_key, model_name = auth
                files = get_user_files(user_id)

                if not files:
                    st.warning("Please upload a document first.")
                else:
                    file_map = dict(files)
                    left_col, right_col = st.columns([1, 2], gap="large")

                    with left_col:
                        with st.container(border=True):
                            st.subheader("📄 Document")
                            selected_file = st.selectbox(
                                "Choose a document:",
                                options=list(file_map.keys()),
                                key="rag_file_select",
                            )
                            file_path = file_map[selected_file]
                            processed_key = f"processed_{user_id}_{selected_file}"

                            if processed_key not in st.session_state:
                                if not os.path.exists(file_path):
                                    st.error(f"File `{selected_file}` not found on disk. Please upload it again.")
                                    st.stop()
                                if os.path.getsize(file_path) == 0:
                                    st.error(f"File `{selected_file}` is empty.")
                                    st.stop()

                                with st.spinner("Reading PDF & building FAISS index..."):
                                    try:
                                        full_text = extract_pdf_text(file_path)
                                        if not full_text.strip():
                                            st.error("No extractable text found in this PDF (scanned PDFs are not supported).")
                                            st.stop()
                                        text_chunks = get_chunks(full_text)
                                        vector_db = get_vector_store(text_chunks)
                                        st.session_state[processed_key] = {
                                            "text": full_text,
                                            "chunks_count": len(text_chunks),
                                            "vector_db": vector_db,
                                        }
                                    except Exception as exc:
                                        st.error(f"Error processing PDF: {exc}")
                                        st.stop()

                            doc_data = st.session_state[processed_key]
                            c1, c2 = st.columns(2)
                            c1.metric("Chunks", doc_data["chunks_count"])
                            c2.metric("Characters", f"{len(doc_data['text']):,}")
                            st.caption(f"Model: `{model_name}`")

                            chat_key = f"chat_{user_id}_{selected_file}"
                            if chat_key not in st.session_state:
                                st.session_state[chat_key] = []

                            st.divider()
                            st.caption("Quick Starter Prompts")
                            starter_prompt = None
                            for label, prompt_text in [
                                ("Summarize document", "Summarize the main points of this document."),
                                ("Key takeaways", "What are the key takeaways from this document?"),
                                ("Important terms", "List and explain the important terms or concepts in this document."),
                            ]:
                                if st.button(label, key=f"starter_{selected_file}_{label}", use_container_width=True):
                                    starter_prompt = prompt_text

                            if st.button(
                                "Clear Document Chat",
                                key=f"clear_chat_{selected_file}",
                                use_container_width=True,
                                disabled=not bool(st.session_state[chat_key]),
                            ):
                                st.session_state[chat_key] = []
                                st.rerun()

                    with right_col:
                        st.subheader(f"💬 Q&A: {selected_file}")
                        chat_box = st.container(height=440, border=True)
                        with chat_box:
                            if not st.session_state[chat_key]:
                                st.info("Ask a question below or pick a starter prompt on the left.")
                            for message in st.session_state[chat_key]:
                                role_label = "You" if message["role"] == "user" else "IRA"
                                with st.chat_message(message["role"]):
                                    st.markdown(f"**{role_label}:** {message['content']}")
                                    if message.get("sources"):
                                        with st.expander("View retrieved context"):
                                            for idx, chunk in enumerate(message["sources"], start=1):
                                                st.markdown(f"**Chunk {idx}:**\n\n{chunk}")

                        typed_question = st.chat_input(f"Ask a question about {selected_file}...")
                        user_question = typed_question or starter_prompt

                        if user_question:
                            with chat_box:
                                st.chat_message("user").markdown(f"**You:** {user_question}")
                                with st.spinner("Searching document & generating answer..."):
                                    try:
                                        vector_db = doc_data["vector_db"]
                                        relevant_chunks = get_relevant_chunks(user_question, vector_db, k=3)

                                        prior_messages = st.session_state[chat_key][-4:]
                                        history_text = "\n".join(
                                            f"{m['role']}: {m['content']}" for m in prior_messages
                                        )

                                        bot_answer = bot_response(
                                            api_key=api_key,
                                            model_name=model_name,
                                            query=user_question,
                                            relevant_chunks=relevant_chunks,
                                            history=history_text,
                                        )

                                        st.session_state[chat_key].append(
                                            {"role": "user", "content": user_question}
                                        )
                                        st.session_state[chat_key].append(
                                            {
                                                "role": "assistant",
                                                "content": bot_answer,
                                                "sources": relevant_chunks,
                                            }
                                        )

                                        with st.chat_message("assistant"):
                                            st.markdown(f"**IRA:** {bot_answer}")
                                            if relevant_chunks:
                                                with st.expander("View retrieved context"):
                                                    for idx, chunk in enumerate(relevant_chunks, start=1):
                                                        st.markdown(f"**Chunk {idx}:**\n\n{chunk}")
                                    except Exception as exc:
                                        st.error(f"Error generating answer: {exc}")


# ---------------------------------------------------------------------------
# Page: Document Manager
# ---------------------------------------------------------------------------
elif selected == "Document Manager":
    st.header("Document Manager")

    if "user_id" not in st.session_state:
        st.warning("Please log in to manage your documents.")
    else:
        user_id = st.session_state["user_id"]
        files = get_user_files(user_id)

        if files:
            st.subheader("Your Uploaded Documents")
            for file_name, file_path in files:
                with st.expander(f"📄 {file_name}"):
                    col1, col2, col3 = st.columns([2, 1, 1])

                    with col1:
                        st.write(f"**File:** {file_name}")
                        st.write(f"**Path:** `{file_path}`")
                        st.write(
                            f"**Status:** {'Available' if os.path.exists(file_path) else 'Missing on disk'}"
                        )

                    with col2:
                        if st.button("View", key=f"mgr_view_{file_name}"):
                            if not os.path.exists(file_path):
                                st.error("File not found on disk.")
                            else:
                                try:
                                    text = extract_pdf_text(file_path)
                                    st.text_area(
                                        "Content:",
                                        text or "(No extractable text)",
                                        height=200,
                                        key=f"mgr_text_{file_name}",
                                    )
                                except Exception as exc:
                                    st.error(f"Error reading file: {exc}")

                    with col3:
                        if st.button("Delete", key=f"mgr_delete_{file_name}"):
                            delete_file(user_id, file_name)
                            clear_user_processed_docs(user_id, file_name)
                            if os.path.exists(file_path):
                                os.remove(file_path)
                            st.success(f"File `{file_name}` deleted.")
                            st.rerun()
        else:
            st.info("No documents uploaded yet. Go to **Upload & Document Q&A** to add files.")
