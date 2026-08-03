import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama


load_dotenv()

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("CHAT_DB_PATH", APP_DIR / "conversations.db"))
DEFAULT_SYSTEM_PROMPT = "Tu es un assistant IA utile et concis."                  
DEFAULT_TITLE = "Nouvelle conversation"
TOKEN_ENCODING = tiktoken.get_encoding("cl100k_base")
DB_LOCK = threading.RLock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect_db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DB_LOCK, connect_db() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);
            """
        )


def create_conversation() -> str:
    conversation_id = str(uuid.uuid4())
    now = utc_now()
    with DB_LOCK, connect_db() as db:
        db.execute(
            """INSERT INTO conversations
               (id, title, system_prompt, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (conversation_id, DEFAULT_TITLE, DEFAULT_SYSTEM_PROMPT, now, now),
        )
    return conversation_id


def ensure_conversation(conversation_id: str | None) -> str:
    if conversation_id:
        with DB_LOCK, connect_db() as db:
            exists = db.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        if exists:
            return conversation_id
    return create_conversation()


def conversation_choices() -> list[tuple[str, str]]:
    with DB_LOCK, connect_db() as db:
        rows = db.execute(
            "SELECT id, title FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [(row["title"], row["id"]) for row in rows]


def get_conversation(conversation_id: str) -> sqlite3.Row | None:
    with DB_LOCK, connect_db() as db:
        return db.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()


def get_messages(conversation_id: str) -> list[dict[str, str]]:
    with DB_LOCK, connect_db() as db:
        rows = db.execute(
            """SELECT role, content FROM messages
               WHERE conversation_id = ? ORDER BY id""",
            (conversation_id,),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def add_message(conversation_id: str, role: str, content: str) -> None:
    now = utc_now()
    with DB_LOCK, connect_db() as db:
        db.execute(
            """INSERT INTO messages (conversation_id, role, content, created_at)
               VALUES (?, ?, ?, ?)""",
            (conversation_id, role, content, now),
        )
        db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )


def save_system_prompt(conversation_id: str, system_prompt: str) -> None:
    prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    with DB_LOCK, connect_db() as db:
        db.execute(
            """UPDATE conversations SET system_prompt = ?, updated_at = ?
               WHERE id = ?""",
            (prompt, utc_now(), conversation_id),
        )


def maybe_set_title(conversation_id: str, first_message: str) -> None:
    title = " ".join(first_message.split())[:48]
    if len(first_message.strip()) > 48:
        title += "…"
    with DB_LOCK, connect_db() as db:
        db.execute(
            """UPDATE conversations SET title = ?, updated_at = ?
               WHERE id = ? AND title = ?""",
            (title or DEFAULT_TITLE, utc_now(), conversation_id, DEFAULT_TITLE),
        )


def delete_conversation(conversation_id: str | None) -> str:
    if conversation_id:
        with DB_LOCK, connect_db() as db:
            db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    choices = conversation_choices()
    return choices[0][1] if choices else create_conversation()


def token_count(text: str) -> int:
    return len(TOKEN_ENCODING.encode(text or ""))


def estimate_request_tokens(
    system_prompt: str, history: list[dict[str, str]], draft: str
) -> tuple[int, int]:
    draft_tokens = token_count(draft)
    contents = [system_prompt] + [item["content"] for item in history] + [draft]
    # Approximation : contenu encodé + petite surcharge structurelle par message.
    total = sum(token_count(content) for content in contents) + 4 * len(contents) + 2
    return draft_tokens, total


def token_label(draft: str, conversation_id: str | None, system_prompt: str) -> str:
    if not conversation_id:
        return "**Tokens :** 0 dans le message · 0 estimés au total"
    history = get_messages(conversation_id)
    draft_tokens, total = estimate_request_tokens(system_prompt, history, draft)
    return (
        f"**Tokens :** {draft_tokens} dans le message · "
        f"{total} estimés au total (prompt + historique + message)"
    )


def build_llm():
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError(
            "GROQ_API_KEY est absente. Ajoutez-la au fichier .env avant de démarrer."
        )
    groq = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=float(os.getenv("TEMPERATURE", "0")),
        api_key=groq_key,
    )
    ollama = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:latest"),
        temperature=float(os.getenv("TEMPERATURE", "0")),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return groq.with_fallbacks([ollama])


def to_langchain_messages(
    system_prompt: str, history: list[dict[str, str]], message: str
) -> list:
    result = [SystemMessage(content=system_prompt)]
    for item in history:
        cls = HumanMessage if item["role"] == "user" else AIMessage
        result.append(cls(content=item["content"]))
    result.append(HumanMessage(content=message))
    return result


def chunk_text(chunk) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def predict(message: str, conversation_id: str | None, system_prompt: str):
    clean_message = message.strip()
    if not clean_message:
        raise gr.Error("Écrivez un message avant de l’envoyer.")

    conversation_id = ensure_conversation(conversation_id)
    prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    save_system_prompt(conversation_id, prompt)
    persisted_history = get_messages(conversation_id)
    langchain_messages = to_langchain_messages(prompt, persisted_history, clean_message)

    add_message(conversation_id, "user", clean_message)
    maybe_set_title(conversation_id, clean_message)
    visible_history = persisted_history + [{"role": "user", "content": clean_message}]
    partial_response = ""

    try:
        for chunk in build_llm().stream(langchain_messages):
            partial_response += chunk_text(chunk)
            streamed = visible_history + [
                {"role": "assistant", "content": partial_response}
            ]
            yield streamed, token_label("", conversation_id, prompt)
    except Exception as exc:
        error_text = f"Erreur lors de la génération : {exc}"
        yield visible_history + [
            {"role": "assistant", "content": error_text}
        ], token_label("", conversation_id, prompt)
        return

    if partial_response:
        add_message(conversation_id, "assistant", partial_response)


def initialize_ui():
    choices = conversation_choices()
    conversation_id = choices[0][1] if choices else create_conversation()
    choices = conversation_choices()
    row = get_conversation(conversation_id)
    prompt = row["system_prompt"] if row else DEFAULT_SYSTEM_PROMPT
    return (
        gr.update(choices=choices, value=conversation_id),
        conversation_id,
        get_messages(conversation_id),
        prompt,
        token_label("", conversation_id, prompt),
        "",
    )


def new_conversation_ui():
    conversation_id = create_conversation()
    return (
        gr.update(choices=conversation_choices(), value=conversation_id),
        conversation_id,
        [],
        DEFAULT_SYSTEM_PROMPT,
        token_label("", conversation_id, DEFAULT_SYSTEM_PROMPT),
        "Nouvelle conversation créée.",
    )


def load_conversation_ui(conversation_id: str | None):
    conversation_id = ensure_conversation(conversation_id)
    row = get_conversation(conversation_id)
    prompt = row["system_prompt"] if row else DEFAULT_SYSTEM_PROMPT
    return (
        conversation_id,
        get_messages(conversation_id),
        prompt,
        token_label("", conversation_id, prompt),
        "Conversation chargée.",
    )


def delete_conversation_ui(conversation_id: str | None):
    next_id = delete_conversation(conversation_id)
    row = get_conversation(next_id)
    prompt = row["system_prompt"] if row else DEFAULT_SYSTEM_PROMPT
    return (
        gr.update(choices=conversation_choices(), value=next_id),
        next_id,
        get_messages(next_id),
        prompt,
        token_label("", next_id, prompt),
        "Conversation supprimée.",
    )


def save_prompt_ui(conversation_id: str | None, system_prompt: str):
    conversation_id = ensure_conversation(conversation_id)
    prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    save_system_prompt(conversation_id, prompt)
    return prompt, token_label("", conversation_id, prompt), "Prompt système enregistré."


def refresh_conversation_list(conversation_id: str):
    return gr.update(choices=conversation_choices(), value=conversation_id)


init_db()

with gr.Blocks(title="Chatbot multi-conversations") as demo:
    current_conversation_id = gr.State()

    gr.Markdown("# 🤖 Chatbot multi-conversations")

    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            conversation_selector = gr.Dropdown(
                label="Conversations", choices=[], interactive=True
            )
            with gr.Row():
                new_conversation_btn = gr.Button("➕ Nouvelle", variant="primary")
                delete_conversation_btn = gr.Button("🗑️ Supprimer", variant="stop")
            status = gr.Markdown("")

        with gr.Column(scale=4):
            with gr.Accordion("⚙️ Prompt système", open=False):
                system_prompt_input = gr.Textbox(
                    value=DEFAULT_SYSTEM_PROMPT,
                    label="Prompt système de cette conversation",
                    lines=3,
                )
                with gr.Row():
                    save_prompt_btn = gr.Button("💾 Enregistrer le prompt")
                    reset_prompt_btn = gr.Button("🔄 Valeur par défaut")

            chatbot_component = gr.Chatbot(
                label="Conversation", height=520
            )
            token_info = gr.Markdown(
                "**Tokens :** 0 dans le message · 0 estimés au total"
            )
            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="Tapez votre message ici…",
                    show_label=False,
                    lines=2,
                    max_lines=8,
                    scale=8,
                )
                submit_btn = gr.Button("Envoyer", variant="primary", scale=1)

    demo.load(
        initialize_ui,
        outputs=[
            conversation_selector,
            current_conversation_id,
            chatbot_component,
            system_prompt_input,
            token_info,
            status,
        ],
    )

    new_conversation_btn.click(
        new_conversation_ui,
        outputs=[
            conversation_selector,
            current_conversation_id,
            chatbot_component,
            system_prompt_input,
            token_info,
            status,
        ],
    )

    conversation_selector.change(
        load_conversation_ui,
        inputs=[conversation_selector],
        outputs=[
            current_conversation_id,
            chatbot_component,
            system_prompt_input,
            token_info,
            status,
        ],
    )

    delete_conversation_btn.click(
        delete_conversation_ui,
        inputs=[current_conversation_id],
        outputs=[
            conversation_selector,
            current_conversation_id,
            chatbot_component,
            system_prompt_input,
            token_info,
            status,
        ],
    )

    save_prompt_btn.click(
        save_prompt_ui,
        inputs=[current_conversation_id, system_prompt_input],
        outputs=[system_prompt_input, token_info, status],
    )

    reset_prompt_btn.click(
        lambda conversation_id: save_prompt_ui(conversation_id, DEFAULT_SYSTEM_PROMPT),
        inputs=[current_conversation_id],
        outputs=[system_prompt_input, token_info, status],
    )

    user_input.input(
        token_label,
        inputs=[user_input, current_conversation_id, system_prompt_input],
        outputs=[token_info],
        show_progress="hidden",
    )

    def bind_send(trigger):
        return trigger(
            predict,
            inputs=[user_input, current_conversation_id, system_prompt_input],
            outputs=[chatbot_component, token_info],
        ).then(lambda: "", outputs=[user_input]).then(
            refresh_conversation_list,
            inputs=[current_conversation_id],
            outputs=[conversation_selector],
        )

    bind_send(submit_btn.click)
    bind_send(user_input.submit)


if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
