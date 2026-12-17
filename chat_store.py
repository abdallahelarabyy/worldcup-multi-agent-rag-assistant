"""
Chat history - saves every chat as a JSON file in chats/ so it can be reopened later.

Each file holds:
  - turns   : what the chat page shows (questions, answers, and the sources behind each answer)
  - memory  : what the assistant remembers (messages + summary), so follow-up
              questions still work after the chat is reopened
"""
import json
import uuid
from datetime import datetime

import config


def new_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def _path(chat_id: str):
    return config.CHATS_DIR / f"{chat_id}.json"


def save_chat(chat_id: str, turns: list, memory_mode: str, memory: dict) -> None:
    config.CHATS_DIR.mkdir(exist_ok=True)
    path = _path(chat_id)
    now = datetime.now().isoformat(timespec="seconds")
    created = json.loads(path.read_text("utf-8"))["created"] if path.exists() else now
    first_question = next(t["content"] for t in turns if t["role"] == "user")
    data = {"id": chat_id, "title": first_question[:60], "created": created, "updated": now,
            "memory_mode": memory_mode, "turns": turns, "memory": memory}
    tmp = path.with_suffix(".tmp")            # write then rename, so a crash never leaves half a file
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(path)


def list_chats() -> list[dict]:
    """All saved chats, newest first (title, date and number of questions only)."""
    if not config.CHATS_DIR.exists():
        return []
    chats = []
    for path in config.CHATS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text("utf-8"))
            chats.append({"id": data["id"], "title": data["title"],
                          "updated": datetime.fromisoformat(data["updated"]),
                          "questions": sum(t["role"] == "user" for t in data["turns"])})
        except (OSError, ValueError, KeyError):
            continue                           # skip a damaged file instead of breaking the page
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def load_chat(chat_id: str) -> dict:
    return json.loads(_path(chat_id).read_text("utf-8"))


def delete_chat(chat_id: str) -> None:
    _path(chat_id).unlink(missing_ok=True)
