"""
Revien Letta Importer — a Letta Agent File (.af) into ImportUnits, ready for
revien.importers.base.run_import.

Letta is the one tool here with a real export file. Two layouts exist, and
both are read (letta 0.16.8's own schema, and the sample files it ships):

    current  {"agents": [{name, block_ids, messages, ...}], "blocks": [...],
             "files": [...], ...}
    legacy   one agent at the top level: {name, created_at, core_memory: [...],
             messages: [...], version, ...}

An .af does NOT hold archival memory, and the current layout holds only the
messages still in the agent's context. Archival memory comes in as a second
file: the JSON list that Letta's own passages listing returns
([{id, text, created_at, tags, ...}]); this importer reads that too.

What becomes what:

    memory block  one unit, its value verbatim.
    messages      one unit per TURN: what the user said and the answer to it.
                  Not one per history: a later export has lost its oldest
                  messages, and refreshing one big unit with it would drop
                  them here too.
    summary       Letta's own note on messages it no longer holds: one unit,
                  because nothing else in the file tells of them.
    passage       one unit.

Left out: system prompts, tool calls and results, heartbeat and login events,
Letta's scripted first message, and the agent's private reasoning.

Identity. Ids inside an .af ("block-0", "message-3") are numbered per file, so
they name nothing across two exports. A block is known by its agent and label,
a turn by its agent and the time of its first message. An agent is known by
its name (a legacy file adds when it was created), so two different agents
with ONE name would refresh each other's blocks: file one of them under
another name with ``agent`` (--agent).
"""

import hashlib
import json
from typing import Any, Dict, Iterator, List, Optional, Tuple

from revien.importers.base import (
    ImportUnit, error_unit, load_json, parse_iso_timestamp, render_turns,
    slugify, warn)

# Said by Letta's startup script, not by the agent (letta/constants.py).
_BOOT_TEXTS = {
    "Boot sequence complete. Persona activated.",
    "Bootup sequence complete. Persona activated. Testing messaging functionality.",
    "*inner thoughts* Still waiting on the user. Sending a message with function.",
}
_SUMMARY_MARK = "The following is a summary of the previous"
# A block up to this long is recalled whole, as one claim. A longer one (a
# persona of several pages) is a document: its text is stored and searched
# like any other, and does not fill a recall by itself.
_CLAIM_CHARS = 2000
_USER, _ASSISTANT, _SUMMARY = "user", "assistant", "summary"


def _content_text(message: Dict) -> str:
    """The text parts of a message; reasoning, images and tool parts are not
    text."""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    return "\n".join(
        part["text"].strip() for part in content or []
        if isinstance(part, dict) and part.get("type") == "text"
        and isinstance(part.get("text"), str) and part["text"].strip())


def _user_words(text: str) -> Tuple[str, str]:
    """(kind, words) of a user-role message. Letta wraps what the user typed
    in a small JSON envelope, and sends its own events the same way."""
    try:
        packed = json.loads(text)
    except ValueError:
        return _USER, text
    if not isinstance(packed, dict) or "type" not in packed:
        return _USER, text
    inner = packed.get("message")
    inner = inner.strip() if isinstance(inner, str) else ""
    if packed["type"] == "user_message":
        return _USER, inner
    if packed["type"] == "system_alert" and _SUMMARY_MARK in inner:
        return _SUMMARY, inner
    if packed["type"] in ("system_alert", "heartbeat", "login"):
        return _USER, ""
    return _USER, text  # JSON the user typed themselves


def _assistant_words(message: Dict, text_is_reply: bool) -> str:
    """What the agent said to the user. MemGPT-style agents answer through a
    ``send_message`` tool call, and the text beside a tool call is their
    private reasoning; for the newer kind the text is the answer."""
    text = _content_text(message)
    if text in _BOOT_TEXTS:
        return ""
    calls = [c.get("function") or {} for c in message.get("tool_calls") or []
             if isinstance(c, dict)]
    said = []
    for call in calls:
        if call.get("name") != "send_message":
            continue
        try:
            words = json.loads(call.get("arguments") or "{}").get("message")
        except (ValueError, AttributeError):
            continue
        if isinstance(words, str) and words.strip():
            said.append(words.strip())
    if said:
        return "\n".join(said)
    return text if text_is_reply or not calls else ""


def _words(message: Dict, text_is_reply: bool) -> Tuple[str, str]:
    role = message.get("role")
    if role == "user":
        return _user_words(_content_text(message))
    if role in ("assistant", "approval"):  # approval: an answer that also asks to run a tool
        return _ASSISTANT, _assistant_words(message, text_is_reply)
    return "", ""


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _agent_units(agent: Dict, blocks: List[Dict], key: str,
                 exported_at: Optional[str]) -> Iterator[ImportUnit]:
    name = str(agent.get("name") or "agent")
    about = {"agent": name}

    seen_labels = set()
    for index, block in enumerate(blocks):
        try:
            label = str(block.get("label") or "block")
            slug = slugify(label)
            if slug in seen_labels:
                slug = f"{slug}-{_digest(block.get('value') or '')}"
            seen_labels.add(slug)
            source_id = f"letta:block:{key}:{slug}"
            yield ImportUnit(
                source_id=source_id, ingest_key=source_id,
                content=(block.get("value") or "").strip(),
                content_type="note",
                # Only a legacy file dates its blocks. Otherwise the date is
                # unknown and stays so; exported_at bounds it.
                timestamp=(parse_iso_timestamp(block.get("updated_at"))
                           or parse_iso_timestamp(block.get("created_at"))),
                timestamp_source="import",
                is_claim=len(block.get("value") or "") <= _CLAIM_CHARS,
                origin_runtime="letta", session_key=key,
                metadata={**about, "kind": "memory block", "label": label,
                          **({"description": block["description"]}
                             if block.get("description") else {}),
                          **({"exported_at": exported_at} if exported_at else {})})
        except Exception as exc:  # noqa: BLE001 - one bad block must not kill the batch
            yield error_unit(f"letta:block:error:{key}:{index}", "letta", "note", exc)

    text_is_reply = agent.get("agent_type") == "letta_v1_agent"
    spoken: List[Tuple[Any, str, str]] = []  # (time, kind, words)
    for index, message in enumerate(agent.get("messages") or []):
        try:
            kind, words = _words(message, text_is_reply)
            if words:
                spoken.append(
                    (parse_iso_timestamp(message.get("created_at")), kind, words))
        except Exception as exc:  # noqa: BLE001 - one bad message must not kill the batch
            yield error_unit(f"letta:message:error:{key}:{index}", "letta",
                             "conversation", exc)
    # The current layout appends messages it had to look up separately, so
    # file order is not always the order they were said in.
    if all(at is not None for at, _, _ in spoken):
        spoken.sort(key=lambda s: s[0])

    turns: List[List[Tuple[Any, str, str]]] = []
    for item in spoken:
        if item[1] == _SUMMARY:
            yield _message_unit([item], key, about)
        elif item[1] == _USER or not turns:
            turns.append([item])
        else:
            turns[-1].append(item)
    for turn in turns:
        yield _message_unit(turn, key, about)


def _message_unit(turn: List[Tuple[Any, str, str]], key: str,
                  about: Dict) -> ImportUnit:
    at, kind, first = turn[0]
    summary = kind == _SUMMARY
    content = first if summary else render_turns([(k, w) for _, k, w in turn])
    stamp = at.isoformat() if at is not None else _digest(first)
    source_id = f"letta:{'summary' if summary else 'turn'}:{key}:{stamp}"
    return ImportUnit(
        source_id=source_id, ingest_key=source_id, content=content,
        content_type="note" if summary else "conversation",
        timestamp=at, timestamp_source="import" if summary else "content",
        origin_runtime="letta", session_key=key,
        metadata={**about, "kind": "summary" if summary else "messages",
                  "messages": len(turn)})


def _passage_units(passages: List[Any], agent: Optional[str]) -> Iterator[ImportUnit]:
    for index, passage in enumerate(passages):
        try:
            text = passage["text"]
            if passage.get("is_deleted"):
                text = ""
            source_id = f"letta:passage:{passage.get('id') or _digest(text)}"
            yield ImportUnit(
                source_id=source_id, ingest_key=source_id, content=text.strip(),
                content_type="note",
                timestamp=parse_iso_timestamp(passage.get("created_at")),
                timestamp_source="import", is_claim=True, origin_runtime="letta",
                session_key=slugify(agent) if agent else None,
                metadata={"kind": "archival passage", **{
                    k: v for k, v in (
                        ("agent", agent), ("tags", passage.get("tags")),
                        ("archive_id", passage.get("archive_id")),
                        ("file_name", passage.get("file_name")),
                        ("metadata", passage.get("metadata"))) if v}})
        except Exception as exc:  # noqa: BLE001 - one bad passage must not kill the batch
            yield error_unit(f"letta:passage:error:{index}", "letta", "note", exc)


def iter_units(path: str, agent: Optional[str] = None) -> Iterator[ImportUnit]:
    """The units of an agent file, or of a saved passages list.

    ``agent``: file the agent under this name instead of its own (see the
    module docstring). Refused for a file of several agents."""
    data = load_json(path)
    if isinstance(data, list):
        if data and not any(isinstance(p, dict) and isinstance(p.get("text"), str)
                            for p in data):
            raise ValueError(f"{path}: a list, but not of Letta passages "
                             "(no entry has a \"text\").")
        yield from _passage_units(data, agent)
        return
    legacy = isinstance(data, dict) and isinstance(data.get("core_memory"), list)
    if not legacy and not (isinstance(data, dict) and isinstance(data.get("agents"), list)):
        raise ValueError(
            f"{path}: not a Letta agent file (no \"agents\" and no "
            "\"core_memory\"), nor a list of passages.")

    agents = [data] if legacy else data["agents"]
    if agent and len(agents) != 1:
        raise ValueError(f"{path}: --agent names one agent, and this file "
                         f"holds {len(agents)}.")
    shared = {} if legacy else {
        str(b.get("id")): b for b in data.get("blocks") or [] if isinstance(b, dict)}
    files = 0 if legacy else len(data.get("files") or [])
    if files:
        warn(f"{path}: {files} attached file(s) were left out; only the "
             "agent's own memory and messages are imported.")

    taken_keys, taken_blocks = set(), set()
    for index, one in enumerate(agents):
        try:
            key = slugify(agent or str(one.get("name") or "agent"))
            if legacy and not agent and one.get("created_at"):
                key = f"{key}-{_digest(str(one['created_at']))}"
            if key in taken_keys:  # two agents of one name in one file
                key = f"{key}-{index}"
            taken_keys.add(key)
            if legacy:
                blocks = [b for b in one["core_memory"] if isinstance(b, dict)]
            else:
                # A block shared by several agents is one memory.
                ids = [str(i) for i in one.get("block_ids") or []
                       if str(i) in shared and str(i) not in taken_blocks]
                taken_blocks.update(ids)
                blocks = [shared[i] for i in ids]
            units = _agent_units(one, blocks, key, None if legacy else data.get("created_at"))
        except Exception as exc:  # noqa: BLE001 - one bad agent must not kill the batch
            yield error_unit(f"letta:agent:error:{index}", "letta", "note", exc)
            continue
        yield from units
