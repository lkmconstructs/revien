"""What recall may show, set by whoever runs Revien and not by who recalls.

``full`` (the default) is recall as it always was. ``facts_only`` answers with
what is current and leaves out how it came to be: no superseded statement, no
side of an open contradiction, no conflict marker, no original conversation,
and nothing that tells the assistant off (docs/RECALL_POLICY.md).

The policy is kept in the database, so every process that opens it follows it,
whichever way it came in. ``REVIEN_RECALL_MODE=facts_only`` puts one process
under it as well, for a database that several clients share. The environment
can only tighten: it never turns off what the database says.

What is held back stays stored and can be looked at, with the owner's token. A
token is shown once, when it is made, and only its hash is kept, so nothing an
assistant's connection can read holds it.
"""

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

FULL, FACTS_ONLY = "full", "facts_only"
MODES = (FULL, FACTS_ONLY)
_KEY = "recall_policy"
ENV_MODE, ENV_TOKEN = "REVIEN_RECALL_MODE", "REVIEN_OWNER_TOKEN"

MESSAGE = ("This memory answers with current facts only. Its history, the "
           "original conversations and a review need the owner's token.")


class OwnerOnly(PermissionError):
    """Asked for something only the owner may see, without their token."""

    def __init__(self, message: str = MESSAGE):
        super().__init__(message)


@dataclass(frozen=True)
class RecallPolicy:
    mode: str = FULL
    owner_hash: str = ""
    #: What the assistant and the person are called in stored notes.
    assistant_names: Tuple[str, ...] = ()
    person_names: Tuple[str, ...] = ()

    @property
    def facts_only(self) -> bool:
        return self.mode == FACTS_ONLY


def _hash(token: str) -> str:
    return hashlib.sha256(token.strip().encode()).hexdigest()


def env_mode() -> Optional[str]:
    raw = os.environ.get(ENV_MODE, "").strip().lower()
    if raw and raw not in MODES:
        # A typo must not quietly mean "show everything".
        raise ValueError(f"{ENV_MODE} must be one of {', '.join(MODES)}: {raw!r}")
    return raw or None


def _read(value: Optional[str]) -> RecallPolicy:
    if not value:
        return RecallPolicy()
    raw = json.loads(value)
    return RecallPolicy(
        mode=raw["mode"] if raw.get("mode") in MODES else FACTS_ONLY,
        owner_hash=raw.get("owner_hash", ""),
        assistant_names=tuple(raw.get("assistant_names", ())),
        person_names=tuple(raw.get("person_names", ())))


def stored_policy(store) -> RecallPolicy:
    return _read(store.get_meta(_KEY))


def policy(store) -> RecallPolicy:
    """The policy this process is under."""
    return _with_env(stored_policy(store))


def _with_env(found: RecallPolicy) -> RecallPolicy:
    if env_mode() == FACTS_ONLY and not found.facts_only:
        return RecallPolicy(FACTS_ONLY, found.owner_hash,
                            found.assistant_names, found.person_names)
    return found


def policy_at(db_path: str) -> RecallPolicy:
    """The policy for a database file that is not open yet, read without
    creating or migrating anything."""
    import sqlite3
    from pathlib import Path

    found = RecallPolicy()
    path = Path(db_path)
    if path.exists():
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM store_meta WHERE key = ?",
                               (_KEY,)).fetchone()
            found = _read(row[0] if row else None)
        except sqlite3.OperationalError:
            pass  # no such table: a database from before, with no policy
        finally:
            conn.close()
    return _with_env(found)


def matches(rules: RecallPolicy, token: Optional[str]) -> bool:
    known = rules.owner_hash
    return bool(token and known) and hmac.compare_digest(_hash(token), known)


def is_owner(store, token: Optional[str]) -> bool:
    return matches(stored_policy(store), token)


def require_owner(store, token: Optional[str]) -> None:
    if not is_owner(store, token):
        raise OwnerOnly()


def set_policy(store, mode: str, token: Optional[str] = None,
               assistant_names: Optional[Tuple[str, ...]] = None,
               person_names: Optional[Tuple[str, ...]] = None) -> Optional[str]:
    """Change the policy. Returns a new owner token the first time, to be
    shown once. After that every change needs it."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}: {mode!r}")
    old, made = stored_policy(store), None
    if old.owner_hash:
        require_owner(store, token)
        owner_hash = old.owner_hash
    else:
        made = "rvn-owner-" + secrets.token_urlsafe(32)
        owner_hash = _hash(made)
    new = RecallPolicy(
        mode, owner_hash,
        old.assistant_names if assistant_names is None else tuple(assistant_names),
        old.person_names if person_names is None else tuple(person_names))
    store.set_meta(_KEY, json.dumps(asdict(new)))
    return made
