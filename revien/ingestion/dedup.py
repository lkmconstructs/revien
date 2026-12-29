"""
Revien Deduplication — Prevents duplicate nodes from polluting the graph.
Layers: exact label match -> fuzzy match (Levenshtein distance + ratio) ->
OPT-IN semantic match (cosine over the embeddings already in vec_nodes).
"""

import os
import re
from typing import List, Optional, Tuple, TYPE_CHECKING

from revien import extensions
from revien.graph.schema import Edge, Node, NodeType
from revien.graph.store import GraphStore
from revien.graph.normalize import normalize_text
from revien.graph.operations import GraphOperations
from revien.ingestion import stance

if TYPE_CHECKING:  # import for typing only — dedup must not require the layer
    from revien.semantic.index import SemanticIndex


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# Cheap negation-marker detector: does either text hold a no at all? Used where
# labels are not identical (the fuzzy and semantic layers). What a claim says no
# to is read by revien/ingestion/stance.py.
_NEGATION_RE = re.compile(
    r"\b(not|no|never|none|without|nothing|neither|nor)\b|n[o'\u2019]t\b",
    re.IGNORECASE,
)


def _has_negation(*texts: Optional[str]) -> bool:
    return any(_NEGATION_RE.search(t) for t in texts if t)


def _says_the_same(a: Node, b: Node) -> bool:
    """Two nodes with a matching label: is one a repeat of the other? For a
    claim, only when it also says the same OF its topic ("I don't like dark
    roast" is not one more mention of "I love dark roast")."""
    if a.node_type not in stance.CLAIM_TYPES:
        return True
    return stance.way(a.label, a.content) == stance.way(b.label, b.content)


# ── Merging into invalidated nodes ────────────────────────────────────────
# A candidate that matches an existing node is either a RE-READ or a NEW
# MENTION, told apart by node_provenance: if the unit writing the candidate
# (a session, a vault note, a file, a keyed item; a one-off capture gets a
# fresh synthetic unit) has already vouched for the node, this is the same
# words read again, which the session adapters do on every sync of a growing
# file. Otherwise somebody said it again, which is new evidence.
#
#                     re-read                 new mention
#   live              merge                   merge, reset last_referenced
#   archived (below)  merge, stays archived   revive, then merge
#   retired (rest)    merge, stays retired    never matched: new node
#
# A re-read changes nothing about a node's standing: it must not revive an
# archived node, keep a node fresh, or (the bug this table replaced) turn a
# superseded claim into a new live node on every sync.
#
# Invalidation reasons that are housekeeping: the engine retired the node for
# disuse, not because anyone said it was wrong. A new mention is the evidence
# the housekeeping lacked, so dedup brings the node back. Every other
# retirement (superseded by a newer fact, corrected or deleted in a distilled
# note, a skill proposal declined, invalidated over the API, or no reason
# recorded) stays retired: on a new mention the node is never matched, the
# mention becomes a new node, and supersession decides what that node means.
REVIVABLE_INVALIDATION_REASONS = frozenset({
    "retention_archive",                  # GraphOperations._retention_sweep
    "orphan: no edges at consolidation",  # consolidate._orphan_pass
})

REVIVE_ACTOR = "dedup:mentioned_again"


def is_revivable(node: Node) -> bool:
    """True when ``node`` is invalidated AND was retired by housekeeping, so a
    fresh mention may bring it back. A live node is not revivable (there is
    nothing to undo); a tombstone never is."""
    if node.invalidated_at is None:
        return False
    if node.node_id.startswith(GraphOperations.TOMBSTONE_PREFIX):
        return False
    reason = (node.metadata or {}).get("_invalidated_reason", "")
    return reason in REVIVABLE_INVALIDATION_REASONS


# What _merge_into does with the node _pick chose (see the table above).
REREAD = "reread"    # same unit again: touch only
MENTION = "mention"  # new unit, live node: touch and reset last_referenced
REVIVE = "revive"    # new unit, archived node: revive, then as MENTION


class Deduplicator:
    """
    Deduplication engine for ingestion.
    Before creating a node, checks if a semantically equivalent node exists.
    If found, increments the existing node's access_count and returns it
    instead of creating a duplicate.
    """

    # Cosine floor for a semantic merge. BENCHED (per-user conversational
    # harness, 10 user graphs, LLM extractor, 2026-08):
    # 0.90 -> 14 merges / 40% generic recall, 0.85 -> 62 / 40%,
    # 0.80 -> 166 / 70%, 0.75 -> 279 / still 70% — a clean knee at 0.80
    # (below it, +68% merge volume for zero recall gain; sampled merges at
    # 0.80 were all legitimate consolidations). This default only matters to
    # callers who opted into REVIEN_SEMANTIC_DEDUP in the first place.
    # Override: REVIEN_SEMANTIC_DEDUP_THRESHOLD.
    SEMANTIC_DEDUP_THRESHOLD = 0.80
    # How many nearest neighbours to consider before giving up on a same-type
    # above-threshold match.
    SEMANTIC_DEDUP_TOP_K = 8

    def __init__(
        self,
        store: GraphStore,
        ops: GraphOperations,
        semantic: Optional["SemanticIndex"] = None,
    ):
        self.store = store
        self.ops = ops
        # Semantic dedup (paraphrase-swarm fix): OPT-IN via
        # REVIEN_SEMANTIC_DEDUP=1 — default off keeps ingestion byte-identical
        # until the A/B numbers exist. Inert without a live semantic index
        # (the embeddings this queries live in its vec_nodes table).
        self.semantic = semantic
        self.semantic_dedup_enabled = _env_flag("REVIEN_SEMANTIC_DEDUP")
        try:
            self.semantic_dedup_threshold = float(os.environ.get(
                "REVIEN_SEMANTIC_DEDUP_THRESHOLD",
                self.SEMANTIC_DEDUP_THRESHOLD,
            ))
        except ValueError:  # bad experiment knob must never crash ingest
            self.semantic_dedup_threshold = self.SEMANTIC_DEDUP_THRESHOLD
        # Contradiction guard: never merge a pair whose negation-marker
        # presence differs ("likes present tense" / "doesn't like present
        # tense" can clear 0.90 cosine — that pair belongs to supersession,
        # not merge). REVIEN_SEMANTIC_DEDUP_NEGATION_GUARD=0 disables for
        # sweeps that want to measure the guard's cost.
        self.negation_guard = _env_flag(
            "REVIEN_SEMANTIC_DEDUP_NEGATION_GUARD", default=True
        )

    def _vouch(self, existing: Node, candidate: Node, unit_id: Optional[str]) -> None:
        """The candidate's unit merged into ``existing``: it vouches for the
        node's name, and for its wording only if its own wording is the same
        (docs/FORGET_SPEC.md §3, §5)."""
        if unit_id is None:
            return
        same_words = normalize_text(candidate.content) == normalize_text(existing.content)
        self.store.record_provenance(
            existing.node_id, unit_id, label_ok=True, wording_ok=same_words)

    def deduplicate_node(
        self, candidate: Node, allow_semantic: bool = True,
        unit_id: Optional[str] = None,
    ) -> Tuple[Node, bool]:
        """
        Check if a semantically equivalent node exists.

        Args:
            candidate: The node the extractor proposes to create.
            unit_id: The unit writing this candidate. A new node is recorded
                as written by it (name and wording); a merge records that it
                vouched for the existing node (see ``_vouch``).
            allow_semantic: Gate for the semantic layer of THIS call — the
                capture path passes False (semantic dedup means embedding the
                candidate inline, and defer_embed exists precisely so capture
                never waits on a model load). The lexical layers always run.

        Returns:
            (node, is_new): The node to use and whether it was newly created.
            If a duplicate exists, returns the existing node (with incremented
            access_count) and is_new=False.
        """
        # Context nodes are never deduplicated — each session is unique
        owner = (unit_id, 1, 1) if unit_id is not None else None
        if candidate.node_type == NodeType.CONTEXT:
            stored = self.store.add_node(candidate, owner=owner)
            return stored, True
        # An extension type that registered with dedup=False is never merged
        # either: each candidate is its own node. Every other type, every
        # built-in and an extension type by default, takes the layers below.
        if not extensions.node_type_dedups(candidate.node_type):
            stored = self.store.add_node(candidate, owner=owner)
            return stored, True

        # 1. Exact label match (NORMALIZED, same type). Precision guard: a
        # merge that happened ONLY because of normalization (raw lowercase
        # labels differ) is written to the audit log with BOTH labels — the
        # reviewable surface for false merges ("Lincoln" the city absorbing
        # "Lincoln" the person is invisible to any surface rule; the audit
        # list is where a human catches it). Benches surface these per run.
        #
        # Every layer chooses among its matches with _pick (the re-read /
        # new-mention table at the top of this module): a node this unit
        # already vouched for, else a live node, else one archived by
        # housekeeping (revived). A node retired by a person or a newer fact
        # is matched only on a re-read; on a new mention the candidate falls
        # through and becomes a new node.
        hit = self._find_exact_match(candidate, unit_id)
        if hit:
            existing, action = hit
            if existing.label.lower() != candidate.label.lower():
                self.store._record_node_audit(
                    existing.node_id,
                    "normalized_merge",
                    actor=f"{candidate.label!r} -> {existing.label!r}",
                    after_node=existing,
                )
            return self._merge_into(existing, candidate, unit_id, action), False

        # 2. Fuzzy match (Levenshtein < 3), same type
        hit = self._find_fuzzy_match(candidate, unit_id)
        if hit:
            existing, action = hit
            return self._merge_into(existing, candidate, unit_id, action), False

        # 3. Semantic match (OPT-IN): paraphrases of the same claim
        # ("dislikes when pacing slows" / "felt the pacing died mid-book")
        # share no surface form the lexical layers can see, and each one that
        # slips through becomes another same-type node crowding top-N recall
        # — the paraphrase swarm. Cosine against the embeddings already in
        # vec_nodes; merge is non-destructive (candidate is simply never
        # created, survivor is reinforced) and leaves a `semantic_merge`
        # audit entry — the reviewable surface for false merges, same
        # contract as normalized_merge above.
        if allow_semantic:
            semantic_hit = self._find_semantic_match(candidate, unit_id)
            if semantic_hit is not None:
                existing, cosine, action = semantic_hit
                self.store._record_node_audit(
                    existing.node_id,
                    "semantic_merge",
                    actor=(
                        f"{candidate.label!r} -> {existing.label!r} "
                        f"(cosine={cosine:.3f})"
                    ),
                    after_node=existing,
                )
                return self._merge_into(existing, candidate, unit_id, action), False

        # 4. No match — create new node
        stored = self.store.add_node(candidate, owner=owner)
        return stored, True

    def _vouched_by(self, nodes: List[Node], unit_id: Optional[str]) -> set:
        """Ids of the ``nodes`` that ``unit_id`` has already vouched for
        (node_provenance). No unit means no record to read: nothing counts
        as a re-read, every match is a new mention."""
        if unit_id is None or not nodes:
            return set()
        rows = self.store.get_provenance_bulk([n.node_id for n in nodes])
        return {nid for nid, prov in rows.items()
                if any(p["unit_id"] == unit_id for p in prov)}

    def _pick(
        self, matches: List[Node], unit_id: Optional[str]
    ) -> Optional[Tuple[Node, str]]:
        """Choose the node ``matches`` (already filtered for type and
        negation, in the layer's own order) should merge into, and what the
        merge does: REREAD, MENTION or REVIVE (see the table at the top of
        this module). None when only retired nodes matched and this unit
        never vouched for any of them."""
        if not matches:
            return None
        vouched = self._vouched_by(matches, unit_id)
        reread = [n for n in matches if n.node_id in vouched]
        if reread:
            live = next((n for n in reread if n.invalidated_at is None), None)
            return (live or reread[0]), REREAD
        for node in matches:
            if node.invalidated_at is None:
                return node, MENTION
        for node in matches:
            if is_revivable(node):
                return node, REVIVE
        return None

    def _merge_into(
        self, existing: Node, candidate: Node, unit_id: Optional[str],
        action: str,
    ) -> Node:
        """Merge ``candidate`` into ``existing`` as ``action`` says: REVIVE
        brings an archived node back (which also resets last_referenced);
        MENTION resets last_referenced, so the retention sweep sees the node
        in use; REREAD only touches. Then record the vouch. Returns the node
        as stored."""
        if action == REVIVE:
            existing = self.ops.revive_node(
                existing.node_id,
                reason=f"mentioned again as {candidate.label!r}",
                construct_id=REVIVE_ACTOR,
            ) or existing
        self.ops.touch_node(existing.node_id, referenced=(action == MENTION))
        self._vouch(existing, candidate, unit_id)
        return existing

    def deduplicate_nodes(
        self, candidates: List[Node]
    ) -> List[Tuple[Node, bool]]:
        """Deduplicate a batch of candidate nodes."""
        results = []
        for candidate in candidates:
            results.append(self.deduplicate_node(candidate))
        return results

    def _find_exact_match(
        self, candidate: Node, unit_id: Optional[str] = None
    ) -> Optional[Tuple[Node, str]]:
        """Find a node with the exact same (normalized) label and type that
        says the same of it, chosen by _pick."""
        return self._pick([
            match for match in self.ops.find_nodes_by_label(
                candidate.label, node_type=candidate.node_type)
            if stance.same_script(match.label, candidate.label)
            and _says_the_same(match, candidate)
        ], unit_id)

    def _find_semantic_match(
        self, candidate: Node, unit_id: Optional[str] = None
    ) -> Optional[Tuple[Node, float, str]]:
        """Nearest same-type node at or above the cosine threshold, chosen
        by _pick, with its cosine and merge action; or None.

        Constraints, in order of why they exist:
          * same node_type only — a preference never absorbs a fact, however
            close the embeddings sit (type carries claim semantics);
          * a retired node (superseded, corrected, deleted...) never absorbs
            a new mention — a retired claim must not swallow its own
            replacement back out of existence; a node archived by
            housekeeping is taken only when no live node clears the
            threshold (see _pick);
          * negation-marker parity (guard, default on) — contradictions go
            to supersession, not merge.
        """
        if not self.semantic_dedup_enabled:
            return None
        sem = self.semantic
        if sem is None or not sem.is_enabled:
            return None
        # Embed the exact text form index_node stores, so the comparison is
        # like-for-like with what is already in vec_nodes.
        text = sem._node_text(candidate.label, candidate.content)
        if not text:
            return None
        candidate_negated = _has_negation(candidate.label, candidate.content)
        qualifying: List[Node] = []
        cosines = {}
        for node_id, cosine in sem.find_similar(
            text, top_k=self.SEMANTIC_DEDUP_TOP_K
        ):
            if cosine < self.semantic_dedup_threshold:
                break  # nearest-first: everything after is farther
            node = self.store.get_node(node_id)
            if node is None or node.node_type != candidate.node_type:
                continue
            if self.negation_guard and (
                _has_negation(node.label, node.content) != candidate_negated
                or stance.clash(node.content or node.label,
                                candidate.content or candidate.label)
            ):
                continue
            qualifying.append(node)
            cosines[node.node_id] = cosine
        hit = self._pick(qualifying, unit_id)
        if hit is None:
            return None
        node, action = hit
        return node, cosines[node.node_id], action

    def _find_fuzzy_match(
        self, candidate: Node, unit_id: Optional[str] = None
    ) -> Optional[Tuple[Node, str]]:
        """Find a node whose label is the same words in another spelling.

        The edit distance only finds the candidates. On its own it merged
        "oat milk" into "soy milk", Friday into Monday and port 8081 into
        8080, so the labels must also hold the same words
        (stance.same_wording), and a claim must say the same of them. Where
        the labels are not identical, a negative anywhere in one of the two
        contents, a later clause included, keeps them apart as well.
        """
        matches = self.ops.find_nodes_by_label_fuzzy(
            candidate.label, max_distance=5, min_ratio=0.75
        )

        candidate_negated = _has_negation(candidate.label, candidate.content)
        return self._pick([
            match for match in matches
            if match.node_type == candidate.node_type
            and stance.same_wording(match.label, candidate.label)
            and _says_the_same(match, candidate)
            and _has_negation(match.label, match.content) == candidate_negated
        ], unit_id)
