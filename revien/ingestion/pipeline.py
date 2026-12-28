"""
Revien Ingestion Pipeline — Orchestrates extraction, deduplication, and storage.
The main entry point for feeding content into the graph.
"""

import logging
import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from revien.graph.schema import (
    LABEL_CUT_KEY, Edge, EdgeType, Modality, Node, NodeType, SourceType)
from revien.graph.store import GraphStore
from revien.graph.normalize import normalize_label, normalize_text
from revien.graph.operations import GraphOperations
from revien.graph.origin import derive_origin, validate_origin
from revien.graph.units import REST_ITEM_PREFIX
from revien.dates import TIMESTAMP_SOURCES
from revien.forget import gate as _gate


def _as_utc(dt: datetime) -> datetime:
    """Naive datetimes are taken as UTC (same rule as the recall engine)."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def claim_has_ended(item) -> bool:
    """True when ``item`` (an IngestionInput, or an importer's ImportUnit)
    says its claim is over: the source retired it, or its end has passed."""
    return bool(item.no_longer_true) or (
        item.valid_until is not None
        and _as_utc(item.valid_until) <= datetime.now(timezone.utc))


def _stamp_ts_source(node: Node, timestamp: Optional[datetime], source: Optional[str]) -> None:
    """Record where the node's recorded_at came from (only when it has one)."""
    if timestamp is not None and source:
        node.metadata = {**(node.metadata or {}), "recorded_at_source": source}


def _ingest_deny_set() -> set:
    """Source IDs that are never captured (per-source ingestion policy, leg 6b).

    Comma-separated ``REVIEN_INGEST_DENY``. Read per-call so policy changes take
    effect without a restart. Empty/unset => deny nothing (current behavior).
    """
    raw = os.environ.get("REVIEN_INGEST_DENY", "")
    return {s.strip() for s in raw.split(",") if s.strip()}


def _caller_metadata(input_data: "IngestionInput") -> Optional[Dict]:
    """Caller-supplied IngestionInput.metadata, JSON-normalised, or None.

    Stored on the CONTEXT node only, namespaced under metadata["caller"] so it
    can never overwrite a reserved key (ingest_key, ingest_content_hash,
    curated, recorded_at_source, origin_declared, dia_id). Derived claim
    nodes (fact/entity/preference/...) do NOT inherit it: it describes the
    verbatim turn the caller sent, not each claim extracted from it.
    """
    md = input_data.metadata
    if not md or not isinstance(md, dict):
        return None
    return json.loads(json.dumps(md, default=str))


def _resolve_origin(input_data: "IngestionInput"):
    """Resolve the (runtime, source, project, session) tuple for one input,
    once per ingest call — shared by the fresh-ingest and refresh paths.

    Each of runtime/source/project/session resolves independently: the
    caller's declared value when given, else derived from source_id
    (revien.graph.origin.derive_origin). Declared runtime/source are
    validated against the fixed vocabulary; ValueError propagates to the
    caller (daemon -> 400, CLI/MCP -> their own handling).

    Returns (origin_tuple, declared) — `declared` is True when the caller
    supplied origin_runtime or origin_source, which gates whether produced
    nodes get metadata["origin_declared"] = True.
    """
    validate_origin(input_data.origin_runtime, input_data.origin_source)
    derived = derive_origin(input_data.source_id)

    def _pick(declared, fallback):
        return declared if declared is not None else fallback

    return (
        (
            _pick(input_data.origin_runtime, derived.runtime),
            _pick(input_data.origin_source, derived.source),
            _pick(input_data.project_key, derived.project),
            _pick(input_data.session_key, derived.session),
        ),
        input_data.origin_runtime is not None
        or input_data.origin_source is not None,
    )


def _fence_enabled_by_env() -> bool:
    """Context fence toggle (recursive-pollution guard, leg 6c). DEFAULT ON —
    same on-by-default convention as REVIEN_RERANK. REVIEN_FENCE=0 disables
    and restores pre-fence ingest behavior byte-identically."""
    return os.environ.get("REVIEN_FENCE", "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
from .extractor import ExtractionResult, RuleBasedExtractor
from .extractor_llm import TextExtractor, build_extractor
from .fence import _NEWLINE_RUNS, fence_content
from .spoken import Stretch, Transcript, carry, checked, locate
from .dedup import Deduplicator
from .temporal import resolve_event_time
from .supersession_ingest import ClaimGovernor, build_governor
# Semantic indexing is opt-in (pip install revien[semantic]). SemanticIndex
# self-disables when the extra is absent, so ingest() is unchanged without it.
from revien.semantic.index import SemanticIndex


@dataclass
class IngestionInput:
    """Standard envelope for content ingestion."""
    source_id: str
    content: str
    content_type: str = "conversation"  # conversation | document | note | code
    timestamp: Optional[datetime] = None
    metadata: Dict = field(default_factory=dict)
    # Claim Sovereignty Layer (Leg 1): the caller declares the modality of THIS
    # input. Defaults describe plain text, so every existing caller is unchanged.
    # A caller that knows the unit carries a non-text medium (e.g. a shared photo)
    # sets source_modality + answerable_by_text=False; a vision pass that has read
    # the medium sets vision_processed=True.
    source_modality: Modality = Modality.TEXT
    answerable_by_text: bool = True
    vision_processed: bool = False
    # Curated-source support (Obsidian vault leg). `links` are labels of
    # entities this unit explicitly references — e.g. [[wikilink]] targets and
    # the note's own title. The pipeline resolves each to an ENTITY node
    # (creating it if absent) and draws a strong CONTEXT->ENTITY edge: the
    # author already drew the graph, we just transcribe it. `curated` marks
    # human-curated content: full confidence, and the CSL gate will never let
    # a machine claim silently supersede it (candidate queue instead).
    links: List[str] = field(default_factory=list)
    curated: bool = False
    # Capture leg: persist now, embed later. Interactive capture (bookmarklet,
    # phone shortcut) must never block on a cold embedding model — with this
    # set, new nodes go to the semantic index's pending queue instead of being
    # embedded inline. Recallable at the next semantic recall (search drains
    # the queue first) or the daemon's ~30s idle sweep. A verbatim-only capture
    # is NOT keyword-anchorable in the gap (keyword anchors exclude CONTEXT).
    defer_embed: bool = False
    # Stable re-ingest identity (repair leg R3). A caller that re-fetches a
    # WHOLE growing unit on every change (claude_code/codex adapters re-read
    # the full session file on mtime bump) sets this to the unit's stable id
    # (their per-session source_id). With a key, re-ingest is idempotent:
    # unchanged content is a no-op, grown/changed content REFRESHES the one
    # existing context node (re-extraction + dedup + only-missing edges)
    # instead of stacking a duplicate whole-session context node every sync.
    # None (default) = today's append-forever behavior, byte-identical.
    # HONESTY NOTE: refresh never REMOVES previously extracted claims — a
    # unit whose content is edited (not just appended to) leaves stale
    # extracted nodes/edges behind. The key is intended for append-only
    # units (growing session logs); mutable-content callers inherit that
    # stale-claim risk. Contradictions are supersession/CSL territory, not
    # refresh's.
    ingest_key: Optional[str] = None
    # Origin Layer (WS0): where the words actually came from. An adapter that
    # knows its own runtime/project/session sets these explicitly; a caller
    # that omits origin_runtime gets it derived from source_id (see
    # revien.graph.origin.derive_origin) in the stamp loop below — unknown
    # source_id shapes derive to None, never a guess.
    origin_runtime: Optional[str] = None
    origin_source: Optional[str] = None
    project_key: Optional[str] = None
    session_key: Optional[str] = None
    # Where ``timestamp`` came from - stamped on every node as
    # metadata["recorded_at_source"] and carried on recall results, because a
    # consuming model is told "dates in brackets are when each memory was said"
    # and that is only true for content/capture/import time:
    #   content  the unit's own time (message timestamps, frontmatter, export)
    #   capture  stamped when Revien captured it live
    #   mtime    a file's modification time (NOT said-at; never rendered)
    #   import   carried in from an import
    timestamp_source: str = "content"
    # An explicit re-import override (docs/FORGET_SPEC.md §7): lifts the
    # suppression record(s) that would block this unit, audited, and ingests.
    # Only the CLI import commands set it; the REST and MCP faces never do.
    override_suppression: bool = False
    # Several ingests that are ONE capture (a LangChain save_context writes the
    # question and the answer separately) share a "capture:<uuid>" id, so a
    # forget of either covers both. It names no stable source: it only groups
    # what one call wrote. Anything not starting "capture:" is ignored.
    capture_id: Optional[str] = None
    # Bi-temporal validity the SOURCE states (an import from a tool that
    # tracks it): when the claim held. Written as the valid_from/valid_until
    # window of the nodes only this unit vouches for. ``no_longer_true`` says
    # the source retired the claim without saying when. A claim that has
    # ended is stored and soft-invalidated: out of default recall, and an
    # as_of query inside its window brings it back. Needs an ingest_key:
    # without one there is no unit whose nodes the window could belong to.
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None
    no_longer_true: bool = False
    # The content IS one claim (a memory or a fact another tool already
    # distilled), not a text to find claims in. It is stored whole as one
    # claim node beside the context node, because default recall returns
    # claims and not verbatim context, and is not cut into pieces. The node is
    # this unit's own: never merged with a similar one ("lives in Oslo" and
    # "lives in Rome" are 3 edits apart, and one sentence can be true in two
    # periods), and rewritten in place when the unit's wording changes. Needs
    # an ingest_key, like the validity above.
    is_claim: bool = False
    # The claims in this content are supplied separately, by the source that
    # already took them from it (a chat message whose facts are in the same
    # export, each with its own lifecycle). Only the words and the names in
    # them are kept: a claim extracted here would be a second copy that stays
    # live after the source has ended its fact. Claims an earlier ingest of
    # the same unit extracted are retired. Needs an ingest_key.
    text_only: bool = False
    # Who said which stretch of the content: [(start, end, speaker)], speaker
    # "user" or "assistant" (revien/ingestion/spoken.py). What is not covered
    # is unknown, and stays unknown. A content put together with
    # spoken.compose() or spoken.said_by() brings its own.
    spoken: Optional[List[Stretch]] = None

    def __post_init__(self):
        if self.spoken is not None:
            self.spoken = checked(self.content, self.spoken)
        elif isinstance(self.content, Transcript):
            self.spoken = self.content.spoken
        self.spoken = self.spoken or []
        self.content = str(self.content)
        if self.timestamp_source not in TIMESTAMP_SOURCES:
            raise ValueError(
                f"timestamp_source must be one of {TIMESTAMP_SOURCES}, "
                f"got {self.timestamp_source!r}")
        if (self.valid_from or self.valid_until or self.no_longer_true
                or self.is_claim or self.text_only
                ) and not (self.ingest_key or "").strip():
            raise ValueError("valid_from, valid_until, no_longer_true, "
                             "is_claim and text_only need an ingest_key")
        if self.is_claim and self.text_only:
            raise ValueError("is_claim and text_only exclude each other")


@dataclass
class IngestionOutput:
    """Result of an ingestion operation."""
    context_node_id: str
    nodes_created: int
    nodes_deduplicated: int
    edges_created: int
    total_nodes_in_graph: int
    total_edges_in_graph: int
    # Claim Sovereignty governance outcomes for THIS ingest (Leg B). Empty unless
    # the CSL governor is wired. Each entry is a GovernanceOutcome: what the gate
    # decided for a contradicting existing claim and what happened to the data.
    governance: List = field(default_factory=list)
    # Context fence (leg 6c): spans of recall re-entry (system-reminders,
    # the ollama/hermes/langchain recall fences) stripped from this input
    # before extraction. 0 when nothing fired or REVIEN_FENCE=0. Existing
    # consumers construct their own response dicts field-by-field, so a new
    # dataclass field with a default is additive, not breaking.
    fenced_spans: int = 0
    # True only when this ingest took the keyed REFRESH path (existing_ctx
    # found, content hash changed) — i.e. run_import's importer classification
    # (F2): a refresh is units_ingested ("nodes created or refreshed"), never
    # units_unchanged, even when the refresh happened to add 0 new nodes/edges
    # (e.g. re-extraction of edited text produced no NEW claims). The keyed
    # true no-op path (unchanged content hash) leaves this False.
    refreshed: bool = False
    # True when the suppression gate refused this capture (a forget said it
    # must not come back). Nothing was written. suppression_note says why.
    suppressed: bool = False
    suppression_note: str = ""
    # Things the caller must be told (forget.key not matching the earlier
    # forgets, so they stopped applying). Empty when nothing is wrong.
    warnings: List[str] = field(default_factory=list)


_KEY_WARNED: set = set()


class _ContextGone(Exception):
    """The context node a keyed refresh was about to update is gone: a forget
    (or a delete) from another connection removed it after it was read."""


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow:
    1. Extract nodes and edges from raw content
    2. Deduplicate nodes against existing graph
    3. Store new nodes and edges
    4. Return summary of what happened
    """

    def __init__(
        self,
        store: GraphStore,
        extractor: Optional[TextExtractor] = None,
        semantic: Optional[SemanticIndex] = None,
        csl: Optional[ClaimGovernor] = None,
    ):
        self.store = store
        self.ops = GraphOperations(store)
        # LOCAL-FIRST: build the configured extractor (env REVIEN_EXTRACTOR,
        # default "rule" = offline, zero-config). The RuleBasedExtractor is the
        # mandatory fallback inside any LLM backend, so ingestion never crashes
        # and never goes to the network unless explicitly opted in.
        self.extractor: TextExtractor = extractor or build_extractor()
        # Opt-in semantic indexing. Self-disables without the `semantic` extra;
        # when enabled, newly-created nodes are embedded at ingest time so the
        # hybrid recall path can find them. Failures inside the index never
        # propagate (it self-disables), so ingest is robust either way.
        self.semantic = semantic if semantic is not None else SemanticIndex(store)
        # The deduplicator gets the index so its OPT-IN semantic layer
        # (REVIEN_SEMANTIC_DEDUP=1) can query vec_nodes; with the gate unset
        # this changes nothing.
        self.dedup = Deduplicator(store, self.ops, semantic=self.semantic)
        # Known-entity gazetteer for mention linking: [(node_id, normalized
        # label)]. Loaded lazily from the store on first ingest, appended as
        # new entities are created, so the scan never re-reads the store per
        # turn. Per-pipeline-instance cache — a fresh pipeline reloads.
        self._gazetteer: Optional[List[tuple]] = None
        # Claim Sovereignty governance (Leg B), opt-in. Off unless a governor is
        # injected or REVIEN_CSL is truthy, so default ingest is unchanged. When
        # on, every ingested claim runs the full classify -> gate -> act path.
        if csl is not None:
            self.csl: Optional[ClaimGovernor] = csl
        elif os.environ.get("REVIEN_CSL", "").strip().lower() in ("1", "true", "yes", "on"):
            self.csl = build_governor(store, self.ops)
        else:
            self.csl = None

    # Named-mention edges: more precise than the extractor's 0.3 co-occurrence
    # guesses (the entity's NAME appears in the turn), below the 0.8 an author
    # explicitly drew.
    MENTION_EDGE_WEIGHT = 0.6
    # Guard against noise links from short labels ("go", "q3") appearing as
    # ordinary words. Normalized length, so "Go" never matches "let's go".
    MIN_MENTION_LABEL_LEN = 4

    def _gazetteer_entries(self) -> List[tuple]:
        """CURATED entities only. Measured verdict (July 6 2026, both benches):
        mention-linking against curated entities is decisive for cross-corpus
        attachment (0.625->1.0 clean, 0->0.75 fragile variants), while scanning
        machine-extracted entities on pure conversation bought ZERO recall
        (identical 0.5141 to 4 decimals — the newly-reachable gold just moved
        from `disconnected` to `outranked`) at -19% ingest rate and +60%
        recall latency. Curated labels are human-written note titles; the
        extractor's entities include noise like 'Deployment\\nRuns'. Gate to
        where the value is, skip the cost where it isn't."""
        if self._gazetteer is None:
            self._gazetteer = [
                (n.node_id, normalize_label(n.label))
                for n in self.store.list_nodes(node_type=NodeType.ENTITY, limit=999999)
                if (n.metadata or {}).get("curated")
            ]
        return self._gazetteer

    def _register_entity(self, node: Node) -> None:
        """Keep the gazetteer current as this pipeline creates curated entities."""
        if (
            self._gazetteer is not None
            and node.node_type == NodeType.ENTITY
            and (node.metadata or {}).get("curated")
        ):
            self._gazetteer.append((node.node_id, normalize_label(node.label)))

    def _link_known_mentions(self, ctx_id: str, content: str) -> int:
        """Draw CONTEXT->ENTITY edges for known entities the content mentions
        in ANY surface form. Word-boundary match on normalized text; skips
        pairs already connected by the extractor. Returns edges created."""
        entries = self._gazetteer_entries()
        if not entries:
            return 0  # conversational-only graph: no curated entities, no scan
        haystack = f" {normalize_text(content)} "
        created = 0
        for node_id, norm in entries:  # noqa: B007 - (id, normalized-label) pairs
            if len(norm) < self.MIN_MENTION_LABEL_LEN or node_id == ctx_id:
                continue
            if f" {norm} " not in haystack:
                continue
            if self._edge_exists(ctx_id, node_id, EdgeType.RELATED_TO):
                continue
            if self._edge_exists(node_id, ctx_id, EdgeType.MENTIONED_BY):
                continue
            self.store.add_edge(Edge(
                edge_type=EdgeType.RELATED_TO,
                source_node_id=ctx_id,
                target_node_id=node_id,
                weight=self.MENTION_EDGE_WEIGHT,
            ))
            created += 1
        return created

    def ingest(self, input_data: IngestionInput) -> IngestionOutput:
        """
        Ingest raw content into the graph.
        Returns a summary of what was created/deduplicated.

        A capture made while forget.key is not the key the earlier forgets
        were made with still runs (a refusal would be a silent failure inside
        a hook), but says so: in the output's ``warnings`` and, once per
        process, in the log. The standing denylist matches nothing then.
        """
        out = self._ingest(input_data)
        self._apply_validity(input_data, out)
        self._apply_text_only(input_data, out)
        try:
            from revien.forget import gate as _g
            problem = _g.key_problem(self.store)
        except Exception:  # noqa: BLE001
            problem = None
        if problem:
            text = _g.key_problem_text(problem)
            out.warnings = [text]
            if text not in _KEY_WARNED:
                _KEY_WARNED.add(text)
                logging.getLogger("revien").error("forget.key mismatch: %s", text)
        return out

    #: Metadata key of the node that holds a unit's one claim
    #: (IngestionInput.is_claim); its value is the unit's ingest key.
    CLAIM_KEY = "claim_of"

    #: Mark on a context node whose speakers were read with its text. A unit
    #: stored before they were is read once more when its source is.
    SPOKEN_KEY = "speakers_read"

    @staticmethod
    def _said_in(input_data: IngestionInput, node: Node) -> List[Stretch]:
        """Where in this input each speaker said the claim ``node``, before
        dedup swaps it for one with another unit's wording."""
        if node.node_type in (NodeType.CONTEXT, NodeType.ENTITY, NodeType.TOPIC):
            return []  # a name or a topic is not something anyone claims
        return locate(input_data.content, input_data.spoken, node.content)

    def _claim_node(self, input_data: IngestionInput,
                    extraction: ExtractionResult) -> Optional[Node]:
        """For an ``is_claim`` input: put the whole claim into ``extraction``
        in place of the pieces the extractor cut from it, and return its node.
        The pieces only lend it their type (a decision stays a decision).
        A ``text_only`` input loses its pieces the same way and gets no claim."""
        ctx = extraction.context_node
        if not (input_data.is_claim or input_data.text_only) or ctx is None:
            return None
        names = [n for n in extraction.nodes if n is not ctx
                 and n.node_type in (NodeType.ENTITY, NodeType.TOPIC)]
        kept = {ctx.node_id, *(n.node_id for n in names)}
        pieces = [n for n in extraction.nodes if n.node_id not in kept]
        extraction.nodes[:] = [ctx, *names]
        extraction.edges[:] = [
            e for e in extraction.edges
            if e.source_node_id in kept and e.target_node_id in kept]
        if input_data.text_only:
            return None
        claim = Node(
            node_type=pieces[0].node_type if pieces else NodeType.FACT,
            label=" ".join(input_data.content.split())[:200],
            content=input_data.content,
            source_id=input_data.source_id,
            source_type=SourceType.EXTRACTED,
            confidence=0.8,
            metadata={self.CLAIM_KEY: input_data.ingest_key},
        )
        extraction.nodes.append(claim)
        extraction.edges += [
            Edge(edge_type=EdgeType.RELATED_TO, source_node_id=claim.node_id,
                 target_node_id=n.node_id, weight=0.5 if n is ctx else 0.7)
            for n in [ctx, *names] if n.node_type != NodeType.TOPIC]
        return claim

    def _claim_of(self, owner: str, ingest_key: Optional[str]) -> Optional[Node]:
        """The node that holds this unit's one claim, when it has one. A
        claim the unit only vouches for (dedup merged a mention into it) is
        another unit's: CLAIM_KEY names whose."""
        ids = [m["node_id"] for m in self.store.nodes_of_unit(owner)]
        return next((n for n in self.store.get_nodes_bulk(ids).values()
                     if ingest_key
                     and (n.metadata or {}).get(self.CLAIM_KEY) == ingest_key), None)

    def _store_claim(self, claim: Node, owner: str) -> tuple:
        """(node, is_new). A unit has one claim node: a changed wording
        rewrites it, so the old wording is not left standing as a fact. When
        another unit vouches for the old wording it does stand, as that
        unit's, and the claim moves to a node of its own."""
        node = self._claim_of(owner, claim.metadata[self.CLAIM_KEY])
        if node is not None and any(
                p["unit_id"] != owner for p in
                self.store.get_provenance_bulk([node.node_id])[node.node_id]):
            self.store.update_node(
                node.node_id, _audit_op="claim_moved", _audit_actor=owner,
                metadata={k: v for k, v in node.metadata.items()
                          if k != self.CLAIM_KEY})
            node = None
        if node is None:
            return self.store.add_node(claim, owner=(owner, 1, 1)), True
        return self.store.update_node(
            node.node_id, _audit_op="ingest_refresh", _audit_actor=owner,
            label=claim.label, content=claim.content,
            recorded_at=claim.recorded_at or node.recorded_at,
            metadata={**node.metadata, **claim.metadata}), False

    #: ``_invalidated_reason`` of a claim its source says is over.
    ENDED_REASON = "ended_in_source"

    def _apply_validity(self, input_data: IngestionInput,
                        out: IngestionOutput) -> None:
        """Write the validity the source states onto what this unit wrote.

        Runs after every ingest of a unit that states one, the no-op of an
        unchanged re-import included: a fact whose words are the same but
        that has ended since the last import is retired by this one.

        Only claims are touched (names and topics are shared vocabulary), and
        only those no other unit vouches for: somebody else still says it. A
        pinned node, and one a person revived, stay as they are. An already
        recorded bound is never moved (GraphStore.set_node_validity). A
        window that ends before it starts is not a window: neither bound is
        written."""
        if not out.context_node_id or out.suppressed or not (
                input_data.valid_from or input_data.valid_until
                or input_data.no_longer_true):
            return
        start, end = input_data.valid_from, input_data.valid_until
        ended = claim_has_ended(input_data)
        with self.store._capture_lock, self.store.transaction(immediate=True):
            origin, _ = _resolve_origin(input_data)
            owner = self._unit_ref(input_data, origin).owner
            ids = {m["node_id"] for m in self.store.nodes_of_unit(owner)}
            ids.add(out.context_node_id)
            provenance = self.store.get_provenance_bulk(ids)
            for node_id, node in self.store.get_nodes_bulk(sorted(ids)).items():
                if (node is None or node.pinned
                        or node.node_type in (NodeType.ENTITY, NodeType.TOPIC)
                        or any(p["unit_id"] != owner for p in provenance[node_id])):
                    continue
                vf = node.valid_from or start
                vu = node.valid_until or end
                if vf is None or vu is None or _as_utc(vf) <= _as_utc(vu):
                    self.store.set_node_validity(
                        node_id, valid_from=start, valid_until=end,
                        actor=self.ENDED_REASON if ended else "source_validity")
                if ended and "_revived_at" not in (node.metadata or {}):
                    self.ops.invalidate_node(
                        node_id, reason=self.ENDED_REASON,
                        construct_id=input_data.ingest_key or input_data.source_id)

    #: ``_invalidated_reason`` of a claim extracted from a text whose source
    #: supplies its claims itself, and the mark on that text's context node.
    TEXT_ONLY_REASON = "stated_by_source"
    TEXT_ONLY_KEY = "text_only"

    def _apply_text_only(self, input_data: IngestionInput,
                         out: IngestionOutput) -> None:
        """Retire the claims an earlier ingest of this ``text_only`` unit
        extracted, from before its source had taken facts from it.

        Runs after an unchanged re-import too. The same claims are spared as
        in _apply_validity (pinned, revived, or said by another unit), except
        that a unit which is text-only itself no longer says anything."""
        if not input_data.text_only or not out.context_node_id or out.suppressed:
            return
        with self.store._capture_lock, self.store.transaction(immediate=True):
            ctx = self.store.get_node(out.context_node_id)
            if ctx is None:
                return
            if not (ctx.metadata or {}).get(self.TEXT_ONLY_KEY):
                self.store.update_node(
                    ctx.node_id, _audit_op="text_only",
                    _audit_actor=input_data.ingest_key,
                    metadata={**(ctx.metadata or {}), self.TEXT_ONLY_KEY: True})
            origin, _ = _resolve_origin(input_data)
            owner = self._unit_ref(input_data, origin).owner
            ids = {m["node_id"] for m in self.store.nodes_of_unit(owner)}
            provenance = self.store.get_provenance_bulk(ids)
            for node_id, node in self.store.get_nodes_bulk(sorted(ids)).items():
                if (node is None or node.pinned or node.invalidated_at is not None
                        or node.node_type in (
                            NodeType.CONTEXT, NodeType.ENTITY, NodeType.TOPIC)
                        or "_revived_at" in (node.metadata or {})
                        or not all(p["unit_id"] == owner
                                   or self._is_text_only(p["unit_id"])
                                   for p in provenance[node_id])):
                    continue
                self.ops.invalidate_node(
                    node_id, reason=self.TEXT_ONLY_REASON,
                    construct_id=input_data.ingest_key)

    def _is_text_only(self, unit_id: str) -> bool:
        ids = [m["node_id"] for m in self.store.nodes_of_unit(unit_id)]
        return any(n.node_type == NodeType.CONTEXT
                   and (n.metadata or {}).get(self.TEXT_ONLY_KEY)
                   for n in self.store.get_nodes_bulk(ids).values() if n)

    def _ingest(self, input_data: IngestionInput) -> IngestionOutput:
        # A source id, a session or a project key can carry a secret (a URL
        # with ?token=): the same cut forget made in the stored identities is
        # made here first, so a unit is named the same before and after, and
        # the identity of a capture never lands the string again.
        for _name in ("source_id", "ingest_key", "origin_source",
                      "project_key", "session_key"):
            _v = getattr(input_data, _name, None)
            if isinstance(_v, str) and _v:
                setattr(input_data, _name, _gate.strip_literals(self.store, _v)[0])
        # 0. Per-source ingestion policy (leg 6b). If this source_id is on the
        #    deny list, capture is a clean no-op: nothing is extracted, stored,
        #    or embedded, and the reason is logged. The graph is untouched.
        deny = _ingest_deny_set()
        if input_data.source_id in deny:
            print(
                f"[revien] ingest denied for source_id={input_data.source_id!r} "
                f"(REVIEN_INGEST_DENY) — no content captured."
            )
            return IngestionOutput(
                context_node_id="",
                nodes_created=0,
                nodes_deduplicated=0,
                edges_created=0,
                total_nodes_in_graph=self.store.count_nodes(),
                total_edges_in_graph=self.store.count_edges(),
            )

        # 0a. Context fence (recursive-pollution guard, leg 6c). Recalled
        #     memory that re-enters a prompt — Claude Code's harness-injected
        #     <system-reminder> blocks, the [Revien Memory Context] fence
        #     ollama_adapter builds from recall, hermes_provider's and
        #     langchain_adapter's recall headers — must not re-enter the
        #     graph as new memory, or the graph re-learns what it already
        #     told you. Strip it BEFORE the ingest_key hash and BEFORE
        #     extraction, so a keyed refresh's "did this change?" check
        #     compares fenced content on both sides.
        #     Mutates input_data.content IN PLACE (not a local copy): the
        #     refresh path below (_refresh_keyed) takes input_data and reads
        #     .content itself, so the same fenced text has to be what both
        #     paths see.
        fenced_spans = 0
        if _fence_enabled_by_env():
            fenced = fence_content(input_data.content)
            fenced_spans = fenced.stripped_spans
            if fenced.stripped_spans:
                print(
                    f"[revien] context-fenced source_id={input_data.source_id!r} "
                    f"spans={fenced.stripped_spans} chars={fenced.stripped_chars} "
                    f"markers={fenced.markers}"
                )
            input_data.spoken = carry(
                input_data.content, input_data.spoken, fenced.content,
                lambda s: _NEWLINE_RUNS.sub("\n\n", fence_content(s).content))
            input_data.content = fenced.content
            # Only short-circuit when FENCING is what emptied the content —
            # content that arrived already empty/whitespace-only is a
            # pre-existing caller-behavior edge case (test_empty_content),
            # not recall re-entry, and is unaffected by this feature.
            if fenced.stripped_spans and not input_data.content.strip():
                print(
                    f"[revien] ingest skipped for source_id={input_data.source_id!r} "
                    f"— content was entirely recall re-entry (fenced to empty), "
                    f"nothing left to capture."
                )
                return IngestionOutput(
                    context_node_id="",
                    nodes_created=0,
                    nodes_deduplicated=0,
                    edges_created=0,
                    total_nodes_in_graph=self.store.count_nodes(),
                    total_edges_in_graph=self.store.count_edges(),
                    fenced_spans=fenced_spans,
                )

        # 0a2. Suppression gate (docs/FORGET_SPEC.md §6). A forget left a
        #      content-free record; if it says this must not come back,
        #      nothing is extracted, stored or embedded. Runs after the fence
        #      so the fingerprint is of the text that would be stored.
        _origin, _origin_declared = _resolve_origin(input_data)
        unit = self._unit_ref(input_data, _origin)
        blocked = self._gate_check(input_data, unit)
        if blocked is not None:
            return self._suppressed_output(blocked, fenced_spans)
        # A source that changed since a forget is new evidence, but the
        # sentences that were forgotten from it stay out (same keyed
        # fingerprint). Mutates the content like the fence does, so the
        # ingest hash and the extraction both see what will be stored.
        _said_text = input_data.content
        if not input_data.override_suppression:
            def _leave_out(s):
                return _gate.strip_forgotten(self.store, unit, s)[0]
            input_data.content, _left_out = _gate.strip_forgotten(
                self.store, unit, input_data.content)
            if _left_out and not input_data.content.strip():
                return self._suppressed_output(_gate.Block(
                    {"unit_id": unit.unit_id or "(shared channel)"},
                    "everything in it was forgotten"), fenced_spans)
        else:
            # an override lifts a unit's suppression, never a named secret
            def _leave_out(s):
                return _gate.strip_literals(self.store, s)[0]
            input_data.content, _ = _gate.strip_literals(
                self.store, input_data.content)
        input_data.spoken = carry(
            _said_text, input_data.spoken, input_data.content, _leave_out)

        # 0b. Stable ingestion key (repair leg R3). With a key, look for the
        #     context node a previous ingest of this same unit stamped:
        #     unchanged content is a clean NO-OP; grown/changed content
        #     REFRESHES that node instead of creating a second one. No key,
        #     or no prior node: fall through to the normal append path (which
        #     stamps the key for next time).
        ingest_key = (input_data.ingest_key or "").strip() or None
        content_hash = None
        if ingest_key:
            content_hash = hashlib.sha256(
                input_data.content.encode("utf-8")
            ).hexdigest()
            existing_ctx = self.store.find_context_node_by_ingest_key(ingest_key)
            adopted = False
            # An item an API caller named (REST_ITEM_PREFIX) never adopts an
            # unkeyed node: its source_id is whatever the caller sent, and
            # could name an adapter's session.
            if existing_ctx is None and not ingest_key.startswith(REST_ITEM_PREFIX):
                # Adoption fallback (pre-R3 upgrade path): historical syncs
                # appended UNKEYED whole-session context nodes under the same
                # stable source_id. Adopt the newest one instead of appending
                # yet another copy on the first post-upgrade sync.
                existing_ctx = self._find_adoptable_context(input_data.source_id)
                adopted = existing_ctx is not None
            if existing_ctx is not None:
                prior_hash = (existing_ctx.metadata or {}).get(
                    "ingest_content_hash"
                )
                if prior_hash is None and adopted:
                    # An adopted pre-R3 node carries no stamp — hash its
                    # stored content so an unchanged session is still a no-op.
                    prior_hash = hashlib.sha256(
                        existing_ctx.content.encode("utf-8")
                    ).hexdigest()
                # The same text, but stored before its speakers were known (or
                # by a caller that did not say): read it once more, for them.
                unheard = bool(input_data.spoken) and not (
                    existing_ctx.metadata or {}).get(self.SPOKEN_KEY)
                if prior_hash == content_hash and not unheard:
                    if adopted:
                        # Same bytes, but stamp the key so every future
                        # ingest of this unit finds it directly.
                        self.store.record_provenance(
                            existing_ctx.node_id, unit.owner, proves=True)
                        self.store.update_node(
                            existing_ctx.node_id,
                            _audit_op="ingest_adopt",
                            _audit_actor=ingest_key,
                            metadata={
                                **(existing_ctx.metadata or {}),
                                "ingest_key": ingest_key,
                                "ingest_content_hash": content_hash,
                            },
                        )
                    # Same unit, same bytes: nothing new — zero counts.
                    return IngestionOutput(
                        context_node_id=existing_ctx.node_id,
                        nodes_created=0,
                        nodes_deduplicated=0,
                        edges_created=0,
                        total_nodes_in_graph=self.store.count_nodes(),
                        total_edges_in_graph=self.store.count_edges(),
                        fenced_spans=fenced_spans,
                    )
                try:
                    return self._refresh_keyed(
                        input_data, ingest_key, content_hash, existing_ctx,
                        fenced_spans=fenced_spans, unit=unit, origin=_origin,
                        origin_declared=_origin_declared,
                    )
                except _ContextGone:
                    # The record it would have refreshed was removed while
                    # this capture waited for the write lock. Nothing was
                    # written; capture it as new below (the gate decides).
                    pass

        # 1. Extract nodes and edges
        extraction = self.extractor.extract(
            content=input_data.content,
            source_id=input_data.source_id,
        )
        claim = self._claim_node(input_data, extraction)

        # 1b. Stamp the input's envelope onto every node it produced (Legs 1-2).
        # source_modality + vision_processed are provenance — they ride onto all
        # nodes so we know an entity/fact came from, say, an image-bearing turn.
        # answerable_by_text=False propagates ONLY to the verbatim CONTEXT unit:
        # the extracted nodes were pulled FROM the text, so text answered for them;
        # it is the turn-as-a-whole whose answer may live in the unread medium.
        # recorded_at (Leg 2) is WHEN THE CONTENT WAS SAID — the same for every
        # node from this unit, and the anchor relative temporal expressions resolve
        # against. (Was silently dropped before; created_at was ingest-time now().)
        ctx_id = extraction.context_node.node_id if extraction.context_node else None
        # Origin Layer (WS0): resolve once per input, then stamp every node.
        # An explicit origin_runtime wins outright (the caller knows its own
        # provenance) and is validated (ValueError propagates); omitted
        # origin_runtime falls back to deriving runtime/source from
        # source_id, keeping a declared project_key/session_key — see
        # _resolve_origin's docstring — never validated (derive_origin only
        # ever returns vocabulary values or None).
        for node in extraction.nodes:
            node.source_modality = input_data.source_modality
            node.vision_processed = input_data.vision_processed
            node.recorded_at = input_data.timestamp
            _stamp_ts_source(node, input_data.timestamp, input_data.timestamp_source)
            node.origin_runtime, node.origin_source, node.project_key, node.session_key = _origin
            if _origin_declared:
                # Declared vs derived must stay distinguishable after the
                # fact — a node whose origin came from derive_origin(source_id)
                # gets no such key.
                node.metadata = {**(node.metadata or {}), "origin_declared": True}
            if node.node_id == ctx_id:
                node.answerable_by_text = input_data.answerable_by_text
                _caller_md = _caller_metadata(input_data)
                if _caller_md is not None:
                    node.metadata = {**(node.metadata or {}), "caller": _caller_md}
                # Stamp the ingest key + content hash (R3) so the NEXT ingest
                # of this same unit finds and refreshes this node.
                if ingest_key:
                    node.metadata = {
                        **(node.metadata or {}),
                        "ingest_key": ingest_key,
                        "ingest_content_hash": content_hash,
                        **({self.SPOKEN_KEY: True} if input_data.spoken else {}),
                    }
            # Curated provenance: human-curated content is ground truth —
            # full confidence, and the `curated` metadata flag is what the
            # CSL gate checks before allowing any auto-supersession.
            if input_data.curated:
                node.confidence = 1.0
                node.metadata = {**(node.metadata or {}), "curated": True}

        # 1c. Temporal resolution (Leg 2): resolve the FIRST bounded temporal
        # expression in the content against recorded_at and attach an event-time
        # RANGE to the verbatim turn. Leaves event_time null when nothing is
        # boundable — fuzzy/unanchored references are never guessed into a date.
        # Best-effort: a resolver error must never break ingestion.
        if extraction.context_node is not None:
            try:
                res = resolve_event_time(input_data.content, input_data.timestamp)
            except Exception:  # noqa: BLE001 - temporal resolution is best-effort
                res = None
            if res is not None:
                cn = extraction.context_node
                cn.event_time_start = res.start
                cn.event_time_end = res.end
                cn.event_time_granularity = res.granularity
                cn.event_time_confidence = res.confidence
                cn.event_time_text = res.text

        # The write section holds the capture lock (the one a forget also
        # takes) and asks the gate once more first: a forget that landed
        # while the extractor ran (it can take seconds) must not be written
        # over. Only the capture lock, not the store lock: semantic dedup may
        # embed inline, and recall must not wait on that.
        with self.store._capture_lock:
            blocked = self._gate_check(input_data, unit)
            if blocked is not None:
                return self._suppressed_output(blocked, fenced_spans)
            _gate.register(self.store, unit)

            # 2. Deduplicate and store nodes, building ID mapping
            id_map = {}  # old_id -> actual_id (may differ if deduplicated)
            nodes_created = 0
            nodes_deduped = 0
            # Track newly-created, non-context nodes for opt-in semantic indexing.
            newly_created: List[tuple] = []  # (node_id, label, content)

            for candidate_node in extraction.nodes:
                old_id = candidate_node.node_id
                said = self._said_in(input_data, candidate_node)
                # allow_semantic tracks defer_embed: semantic dedup embeds the
                # candidate inline, and the capture path's whole contract is
                # "no model inference before the 200".
                if candidate_node is claim:
                    actual_node, is_new = self._store_claim(claim, unit.owner)
                else:
                    actual_node, is_new = self.dedup.deduplicate_node(
                        candidate_node, allow_semantic=not input_data.defer_embed,
                        unit_id=unit.owner,
                    )
                id_map[old_id] = actual_node.node_id
                if said and ctx_id in id_map:
                    self.store.record_said(
                        actual_node.node_id, id_map[ctx_id], said)
                if is_new:
                    nodes_created += 1
                    self._register_entity(actual_node)
                    # Index ALL new nodes, INCLUDING CONTEXT (verbatim turns). For
                    # conversational memory the verbatim turn is the answer-bearing
                    # content; excluding context left the only coherent representation
                    # of a turn invisible to semantic search (only the extracted —
                    # and sometimes shredded — nodes were searchable).
                    newly_created.append(
                        (actual_node.node_id, actual_node.label, actual_node.content)
                    )
                else:
                    nodes_deduped += 1

            # 3. Store edges with remapped IDs
            edges_created = 0
            for edge in extraction.edges:
                remapped_source = id_map.get(edge.source_node_id, edge.source_node_id)
                remapped_target = id_map.get(edge.target_node_id, edge.target_node_id)

                # Skip self-edges
                if remapped_source == remapped_target:
                    continue

                # Skip duplicate edges
                if self._edge_exists(remapped_source, remapped_target, edge.edge_type):
                    continue

                new_edge = Edge(
                    edge_type=edge.edge_type,
                    source_node_id=remapped_source,
                    target_node_id=remapped_target,
                    weight=edge.weight,
                )
                self.store.add_edge(new_edge)
                edges_created += 1

            # 3a2. Declared links (curated-source leg). Each link label becomes an
            # ENTITY node (found case-insensitively or created) with a strong edge
            # from this unit's CONTEXT node. This is where a vault's [[wikilinks]]
            # become graph edges — the author drew them; we transcribe them. The
            # miss taxonomy's `disconnected` bucket (gold unreachable from any
            # anchor) is exactly what these edges close for curated content.
            if input_data.links and extraction.context_node is not None:
                link_ctx_id = id_map.get(
                    extraction.context_node.node_id, extraction.context_node.node_id
                )
                seen_links = set()
                for raw_label in input_data.links:
                    name = (raw_label or "").strip()
                    # A label holds 200 characters. A longer note title,
                    # [[link]] or book title is cut there, as context labels
                    # and imported titles are, kept whole in content, and
                    # the cut is marked (LABEL_CUT_KEY) for a forget.
                    label = name[:200]
                    if not label or label.lower() in seen_links:
                        continue
                    seen_links.add(label.lower())
                    target = self.ops.find_node_by_label(label, node_type=NodeType.ENTITY)
                    if target is not None:
                        self.store.record_provenance(
                            target.node_id, unit.owner, label_ok=True,
                            wording_ok=(normalize_text(target.content)
                                        == normalize_text(name)))
                    if target is None:
                        target = self.store.add_node(Node(
                            node_type=NodeType.ENTITY,
                            label=label,
                            content=name,
                            source_id=input_data.source_id,
                            source_type=SourceType.EXTRACTED,
                            confidence=1.0 if input_data.curated else 0.8,
                            recorded_at=input_data.timestamp,
                            metadata={
                                **({"curated": True} if input_data.curated else {}),
                                **({"recorded_at_source": input_data.timestamp_source}
                                   if input_data.timestamp is not None else {}),
                                **({LABEL_CUT_KEY: len(name)} if label != name else {}),
                            },
                            origin_runtime=_origin[0],
                            origin_source=_origin[1],
                            project_key=_origin[2],
                            session_key=_origin[3],
                        ), owner=(unit.owner, 1, 1))
                        nodes_created += 1
                        self._register_entity(target)
                        newly_created.append((target.node_id, target.label, target.content))
                    if target.node_id == link_ctx_id:
                        continue
                    if not self._edge_exists(link_ctx_id, target.node_id, EdgeType.RELATED_TO):
                        self.store.add_edge(Edge(
                            edge_type=EdgeType.RELATED_TO,
                            source_node_id=link_ctx_id,
                            target_node_id=target.node_id,
                            # Author-drawn edges are strong: 0.8 vs the 0.3 the
                            # extractor gives co-occurrence guesses.
                            weight=0.8,
                        ))
                        edges_created += 1

            # 3a3. Known-entity mention linking (gazetteer pass). The regex
            # extractor only catches Capitalized surface forms — a turn saying
            # "the atlas-server needs a fan" never links to the entity 'Atlas
            # Server' even though the graph KNOWS that entity. Here: scan the
            # content's normalized form for every known entity label (word-
            # boundary, min length guard) and draw the CONTEXT->ENTITY edge the
            # extractor missed. This is the `disconnected` fix for the miss
            # taxonomy and the fragile-variant fix for the attachment track.
            if extraction.context_node is not None:
                edges_created += self._link_known_mentions(
                    id_map.get(extraction.context_node.node_id,
                               extraction.context_node.node_id),
                    input_data.content,
                )

        # 3a4. Last word under BEGIN IMMEDIATE: a forget that committed its
        #      denylist after the checks above is honoured here (any order).
        _undone = _gate.enforce_after_write(
            self.store, unit, input_data.content,
            [nid for nid, _l, _c in newly_created],
            [v for v in id_map.values()
             if v not in {nid for nid, _l, _c in newly_created}])
        if _undone is not None:
            return self._suppressed_output(_undone, fenced_spans)
        newly_created = [
            (n.node_id, n.label, n.content)
            for n in (self.store.get_node(nid) for nid, _l, _c in newly_created)
            if n is not None]

        # 3b. Semantic indexing (opt-in). Embed the newly-created content nodes
        # so keyword-less queries can retrieve them. No-op when the layer is
        # disabled; index_nodes self-disables on any failure rather than
        # breaking ingestion.
        if self.semantic.is_enabled and newly_created:
            if input_data.defer_embed:
                # Capture path: queue instead of embed so the caller gets its
                # 200 back before any model load. See IngestionInput.defer_embed.
                self.semantic.defer_nodes(newly_created)
            else:
                self.semantic.index_nodes(newly_created)
                if self.semantic.is_enabled:
                    # Embedded inline: retire the queue rows store.add_node
                    # left. A failed embed self-disables the layer, which
                    # keeps them queued for a later process.
                    self.store.clear_pending_embeds(
                        [nid for nid, _l, _c in newly_created])

        # 4. Get context node ID from mapping
        context_id = id_map.get(
            extraction.context_node.node_id,
            extraction.context_node.node_id,
        )

        # 5. Claim Sovereignty governance (Leg B, opt-in). Run the full gate path
        #    on the verbatim claim (the stored context node) against existing
        #    memory: classify -> contradiction -> floor/recognizer/tripwire ->
        #    auto-supersede | candidate | preserve. Best-effort: a governance error
        #    must never break ingestion — the new claim is already safely stored.
        governance: List = []
        #    A claim its source says is over is history: it never displaces a
        #    live one.
        if (self.csl is not None and context_id and not input_data.text_only
                and not claim_has_ended(input_data)):
            ctx_node = self.store.get_node(context_id)
            if ctx_node is not None:
                try:
                    governance = self.csl.govern(ctx_node)
                except Exception:  # noqa: BLE001 - governance never breaks ingest
                    governance = []

        return IngestionOutput(
            context_node_id=context_id,
            nodes_created=nodes_created,
            nodes_deduplicated=nodes_deduped,
            edges_created=edges_created,
            total_nodes_in_graph=self.store.count_nodes(),
            total_edges_in_graph=self.store.count_edges(),
            governance=governance,
            fenced_spans=fenced_spans,
            refreshed=False,
        )

    def _unit_ref(self, input_data: IngestionInput, origin) -> "_gate.UnitRef":
        return _gate.unit_for_input(input_data, origin)

    def _suppressed_output(self, block, fenced_spans: int = 0) -> IngestionOutput:
        print(
            f"[revien] ingest suppressed for unit={block.record['unit_id']!r} "
            f"({block.reason}) - nothing captured."
        )
        return IngestionOutput(
            context_node_id="",
            nodes_created=0,
            nodes_deduplicated=0,
            edges_created=0,
            total_nodes_in_graph=self.store.count_nodes(),
            total_edges_in_graph=self.store.count_edges(),
            fenced_spans=fenced_spans,
            suppressed=True,
            suppression_note=block.note,
        )

    def _gate_check(self, input_data: IngestionInput, unit) -> Optional["_gate.Block"]:
        """Ask the suppression gate. With an explicit override the blocking
        records are lifted (and audited) instead of refusing."""
        block = _gate.check(self.store, unit, input_data.content)
        if block is None or not input_data.override_suppression:
            return block
        from revien.forget.restore import lift_for_override
        while block is not None:
            lift_for_override(self.store, block.record)
            block = _gate.check(self.store, unit, input_data.content)
        return None

    def _find_adoptable_context(self, source_id: str) -> Optional[Node]:
        """Adoption fallback for the pre-R3 upgrade path.

        Before ingest keys existed, every sync of a growing session appended
        another UNKEYED whole-session context node — all under the same
        stable per-session source_id (claude-code:<project>:<stem> /
        codex:<project>:<stem>). When the keyed lookup misses, adopt the
        NEWEST unkeyed one (sessions grow, so newest = most complete): stamp
        and refresh IT instead of appending yet another duplicate. Nodes
        already stamped with a (different) key belong to that key and are
        never adopted.

        KNOWN LIMITATION: the OLDER pre-R3 duplicates stay in the graph —
        retroactive merge is deliberately out of scope (risky enough to be
        its own leg); the dream/consolidate pass is the future home for that
        cleanup.
        """
        if not source_id:
            return None
        # list_nodes returns newest first (created_at DESC).
        for node in self.store.list_nodes(
            node_type=NodeType.CONTEXT, source_id=source_id, limit=999999,
        ):
            if "ingest_key" not in (node.metadata or {}):
                return node
        return None

    def _refresh_keyed(
        self,
        input_data: IngestionInput,
        ingest_key: str,
        content_hash: str,
        existing_ctx: Node,
        fenced_spans: int = 0,
        unit=None,
        origin=None,
        origin_declared: bool = False,
    ) -> IngestionOutput:
        """Refresh path (repair leg R3): this unit was ingested before under
        the same key and its content changed (typically a session that GREW).

        The ONE existing context node is updated in place — content, label,
        recorded_at, hash — never duplicated. update_node's content listener
        queues the semantic re-embed automatically (post-commit). The new
        content is re-extracted; extracted nodes run the normal dedup (nodes
        from the unchanged prefix merge into their existing selves), and only
        missing edges are added. Atomic: everything rides one transaction().

        HONESTY NOTE: refresh only ever ADDS — claims extracted from a
        previous version whose text was edited away are NOT removed or
        detached. Correct for append-only units (growing session logs), the
        intended callers; mutable-content callers inherit that stale-claim
        risk. Handling the contradiction is supersession/CSL's job, not
        refresh's.
        """
        ctx_id = existing_ctx.node_id

        # Effective recorded_at for this refresh. A file-mtime timestamp moves
        # forward on every sync and is never "when it was said": keep the
        # EARLIER of (stored, new) so a refresh cannot make an old session
        # look newer. Any other source behaves as before (new value wins).
        ts, ts_source = input_data.timestamp, input_data.timestamp_source
        if (ts is not None and ts_source == "mtime"
                and existing_ctx.recorded_at is not None):
            if _as_utc(existing_ctx.recorded_at) <= _as_utc(ts):
                ts = existing_ctx.recorded_at
                ts_source = (existing_ctx.metadata or {}).get("recorded_at_source")

        # Re-extract from the full new content.
        extraction = self.extractor.extract(
            content=input_data.content,
            source_id=input_data.source_id,
        )
        # Once a claim, always one: left out here, the old wording would stand.
        if not input_data.is_claim and not input_data.text_only and self._claim_of(
                unit.owner, input_data.ingest_key) is not None:
            input_data.is_claim = True
        claim = self._claim_node(input_data, extraction)
        extraction_ctx_id = (
            extraction.context_node.node_id if extraction.context_node else None
        )

        # Temporal re-resolution (best-effort, same contract as ingest()).
        event_updates: Dict = {}
        try:
            res = resolve_event_time(input_data.content, ts)
        except Exception:  # noqa: BLE001 - temporal resolution is best-effort
            res = None
        if res is not None:
            event_updates = {
                "event_time_start": res.start,
                "event_time_end": res.end,
                "event_time_granularity": res.granularity,
                "event_time_confidence": res.confidence,
                "event_time_text": res.text,
            }

        nodes_created = 0
        nodes_deduped = 0
        edges_created = 0
        newly_created: List[tuple] = []

        # BEGIN IMMEDIATE: the write lock is taken here, before the first
        # statement. A deferred transaction would let a forget from another
        # connection commit between the read of the context node and the
        # first write, and the refresh would then fail on a foreign key.
        with self.store._capture_lock, self.store.transaction(immediate=True):
            blocked = self._gate_check(input_data, unit)
            if blocked is not None:
                return self._suppressed_output(blocked, fenced_spans)
            if self.store.get_node(ctx_id) is None:
                raise _ContextGone()
            _gate.register(self.store, unit)
            # The context node is found by the unit's own ingest key: proof
            # it is this unit's record, whatever it was marked before.
            self.store.record_provenance(ctx_id, unit.owner, proves=True)
            # 1. Refresh the existing context node in place. The content
            #    listener fire is deferred to post-commit by the store, so
            #    the re-embed queue only ever sees committed state.
            ctx_updates: Dict = {
                "content": input_data.content,
                "label": (
                    extraction.context_node.label
                    if extraction.context_node is not None
                    else existing_ctx.label
                ),
                "metadata": {
                    **(existing_ctx.metadata or {}),
                    "ingest_key": ingest_key,
                    "ingest_content_hash": content_hash,
                    **({self.SPOKEN_KEY: True} if input_data.spoken else {}),
                },
                **event_updates,
            }
            _caller_md = _caller_metadata(input_data)
            if _caller_md is not None:
                ctx_updates["metadata"]["caller"] = _caller_md
            if ts is not None:
                # Keep the previous recorded_at when the caller has none —
                # a refresh must never NULL a known content time.
                ctx_updates["recorded_at"] = ts
                if ts_source:
                    ctx_updates["metadata"] = {
                        **ctx_updates["metadata"], "recorded_at_source": ts_source}
            self.store.update_node(
                ctx_id,
                _audit_op="ingest_refresh",
                _audit_actor=ingest_key,
                **ctx_updates,
            )

            # 2. Envelope-stamp + dedup the extracted (non-context) nodes.
            #    The extraction's own context node is discarded — its id maps
            #    to the refreshed existing node.
            id_map = {}
            if extraction_ctx_id is not None:
                id_map[extraction_ctx_id] = ctx_id
            # Origin Layer (WS0): resolved once per input by ingest().
            _origin, _origin_declared = origin, origin_declared
            for candidate_node in extraction.nodes:
                if candidate_node.node_id == extraction_ctx_id:
                    continue
                candidate_node.source_modality = input_data.source_modality
                candidate_node.vision_processed = input_data.vision_processed
                candidate_node.recorded_at = ts
                _stamp_ts_source(candidate_node, ts, ts_source)
                (
                    candidate_node.origin_runtime, candidate_node.origin_source,
                    candidate_node.project_key, candidate_node.session_key,
                ) = _origin
                if _origin_declared:
                    candidate_node.metadata = {
                        **(candidate_node.metadata or {}), "origin_declared": True,
                    }
                if input_data.curated:
                    candidate_node.confidence = 1.0
                    candidate_node.metadata = {
                        **(candidate_node.metadata or {}), "curated": True,
                    }
                old_id = candidate_node.node_id
                said = self._said_in(input_data, candidate_node)
                # allow_semantic=False here is a TRANSACTION constraint, not a
                # capture-path one: this loop runs inside store.transaction()
                # (no savepoints — only the outermost commit is real), and
                # semantic dedup can commit on the shared connection
                # (drain_pending, vec-table DDL), which would flush this
                # half-done refresh. Lexical dedup still runs; paraphrase
                # merging for refreshed content waits on a consolidation pass
                # that runs outside any open transaction.
                if candidate_node is claim:
                    actual_node, is_new = self._store_claim(claim, unit.owner)
                else:
                    actual_node, is_new = self.dedup.deduplicate_node(
                        candidate_node, allow_semantic=False, unit_id=unit.owner,
                    )
                id_map[old_id] = actual_node.node_id
                if said:
                    self.store.record_said(actual_node.node_id, ctx_id, said)
                if is_new:
                    nodes_created += 1
                    self._register_entity(actual_node)
                    newly_created.append(
                        (actual_node.node_id, actual_node.label,
                         actual_node.content)
                    )
                else:
                    nodes_deduped += 1

            # 3. Only-missing edges, remapped onto the existing context node.
            for edge in extraction.edges:
                remapped_source = id_map.get(edge.source_node_id, edge.source_node_id)
                remapped_target = id_map.get(edge.target_node_id, edge.target_node_id)
                if remapped_source == remapped_target:
                    continue
                if self._edge_exists(remapped_source, remapped_target, edge.edge_type):
                    continue
                self.store.add_edge(Edge(
                    edge_type=edge.edge_type,
                    source_node_id=remapped_source,
                    target_node_id=remapped_target,
                    weight=edge.weight,
                ))
                edges_created += 1

            # 3b. Declared links (same semantics as ingest(); _edge_exists
            #     keeps re-ingested links idempotent).
            seen_links = set()
            for raw_label in input_data.links or []:
                name = (raw_label or "").strip()
                label = name[:200]  # cut as in ingest(), whole in content
                if not label or label.lower() in seen_links:
                    continue
                seen_links.add(label.lower())
                target = self.ops.find_node_by_label(label, node_type=NodeType.ENTITY)
                if target is not None:
                    self.store.record_provenance(
                        target.node_id, unit.owner, label_ok=True,
                        wording_ok=(normalize_text(target.content)
                                    == normalize_text(name)))
                if target is None:
                    target = self.store.add_node(Node(
                        node_type=NodeType.ENTITY,
                        label=label,
                        content=name,
                        source_id=input_data.source_id,
                        source_type=SourceType.EXTRACTED,
                        confidence=1.0 if input_data.curated else 0.8,
                        recorded_at=ts,
                        metadata={
                            **({"curated": True} if input_data.curated else {}),
                            **({"recorded_at_source": ts_source}
                               if ts is not None and ts_source else {}),
                            **({LABEL_CUT_KEY: len(name)} if label != name else {}),
                        },
                        origin_runtime=_origin[0],
                        origin_source=_origin[1],
                        project_key=_origin[2],
                        session_key=_origin[3],
                    ), owner=(unit.owner, 1, 1))
                    nodes_created += 1
                    self._register_entity(target)
                    newly_created.append(
                        (target.node_id, target.label, target.content)
                    )
                if target.node_id == ctx_id:
                    continue
                if not self._edge_exists(ctx_id, target.node_id, EdgeType.RELATED_TO):
                    self.store.add_edge(Edge(
                        edge_type=EdgeType.RELATED_TO,
                        source_node_id=ctx_id,
                        target_node_id=target.node_id,
                        weight=0.8,
                    ))
                    edges_created += 1

            # 3c. Known-entity mention linking over the new content.
            edges_created += self._link_known_mentions(ctx_id, input_data.content)

        # Last word under BEGIN IMMEDIATE (see ingest(), 3a4).
        _undone = _gate.enforce_after_write(
            self.store, unit, input_data.content,
            [nid for nid, _l, _c in newly_created], existing_ids=[ctx_id])
        if _undone is not None:
            return self._suppressed_output(_undone, fenced_spans)
        newly_created = [
            (n.node_id, n.label, n.content)
            for n in (self.store.get_node(nid) for nid, _l, _c in newly_created)
            if n is not None]

        # Post-commit: semantic indexing for the NEW extracted nodes (the
        # refreshed context node re-embeds via the store's content listener).
        if self.semantic.is_enabled and newly_created:
            if input_data.defer_embed:
                self.semantic.defer_nodes(newly_created)
            else:
                self.semantic.index_nodes(newly_created)
                if self.semantic.is_enabled:
                    # Embedded inline: retire the queue rows store.add_node
                    # left. A failed embed self-disables the layer, which
                    # keeps them queued for a later process.
                    self.store.clear_pending_embeds(
                        [nid for nid, _l, _c in newly_created])

        # Governance parity with ingest(): best-effort, never breaks ingest.
        governance: List = []
        if (self.csl is not None and not input_data.text_only
                and not claim_has_ended(input_data)):
            refreshed = self.store.get_node(ctx_id)
            if refreshed is not None:
                try:
                    governance = self.csl.govern(refreshed)
                except Exception:  # noqa: BLE001 - governance never breaks ingest
                    governance = []

        return IngestionOutput(
            context_node_id=ctx_id,
            nodes_created=nodes_created,
            nodes_deduplicated=nodes_deduped,
            edges_created=edges_created,
            total_nodes_in_graph=self.store.count_nodes(),
            total_edges_in_graph=self.store.count_edges(),
            governance=governance,
            fenced_spans=fenced_spans,
            refreshed=True,
        )

    def _edge_exists(
        self, source_id: str, target_id: str, edge_type: EdgeType
    ) -> bool:
        """Check if an edge with this source/target/type already exists."""
        edges = self.store.get_edges_for_node(source_id)
        for e in edges:
            if (
                e.source_node_id == source_id
                and e.target_node_id == target_id
                and e.edge_type == edge_type
            ):
                return True
        return False
