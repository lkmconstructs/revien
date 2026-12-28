"""
Revien Graph Schema — Pydantic models for nodes, edges, and the graph.
Memory is a graph, not a vector store.
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from revien import extensions as _extensions


class NodeType(str, Enum):
    ENTITY = "entity"
    TOPIC = "topic"
    DECISION = "decision"
    FACT = "fact"
    PREFERENCE = "preference"
    EVENT = "event"
    CONTEXT = "context"
    # A committed-to future act (to-do, follow-up, "I'll X") — DECISION's
    # forward-looking sibling: a decision records a choice made, an action
    # records work still owed. Same lifecycle as every claim type
    # (dedup/recall/supersession apply unchanged).
    ACTION = "action"
    # A skill definition (SKILL.md-style): a named, reusable procedure with
    # trigger words, ingested from a skills folder (WS3, thin leg D1) or
    # proposed by the engine from repeated ACTION sequences (leg D2). Content
    # is the skill body verbatim; metadata carries description/triggers/
    # version/origin/status/scope/path. Participates in recall like any node.
    SKILL = "skill"

    @classmethod
    def _missing_(cls, value):
        # Types registered through revien.extensions. Python calls this for
        # a value that is not a built-in member; None keeps the usual
        # "'x' is not a valid NodeType" error. Built-in lookups never get here.
        return _extensions.node_type_member(value)


class EdgeType(str, Enum):
    RELATED_TO = "related_to"
    DECIDED_IN = "decided_in"
    MENTIONED_BY = "mentioned_by"
    DEPENDS_ON = "depends_on"
    FOLLOWED_BY = "followed_by"
    CONTRADICTS = "contradicts"
    # Non-mutating contradiction: both claims remain live, but recall/lineage can
    # surface the tension instead of silently superseding either side.
    CONFLICTS_WITH = "conflicts_with"
    # Confidence audit
    CORRECTS = "corrects"
    # Provenance / lineage (leg 6a): target is derived FROM source.
    DERIVED_FROM = "derived_from"
    # Evidence-backed alias resolution (alias leg): source and target are the
    # SAME real-world thing wearing different surface forms ("Sam" / "Sam R." /
    # "sam@...") or the same underlying concept named differently ("offline
    # mode" / "Roadmap 2026"). Symmetric AT READ TIME — stored once, in either
    # direction, and every consumer (recall expansion, the CLI listing) treats
    # it undirected. Deliberately NEVER a merge: both nodes stay live, distinct,
    # independently correctable — this edge only widens what recall reaches.
    ALIAS_OF = "alias_of"

    @classmethod
    def _missing_(cls, value):
        # Types registered through revien.extensions; see NodeType._missing_.
        return _extensions.edge_type_member(value)


class SourceType(str, Enum):
    """Confidence source — what evidence backs the node/edge."""
    EXTRACTED = "extracted"  # Ground truth from user or other source, confidence 1.0
    INFERRED = "inferred"  # Pattern-derived, confidence 0.5-0.8
    DERIVED = "derived"  # Computed from graph, inherits parent confidence
    CORRECTED = "corrected"  # Contradicted by later information, confidence 0.0


class Modality(str, Enum):
    """Source modality of the evidence a node was extracted from.

    Claim Sovereignty Layer — Leg 1. Lets the system tell an
    ``unavailable_modality`` miss (the answer lives in a non-text medium that was
    never processed) apart from a true ``retrieval_failure`` — different bugs with
    different fixes.
    """
    TEXT = "text"  # plain text turn/document
    IMAGE = "image"  # the evidence is an image (e.g. a shared photo)
    AUDIO = "audio"  # the evidence is audio
    MIXED = "mixed"  # text PLUS attached non-text media in the same unit


class TemporalGranularity(str, Enum):
    """Precision of a resolved event time — Claim Sovereignty Layer, Leg 2.

    The honest label on an event_time range. A DAY-granular range covers one day;
    a YEAR-granular range covers a whole year ("sometime in 2025"). FUZZY marks a
    bounded-but-low-confidence guess. Consumers MUST read the granularity and the
    [start, end] range — never treat the range start as a precise instant. This is
    what keeps "last year" from silently becoming a specific date the supersession
    layer would later trust as fact.
    """
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    FUZZY = "fuzzy"


# Metadata key the pipeline sets on an entity made from a declared name (a
# note or book title, a [[link]]) longer than a label holds: the label is the
# first 200 characters and the content is the whole name, whose length this
# records. A forget takes the whole name as the entity's wording while the
# content is still that name (revien/forget/engine.py: stated); a content
# edit drops the mark (GraphStore.update_node). Nothing else sets it.
LABEL_CUT_KEY = "label_cut_from_len"


class Node(BaseModel):
    node_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    node_type: NodeType
    label: str = Field(max_length=200)
    content: str
    source_id: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Confidence Layer
    source_type: SourceType = SourceType.INFERRED  # How the node was created
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)  # Confidence 0.0-1.0
    pinned: bool = False  # Immune to decay if True
    confidence_set_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    confidence_set_by: str = ""  # Which construct set this confidence
    source_context: str = ""  # Why this confidence value
    last_referenced: Optional[datetime] = None  # For freshness/decay checks

    # Provenance Layer (leg 6a): soft-invalidation. Non-destructive staleness
    # marker — content is RETAINED. NULL means live; a timestamp means the node
    # has been marked stale (superseded/archived/corrected) and is excluded from
    # default recall. This is NOT deletion and NOT forget.
    invalidated_at: Optional[datetime] = None

    # Claim Sovereignty Layer (Leg 1): modality awareness. `source_modality` is
    # the medium the evidence came from; `answerable_by_text` is False when the
    # answer content lives ONLY in a non-text medium (e.g. a shared photo) and the
    # text alone cannot satisfy a question about it; `vision_processed` records
    # whether a vision model has actually read any attached non-text media. The
    # defaults describe a plain text node, so every pre-Leg-1 node is unchanged.
    source_modality: Modality = Modality.TEXT
    answerable_by_text: bool = True
    vision_processed: bool = False

    # Claim Sovereignty Layer (Leg 2): ingestion-time temporal resolution. Four
    # DISTINCT time concepts, never collapsed. `recorded_at` is WHEN THE CONTENT
    # WAS SAID (= IngestionInput.timestamp) — distinct from created_at (when the
    # row was written). `event_time_start`/`event_time_end` BOUND when the event
    # the claim refers to actually happened, as a RANGE: a fuzzy expression ("last
    # year") is stored honestly as "sometime in 2025", never a guessed day.
    # `event_time_granularity` is the precision label; `event_time_confidence` the
    # resolver's confidence; `event_time_text` the raw expression, kept verbatim.
    recorded_at: Optional[datetime] = None
    event_time_start: Optional[datetime] = None
    event_time_end: Optional[datetime] = None
    event_time_granularity: Optional[TemporalGranularity] = None
    event_time_confidence: Optional[float] = None
    event_time_text: str = ""

    # Bi-temporal validity (B2 — the L3 the comment above used to defer):
    # when this claim WAS TRUE, distinct from when it was said (recorded_at)
    # or written (created_at). NULL = unbounded on that side. Supersession
    # closes the old claim's window and opens the new one's at the same
    # transition instant — which is what makes recall(as_of=...) able to
    # answer "where did she live in March?" after June's fact replaced it.
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None

    # Origin Layer (WS0): where the words actually came from, independent of
    # source_id's free-form conventions. origin_runtime is the producing
    # system (claude-code/codex/hermes/ollama/openai/langchain/obsidian/
    # file/api/chatgpt/claude/readwise/mem0/zep/letta/graphiti); origin_source is how it arrived
    # (live/import/vault/watch/api). project_key/session_key are the
    # adapter's own project/session identifiers when it has them. All four
    # are nullable — unknown/unrecognized sources stay None, never guessed.
    # See revien/graph/origin.py:derive_origin for the source_id -> origin
    # convention table.
    origin_runtime: Optional[str] = None
    origin_source: Optional[str] = None
    project_key: Optional[str] = None
    session_key: Optional[str] = None


class Edge(BaseModel):
    edge_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    edge_type: EdgeType
    source_node_id: str
    target_node_id: str
    weight: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Confidence Layer
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)  # Edge-level confidence
    confidence_set_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    confidence_set_by: str = ""  # Which construct validated this edge
    source_context: str = ""  # Why this edge confidence

    # Provenance Layer, edge half (alias leg): soft-invalidation, mirroring
    # Node.invalidated_at exactly. NULL means live; a timestamp means this
    # edge has been reversed (e.g. a wrong ALIAS_OF removed via `revien
    # aliases --remove`) and is excluded from recall expansion by default.
    # The row is RETAINED — never deleted — so a reversal is auditable and
    # a later re-evidenced alias can be redrawn without archaeology.
    invalidated_at: Optional[datetime] = None


class Graph(BaseModel):
    """Full graph export/import format."""
    nodes: List[Node] = Field(default_factory=list)
    edges: List[Edge] = Field(default_factory=list)
    exported_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    version: str = "1.0"
