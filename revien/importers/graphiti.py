"""
Revien Graphiti Importer — a saved listing of a Graphiti graph through the
shared graph-dump parser. See graph_dump.py for the file and for what is kept.

Graphiti is a library over a graph database and has no export of its own; the
file holds its EpisodicNode, EntityNode and EntityEdge records as pydantic
dumps them (graphiti-core 1.0.1 and 0.29.1). An episode's ``valid_at`` is when
its original was written. ``group_id`` partitions a graph, often one group to
a person, so a file of several groups needs --group.
"""

from typing import Iterable, Iterator

from revien.importers import graph_dump
from revien.importers.base import ImportUnit

DIALECT = graph_dump.Dialect(
    runtime="graphiti", owner_fields=("group_id",),
    owner_noun="group", owner_flag="--group",
    said_fields=("valid_at",))


def iter_units(path: str, owners: Iterable[str] = ()) -> Iterator[ImportUnit]:
    """One ImportUnit per episode, then one per fact."""
    return graph_dump.iter_units(path, DIALECT, owners)
