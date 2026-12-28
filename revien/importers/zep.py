"""
Revien Zep Importer — a saved listing of one Zep user's graph (or of a named
graph) through the shared graph-dump parser. See graph_dump.py for the file
and for what is kept.

Zep has no export button or file; its docs give the list calls as the way to
export a graph. Field names are those of zep-cloud 4.2.0, 3.30.0 and 2.22.1:
v4 records name their user and graph and an episode's ``reference_time``;
v2/v3 records name neither, so a v2/v3 file must hold one user's records.
"""

from typing import Iterable, Iterator

from revien.importers import graph_dump
from revien.importers.base import ImportUnit

DIALECT = graph_dump.Dialect(
    runtime="zep", owner_fields=("user_uuid", "graph_uuid"),
    owner_noun="user", owner_flag="--user",
    said_fields=("reference_time",))


def iter_units(path: str, owners: Iterable[str] = ()) -> Iterator[ImportUnit]:
    """One ImportUnit per episode, then one per fact."""
    return graph_dump.iter_units(path, DIALECT, owners)
