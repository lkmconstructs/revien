Files for tests/test_memory_tool_importers.py. Everyone in them is invented.

The first six were written by the scripts in docs/IMPORTING.md, run with each
tool's own client library against a local stand-in for its server or database.
So the field names, nesting and date formats are that library's; the records
are made up, and no real account was read.

- `mem0_oss.json`: mem0ai 2.2.1, `Memory.get_all()`.
- `mem0_platform.json`: mem0ai 2.2.1, `MemoryClient.get_all()`, two pages,
  records in the shape docs.mem0.ai gives for `POST /v3/memories/`.
- `zep_v4.json`: zep-cloud 4.2.0. `zep_v3.json`: zep-cloud 3.30.0.
- `graphiti.json`: graphiti-core 1.0.1 over its Neo4j driver.
- `letta_passages.json`: letta-client 1.12.1.

- `letta_agent.af`, `letta_legacy.af`: written by hand in the two layouts of
  the agent files that letta 0.16.8 ships for its own tests. The importer was
  also run on those twelve files themselves; they are not copied here.
