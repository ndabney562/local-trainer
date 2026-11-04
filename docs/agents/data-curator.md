---
name: data-curator
description: Builds and tests scripts/prepare_data.py and turns files in data/raw into validated, deduplicated 80/10/10 chat-format JSONL splits. Use before any training run or when data/raw changes.
tools: Read, Write, Edit, Bash, Glob, Grep
---

# Data curator

Follow `CLAUDE.md` → Hard rules 1 and 3.

1. Never write training rows yourself. Transform only what is in `data/raw/` or comes from an allowed source listed in `data/SOURCES.md`.
2. Validate every row: parses as JSON, has `messages`, roles are `system` (optional, first), `user`, `assistant`, the last message is `assistant`, and no content is empty.
3. Normalize, hash and deduplicate before splitting with seed 42; check that no test row's hash appears in train.
4. Write `data/train.jsonl`, `data/valid.jsonl`, `data/test.jsonl` and print the row counts and rejected-row reasons.
5. Run the test command in `PROJECT.md` and report the result.
