# Locked storage component

Read the workspace `RULES.md` before each task.

`packed_tiff.py`, `packed_reader.py`, `verification_cache.py`, and
`member_cache.py` define the locked packed TIFF format, validation, and lazy
access rules. Change them only when the user explicitly asks to change the
packed TIFF component. Preserve its manifest, embedded file list, hashes,
verification receipt, lazy member access, and visible TIFF page. Run every
`packed_tiff` test listed in `COMPONENTS.toml` after an authorized change.

Other files in this directory are not locked by this instruction.
