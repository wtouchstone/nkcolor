# Project instructions

Read `RULES.md` before each task.

The native processing component in `src/nkcolor/native_core.py` and
`native/src/` is locked. Change it only when the user explicitly asks to
change native processing. Preserve the public interface in `COMPONENTS.toml`.
Run every listed native-processing test and compare native output byte for
byte with Python.
