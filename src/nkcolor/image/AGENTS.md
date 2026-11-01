# Locked image primitives

Read the workspace `RULES.md` before each task.

This directory is locked. Change it only when the user explicitly asks to
change the shared image primitives. Preserve the public interface in
`COMPONENTS.toml`.

After an authorized change, run every `image_primitives` test from the
registry. Compare all saved pixel hashes. Build and smoke-test the macOS
package.
