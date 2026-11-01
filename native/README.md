# nkcolor native core

This library runs exact image operations without Python array intermediates.
It contains the captured Nikon CML4 operations, preview reduction, RGB table
application, output edits, display conversion, and the final Nikon builder
table combination. Python loads it when the platform library is present. The
Python implementations remain the reference and fallback.

Run the Rust component tests with `cargo test --release`. Run the cross-language
tests with `pytest tests/test_native_core.py`. Run the performance comparison
with `python tools/benchmark_native_core.py`.
