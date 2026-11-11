"""The server needs the native library and never changes to Python without a word.

User direction, 2026-11-11: all production code is Rust. Python stays as the
reference for the tests, and as a setting for a step whose Rust code is not
exact. A missing library must give a clear error and a clear status.
"""

from __future__ import annotations

import numpy as np
import pytest

from nkcolor import native_core
from nkcolor.image import block_average, rgb16_to_rgb8, rgb16_to_rgb8_python
from nkcolor.nikon import light_conversion


@pytest.fixture
def no_library(monkeypatch, tmp_path):
    """The library file is missing, and the test switch is off."""
    monkeypatch.setattr(native_core, "NATIVE_ROOT", tmp_path)
    monkeypatch.delenv(native_core.TEST_REFERENCE_ENV, raising=False)
    monkeypatch.delenv(native_core.DISABLE_ENV, raising=False)
    native_core.reset_for_tests()
    yield tmp_path
    native_core.reset_for_tests()


@pytest.fixture
def reload_library():
    native_core.reset_for_tests()
    yield
    native_core.reset_for_tests()


def _image(seed=1, shape=(9, 7, 3)):
    return np.random.default_rng(seed).integers(0, 65536, shape, dtype=np.uint16)


def test_a_missing_library_stops_each_step_with_the_reason(no_library):
    with pytest.raises(native_core.NativeCoreUnavailable) as raised:
        native_core.get_native_core("rgb16_to_rgb8")
    message = str(raised.value)
    assert message.startswith("The native processing library did not load.")
    assert str(no_library) in message and "is not in" in message
    assert message.endswith("Reinstall nkcolor to restore it.")
    with pytest.raises(native_core.NativeCoreUnavailable):
        native_core.get_native_core()


def test_a_missing_library_stops_the_real_call_sites(no_library):
    image = _image()
    tables = np.tile(np.arange(65536, dtype=np.uint16), (3, 1))
    with pytest.raises(native_core.NativeCoreUnavailable):
        rgb16_to_rgb8(image)
    with pytest.raises(native_core.NativeCoreUnavailable):
        light_conversion.apply_lut(image, tables)
    with pytest.raises(native_core.NativeCoreUnavailable):
        block_average(_image(shape=(40, 40, 3)), 10)
    from nkcolor.nikon.cml4 import NikonCML4

    with pytest.raises(native_core.NativeCoreUnavailable):
        NikonCML4()


def test_the_status_reports_a_missing_library(no_library):
    status = native_core.native_status()
    assert status["loaded"] is False
    assert status["path"] is None and status["sha256"] is None
    assert "is not in" in status["error"]
    assert status["test_reference"] is False
    assert set(status["steps"]) == set(native_core.native_steps())
    assert {step["implementation"] for step in status["steps"].values()} == {"unavailable"}


def test_the_disable_variable_counts_as_a_missing_library(monkeypatch, reload_library):
    monkeypatch.delenv(native_core.TEST_REFERENCE_ENV, raising=False)
    monkeypatch.setenv(native_core.DISABLE_ENV, "1")
    native_core.reset_for_tests()
    with pytest.raises(native_core.NativeCoreUnavailable, match=native_core.DISABLE_ENV):
        native_core.get_native_core("cms")
    assert native_core.native_status()["loaded"] is False


def test_the_test_switch_runs_the_python_reference_without_the_library(no_library, monkeypatch):
    monkeypatch.setenv(native_core.TEST_REFERENCE_ENV, "1")
    assert native_core.get_native_core("rgb16_to_rgb8") is None
    image = _image(2)
    assert np.array_equal(rgb16_to_rgb8(image), rgb16_to_rgb8_python(image))
    status = native_core.native_status()
    assert status["loaded"] is False and status["test_reference"] is True
    assert {step["implementation"] for step in status["steps"].values()} == {"python-test"}


def test_the_server_ignores_the_test_switch(no_library, monkeypatch):
    monkeypatch.setattr(native_core, "_test_reference_env_allowed", True)
    monkeypatch.setenv(native_core.TEST_REFERENCE_ENV, "1")
    assert native_core.disallow_test_reference() is True
    with pytest.raises(native_core.NativeCoreUnavailable):
        native_core.get_native_core("rgb16_to_rgb8")
    assert native_core.step_implementation("rgb16_to_rgb8") == "unavailable"


def test_a_file_that_is_not_a_library_gives_its_reason(no_library):
    name = native_core._library_names()[0]
    (no_library / name).write_bytes(b"not a shared library")
    native_core.reset_for_tests()
    load = native_core.native_load()
    assert load.core is None and load.path == no_library / name
    assert load.sha256 == native_core.file_sha256(no_library / name)
    assert "did not load" in load.error
    with pytest.raises(native_core.NativeCoreUnavailable, match="did not load"):
        native_core.get_native_core("curve")


def _require_library():
    """A missing library fails the test, unless the test run selects the
    Python references; then the test skips."""
    native_core.reset_for_tests()
    if native_core.native_load().core is None:
        if native_core._test_reference_allowed():
            pytest.skip("the test run selects the Python references")
        pytest.fail(native_core.unavailable_message())


def test_a_library_without_a_needed_function_does_not_load(monkeypatch, reload_library):
    _require_library()
    monkeypatch.setattr(native_core, "_CMS_FUNCTIONS", ("nkcolor_cml4_apply", "nkcolor_missing_for_test"))
    native_core.reset_for_tests()
    load = native_core.native_load()
    assert load.core is None
    assert "The library lacks the functions nkcolor_missing_for_test." in load.error


def test_a_library_of_another_version_does_not_load(monkeypatch, reload_library):
    _require_library()
    monkeypatch.setattr(native_core, "CORE_VERSION", 999)
    native_core.reset_for_tests()
    load = native_core.native_load()
    assert load.core is None
    assert "core version 1, and this server needs version 999" in load.error


def test_the_status_reports_the_loaded_library(reload_library):
    _require_library()
    status = native_core.native_status()
    load = native_core.native_load()
    assert status["loaded"] is True and status["error"] is None
    assert status["path"] == str(load.path)
    assert status["sha256"] == native_core.file_sha256(load.path)
    assert status["core_version"] == native_core.CORE_VERSION
    assert status["cms_version"] == native_core.CMS_VERSION
    assert status["test_reference"] is False
    assert status["python_reference_selected"] == []
    assert {step["implementation"] for step in status["steps"].values()} == {"native"}
    for name in ("light_conversion", "rgb16_to_rgb8", "nikon_tables", "cms", "frame_setup"):
        assert status["steps"][name]["exact"] is True


def test_a_test_block_selects_the_python_reference_on_every_thread(reload_library):
    _require_library()
    from concurrent.futures import ThreadPoolExecutor

    assert native_core.get_native_core("cms") is not None
    with native_core.python_reference_for_tests():
        assert native_core.get_native_core("cms") is None
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert pool.submit(native_core.get_native_core, "curve").result() is None
        assert native_core.step_implementation("curve") == "python-test"
        assert native_core.native_status()["test_reference"] is True
    assert native_core.get_native_core("cms") is not None
    assert native_core.step_implementation("curve") == "native"


def test_an_unknown_step_is_refused():
    with pytest.raises(ValueError, match="not registered"):
        native_core.get_native_core("no_such_step")
    with pytest.raises(ValueError, match="not registered"):
        native_core.step_implementation("no_such_step")


@pytest.fixture
def inexact_step():
    native_core.register_step(
        "test_inexact", "A test step whose Rust code is not exact.", exact=False
    )
    yield "test_inexact"
    native_core._STEPS.pop("test_inexact", None)
    native_core.set_python_reference_selector(None)


def test_a_setting_selects_the_python_reference_only_for_an_inexact_step(
        inexact_step, reload_library):
    _require_library()
    assert native_core.register_step(
        inexact_step, "A test step whose Rust code is not exact.", exact=False
    ).exact is False
    with pytest.raises(ValueError, match="already registered"):
        native_core.register_step(inexact_step, "Another description.", exact=False)
    # Other modules register inexact steps too (the colour fringe correction).
    selectable = native_core.selectable_steps()
    assert inexact_step in selectable and not any(step.exact for step in selectable.values())
    native_core.set_python_reference_selector(lambda: [inexact_step, "cms", "unknown"])
    assert native_core.selected_python_reference() == (inexact_step,)
    assert native_core.get_native_core(inexact_step) is None
    assert native_core.get_native_core("cms") is not None
    status = native_core.native_status()
    assert status["python_reference_selected"] == [inexact_step]
    assert status["steps"][inexact_step]["implementation"] == "python-setting"
    assert status["steps"]["cms"]["implementation"] == "native"
    native_core.set_python_reference_selector(lambda: [])
    assert native_core.get_native_core(inexact_step) is not None
