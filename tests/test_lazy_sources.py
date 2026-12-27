"""Preview arrays read on first use (``nkcolor.lazy_sources``, 2026-11-12)."""

import numpy as np
import pytest

from nkcolor.lazy_sources import LazySources


def _counting(arrays):
    calls = []

    def loader(name):
        def load():
            calls.append(name)
            return arrays[name]
        return load

    return calls, {name: loader(name) for name in arrays}


def test_each_array_loads_once_on_first_access():
    arrays = {"draft": np.zeros((2, 3, 3), np.uint16), "editor": np.ones((4, 5, 3), np.uint16)}
    calls, loaders = _counting(arrays)
    sources = LazySources(loaders, shapes={"draft": (2, 3, 3), "editor": (4, 5, 3)})

    assert "draft" in sources and "missing" not in sources
    assert sorted(sources) == ["draft", "editor"] and len(sources) == 2
    assert sources.shape("editor") == (4, 5, 3)
    assert calls == []
    assert sources["draft"] is arrays["draft"]
    assert sources["draft"] is arrays["draft"]
    assert calls == ["draft"]
    assert sources.loaded("draft") and not sources.loaded("editor")
    assert sources.get("missing") is None


def test_check_runs_on_load_and_with_check_adds_one():
    arrays = {"thumbnail": np.zeros((2, 3, 4), np.uint16)}
    calls, loaders = _counting(arrays)
    sources = LazySources(loaders, lambda _name, value: value[..., :3])
    checked = sources.with_check(lambda _name, value: value + 1)

    assert checked["thumbnail"].shape == (2, 3, 3)
    assert int(checked["thumbnail"].max()) == 1
    assert calls == ["thumbnail"]

    def refuse(name, _value):
        raise ValueError(f"bad {name}")

    with pytest.raises(ValueError, match="bad thumbnail"):
        LazySources(loaders, refuse)["thumbnail"]


def test_set_and_delete_replace_the_loader():
    calls, loaders = _counting({"editor": np.zeros((1, 1, 3), np.uint16)})
    sources = LazySources(loaders, shapes={"editor": (1, 1, 3)})
    replacement = np.ones((2, 2, 3), np.uint16)
    sources["editor"] = replacement

    assert sources["editor"] is replacement
    assert sources.shape("editor") == (2, 2, 3)
    assert calls == []
    del sources["editor"]
    assert "editor" not in sources
    with pytest.raises(KeyError):
        del sources["editor"]
