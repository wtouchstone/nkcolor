"""The browser's model of a frame (user direction, 2026-11-18: "i have the
setting to do it on the client. it should do it on the client").

The browser runs the pixel steps of ``NikonEditSession._render_inversion``
from ``browser_render_model``: the film process tables, the scan codes with
the pre-calibration controls and roll-off, then highlight recovery. These
tests run the same steps here and require the session's own render.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nkcolor.nikon import custom_recovery, light_conversion
from nkcolor.nikon import process_correction as pc
from nkcolor.nikon import roll_negative as rn
from nkcolor.nikon.edit import EditSettings, NikonEditSession

CAPTURE = Path(__file__).resolve().parents[2] / "images/verification/ls50/complete-20260902"
BOUNDS = (0.1, 0.1, 0.9, 0.9)


def _session() -> NikonEditSession:
    correction = pc.for_frame("ecn2", False, "tungsten", "daylight")
    return NikonEditSession(
        CAPTURE,
        roll_conversion=rn.RollConversion(base=np.array([5.3, 5.7, 5.6]), process=correction),
    )


def _browser_render(session, source, browser):
    light = source if browser.source_tables is None else light_conversion.apply_lut(
        source, browser.source_tables
    )
    codes = session.renderer_for(EditSettings.from_mapping({})).corrected_codes(light, browser.model)
    if browser.extended is None:
        return session.renderer_for(EditSettings.from_mapping({})).apply_tables(codes, browser.model)
    return custom_recovery.recover(
        codes,
        browser.extended,
        browser.headroom,
        browser.model.rendered_tables,
        browser.output_lut,
    )


@pytest.mark.parametrize(
    "edit",
    [
        {"cms": False},
        {"cms": False, "shadow_rolloff": True},
        {"cms": False, "highlight_recovery": True},
        {"cms": False, "inversion_balance": {"nikon": False, "red": 0, "blue": 0}},
        {
            "cms": False,
            "shadow_rolloff": True,
            "highlight_recovery": True,
            "matrix": [[1.0, 0.05, 0.0], [0.0, 1.0, 0.0], [0.0, 0.1, 1.0]],
        },
    ],
)
def test_the_browser_steps_give_the_session_render(edit):
    session = _session()
    settings = EditSettings.from_mapping(edit)
    source = session.sources["thumbnail"]
    browser = session.browser_render_model(settings, recovery_bounds=BOUNDS)
    expected, *_ = session._render_inversion(source, settings, recovery_bounds=BOUNDS)
    assert browser.source_tables is not None
    assert (browser.rolloff is not None) == bool(edit.get("shadow_rolloff"))
    assert (browser.extended is not None) == bool(edit.get("highlight_recovery"))
    assert np.array_equal(browser.span, session.renderer_for(settings).context.span)
    assert np.array_equal(_browser_render(session, source, browser), expected)


def test_highlight_recovery_needs_the_bounds_of_its_white_point():
    settings = EditSettings.from_mapping({"cms": False, "highlight_recovery": True})
    with pytest.raises(ValueError, match="bounds"):
        _session().browser_render_model(settings)
