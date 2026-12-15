"""Stream-level checks for the source-checkout observing example."""
import json

import numpy as np
import pytest

from advise_exposure import follow_events
from just_etc.realtime import ExposureAdvisor
from just_etc.realtime_adapter import WindowReference
from just_etc.realtime_depth import ReferenceDepth


def run_stream(events):
    one = np.ones(1)
    ref = WindowReference(
        1,
        (5000.0, 5002.0),
        one * 5001,
        one,
        one.astype(bool),
        1.0,
        one,
        one,
        one,
        0 * one,
        0 * one,
        one,
        0 * one,
    )
    d = ReferenceDepth(ref)
    advisor = ExposureAdvisor(
        ref.wavelength_A,
        ref.pixel_width_A,
        arm=1,
        window_A=ref.window_A,
        target_snr=d.snr_at(10.0),
        max_exposure_s=20.0,
        max_age_s=30.0,
    )
    return list(
        follow_events(
            map(json.dumps, events), advisor, ref, 7.0, 12.0, depth=d, max_reference_s=100.0
        )
    )


def event(kind, t, **kw):
    return dict(event=kind, time_s=t, **kw)


def sample(t, **kw):
    fields = dict(guide_measured_s=t, sky_measured_s=t, source_factor=1.0, sky_factor=1.0)
    return event("sample", t, **{**fields, **kw})


def test_milestone_and_closed_shutter():
    outcomes = run_stream(
        [sample(-1), event("open", 0), sample(5), event("tick", 10), event("close", 11)]
    )
    assert [v["status"] for v in outcomes] == [
        "continue",
        "continue",
        "continue",
        "ready",
        "closed",
    ]
    assert outcomes[0]["predicted_total_s"] == pytest.approx(10.0)
    assert outcomes[3]["estimated_reference_s"] == pytest.approx(10.0)
    assert outcomes[-1]["remaining_s"] is None and outcomes[-1]["predicted_total_s"] is None
    assert outcomes[-1]["estimated_reference_s"] == pytest.approx(11.0)
    json.dumps(outcomes, allow_nan=False)


def test_inputs_may_be_unavailable_and_invalid_samples_need_no_dummy_data():
    rows = run_stream([event("open", 0), event("sample", 2, valid=False), event("tick", 20)])
    assert [r["status"] for r in rows] == ["hold", "hold", "limit"]
    assert all(r["estimated_reference_s"] is None for r in rows)


def test_delayed_sky_and_late_or_duplicate_events():
    rows = run_stream(
        [
            sample(0, sky_measured_s=-10),
            event("open", 0),
            event("tick", 2.1),
            sample(3),
            event("close", 4),
        ]
    )
    assert [r["status"] for r in rows] == ["continue", "continue", "hold", "hold", "closed"]
    assert rows[-1]["estimated_snr"] is None
    for events in (
        [event("open", 0), event("open", 1)],
        [sample(0, sky_measured_s=1)],
        [event("open", 0), event("close", 1), event("tick", 1.1)],
    ):
        with pytest.raises(ValueError, match="event line"):
            run_stream(events)
