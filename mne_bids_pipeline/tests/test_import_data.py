"""Test epoching of raw data."""

import mne
import numpy as np
import pytest

from mne_bids_pipeline._import_data import make_epochs


def _make_rest_epochs(*, tmax: float, duration: float, overlap: float) -> mne.Epochs:
    raw = mne.io.RawArray(
        np.zeros((1, 1001)), mne.create_info(["EEG 001"], 100.0, "eeg")
    )
    return make_epochs(
        task="rest",
        subject="01",
        session=None,
        raw=raw,
        event_id=None,
        conditions=[],
        tmin=0.0,
        tmax=tmax,
        custom_metadata=None,
        metadata_tmin=None,
        metadata_tmax=None,
        metadata_keep_first=None,
        metadata_keep_last=None,
        metadata_query=None,
        event_repeated="error",
        epochs_decim=1,
        task_is_rest=True,
        rest_epochs_duration=duration,
        rest_epochs_overlap=overlap,
    )


@pytest.mark.parametrize(
    "tmax, duration, overlap",
    [
        pytest.param(2.0, 2.0, 0.0, id="tmax equals duration"),
        pytest.param(1.99, 2.0, 0.0, id="no shared sample"),
        pytest.param(1.5, 2.0, 0.5, id="overlap covers the rest"),
        pytest.param(3.0, 2.0, 0.0, id="longer than duration"),
    ],
)
def test_rest_epochs_cover_data(tmax: float, duration: float, overlap: float) -> None:
    """Test that resting-state epochs leave no gap between them."""
    epochs = _make_rest_epochs(tmax=tmax, duration=duration, overlap=overlap)
    step = np.diff(epochs.events[:, 0])
    assert len(step)
    assert (step <= len(epochs.times)).all()


@pytest.mark.parametrize("tmax, duration, overlap", [(0.5, 1, 0), (1.4, 2, 0.5)])
def test_rest_epochs_skipping_data(
    tmax: float, duration: float, overlap: float
) -> None:
    """Test that skipping data between resting-state epochs raises an error."""
    with pytest.raises(ValueError, match="in between would be skipped"):
        _make_rest_epochs(tmax=tmax, duration=duration, overlap=overlap)
