"""Test the pipeline configuration import validator."""

from contextlib import nullcontext
from pathlib import Path
from shutil import rmtree

import mne
import pytest

from mne_bids_pipeline._config_import import ConfigError, _import_config


def test_rest_epochs_duration_validation(tmp_path: Path) -> None:
    """Test that resting-state epoch duration is required."""
    config_path = tmp_path / "config.py"
    config_text = f"bids_root = '{tmp_path}'\nch_types = ['eeg']\ntask_is_rest = True\n"
    config_path.write_text(config_text)

    with pytest.raises(ValueError, match="Please set `rest_epochs_duration`"):
        _import_config(config_path=config_path)

    config_path.write_text(
        config_text + "rest_epochs_duration = 30\nrest_epochs_overlap = 0\n"
    )
    config = _import_config(config_path=config_path)
    assert config.epochs_tmax == 30


def test_epochs_tmax_default(tmp_path: Path) -> None:
    """Test that epochs_tmax depends on the data type unless it is set."""
    config_path = tmp_path / "config.py"
    task_text = f"bids_root = '{tmp_path}'\nch_types = ['eeg']\nconditions = ['foo']\n"
    config_path.write_text(task_text)
    assert _import_config(config_path=config_path).epochs_tmax == 0.5

    rest_text = task_text + (
        "task_is_rest = True\nrest_epochs_duration = 10\nrest_epochs_overlap = 2\n"
    )
    config_path.write_text(rest_text)
    assert _import_config(config_path=config_path).epochs_tmax == 10
    config_path.write_text(rest_text + "epochs_tmax = 8\n")
    assert _import_config(config_path=config_path).epochs_tmax == 8


def test_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test that misspellings are caught by our config import validator."""
    config_path = tmp_path / "config.py"
    bad_text = ""
    # no bids_root
    config_path.write_text(bad_text)
    with pytest.raises(ValueError, match="You need to specify `bids_root`"):
        _import_config(config_path=config_path)
    bad_text += f"bids_root = '{tmp_path}'\n"
    # no ch_types
    config_path.write_text(bad_text)
    with pytest.raises(ValueError, match="Value should have at least 1 item"):
        _import_config(config_path=config_path)
    bad_text += "ch_types = ['eeg']\n"
    # conditions
    config_path.write_text(bad_text)
    with pytest.raises(ValueError, match="name of your conditions"):
        _import_config(config_path=config_path)
    bad_text += "conditions = ['foo']\n"
    config_path.write_text(bad_text)
    _import_config(config_path=config_path)  # working
    working_text = bad_text
    # misspelled sessions
    bad_text += "session = ['foo']\n"
    config_path.write_text(bad_text)
    with pytest.raises(ValueError, match=r".*did you mean 'sessions'\?"):
        _import_config(config_path=config_path)
    bad_text += "config_validation = 'warn'\n"
    config_path.write_text(bad_text)
    capsys.readouterr()
    _import_config(config_path=config_path)
    msg, err = capsys.readouterr()
    assert err == ""
    assert len(msg.splitlines()) == 1
    assert "did you mean 'sessions'?" in msg
    bad_text += "config_validation = 'ignore'\n"
    config_path.write_text(bad_text)
    capsys.readouterr()
    _import_config(config_path=config_path)
    msg, err = capsys.readouterr()
    assert msg == err == ""  # no new message
    # TWA headpos without movement compensation
    bad_text = working_text + "mf_destination = 'twa'\n"
    config_path.write_text(bad_text)
    with pytest.raises(ConfigError, match="cannot compute time-weighted average head"):
        _import_config(config_path=config_path)
    # maxfilter extra kwargs
    bad_text = working_text + "mf_extra_kws = {'calibration': 'x', 'head_pos': False}\n"
    config_path.write_text(bad_text)
    with pytest.raises(ConfigError, match="contains keys calibration, head_pos that"):
        _import_config(config_path=config_path)

    # ZapLine and notch filtering are mutually exclusive.
    for notch_settings in (
        "notch_freq = 50\n",
        "notch_extra_kws = {'method': 'spectrum_fit'}\n",
    ):
        config_path.write_text(working_text + "zapline_fline = 50\n" + notch_settings)
        with pytest.raises(ConfigError, match="(?i)(zapline.*notch|notch.*zapline)"):
            _import_config(config_path=config_path)

    # ZapLine kwargs managed by the Pipeline.
    for key, value in (
        ("sfreq", 1000),
        ("line_freq", 60),
    ):
        config_path.write_text(
            working_text + f"zapline_extra_kws = {{{key!r}: {value!r}}}\n"
        )
        with pytest.raises(ConfigError, match=key):
            _import_config(config_path=config_path)

    # ecg_channel_dict key validation (all subjects have channels specified)
    try:
        # these must exist for dict check to work
        for sub, ses in {"1": "a", "2": "b"}.items():
            _dir = tmp_path / f"sub-{sub}" / f"ses-{ses}" / "eeg"
            _dir.mkdir(parents=True)
            (_dir / f"sub-{sub}_ses-{ses}_eeg.fif").touch()
    except Exception:
        raise
    else:
        # test the config import when sessions = "all"  (default)
        bad_text = (
            working_text + "subjects = ['1', '2']\n"
            "allow_missing_sessions = True\n"
            "ssp_ecg_channel = {'sub-1': 'MEG0111'}\n"
        )  # OK to omit session from sub-1, but entry for sub-2 is missing
        config_path.write_text(bad_text)
        with pytest.raises(ConfigError, match=r"Missing entries.*\n  sub-2_ses-b"):
            _import_config(config_path=config_path)
        # test when single session specified in config
        bad_text = (
            working_text + "subjects = ['1', '2']\n"
            "sessions = ['a']\n"
            "allow_missing_sessions = True\n"
            "ssp_ecg_channel = {'sub-1_ses-b': 'MEG0111'}\n"  # no entry for sub-1_ses-a
        )
        config_path.write_text(bad_text)
        with pytest.raises(ConfigError, match=r"Missing entries.*\n  sub-1_ses-a"):
            _import_config(config_path=config_path)
    # clean up
    finally:
        for sub in ("1", "2"):
            rmtree(tmp_path / f"sub-{sub}")

    # ecg_channel_dict key validation (keys in dict are well-formed)
    bad_text = working_text + "ssp_ecg_channel = {'sub-0_1': 'MEG0111'}\n"  # underscore
    config_path.write_text(bad_text)
    with pytest.raises(ConfigError, match="Malformed keys in ssp_ecg_channel dict"):
        _import_config(config_path=config_path)
    # old values
    bad_text = working_text
    bad_text += "debug = True\n"
    config_path.write_text(bad_text)
    with pytest.raises(ValueError, match="Found a variable.*use on_error=.*"):
        _import_config(config_path=config_path)
    bad_text += "on_error = 'debug' if debug else 'raise'\n"
    config_path.write_text(bad_text)
    _import_config(config_path=config_path)  # this is okay
    # matching deriv and bids
    bad_text = working_text
    bad_text += f"deriv_root = '{tmp_path}'"
    config_path.write_text(bad_text)
    with pytest.raises(ValueError, match="cannot be the same"):
        _import_config(config_path=config_path)


@pytest.mark.parametrize(
    ("name", "val"),
    [
        ("ssp_ecg_channel", "'ECG'"),
        ("eog_channels", "['Fp1']"),
        ("mf_mc_adjust_dig", "True"),
    ],
)
def test_sub_ses_dict_validation(tmp_path: Path, name: str, val: str) -> None:
    """Test validation of dicts keyed by subject/session."""
    (tmp_path / "sub-1" / "eeg").mkdir(parents=True)
    (tmp_path / "sub-1" / "eeg" / "sub-1_task-x_eeg.fif").touch()
    base = f"bids_root = '{tmp_path}'\nch_types = ['eeg']\nconditions = ['foo']\n"
    base += "subjects = ['1']\n"
    for key, match in (
        ("default", None),
        ("sub-1", None),
        ("sub-2", None if name == "mf_mc_adjust_dig" else f"Missing entries in {name}"),
        ("01", f"(?s)Malformed keys in {name} dict.*'01'"),  # no sub- prefix
    ):
        # new file each time, else stale .pyc can be imported
        config_path = tmp_path / f"config_{key.replace('-', '')}.py"
        config_path.write_text(base + f"{name} = {{{key!r}: {val}}}\n")
        ctx = (
            nullcontext() if match is None else pytest.raises(ConfigError, match=match)
        )
        with ctx:
            _import_config(config_path=config_path)


def test_adjust_dig_per_coil(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that mf_mc_adjust_dig="per-coil" requires MNE >= 1.14."""
    base = f"bids_root = '{tmp_path}'\nch_types = ['meg']\nconditions = ['foo']\n"
    for ii, val in enumerate(("'per-coil'", "{'sub-1': 'per-coil'}", "'foo'")):
        config_path = tmp_path / f"config_{ii}.py"  # new file to avoid stale .pyc
        config_path.write_text(base + f"mf_mc_adjust_dig = {val}\n")
        if val == "'foo'":
            with pytest.raises(ValueError, match="mf_mc_adjust_dig"):
                _import_config(config_path=config_path)
            continue
        monkeypatch.setattr(mne, "__version__", "1.14.0.dev0")  # dev is enough
        _import_config(config_path=config_path)
        monkeypatch.setattr(mne, "__version__", "1.13.2")
        with pytest.raises(ConfigError, match="per-coil.*MNE-Python >= 1.14"):
            _import_config(config_path=config_path)
