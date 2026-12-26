"""Download test data and run a test suite."""

import contextlib
import datetime
import os
import re
import shutil
import sys
import warnings
from collections.abc import Collection, Generator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, TypedDict

import mne
import numpy as np
import pandas as pd
import pytest
from h5io import read_hdf5
from mne_bids import BIDSPath, get_bids_path_from_fname, write_raw_bids

from mne_bids_pipeline._config_import import _import_config
from mne_bids_pipeline._config_utils import (
    _get_ssrt,
    _get_sst,
    get_mf_reference_run_task,
    get_runs_tasks,
    get_subjects_sessions,
)
from mne_bids_pipeline._download import main as download_main
from mne_bids_pipeline._main import main
from mne_bids_pipeline._report import _run_sort_key
from mne_bids_pipeline.steps.freesurfer import _01_recon_all
from mne_bids_pipeline.steps.preprocessing._01a_data_quality import (
    get_config as get_config_data_quality,
)
from mne_bids_pipeline.steps.preprocessing._01a_data_quality import (
    get_input_fnames_data_quality,
)

BIDS_PIPELINE_DIR = Path(__file__).absolute().parents[1]


# Where to download the data to
DATA_DIR = Path("~/mne_data").expanduser()


# Once PEP655 lands in 3.11 we can use NotRequired instead of total=False
# Effective defaults are listed in comments
class _TestOptionsT(TypedDict, total=False):
    dataset: str  # key.split("_")[0]
    config: str  # f"config_{key}.py"
    steps: Collection[str]  # ("preprocessing", "sensor")
    task: str | None  # None
    env: dict[str, str]  # {}
    requires: Collection[str]  # ()
    extra_config: str  # ""


TEST_SUITE: dict[str, _TestOptionsT] = {
    "ds003392_base": {},
    "ds003392_otp_mxw": {
        "steps": ("preprocessing",),
    },
    "ds003392_otp_ff": {
        "steps": ("preprocessing",),
    },
    "ds004229": {},
    "ds001971": {},
    "ds004107": {},
    "ds000117": {},
    "ds003775": {},
    "eeg_matchingpennies": {
        "dataset": "eeg_matchingpennies",
    },
    "ds000246": {
        "steps": (
            "preprocessing",
            "preprocessing/make_epochs",  # Test the group/step syntax
            "sensor",
        ),
    },
    "ds000247": {
        "task": "rest",
    },
    "ds000248_base": {
        "steps": ("preprocessing", "sensor", "source"),
        "requires": ("freesurfer",),
        "extra_config": """
_raw_split_size = "60MB"  # hits both task-noise and task-audiovisual
_epochs_split_size = "30MB"
# use n_jobs=1 here to ensure that we get coverage for metadata_query
_n_jobs = {"preprocessing/_05_make_epochs": 1}
""",
    },
    "ds000248_ica": {
        "extra_config": """
_raw_split_size = "60MB"
_epochs_split_size = "30MB"
_n_jobs = {}
"""
    },
    "ds000248_T1_BEM": {
        "steps": ("source/make_bem_surfaces",),
        "requires": ("freesurfer",),
    },
    "ds000248_FLASH_BEM": {
        "steps": ("source/make_bem_surfaces",),
        "requires": ("freesurfer",),
    },
    "ds000248_coreg_surfaces": {
        "steps": ("freesurfer/coreg_surfaces",),
        "requires": ("freesurfer",),
    },
    "ds000248_no_mri": {
        "steps": ("preprocessing", "sensor", "source"),
    },
    "ds001810": {
        "steps": ("preprocessing", "preprocessing", "sensor"),
    },
    "ds003104": {
        "steps": ("preprocessing", "sensor", "source"),
    },
    "ERP_CORE_N400": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "N400",
    },
    "ERP_CORE_ERN": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "ERN",
        "extra_config": """
# use n_jobs = 1 with loky to ensure that the CSP steps get proper coverage
_n_jobs = {
    "sensor/_05_decoding_csp": 1,
    "sensor/_99_group_average": 1,
}
""",
    },
    "ERP_CORE_LRP": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "LRP",
    },
    "ERP_CORE_MMN": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "MMN",
    },
    "ERP_CORE_N2pc": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "N2pc",
    },
    "ERP_CORE_N170": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "N170",
    },
    "ERP_CORE_P3": {
        "dataset": "ERP_CORE",
        "config": "config_ERP_CORE.py",
        "task": "P3",
    },
    "MNE-phantom-KIT-data": {
        "config": "config_MNE_phantom_KIT_data.py",
    },
    "MNE-funloc-data": {
        "config": "config_MNE_funloc_data.py",
        "steps": ["init", "preprocessing", "sensor", "source"],
    },
}


@pytest.fixture()
def dataset_test(request: pytest.FixtureRequest) -> Generator[None, None, None]:
    """Provide a defined context for our dataset tests."""
    # There is probably a cleaner way to get this param, but this works for now
    capsys = request.getfixturevalue("capsys")
    dataset = request.getfixturevalue("dataset")
    test_options = TEST_SUITE[dataset]
    if "freesurfer" in test_options.get("requires", ()):
        if "FREESURFER_HOME" not in os.environ:
            pytest.skip("FREESURFER_HOME required but not found")
    dataset_name = test_options.get("dataset", dataset.split("_")[0])
    with capsys.disabled():
        if request.config.getoption("--download", False):  # download requested
            download_main(dataset_name)
        yield


class _ReportTOCFinder(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_a = False
        self.in_toc = False
        self.toc_links = list()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.in_a = True
        elif tag == "div" and ("id", "toc") in attrs:
            self.in_toc = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self.in_a = False
        elif tag == "div" and self.in_toc:
            self.in_toc = False

    def handle_data(self, data: str) -> None:
        if self.in_a and self.in_toc:
            self.toc_links.append(data)


@pytest.mark.dataset_test
@pytest.mark.parametrize("dataset", list(TEST_SUITE))
def test_run(
    dataset: str,
    monkeypatch: pytest.MonkeyPatch,
    dataset_test: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test running a dataset."""
    test_options = TEST_SUITE[dataset]
    config = test_options.get("config", f"config_{dataset}.py")
    config_path = BIDS_PIPELINE_DIR / "tests" / "configs" / config
    extra_config = TEST_SUITE[dataset].get("extra_config", "")
    if extra_config:
        extra_path = tmp_path / "extra_config.py"
        extra_path.write_text(extra_config)
        monkeypatch.setenv("_MNE_BIDS_STUDY_TESTING_EXTRA_CONFIG", str(extra_path))

    warning_ctx = contextlib.nullcontext
    fix_path = Path(__file__).parent
    if dataset == "ds000247":
        # XXX Workaround for buggy date in ds000247. Remove this and the
        # XXX file referenced here once fixed!!!
        dst = (
            DATA_DIR / "ds000247" / "sub-0002" / "ses-01" / "sub-0002_ses-01_scans.tsv"
        )
        shutil.copy(src=fix_path / "ds000247_scans.tsv", dst=dst)
    elif dataset == "ds001971":
        # XXX Workaround for buggy participant_id in ds001971
        shutil.copy(
            src=fix_path / "ds001971_participants.tsv",
            dst=DATA_DIR / "ds001971" / "participants.tsv",
        )
    elif dataset == "ds003775":
        shutil.copy(
            src=fix_path / "sub-010_ses-t1_scans.tsv",
            dst=DATA_DIR
            / "ds003775"
            / "sub-010"
            / "ses-t1"
            / "sub-010_ses-t1_scans.tsv",
        )
    elif dataset == "ds004229":

        @contextlib.contextmanager
        def warning_ctx():
            with warnings.catch_warnings(record=True):
                warnings.filterwarnings(
                    "ignore", ".*SVD did not converge.*", category=RuntimeWarning
                )
                warnings.filterwarnings(
                    "ignore", ".*cannot determine the transf.*", category=RuntimeWarning
                )
                yield

    # Run the tests.
    steps = test_options.get("steps", ("preprocessing", "sensor"))
    task = test_options.get("task", None)
    command = ["mne_bids_pipeline", str(config_path), f"--steps={','.join(steps)}"]
    if task:
        command.append(f"--task={task}")
    if "--pdb" in sys.argv:
        command.append("--n_jobs=1")
    monkeypatch.setenv("_MNE_BIDS_STUDY_TESTING", "true")
    monkeypatch.setattr(sys, "argv", command)
    with capsys.disabled(), warning_ctx():
        print()
        main()

    # e.g. MNE_BIDS_PIPELINE_TEST_DASK_CLUSTER=slurm makes config_ERP_CORE.py farm
    # workers out through dask-jobqueue (needs a live scheduler, see the SLURM CI job)
    if os.getenv("MNE_BIDS_PIPELINE_TEST_DASK_CLUSTER", ""):
        # guard against silently falling back to a local cluster
        from mne_bids_pipeline import _parallel

        assert _parallel.dask_client is not None
        assert type(_parallel.dask_client.cluster).__name__ == "SLURMCluster"

    # post-run checks for correctness
    config_data = config_path.read_text("utf-8")

    # sub-average evoked present in report
    has_evoked_conditions = (
        re.search(r"^\s*conditions =", config_data, flags=re.MULTILINE) is not None
    )
    if "sensor" in steps and has_evoked_conditions:
        assert dataset not in ("ds000247", "ds000375")
        ds_path = test_options.get("dataset", dataset)
        avg_subj_path = (
            DATA_DIR / "derivatives" / "mne-bids-pipeline" / ds_path / "sub-average"
        )
        assert avg_subj_path.is_dir()
        if ds_path == "ERP_CORE":
            avg_subj_path = avg_subj_path / f"ses-{test_options['task']}"
            assert avg_subj_path.is_dir()
        report_html_paths = list(avg_subj_path.rglob("sub-average*_report.html"))
        assert len(report_html_paths)
        parser = _ReportTOCFinder()
        parser.feed(report_html_paths[0].read_text("utf-8"))
        msg = "\n".join(["Not found in TOC titles:"] + parser.toc_links)
        assert any("Average (sensor)" in name for name in parser.toc_links), msg
    else:
        # Just spot check a few that we know have "conditions" to make sure our
        # conditional is good
        assert dataset not in ("ds000248", "ds004229", "ERP_CORE_P3")

    # every report gets a flow diagram, replaced in place across report saves
    deriv_path = (
        DATA_DIR
        / "derivatives"
        / "mne-bids-pipeline"
        / test_options.get("dataset", dataset)
    )
    report_html_paths = sorted(deriv_path.rglob("sub-*_report.html"))
    if "preprocessing" not in steps:
        # FreeSurfer/BEM-only runs may write no report, or an edge-less recording
        # (e.g. coreg_surfaces consuming its own cached seghead) and no diagram
        for report_html_path in report_html_paths[:1]:
            content = report_html_path.read_text("utf-8")
            assert content.count('<svg id="mbp-flow-svg"') <= 1
    else:
        assert len(report_html_paths)
        content = report_html_paths[0].read_text("utf-8")
        assert content.count('<svg id="mbp-flow-svg"') == 1
        assert content.count('aria-label="Pipeline flow diagram"') == 1
        assert "mbp-flow-cat-" in content  # step-category CSS included
        # tooltip paths are shortened against the recorded roots, which the
        # source node's tooltip defines
        assert "&lt;deriv_root&gt; = " in content
        assert "&lt;bids_root&gt;" in content
        # run sections appear in run order regardless of parallel completion
        # order (gh-845)
        report = mne.open_report(report_html_paths[0].with_suffix(".h5"))
        titles, all_tags, _ = report.get_contents()
        by_prefix: dict[str, list[str]] = dict()
        for title, tags in zip(titles, all_tags):
            for tag in tags:
                if tag.startswith("run-"):
                    run = tag.removeprefix("run-")
                    prefix = title.replace(f"run-{run}", "run-")
                    by_prefix.setdefault(prefix, []).append(run)
                    break
        for prefix, runs in by_prefix.items():
            keys = [_run_sort_key(run) for run in runs]
            assert keys == sorted(keys), (prefix, runs)


# subject -> session -> task -> runs
_LayoutT = dict[str, dict[str | None, dict[str, tuple[str | None, ...]]]]


def _make_fake_bids_dataset(
    bids_root: Path,
    *,
    layout: _LayoutT | None = None,
    subjects: list[str] | None = None,
    task: str | None = None,
    sessions: tuple[str | None, ...] = (None,),
    runs: tuple[str | None, ...] = (None,),
    suffixes: tuple[str, ...] = (
        "channels.tsv",
        "events.tsv",
        "eeg.vhdr",
        "eeg.vmrk",
        "eeg.eeg",
        "eeg.json",
    ),
    readable: bool = False,
) -> None:
    """Create a minimal fake BIDS EEG dataset with empty (invalid) data files.

    The files exist so mne_bids can find them, but their content is empty, so
    actually reading them fails "for real" if a test goes that far. This matters
    for on_error tests: the failure needs to reproduce even inside separate
    (loky) worker processes, which a monkeypatched function would not.

    Give either ``layout`` or, as shorthand for a full cross of one task,
    ``subjects`` and ``task`` (plus maybe ``sessions`` and ``runs``).

    With ``readable=True``, write short random EEG recordings (with "zzz" events)
    instead, so that the pipeline can actually process them.
    """
    if layout is None:
        assert subjects is not None and task is not None
        layout = {sub: {ses: {task: runs} for ses in sessions} for sub in subjects}
    for subject, ses_tasks in layout.items():
        for session, task_runs in ses_tasks.items():
            for this_task, these_runs in task_runs.items():
                for run in these_runs:
                    bids_path = BIDSPath(
                        root=bids_root,
                        subject=subject,
                        session=session,
                        task=this_task,
                        run=run,
                        datatype="eeg",
                        check=False,
                    )
                    if readable:
                        _write_fake_eeg(bids_path)
                        continue
                    bids_path.directory.mkdir(parents=True, exist_ok=True)
                    for suffix in suffixes:
                        (bids_path.directory / f"{bids_path.basename}_{suffix}").touch()
    for _file in ("dataset_description.json", "participants.tsv", "participants.json"):
        (bids_root / _file).touch()


def _write_fake_eeg(bids_path: BIDSPath) -> None:
    ch_names = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4"]
    sfreq = 100.0
    info = mne.create_info(ch_names, sfreq, "eeg")
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(rng.normal(0, 1e-5, (len(ch_names), 6000)), info)
    raw.set_montage("easycap-M1")
    raw.set_meas_date(datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC))
    raw.set_annotations(mne.Annotations(np.arange(2.0, 58.0, 1.0), 0.0, "zzz"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # conversion to BrainVision etc.
        write_raw_bids(
            raw,
            bids_path,
            format="BrainVision",
            allow_preload=True,
            overwrite=True,
            verbose=False,
        )


def _write_pipeline_config(
    config_path: Path,
    *,
    bids_root: Path,
    deriv_root: Path,
    ch_types: list[str] | None = None,
    conditions: list[str] | None = None,
    **extra: Any,
) -> None:
    """Write a minimal pipeline config file from keyword arguments.

    `ch_types`/`conditions` default to the minimal values used across our
    fake-dataset tests. Any other pipeline config option can be passed via
    `extra`, e.g. `subjects=[...]`, `task=...`, `on_error=...`,
    `allow_missing_sessions=...`.
    """
    config: dict[str, Any] = dict(
        bids_root=bids_root,
        deriv_root=deriv_root,
        ch_types=["eeg"] if ch_types is None else ch_types,
        conditions=["zzz"] if conditions is None else conditions,
        **extra,
    )
    lines = []
    for key, val in config.items():
        if isinstance(val, Path):
            val = str(val)
        lines.append(f"{key} = {val!r}")
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fake_study(
    tmp_path: Path, *, config: dict[str, Any], **dataset: Any
) -> tuple[Path, Path, Path]:
    """Make a fake dataset and its config; return config_path, bids_root, deriv_root."""
    bids_root = tmp_path / "fake"
    deriv_root = tmp_path / "derivatives"
    config_path = tmp_path / "config.py"
    _make_fake_bids_dataset(bids_root, **dataset)
    _write_pipeline_config(
        config_path, bids_root=bids_root, deriv_root=deriv_root, **config
    )
    return config_path, bids_root, deriv_root


@pytest.mark.parametrize("allow_missing_sessions", (False, True))
def test_missing_sessions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    allow_missing_sessions: bool,
) -> None:
    """Test the `allow_missing_sessions` config variable."""
    # Only session "a" gets data on disk; session "b" is deliberately missing.
    config_path, bids_root, _ = _fake_study(
        tmp_path,
        subjects=["1"],
        task="foo",
        sessions=("a",),
        config=dict(
            interactive=False,
            subjects=["1"],
            sessions=["a", "b"],
            allow_missing_sessions=allow_missing_sessions,
        ),
    )
    for suffix in ("json", "tsv"):
        (bids_root / "sub-1" / f"sub-1_sessions.{suffix}").touch()
    context = (
        contextlib.nullcontext()
        if allow_missing_sessions
        else pytest.raises(RuntimeError, match=r"Subject 1 is missing session \['b'\]")
    )
    with context:
        _run_main(monkeypatch, capsys, config_path, "init/_01_init_derivatives_dir")


_N: tuple[str | None, ...] = (None,)
_R: tuple[str | None, ...] = ("01", "02")
_TASK_LAYOUT: _LayoutT = {
    "1": {"a": dict(A=_N, B=_N), "b": dict(A=_N, B=_N)},  # complete
    "2": {"a": dict(B=_N), "b": dict(A=_N, B=_N)},  # first (reference) missing
    "3": {"a": dict(A=_N, B=_N), "b": dict(A=_N)},  # second missing
    "4": {"a": dict(A=_N, B=_N), "b": dict(C=_N)},  # none requested in ses-b
    "5": {"a": dict(B=_R), "b": dict(A=_R, B=_R)},  # run entities
}


@pytest.mark.parametrize("allow_missing_tasks", (False, True))
def test_missing_tasks_enumeration(tmp_path: Path, allow_missing_tasks: bool) -> None:
    """Test that enumeration only yields the tasks a subject/session has."""
    config_path, _, _ = _fake_study(
        tmp_path,
        layout=_TASK_LAYOUT,
        config=dict(
            task=["A", "B"],
            sessions=["a", "b"],
            contrasts={},
            allow_missing_sessions=True,
            allow_missing_tasks=allow_missing_tasks,
        ),
    )
    config = _import_config(config_path=config_path)
    if not allow_missing_tasks:
        with pytest.raises(RuntimeError, match=r"Subject 2 session a is missing task"):
            get_subjects_sessions(config)
        return
    want_ss = {"1": ("a", "b"), "2": ("a", "b"), "3": ("a", "b"), "4": ("a",)}
    want_ss["5"] = ("a", "b")
    assert get_subjects_sessions(config) == want_ss
    want_a = {"1": ("a", "b"), "2": ("b",), "3": ("a", "b"), "4": ("a",), "5": ("b",)}
    assert get_subjects_sessions(config, task="A") == want_a
    assert get_subjects_sessions(config, task="B")["3"] == ("a",)
    want_sst = [
        (sub, ses, task)
        for sub, sess in want_ss.items()
        for ses in sess
        for task in _TASK_LAYOUT[sub][ses]
    ]
    assert _get_sst(config=config) == want_sst
    for sub, sess in want_ss.items():
        for ses in sess:
            want = tuple(
                (run, task)
                for task, runs in _TASK_LAYOUT[sub][ses].items()
                for run in runs
            )
            got = get_runs_tasks(
                config=config, subject=sub, session=ses, which=("runs",)
            )
            assert got == want, (sub, ses)
            ref = get_mf_reference_run_task(config=config, subject=sub, session=ses)
            assert ref == want[0], (sub, ses)  # first available, "A" if present
    config.mf_reference_task = "B"  # falls back to A
    assert get_mf_reference_run_task(config=config, subject="3", session="b")[1] == "A"
    config.mf_reference_task, config.mf_reference_run = "A", "03"
    with pytest.raises(ValueError, match="runs for task 'B'"):
        get_mf_reference_run_task(config=config, subject="5", session="a")


def test_missing_tasks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test running the pipeline when a subject lacks the first task."""
    config_path, _, deriv_root = _fake_study(
        tmp_path,
        layout={"1": {None: dict(A=_N, B=_N)}, "2": {None: dict(B=_N)}},
        readable=True,
        config=dict(
            task=["A", "B"],
            contrasts={},
            epochs_tmin=-0.1,
            epochs_tmax=0.3,
            baseline=(None, 0),
        ),
    )
    with pytest.raises(RuntimeError, match=r"Subject 2 is missing task \['A'\], and"):
        _run_main(monkeypatch, capsys, config_path, "init")
    with config_path.open("a") as fid:
        fid.write("allow_missing_tasks = True\n")
    _run_main(monkeypatch, capsys, config_path, "preprocessing,sensor")
    got = {
        sub: sorted(
            p.name for p in (deriv_root / f"sub-{sub}" / "eeg").glob("*epo.fif")
        )
        for sub in ("1", "2")
    }
    assert got == {
        "1": [f"sub-1_task-{t}_{p}epo.fif" for t in "AB" for p in ("", "proc-clean_")],
        "2": ["sub-2_task-B_epo.fif", "sub-2_task-B_proc-clean_epo.fif"],
    }
    assert (deriv_root / "sub-2" / "eeg" / "sub-2_proc-clean_cov.fif").is_file()
    # subject report: only task B
    report = mne.open_report(deriv_root / "sub-2" / "eeg" / "sub-2_report.h5")
    titles, tags, _ = report.get_contents()
    strs = titles + [tag for these in tags for tag in these]
    assert set(re.findall(r"task-[AB]", " ".join(strs))) == {"task-B"}
    # group: A averages one subject, B both
    avg_dir = deriv_root / "sub-average" / "eeg"
    for task, n in (("A", 1), ("B", 2)):
        fname = avg_dir / f"sub-average_task-{task}_proc-clean_ave.fif"
        evoked = mne.read_evokeds(fname, condition=0)
        assert isinstance(evoked, mne.Evoked)
        assert evoked.nave == n, task  # grand_average sets nave to the N averaged
    report = mne.open_report(avg_dir / "sub-average_report.h5")
    titles, _, _ = report.get_contents()
    assert set(re.findall(r"task-[AB]", " ".join(titles))) == {"task-A", "task-B"}
    want = "N = 1 (1 subject excluded due to missing data)"
    assert any(title.endswith(want) for title in titles), titles


@pytest.mark.dataset_test
def test_session_specific_mri(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test of (faked) session-specific MRIs."""
    # The BIDS side of this dataset is ~1.8G, and the pipeline only ever reads it
    # (everything it writes goes under deriv_root, set below), so symlink rather
    # than copy -- copying it does not fit in a typical /tmp tmpfs. The FreeSurfer
    # derivatives below are copied for real, because source/_01_make_bem_surfaces
    # can write BEM surfaces into subjects_dir, which through a symlink would
    # corrupt the user's cached dataset.
    dataset = "MNE-funloc-data"
    test_options = TEST_SUITE[dataset]
    config = test_options.get("config", f"config_{dataset}.py")
    config_path = BIDS_PIPELINE_DIR / "tests" / "configs" / config
    config_obj = _import_config(config_path=config_path)
    # copy the dataset to a tmpdir, and in the destination location make it
    # seem like there's only one subj with different MRIs for different sessions
    new_bids_path = BIDSPath(root=tmp_path / dataset, subject="01", session="a")
    assert new_bids_path.root is not None
    # sub-01/* → sub-01/ses-a/* ;  sub-02/* → sub-01/ses-b/*
    for src_subj, dst_sess in (("01", "a"), ("02", "b")):
        src_dir = config_obj.bids_root / f"sub-{src_subj}"
        dst_dir = new_bids_path.root / "sub-01" / f"ses-{dst_sess}"
        for walk_root, dirs, files in src_dir.walk():
            offset = walk_root.relative_to(src_dir)
            for _dir in dirs:
                (dst_dir / offset / _dir).mkdir(parents=True)
            for _file in files:
                bp = get_bids_path_from_fname(walk_root / _file)
                bp.update(root=new_bids_path.root, subject="01", session=dst_sess)
                # rewrite scans.tsv files to have correct filenames in it
                if _file.endswith("scans.tsv"):
                    lines = [
                        line.replace(f"sub-{src_subj}", f"sub-01_ses-{dst_sess}")
                        for line in (walk_root / _file).read_text().split("\n")
                    ]
                    (dst_dir / offset / bp.basename).write_text("\n".join(lines))
                # For all other files, a simple copy suffices; rewriting
                # `raw.info["subject_info"]["his_id"]` is not necessary because MNE-BIDS
                # overwrites it with the value in `participants.tsv` anyway.
                else:
                    os.symlink(walk_root / _file, dst_dir / offset / bp.basename)
    # emptyroom
    src_dir = config_obj.bids_root / "sub-emptyroom"
    dst_dir = new_bids_path.root / "sub-emptyroom"
    shutil.copytree(src=src_dir, dst=dst_dir, copy_function=os.symlink)
    # root-level files (dataset description, etc)
    src_dir = config_obj.bids_root
    dst_dir = new_bids_path.root
    files = [f for f in src_dir.iterdir() if f.is_file()]
    for _file in files:
        # in theory we should rewrite `participants.tsv` to remove the `sub-02` line,
        # but in practice it will just get ignored so we won't bother.
        os.symlink(_file, dst_dir / _file.name)
    # derivatives (freesurfer files)
    src_dir = config_obj.bids_root / "derivatives" / "freesurfer" / "subjects"
    dst_dir = new_bids_path.root / "derivatives" / "freesurfer" / "subjects"
    dst_dir.mkdir(parents=True)
    freesurfer_subject_mapping = {"sub-01": "sub-01_ses-a", "sub-02": "sub-01_ses-b"}
    for walk_root, dirs, files in src_dir.walk():
        # change "root" so that in later steps of the walk when we're inside a subject's
        # dir, the "offset" (folders between dst_dir and filename) will be correct
        new_root = walk_root
        if "sub-01" in walk_root.parts or "sub-02" in walk_root.parts:
            new_root = Path(
                *[freesurfer_subject_mapping.get(p, p) for p in new_root.parts]
            )
        offset = new_root.relative_to(src_dir)
        # the actual subject dirs need their names changed
        for _dir in dirs:
            _dir = freesurfer_subject_mapping.get(_dir, _dir)
            (dst_dir / offset / _dir).mkdir()
        # for filenames that contain the subject identifier (BEM files, morph maps),
        # we need to change the filename too, not just parent folder name
        for _file in files:
            dst_file = _file
            for subj in freesurfer_subject_mapping:
                if subj in dst_file:
                    dst_file = dst_file.replace(subj, freesurfer_subject_mapping[subj])
                    break
            shutil.copyfile(src=walk_root / _file, dst=dst_dir / offset / dst_file)
    # update config so that `subjects_dir` and `deriv_root` also point to the tempdir
    extra_config = f"""
from pathlib import Path
subjects_dir = "{new_bids_path.root / "derivatives" / "freesurfer" / "subjects"}"
deriv_root = Path("{new_bids_path.root}") / "derivatives" / "mne-bids-pipeline" / "MNE-funloc-data"
"""  # noqa E501
    extra_path = tmp_path / "extra_config.py"
    extra_path.write_text(extra_config)
    monkeypatch.setenv("_MNE_BIDS_STUDY_TESTING_EXTRA_CONFIG", str(extra_path))
    # Run the tests.
    steps = test_options.get("steps", ())
    command = ["mne_bids_pipeline", str(config_path), f"--steps={','.join(steps)}"]
    # hack in the new bids_root
    command.append(f"--root-dir={new_bids_path.root}")
    if "--pdb" in sys.argv:
        command.append("--n_jobs=1")
    monkeypatch.setenv("_MNE_BIDS_STUDY_TESTING", "true")
    monkeypatch.setattr(sys, "argv", command)
    with capsys.disabled():
        print()
        main()
    # check some things that are indicative of different MRIs being used in each session
    results = list()
    for sess in ("a", "b"):
        fname = (
            new_bids_path.root
            / "derivatives"
            / "mne-bids-pipeline"
            / "MNE-funloc-data"
            / "sub-01"
            / f"ses-{sess}"
            / "meg"
            / f"sub-01_ses-{sess}_report.h5"
        )
        assert fname.is_file()
        report = read_hdf5(fname, title="mnepython")
        coregs = next(
            filter(lambda x: x["dom_id"] == "Sensor_alignment", report["_content"])
        )
        pattern = re.compile(
            r"Average distance from (?P<npts>\d+) digitized points to head: "
            r"(?P<dist>\d+(?:\.\d+)?) mm"
        )
        result = pattern.search(coregs["html"])
        assert result is not None
        assert float(result.group("dist")) < 3  # fit between pts and outer_skin < 3 mm
        results.append(result.groups())
    assert results[0] != results[1]  # different npts and/or different mean distance


@pytest.mark.parametrize(
    "runs",
    [
        pytest.param([0, 1, 2], id="0,1,2"),
        pytest.param([3, 4, 5, 6], id="3,4,5,6"),
    ],
)
def test_all_runs_picked(tmp_path: Path, runs: list[str]) -> None:
    """Test that if a task is given, only runs from that task are scanned."""
    subject = "001"
    task = "FCSRT"
    session = "M0"
    config_path, _, _ = _fake_study(  # gh-1140
        tmp_path,
        subjects=[subject],
        task=task,
        sessions=(session,),
        runs=tuple(f"{r:02d}" for r in runs),
        suffixes=("channels.tsv", "events.tsv", "eeg.vhdr"),
        config=dict(subjects=[subject], runs="all"),
    )
    config = _import_config(config_path=config_path)
    cfg = get_config_data_quality(config=config, subject=subject, session=session)
    ssrt = _get_ssrt(config=config, which=("runs",))
    assert len(ssrt) == len(runs)
    for ri, (this_subject, this_session, this_run, this_task) in enumerate(ssrt):
        assert this_subject == subject
        assert this_session == session
        assert this_run is not None
        assert this_task == task
        assert int(this_run) == runs[ri]
        fnames = get_input_fnames_data_quality(
            cfg=cfg, subject=subject, session=session, run=this_run, task=this_task
        )
        for key, path in fnames.items():
            assert path.fpath.is_file(), f"File for {key=} not found: {path.fpath}"


@pytest.fixture()
def fake_freesurfer_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake a minimal FreeSurfer installation (license + fsaverage dir only)."""
    fs_home = tmp_path / "freesurfer_home"
    (fs_home / "license.txt").parent.mkdir(parents=True, exist_ok=True)
    (fs_home / "license.txt").touch()
    (fs_home / "subjects" / "fsaverage").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FREESURFER_HOME", str(fs_home))
    return fs_home


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config_path: Path,
    steps: str,
) -> None:
    monkeypatch.setenv("_MNE_BIDS_STUDY_TESTING", "true")
    monkeypatch.setattr(
        sys, "argv", ["mne_bids_pipeline", str(config_path), f"--steps={steps}"]
    )
    with capsys.disabled():
        print()
        main()


@pytest.mark.filterwarnings("ignore:Channel locations not available:RuntimeWarning")
def test_ica_keeps_eeg_in_meg_eeg_data(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Test that ICA uses EEG channels recorded along with MEG (gh-1343)."""
    ch_types = ["mag"] * 4 + ["eeg"] * 4
    ch_names = [f"MEG{ii:04d}" for ii in range(4)] + ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(ch_names, 100.0, ch_types)
    data = np.random.default_rng(0).standard_normal((len(ch_names), 6000))
    data *= np.array([1e-12 if kind == "mag" else 1e-5 for kind in ch_types])[:, None]
    raw = mne.io.RawArray(data, info)
    raw.info["line_freq"] = 50.0
    raw.set_montage("easycap-M1")
    raw.set_annotations(mne.Annotations(np.arange(2.0, 58.0, 1.0), 0.0, "zzz"))
    config_path, bids_root, deriv_root = (
        tmp_path / "config.py",
        tmp_path / "fake",
        tmp_path / "derivatives",
    )
    bids_path = BIDSPath(root=bids_root, subject="01", task="av", datatype="meg")
    write_raw_bids(raw, bids_path, format="FIF", allow_preload=True, verbose=False)
    _write_pipeline_config(
        config_path,
        bids_root=bids_root,
        deriv_root=deriv_root,
        ch_types=["meg", "eeg"],
        data_type="meg",
        spatial_filter="ica",
        ica_n_components=4,
    )
    steps = "init,preprocessing/_01a,preprocessing/_04,preprocessing/_06a1"
    _run_main(monkeypatch, capsys, config_path, steps)
    (ica_path,) = deriv_root.rglob("*_proc-icafit_ica.fif")
    assert mne.preprocessing.read_ica(ica_path).ch_names == ch_names


@pytest.mark.parametrize(
    ("on_error", "n_jobs"),
    [
        pytest.param("continue", 1, id="continue-serial"),
        pytest.param("abort", 1, id="abort-serial"),
        pytest.param("debug", 1, id="debug-serial"),
        pytest.param("continue", 2, id="continue-parallel"),
        pytest.param("abort", 2, id="abort-parallel"),
    ],
)
def test_on_error(
    on_error: str,
    n_jobs: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that `on_error` controls whether the pipeline aborts or continues.

    The "-parallel" cases (n_jobs=2) matter because with n_jobs>1 subjects are
    dispatched to separate (loky) worker processes; see _make_fake_bids_dataset.
    """
    subjects = ["01", "02", "03", "04"] if n_jobs > 1 else ["01", "02"]
    task = "task1"
    config_path, _, deriv_root = _fake_study(
        tmp_path,
        subjects=subjects,
        task=task,
        config=dict(subjects=subjects, task=task, on_error=on_error, n_jobs=n_jobs),
    )

    debug_calls: list[None] = []
    if on_error == "debug":
        # Don't actually drop into an interactive debugger.
        monkeypatch.setattr("pdb.post_mortem", lambda tb: debug_calls.append(None))

    steps = "preprocessing/data_quality"
    if on_error == "debug":
        with pytest.raises(SystemExit):
            _run_main(monkeypatch, capsys, config_path, steps)
        assert debug_calls == [None]
    elif on_error == "abort":
        with pytest.raises(Exception):  # noqa: B017
            _run_main(monkeypatch, capsys, config_path, steps)
    else:
        assert on_error == "continue"
        _run_main(monkeypatch, capsys, config_path, steps)
        # Every subject should show up in the log, proving that none were
        # skipped due to an early abort, even under real parallel execution.
        log_files = list(deriv_root.glob("task-*_log.xlsx"))
        assert len(log_files) == 1, log_files
        sheets = pd.read_excel(log_files[0], sheet_name=None)
        (df,) = [df for name, df in sheets.items() if "data_quality" in name]
        seen_subjects = sorted(df["subject"].astype(str).str.zfill(2).unique())
        assert seen_subjects == subjects
        assert (~df["success"]).all()


@pytest.mark.parametrize("on_error", ["continue", "abort"])
def test_recon_all_on_error(
    on_error: str,
    monkeypatch: pytest.MonkeyPatch,
    fake_freesurfer_home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that recon-all also honors `on_error` (gh-1022)."""
    subjects = ["01", "02"]
    task = "task1"
    config_path, _, _ = _fake_study(
        tmp_path,
        subjects=subjects,
        task=task,
        config=dict(
            subjects=subjects,
            task=task,
            subjects_dir=tmp_path / "fake" / "derivatives" / "freesurfer" / "subjects",
            on_error=on_error,
        ),
    )

    # Replace the actual recon-all subprocess call with one that fails
    # unconditionally, and keep track of how many subjects were attempted (this
    # step is not tested under n_jobs>1, so the monkeypatch is reliable here).
    calls: list[None] = []

    def _raise(cmd: list[str], **kwargs: Any) -> None:
        calls.append(None)
        raise RuntimeError("Simulated recon-all failure for on_error test")

    monkeypatch.setattr(_01_recon_all, "run_subprocess", _raise)

    steps = "freesurfer/recon_all"
    if on_error == "abort":
        with pytest.raises(RuntimeError, match="Simulated recon-all failure"):
            _run_main(monkeypatch, capsys, config_path, steps)
    else:
        assert on_error == "continue"
        _run_main(monkeypatch, capsys, config_path, steps)

    # "continue" should process every subject; "abort" should stop as soon as
    # the first subject fails.
    if on_error == "continue":
        assert len(calls) == len(subjects)
    else:
        assert len(calls) == 1


def test_recon_all_skips_existing(
    monkeypatch: pytest.MonkeyPatch,
    fake_freesurfer_home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that recon-all is skipped when its output already exists (gh-1022)."""
    subject = "01"
    task = "task1"
    subjects_dir = tmp_path / "fake" / "derivatives" / "freesurfer" / "subjects"
    config_path, _, _ = _fake_study(
        tmp_path,
        subjects=[subject],
        task=task,
        config=dict(subjects=[subject], task=task, subjects_dir=subjects_dir),
    )
    # Pre-create the sentinel output file that marks recon-all as already done.
    aseg = subjects_dir / f"sub-{subject}" / "mri" / "aparc+aseg.mgz"
    aseg.parent.mkdir(parents=True, exist_ok=True)
    aseg.touch()

    calls: list[None] = []

    def _raise(cmd: list[str], **kwargs: Any) -> None:
        calls.append(None)
        raise RuntimeError("recon-all should not have been invoked")

    monkeypatch.setattr(_01_recon_all, "run_subprocess", _raise)

    _run_main(monkeypatch, capsys, config_path, "freesurfer/recon_all")

    assert calls == []
