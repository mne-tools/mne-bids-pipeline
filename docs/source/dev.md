# Dev version

## v1.11.0 (unreleased)

### :new: New features & enhancements

- Added [`ignore_warnings`][mne_bids_pipeline._config.ignore_warnings] config option to allow users to specify warnings to ignore when calling `read_raw_bids` (#1224 by @larsoner)
- Added tracking of the current step in the terminal title (#1266 by @larsoner)
- Added a "Pipeline flow" section to the reports with an auto-generated diagram of the steps that ran for a subject and the files they passed to one another (#1291 by @larsoner)
- Added a new denoising technique, oversampled temporal projection, to the preprocessing steps (#1297 by @nordme and @sylvchev)
- Added [`report_image_format`][mne_bids_pipeline._config.report_image_format] config option to control the encoding of images embedded in reports, e.g. `dict(raster="png")` to trade larger reports for faster processing (#1300 by @larsoner)
- Report HDF5 and HTML files are no longer rewritten when a step did not modify the report (requires MNE-Python ≥ 1.13; older versions keep the previous always-save behavior) (#1300 by @larsoner)
- [`report_image_format`][mne_bids_pipeline._config.report_image_format] now accepts `dict(raster="webp-lossy")`, which encodes about as fast as PNG while producing reports roughly 3× smaller (requires MNE-Python ≥ 1.13) (#1304 by @larsoner)
- Added the [`dask_cluster`][mne_bids_pipeline._config.dask_cluster] option to attach to an external Dask cluster, e.g. on an HPC system via [dask-jobqueue](https://jobqueue.dask.org) (SLURM, PBS, SGE, …), with [`dask_worker_startup_timeout`][mne_bids_pipeline._config.dask_worker_startup_timeout] controlling how long to wait for queued workers; step log messages now also reach each Dask worker's log (e.g., the SLURM job log) (#1307 by @larsoner)
- Added `"jamica"` as an [`ica_algorithm`][mne_bids_pipeline._config.ica_algorithm] option to fit a single-model adaptive mixture ICA (AMICA) decomposition using the [jamica](https://snesmaeili.github.io/jamica/) package (requires MNE-Python ≥ 1.13) (#1320 by @drammock)
- Added [`ica_fit_params`][mne_bids_pipeline._config.ica_fit_params] config option to pass extra `fit_params` to `mne.preprocessing.ICA`, e.g. to loosen convergence tolerances (#1320 by @larsoner)
- Added [`eeg_online_reference_channel`][mne_bids_pipeline._config.eeg_online_reference_channel] to include the online reference electrode as a flat channel when computing an average EEG reference (#1184 by @jschepers and @larsoner)
- Added [`allow_missing_tasks`][mne_bids_pipeline._config.allow_missing_tasks] to process subjects and sessions that lack some of the requested tasks. Each one is processed with the tasks it has. When it is `False` (the default), such datasets now fail at startup with an error naming the subject, session, and task so they can be added to `exclude_subjects` if needed (#1338 by @larsoner)
- Added [`mf_mc_adjust_dig`][mne_bids_pipeline._config.mf_mc_adjust_dig] to adjust the cHPI coil digitization locations during head position estimation, optionally for only some subjects or sessions, including `"per-coil"` adjustment with MNE-Python ≥ 1.14 (#1338 by @larsoner)

### :warning: Behavior changes

- The default for [`mne_log_level`][mne_bids_pipeline._config.mne_log_level] has been changed from `'error'` to `'warning'` to make possible dataset and processing errors more visible (#1224 by @larsoner)
- The EEG reference is now also set on the raw data cleaned by ICA or SSP (`*_proc-clean_raw.fif`, also used for resting-state noise covariances), matching the epochs. Previously it was only set there for an average reference with [`ica_use_icalabel`][mne_bids_pipeline._config.ica_use_icalabel] (#1184 by @jschepers and @larsoner)
- ZapLine line-noise removal now uses `mne-denoise` instead of `meegkit`. [`zapline_fline`][mne_bids_pipeline._config.zapline_fline] continues to control the line frequency and whether ZapLine is enabled; `zapline_iter` has been removed with no direct replacement, and advanced behavior can be configured with [`zapline_extra_kws`][mne_bids_pipeline._config.zapline_extra_kws]. ZapLine and notch filtering cannot be enabled together (#1313 by @BabaSanfour).
- The default for [`epochs_tmax`][mne_bids_pipeline._config.epochs_tmax] is now `None`, which uses [`rest_epochs_duration`][mne_bids_pipeline._config.rest_epochs_duration] for resting-state data and `0.5` (as before) otherwise. Resting-state epochs that would skip data because `epochs_tmax` is too short now raise an error (#1173 by @Shreyanshsingh23)

### :package: Requirements

- Minimum supported versions were raised to Python 3.11, MNE-Python 1.8, MNE-BIDS 0.16, and joblib 1.4.1, following [SPEC 0](https://scientific-python.org/specs/spec-0000) (#1289 by @larsoner)
- Added `jamica` as a dependency for the new [`ica_algorithm`][mne_bids_pipeline._config.ica_algorithm] option `"jamica"` (#1320 by @drammock)
- The minimum supported Python version was raised to 3.11.5 so that patched versions of `soupsieve` (a transitive dependency via `jupyter-server-proxy`) can be installed (#1335 by @larsoner)

### :bug: Bug fixes

- Fixed ICA fitting crashing for a session that lacks a run present in another session of the same subject: the step looked up the runs of all of the subject's sessions instead of only the current one (#1339 by @funkekaiser)
- Fixed config validation of subject/session dicts: [`ssp_ecg_channel`][mne_bids_pipeline._config.ssp_ecg_channel] now accepts the documented `"default"` key, and a missing subject in [`eog_channels`][mne_bids_pipeline._config.eog_channels] now raises an informative error instead of crashing (#1338 by @larsoner)
- Fixed bug where the raw data cleaned by ICA or SSP (`*_proc-clean_raw.fif`, also used for the empty-room or resting-state noise covariance) did not have [`regress_artifact`][mne_bids_pipeline._config.regress_artifact] applied (#1323 by @larsoner)
- Fixed crashes with [`regress_artifact`][mne_bids_pipeline._config.regress_artifact] when the artifact channels are missing from the empty-room recording (which is now left unregressed) or when the filtered data were split across multiple files (#1323 by @larsoner)
- Fixed ICA: fitting no longer crashes when a separate resting-state recording is present, artifact detection no longer uses the empty-room recording (which skipped EOG detection when it lacked EOG channels), ECG epochs are now created from all runs rather than only the first, and artifact-detection log messages now include the task (#1323 by @larsoner)
- Fixed spurious recomputation of the `init` steps on every run: the subject report was declared as a cached output but is legitimately rewritten by later steps, so its modification time always mismatched (#1300 by @larsoner)
- Fixed report section ordering: run-specific sections now always appear in run order, even when parallelization across runs finishes them out of order (#1293 by @larsoner)
- All `FileLock` acquisitions now time out after 10 minutes, so a contended lock raises an error naming the file rather than hanging the run forever (#1301 by @larsoner)
- Handle contrasts with too few epochs for cross-validation by saving NaN scores, excluding invalid subject-level results from group statistics, and reporting the effective sample size (#1265 by @viranovskaya)
- Raise an informative error if [`rest_epochs_duration`][mne_bids_pipeline._config.rest_epochs_duration] is not set for resting-state data and document the parameter (#1272 by @viranovskaya)
- Fixed bug where [`log_level`][mne_bids_pipeline._config.log_level] was not being applied to the MBPlogger (#1224 by @larsoner)
- Corrected import order: remove channels before setting template montage as stated in [`eeg_template_montage`][mne_bids_pipeline._config.eeg_template_montage] (#1220 by @dnacombo)
- Fixed crash when concatenating epochs from runs with different bad channels. The pipeline now uses the union of bad channels across runs. (#1242 by @hoechenberger)
- Fixed a small CSP labeling glitch in the report. (#1241 by @hoechenberger)
- Fixed bug where [`on_error`][mne_bids_pipeline._config.on_error] `"continue"` and `"debug"` were not respected by the `init` and `freesurfer/recon_all` steps, which could abort the whole run instead of moving on to (or debugging) the next subject (#1022 by @larsoner)
- The pipeline now recognizes source space files named with a dash between the spacing letters and number (e.g., `sample-oct-6-src.fif`), avoiding needless recomputation (#1047 by @larsoner)
- Fixed the group-average report titles when subjects are excluded for missing data (e.g., `N = 11 subjects excluded …` for one of two subjects), and the [`mf_reference_run`][mne_bids_pipeline._config.mf_reference_run] error message, which now names the task whose runs were checked (#1338 by @larsoner)

[//5]: # (### :books: Documentation)

### :medical_symbol: Code health and infrastructure

- Pinned Python version for development to 3.13. (#1243 by @hoechenberger)
- Improved the accounting of options used in each step (#1268 by @larsoner)
- The CSP decoding step now band-pass filters the epochs once per passband instead of once per table row, cutting its runtime roughly in half with identical results (#1304 by @larsoner)
- The pipeline flow recordings are now read and written with the standard-library `json` module rather than `json_tricks` (about 8× faster for their plain-JSON schema) and memoized per process, so a step no longer re-parses the whole recording on each of its calls (#1305 by @larsoner)
- Moved from `lefthook` to `prek` for pre-commit hooks, matching MNE-Python, and removed the no-longer-needed bot workflow that pushed commits to trigger CircleCI on Dependabot PRs (#1310 by @larsoner)
- Added `AGENTS.md` (and a `CLAUDE.md` pointing to it) with guidance for AI coding agents, deferring to MNE-Python's policy on AI assistance (#1317 by @larsoner)
- Stopped using the `inplace` keyword of pandas methods, which pandas 3.1 deprecates (#1323 by @larsoner)
