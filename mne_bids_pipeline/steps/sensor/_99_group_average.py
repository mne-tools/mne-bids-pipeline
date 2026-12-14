"""Group average at the sensor level.

The M/EEG-channel data are averaged for group averages.
"""

import os
import os.path as op
from collections.abc import Sequence
from functools import partial
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath
from scipy.io import loadmat, savemat

from mne_bids_pipeline._config_utils import (
    _allow_missing_sessions,
    _bids_kwargs,
    _get_task_conditions_dict,
    _get_task_contrasts,
    _get_task_decoding_contrasts,
    _get_task_float,
    _pl,
    _restrict_analyze_channels,
    get_eeg_reference,
    get_sessions,
    get_subjects,
    get_subjects_given_session,
    get_subjects_sessions,
)
from mne_bids_pipeline._decoding import _handle_csp_args
from mne_bids_pipeline._logging import gen_log_kwargs, logger
from mne_bids_pipeline._parallel import get_parallel_backend, parallel_func
from mne_bids_pipeline._report import (
    _all_conditions,
    _contrasts_to_names,
    _get_prefix_tags,
    _open_report,
    _plot_decoding_time_generalization,
    _plot_full_epochs_decoding_scores,
    _plot_time_by_time_decoding_scores_gavg,
    _sanitize_cond_tag,
    add_csp_grand_average,
    add_event_counts,
    plot_time_by_time_decoding_t_values,
)
from mne_bids_pipeline._run import (
    _ignore_warnings,
    _prep_out_files,
    _update_for_splits,
    failsafe_run,
    save_logs,
)
from mne_bids_pipeline.typing import FloatArrayT, InFilesT, OutFilesT, TypedDict


def get_input_fnames_average_evokeds(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
) -> InFilesT:
    in_files = dict()
    # for each session, only use subjects who actually have data for that session
    subjects = get_subjects_given_session(cfg, session)
    for this_subject in subjects:
        in_files[f"evoked-{this_subject}"] = BIDSPath(
            subject=this_subject,
            session=session,
            task=task,
            acquisition=cfg.acq,
            run=None,
            recording=cfg.rec,
            space=cfg.space,
            suffix="ave",
            extension=".fif",
            datatype=cfg.datatype,
            root=cfg.deriv_root,
            check=False,
        )
    return in_files


@failsafe_run(
    get_input_fnames=get_input_fnames_average_evokeds,
)
def average_evokeds(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
    in_files: InFilesT,
) -> OutFilesT:
    logger.info(**gen_log_kwargs(message="Creating grand averages"))
    # Container for all conditions:
    conditions = _all_conditions(cfg=cfg, task=task)
    evokeds_nested: list[list[mne.Evoked]] = [list() for _ in range(len(conditions))]

    subjects = get_subjects_given_session(cfg, session)
    n_subjects = len(subjects)
    for this_subject in subjects:
        fname_in = in_files.pop(f"evoked-{this_subject}")
        these_evokeds = mne.read_evokeds(fname_in.fpath)
        assert isinstance(these_evokeds, list)
        for idx, evoked in enumerate(these_evokeds):
            assert isinstance(evoked, mne.Evoked)
            evokeds_nested[idx].append(evoked)  # Insert into the container
    del this_subject
    assert subject == "average", subject  # make sure we didn't bungle it

    evokeds: list[mne.Evoked] = list()
    for these_evokeds in evokeds_nested:
        if not these_evokeds:  # empty
            continue
        with _ignore_warnings("Only a single dataset was passed"):
            evokeds.append(
                mne.grand_average(
                    these_evokeds, interpolate_bads=cfg.interpolate_bads_grand_average
                )  # Combine subjects
            )
        # Keep condition in comment
        evokeds[-1].comment = "Grand average: " + these_evokeds[0].comment

    out_files = dict()
    fname_out = out_files["evokeds"] = BIDSPath(
        subject=subject,
        session=session,
        task=task,
        acquisition=cfg.acq,
        run=None,
        processing="clean",
        recording=cfg.rec,
        space=cfg.space,
        suffix="ave",
        extension=".fif",
        datatype=cfg.datatype,
        root=cfg.deriv_root,
        check=False,
    )
    # short-circuit, writing a dummy file (can be needed when no data present for a
    # given missing run)
    fname_verbose = fname_out.fpath.with_suffix(".fif.IS_INTENTIONALLY_EMPTY.txt")
    if not evokeds:
        msg = "No evoked data present for any subject, writing empty file."
        logger.info(**gen_log_kwargs(message=msg))
        fname_out.fpath.write_bytes(b"")
        fname_verbose.write_text("No evoked data present for any subject.\n", "utf-8")
        return _prep_out_files(exec_params=exec_params, out_files=out_files)
    fname_verbose.unlink(missing_ok=True)  # should remove if previously written

    if not fname_out.fpath.parent.exists():
        os.makedirs(fname_out.fpath.parent)

    msg = f"Saving grand-averaged evoked sensor data: {fname_out.basename}"
    logger.info(**gen_log_kwargs(message=msg))
    mne.write_evokeds(fname_out.fpath, evokeds, overwrite=True)
    if exec_params.interactive:
        for evoked in evokeds:
            evoked.plot()

    # Reporting
    evokeds = [_restrict_analyze_channels(evoked, cfg) for evoked in evokeds]
    with _open_report(
        cfg=cfg, exec_params=exec_params, subject=subject, session=session, task=task
    ) as report:
        # Add event stats.
        add_event_counts(
            cfg=cfg,
            report=report,
            subject=subject,
            session=session,
            task=task,
        )

        # Evoked responses
        if evokeds:
            n_contrasts = len(cfg.contrasts)
            n_signals = len(evokeds) - n_contrasts
            msg = (
                f"Adding {n_signals} evoked response{_pl(n_signals)} and "
                f"{n_contrasts} contrast{_pl(n_contrasts)} using N={n_subjects} "
                "subject(s) to the report"
            )
        else:
            msg = "No evoked conditions or contrasts found."
        logger.info(**gen_log_kwargs(message=msg))
        # construct the common part of the titles
        _title = f"N = {n_subjects}"
        if n_missing := (len(cfg.subjects) - n_subjects):
            _title += (
                f" ({n_missing} subject{_pl(n_missing)} excluded due to missing data)"
            )
        for condition, evoked in zip(conditions, evokeds):
            prefix, extra_tags = _get_prefix_tags(
                cfg=cfg, task=task, condition=condition
            )
            tags = ("evoked",) + extra_tags
            if condition in cfg.conditions:
                title = f"Average (sensor){prefix}, {_title}"
            else:  # It's a contrast of two conditions.
                title = f"Average (sensor) contrast{prefix}, {_title}"
                tags = tags + ("contrast",)
            with _ignore_warnings("No .* channel locations found, cannot create"):
                report.add_evokeds(
                    evokeds=evoked,
                    titles=title,
                    projs=False,
                    tags=tags,
                    n_time_points=cfg.report_evoked_n_time_points,
                    # captions=evoked.comment,  # TODO upstream
                    replace=True,
                    n_jobs=1,  # don't auto parallelize
                )

    assert len(in_files) == 0, list(in_files)
    return _prep_out_files(exec_params=exec_params, out_files=out_files)


class ClusterAcrossTime(TypedDict):
    times: FloatArrayT
    p_value: float


def _decoding_cluster_permutation_test(
    scores: FloatArrayT,
    times: FloatArrayT,
    cluster_forming_t_threshold: float | None,
    n_permutations: int,
    random_seed: int,
) -> tuple[FloatArrayT, list[ClusterAcrossTime], int]:
    """Perform a cluster permutation test on decoding scores.

    The clusters are formed across time points.
    """
    t_vals, all_clusters, cluster_p_vals, H0 = mne.stats.permutation_cluster_1samp_test(
        X=scores,
        threshold=cluster_forming_t_threshold,
        n_permutations=n_permutations,
        adjacency=None,  # each time point is "connected" to its neighbors
        out_type="mask",
        tail=1,  # one-sided: significantly above chance level
        seed=random_seed,
        verbose="error",  # ignore No clusters found
    )
    n_permutations = H0.size - 1

    # Convert to a list of Clusters
    clusters = []
    for cluster_idx, cluster_time_slice in enumerate(all_clusters):
        cluster_times = times[cluster_time_slice]
        cluster_p_val = cluster_p_vals[cluster_idx]
        cluster = ClusterAcrossTime(times=cluster_times, p_value=cluster_p_val)
        clusters.append(cluster)

    return t_vals, clusters, n_permutations


def _get_epochs_in_files(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
) -> InFilesT:
    in_files = dict()
    # here we just need one subject's worth of Epochs, to get the time domain. But we
    # still must be careful that the subject actually has data for the requested session
    subjects = get_subjects_given_session(cfg, session)
    in_files["epochs"] = BIDSPath(
        subject=subjects[0],
        session=session,
        task=task,
        acquisition=cfg.acq,
        run=None,
        recording=cfg.rec,
        space=cfg.space,
        suffix="epo",
        extension=".fif",
        datatype=cfg.datatype,
        root=cfg.deriv_root,
        check=False,
    )
    _update_for_splits(in_files, "epochs", single=True)
    return in_files


def _decoding_out_fname(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    cond_1: str | None,
    cond_2: str | None,
    task: str | None,
    kind: str,
    extension: str = ".mat",
) -> BIDSPath:
    if cond_1 is None:
        assert cond_2 is None
        processing = ""
    else:
        assert cond_2 is not None
        processing = f"{cond_1}+{cond_2}+"
    processing = (
        f"{processing}{kind}+{cfg.decoding_metric}".replace(op.sep, "")
        .replace("_", "-")
        .replace("-", "")
    )
    return BIDSPath(
        subject=subject,
        session=session,
        task=task,
        acquisition=cfg.acq,
        run=None,
        recording=cfg.rec,
        space=cfg.space,
        processing=processing,
        suffix="decoding",
        extension=extension,
        datatype=cfg.datatype,
        root=cfg.deriv_root,
        check=False,
    )


def _get_input_fnames_decoding(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
    cond_1: str,
    cond_2: str,
    kind: str,
    extension: str = ".mat",
) -> InFilesT:
    in_files = _get_epochs_in_files(
        cfg=cfg, subject="ignored", session=session, task=task
    )
    subjects = get_subjects_given_session(cfg, session)
    for this_subject in subjects:
        in_files[f"scores-{this_subject}"] = _decoding_out_fname(
            cfg=cfg,
            subject=this_subject,
            session=session,
            task=task,
            cond_1=cond_1,
            cond_2=cond_2,
            kind=kind,
            extension=extension,
        )
    return in_files


def _exclude_all_nan_decoding_subjects(
    *,
    mean_scores: FloatArrayT,
    subjects: Sequence[str],
    contrast_msg: str,
) -> tuple[FloatArrayT, list[str]]:
    """Exclude subject-level decoding results that contain only NaNs."""
    if mean_scores.shape[0] != len(subjects):
        raise ValueError(
            "The number of subject score arrays does not match the subject list: "
            f"{mean_scores.shape[0]} != {len(subjects)}"
        )

    all_nan = np.asarray(
        np.isnan(mean_scores)
        if mean_scores.ndim == 1
        else np.isnan(mean_scores).all(axis=tuple(range(1, mean_scores.ndim))),
        dtype=bool,
    ).reshape(-1)
    excluded_subjects = [
        this_subject for this_subject, exclude in zip(subjects, all_nan) if exclude
    ]
    if excluded_subjects:
        joined_subjects = ", ".join(excluded_subjects)
        msg = (
            f"Excluding {len(excluded_subjects)} subject(s) from the group decoding "
            f"average for {contrast_msg} because their scores are all NaN: "
            f"{joined_subjects}."
        )
        logger.warning(**gen_log_kwargs(message=msg))

    valid_subjects = [
        this_subject for this_subject, exclude in zip(subjects, all_nan) if not exclude
    ]
    return mean_scores[~all_nan], valid_subjects


@failsafe_run(
    get_input_fnames=partial(
        _get_input_fnames_decoding,
        kind="TimeByTime",
    ),
)
def average_time_by_time_decoding(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
    cond_1: str,
    cond_2: str,
    in_files: InFilesT,
) -> OutFilesT:
    contrast_msg = f"{cond_1} – {cond_2}"
    msg = f"Averaging time-by-time decoding results: {contrast_msg}"
    logger.info(**gen_log_kwargs(message=msg))
    # Get the time points from the very first subject. They are identical
    # across all subjects and conditions, so this should suffice.
    epochs = mne.read_epochs(in_files.pop("epochs").fpath, preload=False)
    decim = cfg.decoding_time_decim
    if cfg.decoding_time_generalization:
        decim = max(cfg.decoding_time_generalization_decim, decim)
    if decim > 1:
        epochs.decimate(decim, verbose="error")
    times = epochs.times
    del epochs

    time_points_shape: tuple[int, ...] = (len(times),)
    if cfg.decoding_time_generalization:
        time_points_shape += (len(times),)

    subjects = get_subjects_given_session(cfg, session)
    n_subjects_total = len(subjects)

    # Extract mean CV scores from all subjects.
    mean_scores: FloatArrayT = np.empty((n_subjects_total, *time_points_shape))

    # Remaining in_files are all decoding data
    assert len(in_files) == n_subjects_total, list(in_files.keys())
    for sub_idx, key in enumerate(list(in_files)):
        decoding_data = loadmat(in_files.pop(key))
        mean_scores[sub_idx, :] = decoding_data["scores"].mean(axis=0)

    mean_scores, subjects = _exclude_all_nan_decoding_subjects(
        mean_scores=mean_scores,
        subjects=subjects,
        contrast_msg=contrast_msg,
    )
    n_subjects = len(subjects)

    mean = np.full(time_points_shape, np.nan)
    mean_min = np.full(time_points_shape, np.nan)
    mean_max = np.full(time_points_shape, np.nan)
    mean_se = np.full(time_points_shape, np.nan)
    mean_ci_lower = np.full(time_points_shape, np.nan)
    mean_ci_upper = np.full(time_points_shape, np.nan)
    contrast_score_stats = {
        "cond_1": cond_1,
        "cond_2": cond_2,
        "times": times,
        "N": n_subjects,
        "subjects": subjects,
        "decim": decim,
        "mean": mean,
        "mean_min": mean_min,
        "mean_max": mean_max,
        "mean_se": mean_se,
        "mean_ci_lower": mean_ci_lower,
        "mean_ci_upper": mean_ci_upper,
        "cluster_all_times": np.array([]),
        "cluster_all_t_values": np.array([]),
        "cluster_t_threshold": np.nan,
        "cluster_n_permutations": np.nan,
        "clusters": list(),
    }

    # Cluster permutation test.
    # We can only permute for two or more subjects
    #
    # If we've performed time generalization, we will only use the diagonal
    # CV scores here (classifiers trained and tested at the same time
    # points).

    if n_subjects > 1:
        # Constrain cluster permutation test to time points of the
        # time-locked event or later.
        # We subtract the chance level from the scores as we'll be
        # performing a 1-sample test (i.e., test against 0)!
        idx = np.where(times >= 0)[0]

        if cfg.decoding_time_generalization:
            cluster_permutation_scores = mean_scores[:, idx, idx] - 0.5
        else:
            cluster_permutation_scores = mean_scores[:, idx] - 0.5

        cluster_permutation_times = times[idx]
        if cfg.cluster_forming_t_threshold is None:
            import scipy.stats

            cluster_forming_t_threshold = scipy.stats.t.ppf(
                1 - 0.05, len(cluster_permutation_scores) - 1
            )
        else:
            cluster_forming_t_threshold = cfg.cluster_forming_t_threshold

        t_vals, clusters, n_perm = _decoding_cluster_permutation_test(
            scores=cluster_permutation_scores,
            times=cluster_permutation_times,
            cluster_forming_t_threshold=cluster_forming_t_threshold,
            n_permutations=cfg.cluster_n_permutations,
            random_seed=cfg.random_state,
        )
        msg = f"Found {len(clusters)} cluster{_pl(clusters)} for {contrast_msg}"
        logger.info(**gen_log_kwargs(message=msg))

        contrast_score_stats.update(
            {
                "cluster_all_times": cluster_permutation_times,
                "cluster_all_t_values": t_vals,
                "cluster_t_threshold": cluster_forming_t_threshold,
                "clusters": clusters,
                "cluster_n_permutations": n_perm,
            }
        )

        del cluster_permutation_scores, cluster_permutation_times, n_perm

    # Now we can calculate some descriptive statistics on the mean scores.
    # We use the [:] here as a safeguard to ensure we don't mess up the
    # dimensions.
    #
    # For time generalization, all values (each time point vs each other)
    # are considered.
    if n_subjects:
        mean[:] = mean_scores.mean(axis=0)
        mean_min[:] = mean_scores.min(axis=0)
        mean_max[:] = mean_scores.max(axis=0)

    # Finally, for each time point, bootstrap the mean, and calculate the
    # SD of the bootstrapped distribution: this is the standard error of
    # the mean. We also derive 95% confidence intervals.
    if n_subjects:
        rng = np.random.default_rng(seed=cfg.random_state)
        for time_idx in range(len(times)):
            if cfg.decoding_time_generalization:
                data = mean_scores[:, time_idx, time_idx]
            else:
                data = mean_scores[:, time_idx]
            scores_resampled = rng.choice(
                data, size=(cfg.n_boot, n_subjects), replace=True
            )
            bootstrapped_means = scores_resampled.mean(axis=1)

            # SD of the bootstrapped distribution == SE of the metric.
            se = bootstrapped_means.std(ddof=1)
            ci_lower = np.quantile(bootstrapped_means, q=0.025)
            ci_upper = np.quantile(bootstrapped_means, q=0.975)

            mean_se[time_idx] = se
            mean_ci_lower[time_idx] = ci_lower
            mean_ci_upper[time_idx] = ci_upper

            del bootstrapped_means, se, ci_lower, ci_upper

    out_files = dict()
    out_files["mat"] = _decoding_out_fname(
        cfg=cfg,
        subject=subject,
        session=session,
        task=task,
        cond_1=cond_1,
        cond_2=cond_2,
        kind="TimeByTime",
    )
    savemat(out_files["mat"], contrast_score_stats)

    section = f"Decoding: time-by-time, N = {len(subjects)}"
    with _open_report(
        cfg=cfg, exec_params=exec_params, subject=subject, session=session, task=task
    ) as report:
        import matplotlib.pyplot as plt

        logger.info(**gen_log_kwargs(message="Adding time-by-time decoding results"))

        prefix, extra_tags = _get_prefix_tags(
            cfg=cfg, task=task, contrast=(cond_1, cond_2), add_contrast=True
        )
        tags = ("epochs", "contrast", "decoding") + extra_tags
        decoding_data = loadmat(out_files["mat"])
        effective_n = int(decoding_data["N"].squeeze())

        # Plot scores
        fig = _plot_time_by_time_decoding_scores_gavg(
            cfg=cfg,
            decoding_data=decoding_data,
        )
        if effective_n:
            caption = (
                f"Based on N={effective_n} subjects. Standard error and confidence "
                f"interval of the mean were bootstrapped with {cfg.n_boot} "
                f"resamples. CI must not be used for statistical inference here, "
                f"as it is not corrected for multiple testing."
            )
        else:
            caption = "No subjects had valid decoding scores for this contrast."
        if effective_n > 1:
            caption += (
                f" Time periods with decoding performance significantly above "
                f"chance, if any, were derived with a one-tailed "
                f"cluster-based permutation test "
                f"({decoding_data['cluster_n_permutations'].squeeze()} "
                f"permutations) and are highlighted in yellow."
            )
        title = f"Decoding over time: {cond_1} vs. {cond_2}"
        report.add_figure(
            fig=fig,
            title=title,
            caption=caption,
            section=section,
            tags=tags,
            replace=True,
        )
        plt.close(fig)

        # Plot t-values used to form clusters
        if effective_n > 1:
            fig = plot_time_by_time_decoding_t_values(decoding_data=decoding_data)
            t_threshold = np.round(decoding_data["cluster_t_threshold"], 3).item()
            caption = (
                f"Observed t-values. Time points with "
                f"t-values > {t_threshold} were used to form clusters."
            )
            report.add_figure(
                fig=fig,
                title=f"t-values across time{prefix}",
                caption=caption,
                section=section,
                tags=tags,
                replace=True,
            )
            plt.close(fig)

        if cfg.decoding_time_generalization:
            fig = _plot_decoding_time_generalization(
                decoding_data=decoding_data,
                metric=cfg.decoding_metric,
                kind="grand-average",
            )
            caption = (
                f"Time generalization (generalization across time, GAT): "
                f"each classifier is trained on each time point, and tested "
                f"on all other time points. The results were averaged across "
                f"N={decoding_data['N'].item()} subjects."
            )
            title = f"Time generalization{prefix}"
            report.add_figure(
                fig=fig,
                title=title,
                caption=caption,
                section=section,
                tags=tags,
                replace=True,
            )
            plt.close(fig)

    return _prep_out_files(out_files=out_files, exec_params=exec_params)


@failsafe_run(
    get_input_fnames=partial(
        _get_input_fnames_decoding,
        kind="FullEpochs",
    ),
)
def average_full_epochs_decoding(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    cond_1: str,
    cond_2: str,
    task: str | None,
    in_files: InFilesT,
) -> OutFilesT:
    subjects = get_subjects_given_session(cfg, session)
    n_subjects_total = len(subjects)
    in_files.pop("epochs")  # not used but okay to include

    # Extract mean CV scores from all subjects.
    mean_scores = np.empty(n_subjects_total)
    for sub_idx, key in enumerate(list(in_files)):
        decoding_data = loadmat(in_files.pop(key))
        mean_scores[sub_idx] = decoding_data["scores"].mean()

    contrast_msg = f"{cond_1} – {cond_2}"
    mean_scores, subjects = _exclude_all_nan_decoding_subjects(
        mean_scores=mean_scores,
        subjects=subjects,
        contrast_msg=contrast_msg,
    )
    n_subjects = len(subjects)
    contrast_score_stats = {
        "cond_1": cond_1,
        "cond_2": cond_2,
        "N": n_subjects,
        "subjects": subjects,
        "scores": mean_scores,
        "mean": np.nan,
        "mean_min": np.nan,
        "mean_max": np.nan,
        "mean_se": np.nan,
        "mean_ci_lower": np.nan,
        "mean_ci_upper": np.nan,
    }

    # Now we can calculate some descriptive statistics on the mean scores.
    if n_subjects:
        contrast_score_stats["mean"] = mean_scores.mean()
        contrast_score_stats["mean_min"] = np.min(mean_scores)
        contrast_score_stats["mean_max"] = np.max(mean_scores)

        # Finally, bootstrap the mean, and calculate the
        # SD of the bootstrapped distribution: this is the standard error of
        # the mean. We also derive 95% confidence intervals.
        rng = np.random.default_rng(seed=cfg.random_state)
        scores_resampled = rng.choice(
            mean_scores, size=(cfg.n_boot, n_subjects), replace=True
        )
        bootstrapped_means = scores_resampled.mean(axis=1)

        # SD of the bootstrapped distribution == SE of the metric.
        se = bootstrapped_means.std(ddof=1)
        ci_lower = np.quantile(bootstrapped_means, q=0.025)
        ci_upper = np.quantile(bootstrapped_means, q=0.975)

        contrast_score_stats["mean_se"] = se
        contrast_score_stats["mean_ci_lower"] = ci_lower
        contrast_score_stats["mean_ci_upper"] = ci_upper

        del bootstrapped_means, se, ci_lower, ci_upper

    out_files = dict()
    fname_out = out_files["mat"] = _decoding_out_fname(
        cfg=cfg,
        subject=subject,
        session=session,
        cond_1=cond_1,
        cond_2=cond_2,
        task=task,
        kind="FullEpochs",
    )
    if not fname_out.fpath.parent.exists():
        os.makedirs(fname_out.fpath.parent)
    savemat(fname_out, contrast_score_stats)
    return _prep_out_files(out_files=out_files, exec_params=exec_params)


def get_input_files_average_full_epochs_report(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
    decoding_contrasts: list[list[str]],
) -> InFilesT:
    in_files = dict()
    for contrast in decoding_contrasts:
        in_files[f"decoding-full-epochs-{contrast}"] = _decoding_out_fname(
            cfg=cfg,
            subject=subject,
            session=session,
            task=task,
            cond_1=contrast[0],
            cond_2=contrast[1],
            kind="FullEpochs",
        )
    return in_files


@failsafe_run(
    get_input_fnames=get_input_files_average_full_epochs_report,
)
def average_full_epochs_report(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
    decoding_contrasts: list[list[str]],
    in_files: InFilesT,
) -> OutFilesT:
    """Add decoding results to the grand average report."""
    out_files = dict()
    out_files["cluster"] = _decoding_out_fname(
        cfg=cfg,
        subject=subject,
        session=session,
        task=task,
        cond_1=None,
        cond_2=None,
        kind="FullEpochs",
        extension=".xlsx",
    )
    with _open_report(
        cfg=cfg, exec_params=exec_params, subject=subject, session=session, task=task
    ) as report:
        import matplotlib.pyplot as plt  # nested import to help joblib

        prefix, extra_tags = _get_prefix_tags(cfg=cfg, task=task)
        logger.info(
            **gen_log_kwargs(message="Adding full-epochs decoding results to report")
        )

        # Full-epochs decoding
        all_decoding_scores = []
        for key in list(in_files):
            if not key.startswith("decoding-full-epochs-"):
                continue
            decoding_data = loadmat(in_files.pop(key))
            all_decoding_scores.append(np.atleast_1d(decoding_data["scores"].squeeze()))
            del decoding_data

        fig, caption, data = _plot_full_epochs_decoding_scores(
            contrast_names=_contrasts_to_names(decoding_contrasts),
            scores=all_decoding_scores,
            metric=cfg.decoding_metric,
            kind="grand-average",
        )
        with pd.ExcelWriter(out_files["cluster"]) as w:
            data.to_excel(w, sheet_name="FullEpochs", index=False)
        effective_ns = [len(scores) for scores in all_decoding_scores]
        if len(set(effective_ns)) == 1:
            section = f"Decoding: full-epochs, N = {effective_ns[0]}"
        else:
            section = (
                "Decoding: full-epochs, effective N = "
                f"{min(effective_ns)}–{max(effective_ns)}"
            )
        tags = ("epochs", "contrast", "decoding") + extra_tags
        tags += tuple(
            f"{_sanitize_cond_tag(cond_1)}–{_sanitize_cond_tag(cond_2)}"
            for cond_1, cond_2 in cfg.decoding_contrasts
        )
        report.add_figure(
            fig=fig,
            title=f"Full-epochs decoding{prefix}",
            section=section,
            caption=caption,
            tags=tags,
            replace=True,
        )
        plt.close(fig)
    return _prep_out_files(exec_params=exec_params, out_files=out_files)


@failsafe_run(
    get_input_fnames=partial(
        _get_input_fnames_decoding,
        kind="CSP",
        extension=".xlsx",
    ),
)
def average_csp_decoding(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    task: str | None,
    cond_1: str,
    cond_2: str,
    in_files: InFilesT,
) -> OutFilesT:
    contrast_msg = f"{cond_1} – {cond_2}"
    msg = f"Summarizing CSP results: {contrast_msg}"
    logger.info(**gen_log_kwargs(message=msg))
    in_files.pop("epochs")
    subjects = get_subjects_given_session(cfg, session)

    all_decoding_data_freq = []
    all_decoding_data_time_freq = []
    for key in list(in_files):
        fname_xlsx = in_files.pop(key)
        with pd.ExcelFile(fname_xlsx) as xf:
            decoding_data_freq = pd.read_excel(
                xf,
                sheet_name="CSP Frequency",
                dtype={"subject": str},  # don't drop trailing zeros
            )
            all_decoding_data_freq.append(decoding_data_freq)
            if "CSP Time-Frequency" in xf.sheet_names:
                decoding_data_time_freq = pd.read_excel(
                    xf,
                    sheet_name="CSP Time-Frequency",
                    dtype={"subject": str},  # don't drop trailing zeros
                )
                all_decoding_data_time_freq.append(decoding_data_time_freq)
        del fname_xlsx

    # Now calculate descriptes and bootstrap CIs.
    grand_average_freq = _average_csp_time_freq(
        cfg=cfg,
        subject=subject,
        session=session,
        data=all_decoding_data_freq,
    )
    if len(all_decoding_data_time_freq):
        grand_average_time_freq = _average_csp_time_freq(
            cfg=cfg,
            subject=subject,
            session=session,
            data=all_decoding_data_time_freq,
        )
    else:
        grand_average_time_freq = None

    out_files = dict()
    out_files["freq"] = _decoding_out_fname(
        cfg=cfg,
        subject=subject,
        session=session,
        task=task,
        cond_1=cond_1,
        cond_2=cond_2,
        kind="CSP",
        extension=".xlsx",
    )
    with pd.ExcelWriter(out_files["freq"]) as w:
        grand_average_freq.to_excel(w, sheet_name="CSP Frequency", index=False)
        if grand_average_time_freq is not None:
            grand_average_time_freq.to_excel(
                w, sheet_name="CSP Time-Frequency", index=False
            )
    del grand_average_time_freq

    # Perform a cluster-based permutation test.
    freq_name_to_bins_map, time_bins = _handle_csp_args(
        cfg.decoding_csp_times,
        cfg.decoding_csp_freqs,
        cfg.decoding_metric,
        epochs_tmin=cfg.epochs_tmin,
        epochs_tmax=cfg.epochs_tmax,
        time_frequency_freq_min=cfg.time_frequency_freq_min,
        time_frequency_freq_max=cfg.time_frequency_freq_max,
    )
    if not len(time_bins):
        fname_csp_cluster_results = None
    else:
        time_bins_df = pd.DataFrame(time_bins, columns=["t_min", "t_max"])
        del time_bins
        data_for_clustering = {}
        for freq_range_name in freq_name_to_bins_map:
            a = np.empty(
                shape=(
                    len(subjects),
                    len(time_bins_df),
                    len(freq_name_to_bins_map[freq_range_name]),
                )
            )
            a.fill(np.nan)
            data_for_clustering[freq_range_name] = a

        g = pd.concat(all_decoding_data_time_freq).groupby(
            ["subject", "freq_range_name", "t_min", "t_max"]
        )

        for (subject_, freq_range_name, t_min, t_max), df in g:  # type: ignore
            scores = df["mean_crossval_score"]
            sub_idx = subjects.index(subject_)
            time_bin_idx = time_bins_df.loc[
                (np.isclose(time_bins_df["t_min"], t_min))
                & (np.isclose(time_bins_df["t_max"], t_max)),
                :,
            ].index
            assert len(time_bin_idx) == 1
            time_bin_idx = time_bin_idx[0]
            data_for_clustering[freq_range_name][sub_idx][time_bin_idx] = scores

        if cfg.cluster_forming_t_threshold is None:
            import scipy.stats

            cluster_forming_t_threshold = scipy.stats.t.ppf(
                1 - 0.05,
                len(subjects) - 1,  # one-sided test
            )
        else:
            cluster_forming_t_threshold = cfg.cluster_forming_t_threshold

        cluster_permutation_results = {}
        for freq_range_name, X in data_for_clustering.items():
            if len(X) < 2:
                t_vals = np.full(X.shape[1:], np.nan)
                H0 = all_clusters = cluster_p_vals = np.array([])
            else:
                (
                    t_vals,
                    all_clusters,
                    cluster_p_vals,
                    H0,
                ) = mne.stats.permutation_cluster_1samp_test(  # noqa: E501
                    X=X - 0.5,  # One-sample test against zero.
                    threshold=cluster_forming_t_threshold,
                    n_permutations=cfg.cluster_n_permutations,
                    adjacency=None,  # each time & freq bin connected to its neighbors
                    out_type="mask",
                    tail=1,  # one-sided: significantly above chance level
                    seed=cfg.random_state,
                    verbose="error",  # ignore No clusters found
                )
                msg = (
                    f"Found {len(all_clusters)} cluster{_pl(all_clusters)} for "
                    f"{contrast_msg} in {freq_range_name}"
                )
                logger.info(**gen_log_kwargs(message=msg))
            n_permutations = H0.size - 1
            all_clusters = np.array(all_clusters)  # preserve "empty" 0th dimension
            cluster_permutation_results[freq_range_name] = {
                "mean_crossval_scores": X.mean(axis=0),
                "t_vals": t_vals,
                "clusters": all_clusters,
                "cluster_p_vals": cluster_p_vals,
                "cluster_t_threshold": cluster_forming_t_threshold,
                "n_permutations": n_permutations,
                "time_bin_edges": cfg.decoding_csp_times,
                "freq_bin_edges": cfg.decoding_csp_freqs[freq_range_name],
            }

        out_files["cluster"] = out_files["freq"].copy().update(extension=".mat")
        savemat(file_name=out_files["cluster"], mdict=cluster_permutation_results)
        fname_csp_cluster_results = out_files["cluster"]

    assert subject == "average"
    with _open_report(
        cfg=cfg, exec_params=exec_params, subject=subject, session=session, task=task
    ) as report:
        add_csp_grand_average(
            cfg=cfg,
            subject=subject,
            session=session,
            task=task,
            report=report,
            cond_1=cond_1,
            cond_2=cond_2,
            fname_csp_freq_results=out_files["freq"],
            fname_csp_cluster_results=fname_csp_cluster_results,
        )
    return _prep_out_files(out_files=out_files, exec_params=exec_params)


def _average_csp_time_freq(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    data: list[pd.DataFrame],
) -> pd.DataFrame:
    # Prepare a dataframe for storing the results.
    grand_average = data[0].copy()
    del grand_average["mean_crossval_score"]

    grand_average["subject"] = subject
    grand_average["mean"] = np.nan
    grand_average["mean_se"] = np.nan
    grand_average["mean_ci_lower"] = np.nan
    grand_average["mean_ci_upper"] = np.nan

    # Now generate descriptive and bootstrapped statistics.
    subjects = get_subjects_given_session(cfg, session)
    n_subjects = len(subjects)
    rng = np.random.default_rng(seed=cfg.random_state)
    for row_idx, row in grand_average.iterrows():
        all_scores = np.array([df.loc[row_idx, "mean_crossval_score"] for df in data])

        grand_average.loc[row_idx, "mean"] = all_scores.mean()

        # Abort here if we only have a single subject – no need to bootstrap
        # CIs etc.
        if n_subjects == 1:
            continue

        # Bootstrap the mean, and calculate the
        # SD of the bootstrapped distribution: this is the standard error of
        # the mean. We also derive 95% confidence intervals.
        scores_resampled = rng.choice(
            all_scores, size=(cfg.n_boot, n_subjects), replace=True
        )
        bootstrapped_means = scores_resampled.mean(axis=1)

        # SD of the bootstrapped distribution == SE of the metric.
        with np.errstate(over="raise"):
            se = bootstrapped_means.std(ddof=1)
        ci_lower = np.quantile(bootstrapped_means, q=0.025)
        ci_upper = np.quantile(bootstrapped_means, q=0.975)

        grand_average.loc[row_idx, "mean_se"] = se
        grand_average.loc[row_idx, "mean_ci_lower"] = ci_lower
        grand_average.loc[row_idx, "mean_ci_upper"] = ci_upper

        del (
            bootstrapped_means,
            se,
            ci_lower,
            ci_upper,
            scores_resampled,
            all_scores,
            row_idx,
            row,
        )

    return grand_average


# TODO: Eventually split out the sensor grand-averaging from the decoding steps so that
# tweaking decoding params doesn't affect sensor-level grand averaging
def get_config(
    *,
    config: SimpleNamespace,
    task: str | None,
) -> SimpleNamespace:
    subjects_sessions = get_subjects_sessions(config, task=task)
    cfg = SimpleNamespace(
        subjects=get_subjects(config),
        subjects_sessions=subjects_sessions,
        allow_missing_sessions=_allow_missing_sessions(config, subjects_sessions),
        conditions=_get_task_conditions_dict(conditions=config.conditions, task=task),
        contrasts=_get_task_contrasts(contrasts=config.contrasts, task=task),
        epochs_tmin=_get_task_float(config.epochs_tmin, task=task),
        epochs_tmax=_get_task_float(config.epochs_tmax, task=task),
        time_frequency_freq_min=config.time_frequency_freq_min,
        time_frequency_freq_max=config.time_frequency_freq_max,
        decode=config.decode,
        decoding_time=config.decoding_time,
        decoding_time_decim=config.decoding_time_decim,
        decoding_metric=config.decoding_metric,
        decoding_time_generalization=config.decoding_time_generalization,
        decoding_time_generalization_decim=config.decoding_time_generalization_decim,
        decoding_csp=config.decoding_csp,
        decoding_csp_freqs=config.decoding_csp_freqs,
        decoding_csp_times=config.decoding_csp_times,
        decoding_contrasts=_get_task_decoding_contrasts(config, task=task),
        random_state=config.random_state,
        n_boot=config.n_boot,
        cluster_forming_t_threshold=config.cluster_forming_t_threshold,
        cluster_n_permutations=config.cluster_n_permutations,
        analyze_channels=config.analyze_channels,
        interpolate_bads_grand_average=config.interpolate_bads_grand_average,
        ch_types=config.ch_types,
        eeg_reference=get_eeg_reference(config),
        report_evoked_n_time_points=config.report_evoked_n_time_points,
        cluster_permutation_p_threshold=config.cluster_permutation_p_threshold,
        **_bids_kwargs(config=config),
    )
    return cfg


def main(*, config: SimpleNamespace) -> None:
    subject = "average"
    if config.task_is_rest:
        msg = 'Skipping, task is "rest" …'
        logger.info(**gen_log_kwargs(message=msg, subject=subject))
        return
    exec_params = config.exec_params
    if hasattr(exec_params.overrides, "subjects"):
        msg = "Skipping, --subject is set …"
        logger.info(**gen_log_kwargs(message=msg, subject=subject))
        return

    # In theory we could make this a tiny bit more efficient by combining the
    # parallelization across tasks, but it's a pain given how get_config works
    for task in config.all_tasks:
        _run_decoding(config=config, task=task)


def _run_decoding(*, config: SimpleNamespace, task: str | None) -> None:
    subject = "average"
    exec_params = config.exec_params
    cfg = get_config(
        config=config,
        task=task,
    )
    sessions = [s for s in get_sessions(config) if get_subjects_given_session(cfg, s)]
    if cfg.decode or cfg.decoding_csp:
        decoding_contrasts = _get_task_decoding_contrasts(config=cfg, task=task)
    else:
        decoding_contrasts = []
    logs = list()
    with get_parallel_backend(exec_params):
        # 1. Evoked data
        logs += [
            average_evokeds(
                cfg=cfg,
                exec_params=exec_params,
                subject=subject,
                session=session,
                task=task,
            )
            for session in sessions
        ]

        # 2. Time decoding
        if cfg.decode and decoding_contrasts:
            # Full epochs (single report function plots across all contrasts
            # so it's a separate cached step)
            logs += [
                average_full_epochs_decoding(
                    cfg=cfg,
                    subject=subject,
                    session=session,
                    task=task,
                    cond_1=contrast[0],
                    cond_2=contrast[1],
                    exec_params=exec_params,
                )
                for session in sessions
                for contrast in decoding_contrasts
            ]
            logs += [
                average_full_epochs_report(
                    cfg=cfg,
                    exec_params=exec_params,
                    subject=subject,
                    session=session,
                    task=task,
                    decoding_contrasts=decoding_contrasts,
                )
                for session in sessions
            ]
            # Time-by-time
            if cfg.decoding_time:
                sc = [
                    (session, contrast)
                    for session in sessions
                    for contrast in decoding_contrasts
                ]
                parallel, run_func = parallel_func(
                    average_time_by_time_decoding,
                    exec_params=exec_params,
                    n_iter=len(sc),
                )
                logs += parallel(
                    run_func(
                        cfg=cfg,
                        exec_params=exec_params,
                        subject=subject,
                        session=session,
                        task=task,
                        cond_1=contrast[0],
                        cond_2=contrast[1],
                    )
                    for session, contrast in sc
                )

        # 3. CSP
        if cfg.decoding_csp and decoding_contrasts:
            parallel, run_func = parallel_func(
                average_csp_decoding, exec_params=exec_params, n_iter=len(sc)
            )
            logs += parallel(
                run_func(
                    cfg=cfg,
                    exec_params=exec_params,
                    subject=subject,
                    session=session,
                    task=task,
                    cond_1=contrast[0],
                    cond_2=contrast[1],
                )
                for session, contrast in sc
            )

    save_logs(config=config, logs=logs)
