"""Test some properties of our core processing-step functions."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import mne
import pytest

from mne_bids_pipeline._config_utils import _get_step_modules

# mne_bids_pipeline.init._01_init_derivatives_dir: <module>
FLAT_MODULES = {x.__name__: x for x in sum(_get_step_modules().values(), ())}


@pytest.mark.parametrize("module_name", list(FLAT_MODULES))
def test_all_functions_return(module_name: str) -> None:
    """Test that all functions decorated with failsafe_run return a dict."""
    # Find the functions within the module that use the failsafe_run decorator
    module = FLAT_MODULES[module_name]
    funcs = list()
    ignore = {  # decorated functions that we can safely ignore
        "_fake_sss_context"
    }
    for name in dir(module):
        obj = getattr(module, name)
        if not callable(obj):
            continue
        if getattr(obj, "__module__", None) != module_name:
            continue
        if not hasattr(obj, "__wrapped__"):  # not decorated
            continue
        if name in ignore:
            continue
        # All our failsafe_run decorated functions should look like this
        assert "__mne_bids_pipeline_failsafe_wrapper__" in repr(obj.__code__), (
            f"{module_name}.{name} is missing failsafe_run decorator"
        )
        funcs.append(obj)

    assert len(funcs) != 0, f"No failsafe_runs functions found in {module_name}"

    # Adapted from numpydoc RT01 validation
    def get_returns_not_on_nested_functions(node: ast.AST) -> list[ast.Return]:
        returns = [node] if isinstance(node, ast.Return) else []
        for child in ast.iter_child_nodes(node):
            # Ignore nested functions and its subtrees.
            if not isinstance(child, ast.FunctionDef):
                child_returns = get_returns_not_on_nested_functions(child)
                returns.extend(child_returns)
        return returns

    for func in funcs:
        what = f"{module_name}.{func.__name__}"
        tree = ast.parse(inspect.getsource(func.__wrapped__)).body
        if func.__closure__[-1].cell_contents is False:
            continue  # last closure node is require_output=False
        assert tree, f"Failed to parse source code for {what}"
        returns = get_returns_not_on_nested_functions(tree[0])
        return_values = [r.value for r in returns]
        # Replace Constant nodes valued None for None.
        for i, v in enumerate(return_values):
            if isinstance(v, ast.Constant) and v.value is None:
                return_values[i] = None
        assert len(return_values), f"Function does not return anything: {what}"
        for r in return_values:
            what = f"Function does _prep_out_files: {what}"
            assert isinstance(r, ast.Call), what
            assert isinstance(r.func, ast.Name), what
            assert r.func.id in ("_prep_out_files", "_prep_out_files_path"), what


@pytest.mark.parametrize("module_name", list(FLAT_MODULES))
def test_get_config_gets_session(module_name: str) -> None:
    """Test that main passes the session to get_config when it loops over them."""
    module = FLAT_MODULES[module_name]
    get_config = getattr(module, "get_config", None)
    if get_config is None or "session" not in inspect.signature(get_config).parameters:
        return
    nodes = list(ast.walk(ast.parse(inspect.getsource(module.main))))
    loop_names = {
        n.id
        for c in nodes
        if isinstance(c, ast.comprehension)
        for n in ast.walk(c.target)
        if isinstance(n, ast.Name)
    }
    if "session" not in loop_names:
        return
    calls = [
        c
        for c in nodes
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Name)
        and c.func.id == "get_config"
    ]
    assert calls, f"{module_name}.main does not call get_config"
    for call in calls:
        assert "session" in [kw.arg for kw in call.keywords], (
            f"{module_name}.main loops over sessions but does not pass them to "
            "get_config"
        )


def test_source_group_average_subject_skips_fsaverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a --subject run does not fetch fsaverage (gh-1344)."""
    from mne_bids_pipeline.steps.source import _99_group_average

    def fetch_fsaverage(**kwargs: object) -> None:
        raise AssertionError("fetch_fsaverage should not be called")

    monkeypatch.setattr(mne.datasets, "fetch_fsaverage", fetch_fsaverage)
    config = SimpleNamespace(
        run_source_estimation=True,
        subjects_dir=tmp_path,
        exec_params=SimpleNamespace(overrides=SimpleNamespace(subjects=["01"])),
    )
    _99_group_average.main(config=config)
