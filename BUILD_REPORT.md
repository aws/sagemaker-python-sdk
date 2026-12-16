# Build report

## Implementation

- Commit: `0bcb375628f70c2d84f4f3fd9761c53b0485c1a2`
- Public facade: `sagemaker-train/src/sagemaker/ai_registry/data_preparer/auto_labeling/api.py`
- Public exports: `sagemaker-train/src/sagemaker/ai_registry/__init__.py`, `sagemaker-train/src/sagemaker/ai_registry/data_preparer/__init__.py`, and `sagemaker-train/src/sagemaker/ai_registry/data_preparer/auto_labeling/__init__.py`
- Focused tests: `sagemaker-train/tests/unit/ai_registry/data_preparer/auto_labeling/test_api.py` and `sagemaker-train/tests/unit/ai_registry/test_auto_labeling_imports.py`

The additive facade provides `submit_labeling`, `LabelingJob`, `LabelingResult`, and `LabelingUsage`. Existing operator exports remain compatible. Public consumers use the facade rather than importing `operators.*`.

## Evidence

- Passed: `black --check` on all changed Python files.
- Passed: `python -m compileall -q` on all changed Python files.
- Passed smoke test with local dependencies: public imports, persisted-record reattachment, bounded polling, selected-artifact readback, raw/typed summary preservation, and normalized usage. The smoke test made no AWS, credential, provider, network, publish, or push call.
- Passed: `git diff --check` before commit.

## Limitations

- The focused pytest files were not run. Available local tox environments lack test dependencies. The available standalone Python environment has an incomplete pytest/Pydantic dependency set (`typing_extensions`, then `pygments.formatters.terminal`). No packages were installed and no provider was contacted to repair it.
- Official tox and CI were not run. The smoke test is local evidence only, not an official tox or CI result.
