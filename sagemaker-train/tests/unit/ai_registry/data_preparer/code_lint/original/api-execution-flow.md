<!-- Trimmed copy of the aws-ai-ml agent skill's dataset-transformation/references/api-execution-flow.md at b5c0f7934e8daa7ccb340beaf5031053a007b425: only the section the original lint_job_code.py reads, verbatim. -->

### Direct BYOC path

- **Direct BYOC means separately supplied or explicitly requested
  user/agent-authored code, not service-generated code.** When the user
  supplies the transformer source, preserve it as the reviewed
  `transformer.py` and submit it through `api_byoc.py`; this path does not run
  CodeGen. Only start from `byoc_transformer.py` and implement its edit region
  when the user explicitly requests agent-authored direct-BYOC code, explicitly
  requests custom or bespoke row-filter logic with complete predicates, or a
  validated workflow reference requires that implementation. In notebook mode,
  write the reviewed source to `[PROJECT_DIR]/scripts/transformer.py` during
  artifact generation and emit the separate `%%writefile` cell with identical
  source; copy user-supplied source to that canonical path if needed. Before
  writing or copying, compare an existing canonical file with the reviewed
  source. Reuse it when identical. If it differs, include the potential
  overwrite at the Step 5 artifact-generation approval point and ask whether
  to replace it or use a different project/path. State that replacement
  overwrites the existing contents and is not automatically reversible; do not
  write until the user decides. After that
  conflict is resolved, keep the required notebook `%%writefile` cell. In
  script mode, create the directory and write the file directly before running
  the submitter. The submitter reads the reviewed file from disk and uploads it to
  `USER_TRANSFORMATION_CODE_S3_URI`, then uses that URI as
  `TransformationCodeS3Uri`. It contains no `CodeGen` operator and no
  `SpecificationS3Uri`. The full-dataset submit uses `WAIT = False` and prints
  the UTC submission time and job ARN for later re-attachment.
- The code must expose `transform_dataset(inputs: dict[str, str], output_dir: str) -> dict`, reading each input from the `inputs` name→path mapping, writing output file(s) into `output_dir`, and returning a stats dict (`{"outputs": [...], "total_records": int, "transformed_records": int, "errors": int}`).
- `BYOCConfig` must NOT accept `AutoExecute` (CodeGen-only key).
- Do not point direct BYOC at a CodeGen output URI. Conversely, do not describe
  CodeGen Job 2 as the user's direct BYOC artifact; both use the BYOC wire
  operator, but their provenance and approval gates are different.
- **Input.** Each input is a DataSet registered from one file, as Cell 4 of `code_templates/api_byoc.py` registers it; `inputs` maps that DataSet's name to the local path of the file. A DataSet whose source is a folder, such as the one a synthetic dataset generation job registers for its output, fails pre-compute validation with an S3 404.
- A DQ job's `record_level/evaluated_data.jsonl` is such a file. A job can fail on its input's size, at a limit no API publishes and that may change; the caller then narrows the input.
- **Output, one file.** A job that writes one output file publishes it as `dataset.jsonl`, whatever name the code gave the file, in a new version of the input DataSet's name ([Immutability / output as a new hub version](#immutability--output-as-a-new-hub-version)).
- **Output, several files.** A job that writes several files into `output_dir` publishes each one, unchanged, in a folder of its own named by the file's stem with `_` as `-` (`export_v1.jsonl` in `export-v1/`), below the job's output folder, and registers each as its own new DataSet named by that folder. No `dataset.jsonl` is published. Return every path in `outputs`.
  - A file with no rows is published and registered like any other.
  - `OutputDatasetArns` and the `datasets` list of `_response.json` hold one entry per file, in the alphabetical order of the stems, not the order written. Match an entry by the file name at the end of its `s3Uri` (or the DataSet's `DatasetS3Uri`), never by position. Each entry's `stats.outputRecords` is that file's line count.
  - The output DataSet's name is the folder's name, so any two file names that map to the same folder name (`export_v1.jsonl` and `export-v1.jsonl`), in any job of the account, add versions to one DataSet, as they do to a DataSet the account already has under that name. Take a path or an ARN from the job's response, never from the name.
  - No API publishes this layout, and it may change.
- **Names.** No identifier other than `_` may start with `_`, dunders included (`__name__`): the code is compiled with RestrictedPython, and such a name fails the job with a `SyntaxError`.
- **`os`.** `os` imports, but only `os.path` and `os.listdir` are available, and `output_dir` already exists, so write into it directly. Any other `os` attribute (`os.makedirs`) fails the job with `ClientError: Your transformation code uses a restricted function`. The `os.makedirs(output_dir, ...)` line in the `transform_dataset` of the local `op_*.md` examples (for example `op_clean.md`) does not carry over to custom code.
- **Modules.** The runtime imports only the modules of its allow-list; any other import fails the job with `ImportError: Import of '<module>' is not allowed in sandbox`. These modules import:

  ```
  json, csv, re, io, collections, itertools, math, datetime, hashlib, base64, os, pandas,
  numpy, random, string, statistics, functools, copy, textwrap, uuid, decimal, typing
  ```

  These are refused:

  ```
  zipfile, gzip, glob, unicodedata, heapq, bisect, struct, sys, sqlite3, pyarrow, boto3
  ```

  The two lists are observed on jobs. No API publishes them, and they may change. A refused import, or a restricted call, fails the job after it launches.
- **Check before upload.** Check custom code with `../../eval-dataset-construction/scripts/lint_job_code.py --kind byoc <module>`, which reads the two lists above (so they stay two fenced blocks in this section); `--help` lists its rules.
- **Time.** A BYOC job's Executing phase takes about 2.5 minutes, mostly fixed overhead, and an account ran 3 at once without a refusal. No API reports either, and both may change; check the account's current limits against [SageMaker AI quotas](https://docs.aws.amazon.com/sagemaker/latest/dg/regions-quotas.html).

### Next
