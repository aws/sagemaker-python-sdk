<!-- Trimmed copy of the aws-ai-ml agent skill's synthetic-dataset-generation/references/execution-environment.md at b5c0f7934e8daa7ccb340beaf5031053a007b425: only the section the original lint_job_code.py reads, verbatim. -->

## Allowed Modules

**Pre-imported standard library** — available in generated code without an
`import` statement:

```
abc, base64, collections, copy, csv, dataclasses, datetime, decimal, enum,
functools, glob, hashlib, io, itertools, json, logging, math, operator,
random, re, statistics, string, struct, textwrap, threading, time, typing,
uuid
```

**Optional third-party packages** — installed in the container, but generated
code must use an explicit `import` statement to bring them in:

```
faker, numpy, pandas
```

**Allowed stdlib submodules** — reachable by attribute or explicit import:

```
collections.abc
```

Any module not listed above is unavailable at run time, with one exception:
`os` also imports in the service, although the list omits it. A spec that
requires another module cannot be implemented as written. `pyarrow` is
refused, but `pandas.read_parquet` reads a parquet file.

## Next
