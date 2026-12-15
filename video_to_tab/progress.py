"""Optional newline-delimited progress events on stderr for interactive clients."""

import json
import os
import sys


PREFIX = "VTAB_PROGRESS "
ENVIRONMENT_FLAG = "VTAB_PROGRESS"


def enabled():
    return os.environ.get(ENVIRONMENT_FLAG) == "1"


def emit(stage, detail, **evidence):
    if enabled():
        print(
            PREFIX + json.dumps({"stage": stage, "detail": detail, **evidence}),
            file=sys.stderr,
            flush=True,
        )
