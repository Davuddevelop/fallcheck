# Quoting for the commands fallcheck prints, so that pasting one works when a path has spaces in it.
from __future__ import annotations

import os
import shlex
import subprocess


def quote(arg: str) -> str:
    if os.name != "nt":
        return shlex.quote(arg)
    if arg and not any(c in " \t&()[]{}^=;!'+,`~|<>" for c in arg):
        return arg
    quoted = subprocess.list2cmdline([arg])                 # quotes only when there is a space
    return quoted if quoted.startswith('"') else f'"{quoted}"'
