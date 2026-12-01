"""For the tests: close() and the daemon's exit status. A crash, or a sanitizer's report of a leak,
at its end shows only there."""
from typing import Any

failed: list[int | None] = []   # the exit statuses that were not 0


def close(v: Any) -> bool:
    """Close v; whether its daemon ended with status 0."""
    proc = v._proc
    v.close()
    status = proc.returncode if proc is not None else None
    if status != 0:
        failed.append(status)
        print(f"FAIL: the daemon ended with status {status}")
    return status == 0
