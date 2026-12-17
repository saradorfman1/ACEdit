"""Work-pool claims, shared by every pool under ablations/ (generation workers, scorers, judge pools).

Any number of workers, on any partitions, can share one output tree: before a worker does a unit of work it claims
the unit, and it skips units another live worker holds. A claim is a directory (`mkdir` is atomic, also on NFS)
holding a `job` file, "<holder> <host> <pid> <time>". The holder is the SLURM job id, or `local-<host>-<pid>`
outside SLURM (`me()`); one worker per SLURM job per pool, since a job's workers share its id.

`claim(d)` returns True when this worker now holds `d`:
  * `mkdir` wins: the `job` file is written next (temp file + rename, so no reader sees half of it). If that write
    fails (quota full), the directory is removed again and the claim fails: no claim is ever left without a holder.
  * this worker already holds it (a requeued SLURM job keeps its id and resumes its own claim): True.
  * a live holder (`alive`) has it: False.
  * the `job` file is missing: another worker is between `mkdir` and its write, unless the directory is older than
    `ORPHAN_S` -- then that worker died there (a claim made before this module, or killed in that instant) and the
    claim is taken over.
  * a dead holder has it: taken over.
A takeover runs under a second `mkdir` lock (`<d>.takeover`) and re-reads the holder inside it, so of several workers
that all saw the same dead holder exactly one wins, and none can take a claim a live worker made in the meantime.

`alive(holder)`: a SLURM job is alive while squeue lists it as running (RUNNING, COMPLETING, CONFIGURING, SUSPENDED,
STOPPED); a pending or requeued job has no process left, so its claims are free. When squeue fails for any reason but
"Invalid job id" (controller outage, timeout) the holder counts as alive: otherwise an outage makes every claim look
dead and workers take each other's examples. A local holder on this host is alive while its pid is; one on another
host cannot be checked and counts as alive (remove its claim by hand if that run died). Older pools wrote holders
without a host (`local<pid>`, `local-<pid>`); those count as dead, as they did there.

A worker that deletes or overwrites files of a unit, or marks it done, checks `holds(d)` right before, so a worker
whose claim was taken over (e.g. after its job looked dead) stops instead of mixing its files with the new holder's.

Shell pools call the command line (standard library only, any python):
    python ablations/claims.py claim DIR HOLDER     exit 0 = HOLDER now holds DIR, 1 = not
    python ablations/claims.py holds DIR HOLDER     exit 0 = HOLDER holds DIR
    python ablations/claims.py alive HOLDER         exit 0 = alive
    python ablations/claims.py me                   this process's holder id
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time

ORPHAN_S = 300  # a claim directory without a `job` file older than this was left by a worker that died
JOB_FILE = "job"
_LEGACY_JOB_FILES = ("owner",)  # the claim format before this module
_RUNNING = {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "STOPPED"}


def me() -> str:
    """This worker's holder id: the SLURM job id, else local-<host>-<pid>."""
    return os.environ.get("SLURM_JOB_ID") or f"local-{socket.gethostname()}-{os.getpid()}"


def holder(d: str | os.PathLike) -> str | None:
    """The holder written in claim `d`, "" for a claim whose `job` file is not written (yet), None for no claim."""
    for name in (JOB_FILE, *_LEGACY_JOB_FILES):
        try:
            with open(os.path.join(d, name)) as f:
                words = f.read().split()
            return words[0] if words else ""
        except FileNotFoundError:
            continue
        except NotADirectoryError:
            return None
    return "" if os.path.isdir(d) else None


def alive(job: str) -> bool:
    """Is the worker `job` still running? (module docstring)"""
    if not job:
        return False
    if job == me():
        return True
    if job.startswith("local"):
        parts = job.split("-")
        if len(parts) < 3 or not parts[-1].isdigit():
            return False  # an old local id without a host
        host, pid = "-".join(parts[1:-1]), int(parts[-1])
        if host != socket.gethostname():
            return True  # cannot check another host's process
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return True  # unknown: never take over on a guess
    if out.returncode != 0:
        return "Invalid job id" not in out.stderr
    return bool(_RUNNING & set(out.stdout.split()))


def _write_job(d: str, who: str) -> None:
    tmp = os.path.join(d, f".{JOB_FILE}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(f"{who} {socket.gethostname()} {os.getpid()} {time.strftime('%F %T')}\n")
    os.replace(tmp, os.path.join(d, JOB_FILE))


def _age(path: str) -> float:
    try:
        return time.time() - os.stat(path).st_mtime
    except FileNotFoundError:
        return 0.0


def _take_over(d: str, seen: str, who: str) -> bool:
    lock = f"{d}.takeover"
    try:
        os.mkdir(lock)
    except FileExistsError:
        if _age(lock) <= ORPHAN_S:
            return False  # another worker is taking it over right now
        try:  # a taker died inside its lock: move the lock aside (one mover wins) and retry once
            os.rename(lock, f"{lock}.stale.{who}.{os.getpid()}")
            shutil.rmtree(f"{lock}.stale.{who}.{os.getpid()}", ignore_errors=True)
            os.mkdir(lock)
        except OSError:
            return False
    try:
        now = holder(d)
        if now is None or now != seen:
            return False  # released, or someone took it while we looked
        try:
            _write_job(d, who)
        except OSError as e:
            print(f"could not write claim {d}: {e}", flush=True)
            return False
        print(f"took over claim {os.path.basename(d)} from {seen or 'a worker that never wrote its id'}", flush=True)
        return True
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass


def claim(d: str | os.PathLike, who: str | None = None) -> bool:
    """True when `who` (default `me()`) now holds claim directory `d` (module docstring)."""
    d, who = os.fspath(d), who or me()
    for _ in range(3):  # the holder can release between our mkdir and our read; try again then
        try:
            os.mkdir(d)
        except FileExistsError:
            if not os.path.isdir(d) and os.path.lexists(d):
                print(f"{d} exists but is not a claim directory: not claiming it", flush=True)
                return False
            h = holder(d)
            if h is None:
                continue
            if h == who:
                return True
            if h == "":
                return _age(d) > ORPHAN_S and _take_over(d, "", who)
            return not alive(h) and _take_over(d, h, who)
        try:
            _write_job(d, who)
        except OSError as e:  # e.g. the quota is full: say so, the caller only sees False
            print(f"could not write claim {d}: {e}", flush=True)
            shutil.rmtree(d, ignore_errors=True)
            return False
        return True
    return False


def holds(d: str | os.PathLike, who: str | None = None) -> bool:
    """Does `who` (default `me()`) hold claim `d` right now?"""
    return holder(d) == (who or me())


def release(d: str | os.PathLike, who: str | None = None) -> None:
    """Remove claim `d` if `who` (default `me()`) holds it."""
    if holds(d, who):
        shutil.rmtree(d, ignore_errors=True)


def main(argv: list[str]) -> int:
    if argv[:1] == ["me"] and len(argv) == 1:
        print(me())
        return 0
    if argv[:1] == ["alive"] and len(argv) == 2:
        return 0 if alive(argv[1]) else 1
    if argv[:1] in (["claim"], ["holds"]) and len(argv) == 3:
        return 0 if (claim if argv[0] == "claim" else holds)(argv[1], argv[2]) else 1
    print(__doc__.split("Shell pools")[1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
