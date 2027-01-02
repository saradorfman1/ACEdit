"""Tests for editing_dmd/claims.py (standard library only; squeue is stubbed).

Run with: python scripts/tests/test_claims.py   (or pytest)
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from editing_dmd import claims  # noqa: E402

HOST = socket.gethostname()


@contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _squeue(rc=0, stdout="", stderr=""):
    return lambda *a, **k: SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_fresh_claim_writes_its_holder():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        assert claims.claim(c, "111")
        assert claims.holder(c) == "111" and claims.holds(c, "111")
        assert claims.claim(c, "111"), "a holder (e.g. a requeued job) resumes its own claim"


def test_live_holder_keeps_the_claim():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        assert claims.claim(c, "111")
        with _patched(claims.subprocess, "run", _squeue(stdout="RUNNING\n")):
            assert not claims.claim(c, "222")
        assert claims.holder(c) == "111"


def test_dead_holder_is_taken_over_once():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        assert claims.claim(c, "111")
        with _patched(claims.subprocess, "run", _squeue(rc=1, stderr="slurm_load_jobs error: Invalid job id specified")):
            assert claims.claim(c, "222")
        assert claims.holder(c) == "222"
        # a second taker that also saw "111" dead must not take the claim "222" now holds
        assert not claims._take_over(c, "111", "333")
        assert claims.holder(c) == "222"


def test_pending_or_requeued_holder_is_dead_and_unknown_is_alive():
    with _patched(claims.subprocess, "run", _squeue(stdout="PENDING\n")):
        assert not claims.alive("123")
    with _patched(claims.subprocess, "run", _squeue(stdout="")):
        assert not claims.alive("123")  # finished, still listed with no running state
    with _patched(claims.subprocess, "run", _squeue(rc=1, stderr="Unable to contact slurm controller")):
        assert claims.alive("123"), "an squeue failure must never free a claim"
    with _patched(claims.subprocess, "run", _squeue(stdout="COMPLETING\n")):
        assert claims.alive("123")


def test_local_holders():
    assert claims.alive(f"local-{HOST}-{os.getpid()}")
    assert not claims.alive(f"local-{HOST}-{_dead_pid()}")
    assert claims.alive("local-some-other-host-12345"), "another host's process cannot be checked"
    assert not claims.alive("local12345") and not claims.alive("local-12345"), "old ids without a host"


def test_holder_without_id_is_waited_for_then_taken_over():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        os.mkdir(c)  # a worker between mkdir and its write, or one that died there
        assert not claims.claim(c, "222")
        old = time.time() - claims.ORPHAN_S - 60
        os.utime(c, (old, old))
        assert claims.claim(c, "222")
        assert claims.holder(c) == "222"


def test_failed_write_leaves_no_claim():
    def fail(d, who):
        raise OSError(122, "Disk quota exceeded")
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        with _patched(claims, "_write_job", fail):
            assert not claims.claim(c, "111")
        assert not os.path.exists(c)
        assert claims.claim(c, "222")


def test_stale_takeover_lock_is_cleared():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        assert claims.claim(c, "111")
        os.mkdir(c + ".takeover")
        with _patched(claims.subprocess, "run", _squeue(rc=1, stderr="Invalid job id specified")):
            assert not claims.claim(c, "222"), "a fresh takeover lock means someone is taking over"
            old = time.time() - claims.ORPHAN_S - 60
            os.utime(c + ".takeover", (old, old))
            assert claims.claim(c, "222")
        assert not os.path.exists(c + ".takeover")


def test_legacy_owner_file_is_read():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, ".claim")
        os.mkdir(c)
        Path(c, "owner").write_text("4242 node-1 2026-11-01 10:00:00\n")  # the old claim format
        assert claims.holder(c) == "4242"


def test_release_only_by_the_holder():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        assert claims.claim(c, "111")
        claims.release(c, "222")
        assert claims.holds(c, "111")
        claims.release(c, "111")
        assert claims.holder(c) is None


def test_a_path_that_is_not_a_directory_is_never_claimed():
    with tempfile.TemporaryDirectory() as d:
        stray = os.path.join(d, "unit")
        Path(stray).write_text("not a claim")
        assert not claims.claim(stray, "111")
        dangling = os.path.join(d, "link")
        os.symlink(os.path.join(d, "nowhere"), dangling)
        assert not claims.claim(dangling, "111")


def test_command_line():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "unit")
        cli = [sys.executable, "-I", str(Path(claims.__file__))]
        assert subprocess.run(cli + ["claim", c, "local-x-1"]).returncode == 0
        assert subprocess.run(cli + ["holds", c, "local-x-1"]).returncode == 0
        assert subprocess.run(cli + ["holds", c, "local-x-2"]).returncode == 1
        assert subprocess.run(cli + ["alive", f"local-{HOST}-{_dead_pid()}"]).returncode == 1


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    ok = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS: {fn.__name__}")
            ok += 1
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            print(f"FAIL: {fn.__name__}: {exc!r}")
    print(f"\n{ok}/{len(tests)} passed")
    sys.exit(0 if ok == len(tests) else 1)


if __name__ == "__main__":
    main()
