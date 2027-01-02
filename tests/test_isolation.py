"""run_in_subprocess -- a safe, isolated-subprocess primitive. All offline, dspy-free.

Every `factory` used here MUST be a plain, MODULE-LEVEL function (never a local closure/lambda
inside a test) -- `multiprocessing`'s "spawn" start method needs to re-import it in the fresh
child interpreter, the exact constraint the function under test itself documents.
"""
import atexit
import functools
import json
import multiprocessing
import multiprocessing.connection
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from rlm_harness.isolation import run_in_subprocess

# ---- what this module does as it is imported --------------------------------------------------

# The kit's child imports this module to find its factory, which is before the kit has run
# anything in that process. So what is registered for the exit here runs after everything the
# kit registers there, `atexit` running the latest first, and a factory puts in this list what
# a module imported that early would have registered. Empty in every other process.
_last_at_exit = []
atexit.register(lambda: [step() for step in _last_at_exit])

# And a child that cannot start the kit's watch, which is what a ``max_memory_mb`` with no room
# for one more thread leaves. Set by the one test that wants it, for the processes it starts.
_NO_WATCH = "RLM_HARNESS_TESTS_NO_WATCH"
if os.environ.get(_NO_WATCH):
    def _start_any_thread_but_the_watch(self, _start=threading.Thread.start):
        if self.name == "rlm-harness-caller-watch":
            raise RuntimeError("can't start new thread")
        _start(self)

    threading.Thread.start = _start_any_thread_but_the_watch

# ---- module-level factories (picklable -- see the module docstring above) --------------------

def _add(a, b):
    return a + b


def _boom():
    raise ValueError("kaboom")


class _UnpicklableError(Exception):
    def __init__(self):
        super().__init__("weird")
        # A real reason pickling fails: an open file handle held as an attribute.
        self.handle = open(__file__)  # noqa: SIM115 -- deliberately left open, never used


def _boom_unpicklable():
    raise _UnpicklableError()


def _exit_without_relaying():
    # Simulates a child that dies WITHOUT ever going through the relay code -- e.g. os._exit,
    # a segfault, or an external OOM kill -- proving the parent notices the exit rather than
    # hanging forever waiting for a payload that will never arrive.
    os._exit(1)


# Far more than a pipe holds, which on Linux is 65,536 bytes: there the largest ``str`` that came
# back before the result was read first was 65,507 characters, a message of exactly that size.
_MORE_THAN_A_PIPE_HOLDS = 4 * 1024 * 1024


def _return_text(size):
    return "x" * size


def _raise_with_text(size):
    raise ValueError("x" * size)


class _NoMemoryForTheFirstPickle:
    """Stands in for ``pickle`` in the child. Its first ``dumps`` finds no memory, which is what
    the pickle of a result does when the result fits under ``max_memory_mb`` and a copy of it
    does not."""

    def __init__(self):
        self._refused = False

    def dumps(self, obj):
        if not self._refused:
            self._refused = True
            raise MemoryError
        return pickle.dumps(obj)


def _return_a_result_there_is_no_memory_to_pickle():
    import rlm_harness.isolation as isolation_module

    isolation_module.pickle = _NoMemoryForTheFirstPickle()  # in the child, which ends with it
    return "a result"


def _return_one_end_of_a_pipe():
    return multiprocessing.Pipe(duplex=False)[0]


def _return_a_socket():
    return socket.socket()


class _HoldsASocket(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.sock = socket.socket()


def _raise_holding_a_socket():
    raise _HoldsASocket("the request failed")


def _fork_a_sleeper(started):
    """Leaves a process forked from this one: it holds every descriptor the child held, as a
    worker of a fork-context pool does. ``started`` gets this process's pid and its."""
    pid = os.fork()
    if pid == 0:
        try:
            time.sleep(600)
        finally:
            os._exit(0)
    _note(started, f"{os.getpid()} {pid}")


def _fork_a_sleeper_then_exit_without_relaying(started):
    """Dies as `_exit_without_relaying` does, with that process left behind."""
    _fork_a_sleeper(started)
    os._exit(1)


def _fork_a_sleeper_then_return(started):
    _fork_a_sleeper(started)
    return "a result"


def _fork_a_sleeper_then_return_text(started, size):
    _fork_a_sleeper(started)
    return "x" * size


def _return_text_and_stop_after_its_length(stalled, size):
    """Returns a result, having arranged for this process to stop itself as soon as it has
    written the length of its message, and to say so in ``stalled``. Stopped from outside while
    it is part way through a write, a sender does not stall where the signal finds it on every
    platform: on Linux it stopped at once, and on macOS the write was finished first and the
    whole message arrived (a review)."""
    import rlm_harness.isolation as isolation_module

    real = os.write

    def write_then_stop_after_the_length(descriptor, data):
        written = real(descriptor, data)
        if len(data) == isolation_module._LENGTH.size and not os.path.exists(stalled):
            _note(stalled, str(os.getpid()))
            os.kill(os.getpid(), signal.SIGSTOP)
        return written

    os.write = write_then_stop_after_the_length
    return "x" * size


def _return_leaving_a_thread_asleep():
    """The child does not exit until the thread has finished, as any Python process."""
    threading.Thread(target=time.sleep, args=(600,)).start()
    return "a result"


def _sleep(seconds):
    time.sleep(seconds)


def _sleep_ignoring_sigterm(seconds):
    # The handler MUST be installed INSIDE the factory's own body (the code that actually runs
    # as the child's entry point) -- installing it at module import time would also arm it in
    # the PARENT process and in any other spawned child importing this same module.
    signal.signal(signal.SIGTERM, lambda *a: None)
    time.sleep(seconds)


def _note(path, text):
    """Write ``text`` to ``path`` in one step. The parent reads these files, and the child can be
    stopped between any two of its instructions: a reader sees the whole text or no file."""
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(f"{path}.tmp", path)


_SLEEPER = "import time; time.sleep(600)"

# Says it ignores SIGTERM only once it does. Started and signalled at once it would still end on
# that SIGTERM, and a test of the SIGKILL that follows would pass without one having been sent.
_DEAF_SLEEPER = (
    "import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "open(sys.argv[1] + '.tmp', 'w').close(); os.replace(sys.argv[1] + '.tmp', sys.argv[1]); "
    "time.sleep(600)"
)


def _start_two_processes_then_sleep(started):
    """What an RLM run does with its sandbox: start processes and wait on them. One ends on
    SIGTERM and one ignores it; ``started`` gets this process's pid and theirs."""
    plain = subprocess.Popen([sys.executable, "-c", _SLEEPER])
    deaf = subprocess.Popen([sys.executable, "-c", _DEAF_SLEEPER, f"{started}.deaf"])
    while not os.path.exists(f"{started}.deaf"):
        time.sleep(0.01)
    _note(started, f"{os.getpid()} {plain.pid} {deaf.pid}")
    time.sleep(600)


def _report_pid_then_sleep(started):
    _note(started, str(os.getpid()))
    time.sleep(600)


def _ignore_sigterm_then_report(started):
    # Reported only once the signal is ignored, for the reason `_DEAF_SLEEPER` gives.
    signal.signal(signal.SIGTERM, lambda *a: None)
    _note(started, str(os.getpid()))
    time.sleep(600)


def _sleep_then_clean_up(started):
    try:
        _note(started, str(os.getpid()))
        time.sleep(600)
    except SystemExit:
        _note(f"{started}.system_exit", "")
        raise
    finally:
        _note(f"{started}.cleaned_up", "")


def _swallow_sigterm_and_return(started):
    try:
        _note(started, str(os.getpid()))
        time.sleep(600)
    except SystemExit:
        _note(f"{started}.system_exit", "")
        return "a result"


def _swallow_sigterm_and_carry_on(started):
    while True:
        try:
            _note(started, str(os.getpid()))
            time.sleep(600)
        except SystemExit:
            _note(f"{started}.swallowed", "")


# Ends on a SIGTERM of its own and on nothing else, and leaves a file saying it got one.
_SIGTERM_NOTER = """
import os, signal, sys, time

def note(path):
    open(path + ".tmp", "w").close()
    os.replace(path + ".tmp", path)

def on_sigterm(*_):
    note(sys.argv[1] + ".sigterm")
    sys.exit(0)

signal.signal(signal.SIGTERM, on_sigterm)
note(sys.argv[1])
time.sleep(600)
"""


def _wait_for_a_process_that_notes_its_sigterm(started):
    """Its cleanup waits for a process it started, as a run's waits for its sandbox to close."""
    noter = subprocess.Popen([sys.executable, "-c", _SIGTERM_NOTER, f"{started}.noter"])
    try:
        while not os.path.exists(f"{started}.noter"):
            time.sleep(0.01)
        _note(started, f"{os.getpid()} {noter.pid}")
        time.sleep(600)
    finally:
        noter.wait()


# Never ends on SIGTERM, and leaves a file for each one it gets: `.sigterm1`, `.sigterm2`.
_SIGTERM_COUNTER = """
import os, signal, sys, time

seen = []

def note(path):
    open(path + ".tmp", "w").close()
    os.replace(path + ".tmp", path)

def on_sigterm(*_):
    seen.append(1)
    note(sys.argv[1] + ".sigterm%d" % len(seen))

signal.signal(signal.SIGTERM, on_sigterm)
note(sys.argv[1])
time.sleep(600)  # resumed after each signal, so ten minutes in all
"""


def _clean_up_until_the_group_gets_a_second_sigterm(started):
    """A cleanup that is still going when a second SIGTERM goes round the child's group. It
    learns of that one from a process in the group, which got it in the same call."""
    counter = subprocess.Popen([sys.executable, "-c", _SIGTERM_COUNTER, f"{started}.counter"])
    while not os.path.exists(f"{started}.counter"):
        time.sleep(0.01)
    try:
        _note(started, f"{os.getpid()} {counter.pid}")
        time.sleep(600)
    except SystemExit:
        _note(f"{started}.system_exit", "")
        while not os.path.exists(f"{started}.counter.sigterm2"):
            time.sleep(0.01)
        # Here and not in a `finally`: a second SIGTERM raised in the loop must not get to it.
        _note(f"{started}.cleaned_up", "")
        raise


def _leave_on_sigterm_with_a_thread_still_running(started):
    """Ended by its first SIGTERM at once, with a thread that has not finished: the child then
    waits for the thread on its way out, as any Python process does. The thread says when that
    wait has begun, which is after the child last looked for its caller."""
    deaf = subprocess.Popen([sys.executable, "-c", _DEAF_SLEEPER, f"{started}.deaf"])
    while not os.path.exists(f"{started}.deaf"):
        time.sleep(0.01)

    def outlast_the_main_thread():
        while threading.main_thread().is_alive():
            time.sleep(0.01)
        _note(f"{started}.exiting", "")
        time.sleep(600)

    threading.Thread(target=outlast_the_main_thread).start()
    _note(started, f"{os.getpid()} {deaf.pid}")
    time.sleep(600)


def _return_with_a_thread_still_running(started, until):
    """Returns by itself, with no SIGTERM, leaving a process that ignores SIGTERM and a thread
    that has not finished: the child sends its result off and then waits for the thread. The
    thread says when that wait has begun, and is done when ``until()`` is."""
    deaf = subprocess.Popen([sys.executable, "-c", _DEAF_SLEEPER, f"{started}.deaf"])
    while not os.path.exists(f"{started}.deaf"):
        time.sleep(0.01)

    def outlast_the_main_thread():
        while threading.main_thread().is_alive():
            time.sleep(0.01)
        _note(f"{started}.exiting", "")
        until()

    threading.Thread(target=outlast_the_main_thread).start()
    _note(started, f"{os.getpid()} {deaf.pid}")
    return "a result"


def _return_with_a_thread_that_does_not_finish(started):
    return _return_with_a_thread_still_running(started, functools.partial(time.sleep, 600))


def _return_with_a_thread_that_finishes_once_the_caller_is_gone(started):
    return _return_with_a_thread_still_running(started, multiprocessing.parent_process().join)


def _return_once_its_caller_is_gone(started):
    """Ends its own caller and then returns by itself, so the child has a result and nobody to
    send it to. SIGTERM is ignored first: the watch sends one when the caller dies, and raised
    in ``factory()`` it would end the child with nothing to send."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _note(started, str(os.getpid()))
    os.kill(os.getppid(), signal.SIGKILL)
    multiprocessing.parent_process().join()
    return "a result"


def _return_then_stay_in_an_exit_handler(started):
    """Returns by itself, with no SIGTERM, and then does not exit: a handler it registered for
    its exit says that it has begun, and sleeps. A sleep, in the middle of which a signal's
    handler runs on every platform. In the middle of a wait for a thread, which is where the
    factories above hold their child, it runs only "if the underlying threading implementation
    supports it" (the documentation of ``threading.Lock.acquire``), and the tests that use
    those do not need it to."""
    def stay():
        _note(f"{started}.exiting", "")
        time.sleep(600)

    atexit.register(stay)
    _note(started, str(os.getpid()))
    return "a result"


def _return_then_wait_in_a_handler_registered_before_the_kits(started):
    """Returns by itself, and is then held in an exit handler that runs after the kit's own, as
    one does that a module registered when the child imported it to find ``factory``. It waits
    there for a process that ends on SIGTERM, beside one that ignores it."""
    deaf = subprocess.Popen([sys.executable, "-c", _DEAF_SLEEPER, f"{started}.deaf"])
    while not os.path.exists(f"{started}.deaf"):
        time.sleep(0.01)
    plain = subprocess.Popen([sys.executable, "-c", _SLEEPER])

    def wait_for_the_process_that_ends_on_sigterm():
        _note(f"{started}.exiting", "")
        plain.wait()

    _last_at_exit.append(wait_for_the_process_that_ends_on_sigterm)
    _note(started, f"{os.getpid()} {deaf.pid} {plain.pid}")


def _leave_a_process_running():
    return subprocess.Popen([sys.executable, "-c", _SLEEPER]).pid


def _fork_a_group_leader_that_leaves_once_the_caller_is_gone(started):
    """A process forked from the child, in a session of its own with a process it started. It
    has a copy of the child's memory and goes the child's way out, once the caller is gone:
    back from ``factory()`` and through every handler the child registered for its exit."""
    child = os.getpid()
    if os.fork() == 0:
        os.setsid()
        sleeper = subprocess.Popen([sys.executable, "-c", _SLEEPER])
        _note(started, f"{child} {os.getpid()} {sleeper.pid}")
        multiprocessing.parent_process().join()
        return
    time.sleep(600)


def _terminate_a_forked_worker():
    """What a ``factory()`` with a pool of its own does to a worker it is done with, here before
    the worker has run at all: on one core the forked process waits for the one that forked
    it, and that one sends the SIGTERM first. (Linux can pin a process. Elsewhere the worker
    has usually started, which is the easy case.)"""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    worker = multiprocessing.get_context("fork").Process(target=time.sleep, args=(600,))
    worker.start()
    worker.terminate()
    worker.join()
    return worker.exitcode


def _in_a_forked_process(ask):
    """What ``ask()`` returns, True or False, in a process forked from this one."""
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.write(write_end, b"1" if ask() else b"0")
        finally:
            os._exit(0)
    os.close(write_end)
    os.waitpid(pid, 0)
    try:
        return {b"1": True, b"0": False}[os.read(read_end, 1)]
    finally:
        os.close(read_end)


def _sigterm_is_blocked():
    return signal.SIGTERM in signal.pthread_sigmask(signal.SIG_BLOCK, ())


def _what_a_fork_leaves_of_sigterm():
    return {
        "a handler in the forked process": _in_a_forked_process(
            lambda: callable(signal.getsignal(signal.SIGTERM))
        ),
        "blocked in the forked process": _in_a_forked_process(_sigterm_is_blocked),
        "blocked in the process that forked": _sigterm_is_blocked(),
    }


def _sigterm_is_ignored():
    return signal.getsignal(signal.SIGTERM) is signal.SIG_IGN


def _ask_a_forked_process_and_note_at_exit_whether_sigterm_is_ignored(noted):
    atexit.register(lambda: _note(noted, str(_sigterm_is_ignored())))
    return _in_a_forked_process(_sigterm_is_ignored)


def _sigterm_that_another_thread_takes():
    """A SIGTERM for this process from a thread that has it blocked, so that another thread
    takes it, which in the child is the watch. Back once that thread has run the handler in C:
    that is when Python writes to the wake-up descriptor. What is left is the handler in Python,
    which the main thread runs at its next step."""
    taken, tell = os.pipe()
    os.set_blocking(tell, False)
    signal.set_wakeup_fd(tell)
    os.kill(os.getpid(), signal.SIGTERM)
    os.read(taken, 1)
    signal.set_wakeup_fd(-1)
    os.close(taken)
    os.close(tell)


def _fork_while_a_sigterm_arrives(noted, when):
    """Fork, with one SIGTERM for this process arriving at a chosen point of the fork, and note
    what that left: of SIGTERM, and of exceptions raised in a fork hook, which Python hands to
    ``sys.unraisablehook`` instead of to anyone who called. The points are the calls the hooks
    make to look at the signal mask, to block SIGTERM and to give the mask back. Nothing else of
    a fork can be stepped into from here, the hooks having been registered before this ran."""
    raised_in_a_hook = []
    sys.unraisablehook = lambda unraisable: raised_in_a_hook.append(unraisable.exc_type.__name__)
    real = signal.pthread_sigmask
    to_send = [when]

    def pthread_sigmask(how, mask):
        if to_send == ["as the fork begins"]:
            to_send.clear()
            signal.raise_signal(signal.SIGTERM)
        was = real(how, mask)
        if to_send and how == signal.SIG_BLOCK and signal.SIGTERM in mask:
            if to_send.pop() == "with the block on":
                _sigterm_that_another_thread_takes()
            else:  # for this thread alone: it waits until the block comes off
                signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
        return was

    signal.pthread_sigmask = pthread_sigmask
    try:
        left = _what_a_fork_leaves_of_sigterm()  # the first of its forks is the one
    finally:
        signal.pthread_sigmask = real
    _note(noted, json.dumps({**left, "raised in a fork hook": raised_in_a_hook}))


def _own_sigterm_handler(signum, frame):
    pass


def _set_a_sigterm_handler_then_fork_and_look_for_it():
    signal.signal(signal.SIGTERM, _own_sigterm_handler)
    return _in_a_forked_process(
        lambda: signal.getsignal(signal.SIGTERM) is _own_sigterm_handler
    )


# A forked process runs its hooks in the order they were registered, and this one is registered
# when the module is imported: in the child that is to find the factory, before the child
# registers the hook that gives a forked process back what SIGTERM did. So this is the one place
# a test can send a forked process a SIGTERM that is sure to be sent first.
_sigterm_the_next_forked_process = False


def _sigterm_a_forked_process_before_the_later_hooks():
    if _sigterm_the_next_forked_process:
        os.kill(os.getpid(), signal.SIGTERM)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_sigterm_a_forked_process_before_the_later_hooks)


def _fork_a_process_that_gets_sigterm_before_its_hooks_are_done():
    """How the forked process ended, as ``Process.exitcode`` would say it."""
    global _sigterm_the_next_forked_process
    _sigterm_the_next_forked_process = True
    pid = os.fork()
    if pid == 0:
        os._exit(0)  # only a forked process the SIGTERM did not end gets here
    _sigterm_the_next_forked_process = False
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def _allocate_mb(mb):
    data = bytearray(mb * 1024 * 1024)
    return len(data)


def _busy_loop_cpu_bound():
    x = 0
    while True:
        x += 1


# ---- tests --------------------------------------------------------------------------------

def test_simple_factory_relays_the_result():
    assert run_in_subprocess(functools.partial(_add, 2, 3)) == 5


def test_picklable_exception_relays_unchanged():
    with pytest.raises(ValueError, match="kaboom"):
        run_in_subprocess(_boom)


def test_unpicklable_exception_falls_back_to_a_runtime_error():
    # Confirms the CHILD pickles the exception itself and sends the fallback when that fails
    # -- not merely "doesn't hang forever" as a weaker, after-the-fact observation.
    with pytest.raises(RuntimeError, match="_UnpicklableError"):
        run_in_subprocess(_boom_unpicklable)


def test_child_exiting_without_relaying_raises_a_clear_error_not_a_hang():
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="without delivering a result"):
        run_in_subprocess(_exit_without_relaying)
    elapsed = time.monotonic() - started
    # Noticed when the child exits, not an indefinite hang.
    assert elapsed < 30.0


def test_timeout_raises_and_the_process_is_actually_gone(monkeypatch):
    processes = []
    _patch_process_capture(monkeypatch, processes)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        run_in_subprocess(functools.partial(_sleep, 60), timeout_s=1.0, grace_period_s=1.0)
    elapsed = time.monotonic() - started
    assert elapsed < 10.0  # terminated promptly, not left running the full 60s

    assert len(processes) == 1
    proc = processes[0]
    assert proc.exitcode is not None  # reaped -- join() was called after the kill, no zombie
    assert not proc.is_alive()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows has no catchable SIGTERM: `terminate()` maps to TerminateProcess, which the "
    "child cannot ignore, so the escalation this test is named for can never be reached there.",
)
def test_sigterm_ignoring_factory_escalates_to_sigkill(monkeypatch):
    processes = []
    _patch_process_capture(monkeypatch, processes)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        run_in_subprocess(
            functools.partial(_sleep_ignoring_sigterm, 60), timeout_s=1.0, grace_period_s=1.0
        )
    elapsed = time.monotonic() - started
    # Proves the escalation path fired (terminate, wait out the grace period, THEN kill) --
    # not just the first-stage terminate, which this factory deliberately survives.
    assert 1.5 < elapsed < 10.0

    proc = processes[0]
    assert proc.exitcode is not None
    assert not proc.is_alive()


# ---- a result larger than the pipe it comes back through ----------------------------------

@pytest.mark.parametrize("timeout_s", [120, None])
def test_a_result_larger_than_a_pipe_holds_comes_back(timeout_s):
    """A consumer's child returned a report, and the call ran until ``timeout_s`` and raised
    ``TimeoutError`` for a ``factory()`` that had finished in a fraction of a second. The result
    was sent through a pipe, the child could not exit until all of it was written, and the
    caller waited for the child to exit before it read anything: past what the pipe holds, each
    was waiting for the other. With no ``timeout_s`` the call never came back at all."""
    result = _back_from(functools.partial(_return_text, _MORE_THAN_A_PIPE_HOLDS), timeout_s=timeout_s)
    assert len(result) == _MORE_THAN_A_PIPE_HOLDS
    assert result.count("x") == _MORE_THAN_A_PIPE_HOLDS


@pytest.mark.parametrize("timeout_s", [120, None])
def test_an_exception_larger_than_a_pipe_holds_comes_back(timeout_s):
    """What ``factory()`` raises takes the same road, and an exception gets that large without
    anyone meaning it to: a validation error that quotes the whole input in its message."""
    with pytest.raises(ValueError) as raised:
        _back_from(functools.partial(_raise_with_text, _MORE_THAN_A_PIPE_HOLDS), timeout_s=timeout_s)
    (text,) = raised.value.args
    assert len(text) == _MORE_THAN_A_PIPE_HOLDS
    assert text.count("x") == _MORE_THAN_A_PIPE_HOLDS


def test_a_result_there_is_no_memory_to_pickle_is_a_memory_error():
    """The pickle takes room for more copies of the result, and ``max_memory_mb`` bounds them
    all. Seen on Linux with a 20 MB ``str``: it was built from a cap of 80 or 90 MB and came back
    from one of 140 or 150, and under the caps between the caller was told the result "is not
    picklable", of a ``str``. A result that large used not to come back under any cap, so nobody
    had been sent looking yet."""
    with pytest.raises(MemoryError, match="no memory left to pickle its result of type 'str'"):
        run_in_subprocess(_return_a_result_there_is_no_memory_to_pickle, timeout_s=120)


_arranged_for_posix = pytest.mark.skipif(
    sys.platform == "win32",
    reason="What this arranges is POSIX: a fork, a SIGKILL, a SIGSTOP, a pipe read as it "
    "fills. On Windows the result is still one message of a `Connection`.",
)


def _act_once_the_message_has_begun(monkeypatch, processes, act):
    """Call ``act(child)`` once, when the start of the child's message is in the pipe and before
    the caller reads any of it. A message larger than the pipe holds cannot all be in there, and
    its sender is waiting for room. Returns the list that says whether it was called."""
    import rlm_harness.isolation as isolation_module

    real = isolation_module._Reader.pull
    acted = []

    def pull_once_acted(self):
        if not acted and multiprocessing.connection.wait([self.receiver], 0):
            acted.append(processes[-1].pid)
            act(processes[-1])
        real(self)

    monkeypatch.setattr(isolation_module._Reader, "pull", pull_once_acted)
    return acted


def _kill(child):
    """SIGKILL, and no wait for it to land: a sender that was waiting for room in the pipe writes
    nothing more once it is sent, and the caller finds the child dead when it asks."""
    os.kill(child.pid, signal.SIGKILL)


@_arranged_for_posix
def test_a_child_killed_part_way_through_its_result_is_not_waited_for(monkeypatch):
    """A child that something kills while it is writing its result leaves part of a message in
    the pipe. The caller's own copy of the sending end kept that pipe open, so the read waited
    for the rest for good, with ``timeout_s`` set as well: it was the read that did not come
    back, after the wait that ``timeout_s`` bounds. The child is killed here once the start of
    its message is in the pipe."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    killed = _act_once_the_message_has_begun(monkeypatch, processes, _kill)
    with pytest.raises(RuntimeError, match="without delivering a result"):
        _back_from(functools.partial(_return_text, _MORE_THAN_A_PIPE_HOLDS), timeout_s=120)
    assert killed, "the child was never killed, so this saw an ordinary call"


@_arranged_for_posix
def test_a_child_killed_part_way_is_not_waited_for_while_a_process_it_forked_lives(
    tmp_path, monkeypatch
):
    """A process forked from the child holds the sending end of the pipe too, so the pipe does
    not end when the child is killed. The read waited for the rest of the message for as long
    as that process lived, which here is ten minutes. Nothing is waited for inside a read any
    more, and the child is asked every half second."""
    started = tmp_path / "started"
    processes = []
    _patch_process_capture(monkeypatch, processes)
    killed = _act_once_the_message_has_begun(monkeypatch, processes, _kill)
    try:
        with pytest.raises(RuntimeError, match="without delivering a result"):
            _back_from(
                functools.partial(
                    _fork_a_sleeper_then_return_text, str(started), _MORE_THAN_A_PIPE_HOLDS
                )
            )
        assert killed, "the child was never killed, so this saw an ordinary call"
    finally:
        if started.exists():
            _kill_quietly(*_pids(started))


@_arranged_for_posix
def test_a_sender_that_stalls_part_way_is_ended_at_the_limit_and_not_waited_for(
    tmp_path, monkeypatch
):
    """The result was read with ``recv_bytes()``, which comes back when the whole message has.
    A sender that stalled after the length of its message kept the caller in that read past
    ``timeout_s`` for as long as it stalled: 2.69 s for a stall of 2.4 s, with ``timeout_s=1``
    (a review, on macOS). The sender stops itself here as soon as it has written that length,
    and is never let go on: a call that waited for it would not come back.

    A limit that passes before the child has begun to send measures nothing, and how long that
    takes is the machine's business, so such a run is repeated with a longer one."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    try:
        for attempt, timeout_s in enumerate((2.0, 10.0, 60.0)):
            stalled = tmp_path / f"stalled-{attempt}"
            with pytest.raises(TimeoutError) as caught:
                _back_from(
                    functools.partial(
                        _return_text_and_stop_after_its_length,
                        str(stalled),
                        _MORE_THAN_A_PIPE_HOLDS,
                    ),
                    timeout_s=timeout_s,
                    grace_period_s=0.2,
                )
            if stalled.exists():
                break
        else:
            pytest.fail("the child never got as far as sending, so nothing was measured")
        assert "its result had not arrived in full" in str(caught.value)
        child = processes[-1]
        assert _pids(stalled) == [child.pid]
        assert child.exitcode == -signal.SIGKILL, "the sender was not ended and collected"
    finally:
        for child in processes:
            if child.is_alive():
                child.kill()


@_arranged_for_posix
def test_a_child_that_dies_without_a_result_is_noticed_while_a_process_it_forked_lives(tmp_path):
    """What says a child has exited is its sentinel, one end of a pipe, and a process forked
    from the child holds the other end, as it holds the sending end of the result's pipe. While
    that process lives neither says anything. A call with no ``timeout_s`` that only waited on
    the two stayed in that wait until the forked process ended, which here is ten minutes
    away: so the child itself has to be asked."""
    started = tmp_path / "started"
    try:
        with pytest.raises(RuntimeError, match="without delivering a result"):
            _back_from(
                functools.partial(_fork_a_sleeper_then_exit_without_relaying, str(started))
            )
    finally:
        if started.exists():
            _kill_quietly(*_pids(started))


@_arranged_for_posix
@pytest.mark.parametrize("timeout_s", [600, None])
def test_a_child_that_answered_is_not_waited_for_while_a_process_it_forked_lives(
    tmp_path, timeout_s
):
    """The same quiet sentinel, after the result. ``join(timeout)`` waits on it, so a child
    that had answered and left a process holding its descriptors kept a call WITH a
    ``timeout_s`` waiting until the limit, and only then got its result back: the limit here is
    ten minutes, which is what the call used to take. With no limit the wait is on the sentinel
    too, so that an exception raised in it reaches the caller, and the child is asked there as
    well."""
    started = tmp_path / "started"
    try:
        result = _back_from(
            functools.partial(_fork_a_sleeper_then_return, str(started)), timeout_s=timeout_s
        )
    finally:
        if started.exists():
            _kill_quietly(*_pids(started))
    assert result == "a result"


def test_a_result_that_arrives_after_the_caller_looked_is_not_lost(monkeypatch):
    """A wait that ends at the deadline finds nothing to read. A child that then sends its
    result and exits, before the caller has asked whether it is still there, is not a child
    that "exited without delivering a result": the caller had read the pipe once, before the
    last moment at which the child could be found gone. The first look here is made to see
    nothing and to come back only once the child has exited, which a small result lets it do
    unread."""
    import rlm_harness.isolation as isolation_module

    processes = []
    _patch_process_capture(monkeypatch, processes)
    real = isolation_module._received
    looks = []

    def look_before_anything_was_sent(receiver):
        looks.append(receiver)
        if len(looks) > 1:
            return real(receiver)
        multiprocessing.connection.wait([processes[-1].sentinel])
        return None

    monkeypatch.setattr(isolation_module, "_received", look_before_anything_was_sent)
    assert _back_from(functools.partial(_add, 2, 3), timeout_s=120) == 5


def test_a_result_from_a_child_that_has_not_exited_in_time_is_discarded_and_said_to_be(monkeypatch):
    """``timeout_s`` is also the limit on the child's exit, which comes after the threads
    ``factory()`` left running. A child still there at the limit is stopped and the call raises
    ``TimeoutError``, as it always did, and the result goes with it. What changed is that the
    caller has read that result by then, and the message said "factory() did not finish": of a
    ``factory()`` whose result was in hand. The wait for the exit is skipped here, which is the
    limit passing with the child still there."""
    import rlm_harness.isolation as isolation_module

    monkeypatch.setattr(isolation_module, "_gone_by", lambda process, deadline: False)
    with pytest.raises(TimeoutError, match="its result was read.*the result is discarded"):
        _back_from(_return_leaving_a_thread_asleep, timeout_s=120)


def test_a_child_that_exits_after_it_was_found_still_there_is_a_timeout(monkeypatch):
    """The caller asks once whether the child is gone and acts on that answer twice: for the
    second look at the pipe, and for the timeout. It used to ask twice. A child that was still
    there at the first asking, and then sent its result and exited, was gone at the second: no
    second look, no timeout, and "exited without delivering a result" for a result that was in
    the pipe. The answer here is "still there", and it is given once the child has sent its
    result and exited."""
    import rlm_harness.isolation as isolation_module

    def still_there_and_then_it_exits(process, deadline):
        multiprocessing.connection.wait([process.sentinel])
        return False

    monkeypatch.setattr(
        isolation_module, "_wait_for_a_result", lambda process, receiver, deadline: None
    )
    monkeypatch.setattr(isolation_module, "_received", lambda receiver: None)
    monkeypatch.setattr(isolation_module, "_gone_by", still_there_and_then_it_exits)
    with pytest.raises(TimeoutError, match="did not finish within 120s"):
        _back_from(functools.partial(_add, 2, 3), timeout_s=120)


@_arranged_for_posix
@pytest.mark.parametrize("interrupted", [False, True], ids=["returns", "interrupted"])
def test_a_child_that_something_else_collected_is_gone_and_is_not_signalled(
    monkeypatch, interrupted
):
    """An ``os.waitpid(-1, ...)`` anywhere in the caller's process, or a ``SIGCHLD`` ignored
    where the call cannot see it, collects the child before this call can, and ``is_alive()``
    is then true of that child for ever: nothing is left to ask about. (A ``SIGCHLD`` the call
    can see ignored is refused, and has a test of its own.) The wait for the exit looped on
    ``is_alive()``, so it spun a core until ``timeout_s``, discarded a result it had read, and
    signalled a pid that had been free to become another process's for all that time. The
    child is collected here by the test, once it has exited and before the call has asked
    about it. An interrupt that comes after the call has found the child gone signals nothing
    either: that is the second case, where the first look reads nothing and the second is
    interrupted."""
    import rlm_harness.isolation as isolation_module

    processes = []
    _patch_process_capture(monkeypatch, processes)
    real = isolation_module._received
    collected = []

    def look_once_something_else_has_collected_the_child(receiver):
        if not collected:
            (child,) = processes
            multiprocessing.connection.wait([child.sentinel])
            collected.append(os.waitpid(child.pid, 0))
            return None if interrupted else real(receiver)
        raise _Interrupt

    stops = []
    monkeypatch.setattr(
        isolation_module, "_received", look_once_something_else_has_collected_the_child
    )
    # Not the real one, which signals: run against the loop this replaced, the pid it is
    # given has been free for two minutes.
    monkeypatch.setattr(isolation_module, "_stop", lambda process, grace: stops.append(process))
    try:
        if interrupted:
            with pytest.raises(_Interrupt):
                _back_from(functools.partial(_add, 2, 3), timeout_s=120)
        else:
            assert _back_from(functools.partial(_add, 2, 3), timeout_s=120) == 5
        # What it costs, and the docstring says so: ``multiprocessing`` never learns that this
        # child exited, and keeps the ``Process`` and its two descriptors for good.
        (child,) = processes
        assert child.exitcode is None
        assert child in multiprocessing.active_children()
    finally:
        # Tidied here, for the rest of the run: `_back_from` kills the children that
        # ``multiprocessing`` lists as live, and this one's pid is no longer its own.
        if collected:
            (child,) = processes
            child._popen.returncode = os.waitstatus_to_exitcode(collected[0][1])
    assert not stops, "a pid that was no longer the child's was signalled"


def test_what_the_callers_own_handler_raises_in_the_read_reaches_the_caller(monkeypatch):
    """The result is read on the caller's thread, where a signal handler of the caller's can
    raise. What a watchdog raises is ``TimeoutError``, an ``OSError``, and any ``OSError`` out
    of the read was taken for "no result": the exception was lost, and the call returned the
    result as if nothing had been raised, or waited out ``timeout_s`` for a child whose message
    nobody was reading. It is raised here from inside the read, as a handler would raise it:
    from ``os.read`` of the pipe where the caller reads it as it fills, and from
    ``recv_bytes()`` on Windows."""
    import rlm_harness.isolation as isolation_module

    theirs = TimeoutError("the caller's own watchdog")
    reads = []
    if isolation_module._OWN_FRAMING:
        real_init = isolation_module._Reader.__init__
        real_read = os.read
        descriptors = []

        def init_that_notes_the_descriptor(self, receiver):
            real_init(self, receiver)
            descriptors.append(receiver.fileno())

        def read_with_a_handler_raising_in_it(descriptor, size):
            if descriptor in descriptors and not reads:
                reads.append(descriptor)
                raise theirs
            return real_read(descriptor, size)

        monkeypatch.setattr(isolation_module._Reader, "__init__", init_that_notes_the_descriptor)
        monkeypatch.setattr(os, "read", read_with_a_handler_raising_in_it)
    else:
        real = multiprocessing.connection._ConnectionBase.recv_bytes

        def recv_bytes_with_a_handler_raising_in_it(self, *args):
            reads.append(self)
            if len(reads) == 1:
                raise theirs
            return real(self, *args)

        monkeypatch.setattr(
            multiprocessing.connection._ConnectionBase,
            "recv_bytes",
            recv_bytes_with_a_handler_raising_in_it,
        )
    with pytest.raises(TimeoutError) as raised:
        _back_from(functools.partial(_add, 2, 3), timeout_s=120)
    assert raised.value is theirs


def test_a_result_that_holds_a_connection_is_not_a_descriptor_of_the_callers_own():
    """Plain ``pickle`` copies a ``multiprocessing`` ``Connection`` as the NUMBER of its
    descriptor. In the caller that number is some descriptor of the caller's own, and dropping
    the result closed it. The ``Queue`` the result used to go through wrote with
    ``ForkingPickler``, which sends an offer to hand the descriptor over; the child is gone
    before the caller can take it up, so the call raised, and has to go on raising."""
    try:
        result = _back_from(_return_one_end_of_a_pipe, timeout_s=120)
    except TimeoutError:
        raise  # the call's own, of a child that never answered: an ``OSError`` too, and not this
    except OSError:
        return
    result._handle = None  # so that dropping it closes nothing of this process's
    pytest.fail("the caller was handed a Connection whose descriptor number the child chose")


def test_a_result_that_plain_pickle_refuses_is_still_said_to_be_unpicklable():
    """What is sent is ``ForkingPickler``'s, and before it comes the check the child always
    made, with plain ``pickle``, which refuses more. A ``socket`` is to ``ForkingPickler`` what
    a ``Connection`` is, an offer to hand a descriptor over: without the check the caller got
    the ``OSError`` of an offer nobody was left to keep, where it had been told what was wrong
    with the result."""
    with pytest.raises(RuntimeError, match="its result of type 'socket' is not picklable"):
        _back_from(_return_a_socket, timeout_s=120)


def test_an_exception_that_holds_a_socket_comes_back_as_its_own_text():
    """The same check, for what ``factory()`` raised: without it the exception reached the
    caller as that ``OSError``, with nothing of its own type or text."""
    with pytest.raises(RuntimeError, match="_HoldsASocket: the request failed"):
        _back_from(_raise_holding_a_socket, timeout_s=120)


# ---- what a stopped child leaves behind (POSIX) -------------------------------------------

_posix_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows has no process group to signal and no SIGTERM a child can catch: a timeout "
    "there ends the child alone, which is what the docstring says.",
)


@_posix_only
def test_a_timeout_ends_the_processes_the_child_started(tmp_path):
    """A consumer ran each request through here with a timeout, and every timeout during a
    sandbox cell that did not end left a Deno using a whole CPU, with pid 1 for a parent and
    nothing that would ever stop it: only the child was signalled. The process that ignores
    SIGTERM is why the SIGKILL goes to the group even when the child itself has already left
    on the SIGTERM, as this one does."""
    child, plain, deaf = _pids(_time_out_once_started(tmp_path, _start_two_processes_then_sleep))
    try:
        _assert_gone(child)
        _assert_gone(plain)
        _assert_gone(deaf)
    finally:
        _kill_quietly(child, plain, deaf)


@_posix_only
def test_the_sigterm_goes_to_the_group_as_well(tmp_path):
    """Not the SIGKILL alone. A process the child started gets the chance to close what it owns
    that the child gets, and a child whose cleanup waits for that process is waiting for
    something only the group signal ends: with the SIGTERM sent to the child by pid, the wait
    lasts the whole grace period and the process is then killed where it stands."""
    started = _time_out_once_started(
        tmp_path, _wait_for_a_process_that_notes_its_sigterm, grace_period_s=30.0
    )
    try:
        assert os.path.exists(f"{started}.noter.sigterm"), (
            "the process the child started was never sent SIGTERM"
        )
    finally:
        _kill_quietly(*_pids(started))


@_posix_only
def test_sigterm_reaches_the_factory_as_system_exit_so_its_cleanup_runs(tmp_path):
    """A process that left the child's group (one started in its own session, as the kit's
    Antigravity route starts `agy`) is out of the group signal's reach, and only the code that
    started it can end it. That code is an ``except`` or a ``finally``, which Python's default
    for SIGTERM never runs."""
    started = _time_out_once_started(tmp_path, _sleep_then_clean_up)
    assert os.path.exists(f"{started}.cleaned_up"), "the factory's `finally` did not run"
    assert os.path.exists(f"{started}.system_exit"), "the signal was not raised as SystemExit"


@_posix_only
@pytest.mark.parametrize("factory", [_sleep_then_clean_up, _swallow_sigterm_and_return])
def test_a_child_ended_by_a_sigterm_from_elsewhere_relays_nothing(tmp_path, factory):
    """The child turns SIGTERM into ``SystemExit``, and what ``factory()`` raises is relayed and
    raised in the caller. Relayed here, a `kill` of the child from anywhere would raise
    ``SystemExit`` in the process that was waiting for it, which for a server's main thread is
    the server exiting. The caller gets what it got before the child handled the signal, and
    gets it from a ``factory()`` that caught the exception and returned something as well: a
    child that was told to stop does not answer. The file is what says the exception got as far
    as ``factory()``: a child that the signal ended where it stood relays nothing either."""
    started = tmp_path / "started"

    def send():
        _wait_for(started.exists, timeout=60, what="the child to reach its factory")
        os.kill(int(started.read_text(encoding="utf-8")), signal.SIGTERM)

    sender = _Sender(send)
    try:
        with pytest.raises(RuntimeError, match="without delivering a result"):
            run_in_subprocess(functools.partial(factory, str(started)), timeout_s=120)
    finally:
        sender.finish()
    assert os.path.exists(f"{started}.system_exit"), "the signal was not raised in the factory"


@_posix_only
def test_a_second_sigterm_ends_a_child_that_swallowed_the_first(tmp_path):
    """A ``factory()`` with an ``except BaseException`` around its loop swallows the exception
    the first SIGTERM is raised as, and carries on. Before the child handled the signal, one
    SIGTERM ended such a child; if every later one were dropped as well, nothing short of
    SIGKILL would. The second is not raised: it ends the child where it stands."""
    started = tmp_path / "started"
    swallowed = tmp_path / "started.swallowed"

    def send():
        _wait_for(started.exists, timeout=60, what="the child to reach its factory")
        pid = int(started.read_text(encoding="utf-8"))
        os.kill(pid, signal.SIGTERM)
        _wait_for(swallowed.exists, timeout=60, what="the factory to swallow the first SIGTERM")
        os.kill(pid, signal.SIGTERM)

    sender = _Sender(send)
    try:
        with pytest.raises(RuntimeError, match="without delivering a result"):
            run_in_subprocess(
                functools.partial(_swallow_sigterm_and_carry_on, str(started)), timeout_s=120
            )
    finally:
        sender.finish()


@_posix_only
def test_sigterm_does_what_it_did_before_once_the_factory_has_returned(tmp_path, monkeypatch):
    """The handler is there to unwind ``factory()``. Once that has returned with no SIGTERM
    there is nothing left to unwind, and a SIGTERM ends the child where it stands, as it did
    before the child had a handler: here in an exit handler that does not come back. Raised
    there, the signal would be dropped with the handler it interrupted, and the child would
    exit with a status of its own making. The handler is still set, for a caller that dies,
    and what it does for one that has not is what the default did.

    The caller has the result by then: the child sends it before it exits, and so before any
    exit handler of its own."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    started = tmp_path / "started"
    exiting = tmp_path / "started.exiting"
    pids = []

    def send():
        _wait_for(exiting.exists, timeout=60, what="the child to get to its exit handler")
        pids.extend(_pids(started))
        os.kill(pids[0], signal.SIGTERM)

    sender = _Sender(send)
    try:
        try:
            result = run_in_subprocess(
                functools.partial(_return_then_stay_in_an_exit_handler, str(started)),
                timeout_s=120,
            )
        finally:
            sender.finish()
        assert result == "a result"
        assert processes[0].exitcode == -signal.SIGTERM
    finally:
        _kill_quietly(*pids)


@_posix_only
def test_nothing_is_ended_when_the_factory_returns_by_itself(monkeypatch):
    """A process that ``factory()`` left running is left running, and the child exits as any
    process does. What the child does on its way out for a caller that is gone, it does for
    that caller alone: sent whenever a child exits, its SIGKILL would end every process a run
    meant to leave behind, and the child with them, before the rest of its exit."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    left_running = run_in_subprocess(_leave_a_process_running, timeout_s=120)
    try:
        assert processes[0].exitcode == 0
        assert _alive(left_running)
    finally:
        _kill_quietly(left_running)


@_posix_only
def test_a_child_whose_caller_ignores_sigterm_gets_the_ignoring_back(tmp_path):
    """What SIGTERM did before the child's handler is not always the default: a child starts
    with the ignoring of a caller that ignores SIGTERM. That is what it is given back, and what
    a process forked from it is given, and not the default, which would end both on a signal
    their caller had arranged for them not to hear."""
    noted = tmp_path / "at-exit"
    as_it_was = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        ignored_in_a_forked_process = run_in_subprocess(
            functools.partial(
                _ask_a_forked_process_and_note_at_exit_whether_sigterm_is_ignored, str(noted)
            ),
            timeout_s=120,
        )
    finally:
        signal.signal(signal.SIGTERM, as_it_was)
    assert ignored_in_a_forked_process is True
    assert noted.read_text(encoding="utf-8") == "True"


@_posix_only
def test_a_process_forked_from_the_child_ends_on_sigterm_as_it_did():
    """The handler that raises SIGTERM in ``factory()`` is the child's, and a forked process
    inherits every handler. A ``multiprocessing`` worker forked by ``factory()`` then took
    ``terminate()`` as an exception: it exited with a status of its own instead of by the
    signal, a worker with an ``except BaseException`` around its loop did not exit at all, and
    once the child was gone the worker ignored every SIGTERM after the first, having read its
    dead parent as the dead caller. And a worker sent its SIGTERM before it had run never saw
    one: Python drops what a forked process was sent before its hooks, when the signal has a
    Python handler, so the hook that takes the handler away came too late for it."""
    assert run_in_subprocess(_terminate_a_forked_worker, timeout_s=120) == -signal.SIGTERM


@_posix_only
def test_a_fork_leaves_sigterm_as_it_was_on_both_sides():
    """The forked process is given back what SIGTERM did as it starts, not at its first
    SIGTERM: a handler runs when the main thread next gets back to the interpreter, and a
    worker deep in a call that does not return would not end on the signal that used to end it
    at once. SIGTERM is blocked across the fork so that none is delivered in between, and a
    block left in place would be worse than what it is there for: on the far side a worker no
    SIGTERM ever ends, on the near side a ``factory()`` that no longer hears its own."""
    assert run_in_subprocess(_what_a_fork_leaves_of_sigterm, timeout_s=120) == {
        "a handler in the forked process": False,
        "blocked in the forked process": False,
        "blocked in the process that forked": False,
    }


@_posix_only
def test_a_sigterm_sent_to_a_forked_process_before_its_hooks_are_done_still_ends_it():
    """The hook that gives SIGTERM back is not the first to run in a forked process, and until
    it has run the child's handler is still set. A SIGTERM delivered then was raised inside
    whichever hook was running, printed, and dropped, and the worker ran on with its one
    SIGTERM spent. Blocked from before the fork, it waits until the hook is done instead."""
    exitcode = run_in_subprocess(
        _fork_a_process_that_gets_sigterm_before_its_hooks_are_done, timeout_s=120
    )
    assert exitcode == -signal.SIGTERM


@_posix_only
@pytest.mark.parametrize(
    ("when", "raised_in_a_fork_hook"),
    [
        ("as the fork begins", ["_Terminated"]),
        ("with the block on", []),
        ("as the block comes off", []),
    ],
)
def test_a_sigterm_that_arrives_during_a_fork_leaves_nothing_blocked(
    tmp_path, when, raised_in_a_fork_hook
):
    """A handler that raises has to have somewhere to raise. During a fork the main thread is in
    the fork's hooks, and Python prints and drops what a hook raises, after skipping the rest of
    the hook. Raised at the top of the hook that takes the block off SIGTERM, with the signal
    taken by the watch thread while the main thread had it blocked, the exception left the main
    thread with SIGTERM blocked for good, and every process it forked afterwards with it: a
    worker no SIGTERM ends. So from the moment a fork is noted until the block has come off,
    the child is told to stop and nothing is raised.

    A SIGTERM before the fork is noted is still raised in the hook, the one case of the three
    in which anything is. It ends that hook before it has blocked anything, so there is
    nothing left on: that fork goes unblocked, and no other.

    The child ends as one that swallowed its SIGTERM does, without an answer, which is also what
    says the signal was sent."""
    noted = tmp_path / "noted"
    with pytest.raises(RuntimeError, match="without delivering a result"):
        run_in_subprocess(
            functools.partial(_fork_while_a_sigterm_arrives, str(noted), when), timeout_s=120
        )
    assert json.loads(noted.read_text(encoding="utf-8")) == {
        "a handler in the forked process": False,
        "blocked in the forked process": False,
        "blocked in the process that forked": False,
        "raised in a fork hook": raised_in_a_fork_hook,
    }


@_posix_only
def test_a_forked_process_keeps_a_sigterm_handler_the_factory_set():
    """What a forked process is given back is what SIGTERM did before the child's handler, and
    only in place of that handler. One ``factory()`` set itself is not the child's to undo."""
    kept = run_in_subprocess(_set_a_sigterm_handler_then_fork_and_look_for_it, timeout_s=120)
    assert kept is True


class _Interrupt(BaseException):
    """Stands in for KeyboardInterrupt, which pytest would read as the user stopping the run."""


@_posix_only
@pytest.mark.parametrize("where", ["start", "wait"])
def test_an_interrupted_call_ends_the_child_and_what_it_started(tmp_path, monkeypatch, where):
    """Ctrl-C on the thread that made the call. The child is in its own session, so the
    terminal's SIGINT no longer reaches it: without this the interrupt left it running, and the
    interpreter then waited for it on exit. Raised once the child's processes are known to be
    running, in the wait for the result and in the step before it, which has already started
    the child when it is interrupted. The wait is ``multiprocessing.connection.wait``, and the
    first call of it in a call is the one for the result."""
    started = tmp_path / "started"
    owner, name = {
        "start": (multiprocessing.process.BaseProcess, "start"),
        "wait": (multiprocessing.connection, "wait"),
    }[where]
    real = getattr(owner, name)
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(args)
        if len(calls) > 1:
            # The grace period's wait, and the reap that follows the kill.
            return real(*args, **kwargs)
        if where == "start":
            real(*args, **kwargs)
        _wait_for(started.exists, timeout=60, what="the child to start its processes")
        raise _Interrupt

    monkeypatch.setattr(owner, name, interrupted)
    with pytest.raises(_Interrupt):
        run_in_subprocess(
            functools.partial(_start_two_processes_then_sleep, str(started)), timeout_s=120
        )
    child, plain, deaf = _pids(started)
    try:
        _assert_gone(child)
        _assert_gone(plain)
        _assert_gone(deaf)
    finally:
        _kill_quietly(child, plain, deaf)


@_posix_only
def test_a_watchdog_in_the_wait_for_the_exit_reaches_the_caller_with_no_limit_set(monkeypatch):
    """With no ``timeout_s`` the wait for the child's exit was one ``join()``, and
    ``multiprocessing`` collects a child inside an ``except OSError``. What a signal handler of
    the caller's raised there (a watchdog's ``TimeoutError`` is an ``OSError``) ended the
    ``join()`` without a trace: the call returned the result as if nothing had been raised, and
    left the child running. The child here has answered and stays, on a thread ``factory()``
    left, and the alarm is set once the call starts to wait for its exit.

    A real signal, so the call is made on this thread, where handlers run. Where in the wait
    the alarm lands does not decide this, but for the instant in which ``multiprocessing`` is
    asked after the child, where it is lost: this thread would have to be held up for the 0.2 s
    between setting the alarm and the first wait, and the test then fails after two minutes."""
    import rlm_harness.isolation as isolation_module

    processes = []
    _patch_process_capture(monkeypatch, processes)
    theirs = TimeoutError("the caller's own watchdog")
    real = isolation_module._gone_by

    def raise_theirs(signum, frame):
        raise theirs

    def gone_by_with_the_alarm_set(process, deadline):
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        return real(process, deadline)

    def end_the_child():
        for child in processes:
            child.kill()

    monkeypatch.setattr(isolation_module, "_gone_by", gone_by_with_the_alarm_set)
    # Not reached unless the alarm is lost and the call waits on: it then ends in a failure of
    # this test, and not in ten minutes of waiting for the thread.
    backstop = threading.Timer(120, end_the_child)
    backstop.daemon = True
    before = signal.signal(signal.SIGALRM, raise_theirs)
    try:
        backstop.start()
        with pytest.raises(TimeoutError) as caught:
            run_in_subprocess(_return_leaving_a_thread_asleep)
        assert caught.value is theirs
        (child,) = processes
        assert not child.is_alive(), "the child was left running"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
        backstop.cancel()
        end_the_child()


@_posix_only
def test_a_wait_for_the_exit_that_was_cut_short_is_an_error_and_the_child_is_stopped(monkeypatch):
    """Once the child's descriptors are closed the caller is inside ``multiprocessing``'s own
    wait, and that wait discards an ``OSError`` raised in it. The ``join()`` comes back with
    nothing, as it does for a child that something else collected. Taken for that child, one
    that was still running was left running, and the caller was told that it had "exited
    without delivering a result". So the kernel is asked which of the two it is. Arranged
    here: the sentinel is said to be readable and the ``join()`` that follows comes back at
    once, as soon as the child is started. That child has not reached ``factory()`` or made its
    session yet, so the stop this sees is the one by pid alone, and not the group's."""
    import rlm_harness.isolation as isolation_module

    processes = []
    _patch_process_capture(monkeypatch, processes)
    real_wait = multiprocessing.connection.wait
    real_join = multiprocessing.process.BaseProcess.join
    arranged = []

    def wait_that_finds_the_descriptors_closed(object_list, *args, **kwargs):
        if _is_the_wait_for_the_exit(object_list, processes) and not arranged:
            arranged.append("wait")
            return list(object_list)
        return real_wait(object_list, *args, **kwargs)

    def join_that_is_cut_short(self, timeout=None):
        if arranged == ["wait"]:
            arranged.append("join")
            return None
        return real_join(self, timeout)

    monkeypatch.setattr(
        isolation_module, "_wait_for_a_result", lambda process, receiver, deadline: None
    )
    monkeypatch.setattr(multiprocessing.connection, "wait", wait_that_finds_the_descriptors_closed)
    monkeypatch.setattr(multiprocessing.process.BaseProcess, "join", join_that_is_cut_short)
    try:
        with pytest.raises(RuntimeError, match="the wait for the child to exit was cut short"):
            _back_from(functools.partial(_sleep, 600))
        assert arranged == ["wait", "join"]
        (child,) = processes
        assert not child.is_alive(), "the child was left running"
    finally:
        for child in processes:
            if child.is_alive():
                child.kill()


@_posix_only
def test_a_process_that_ignores_sigchld_is_refused_before_a_child_is_started(monkeypatch):
    """The kernel collects every child of a process that ignores ``SIGCHLD``, and
    ``multiprocessing`` is never told. Such a caller got a ``TimeoutError`` from every call,
    for a ``factory()`` that had finished. Let through to its result, it kept a ``Process`` and
    two descriptors of every call, and its 508th failed with ``Too many open files``. So it is
    told at the first, before anything is started. The signal is ignored here for the length of
    the call only, on this thread, which is the one that may set it."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    before = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        with pytest.raises(RuntimeError, match="this process ignores SIGCHLD"):
            run_in_subprocess(functools.partial(_add, 2, 3))
        assert processes == [], "a child was started"
    finally:
        signal.signal(signal.SIGCHLD, before)
    assert _back_from(functools.partial(_add, 2, 3), timeout_s=120) == 5


@_posix_only
def test_a_caller_that_handles_sigchld_itself_is_not_refused():
    """Only a ``SIGCHLD`` that is ignored is refused. A process that handles the signal still
    has its children to collect, and ``multiprocessing`` works in it as it does with the
    default. Refused for anything but the default, every host that has a handler lost the
    call."""
    before = signal.signal(signal.SIGCHLD, lambda signum, frame: None)
    try:
        assert _back_from(functools.partial(_add, 2, 3), timeout_s=120) == 5
    finally:
        signal.signal(signal.SIGCHLD, before)


@_posix_only
def test_a_child_that_the_asking_itself_collects_is_gone(monkeypatch):
    """`_no_longer_a_child` asks the kernel with a ``waitpid`` that does not wait, and there are
    three answers to it. A child that is still running is still a child. One that something
    else collected is not. And one that has exited since the ``join()`` that was cut short is
    collected by the asking itself, and is gone as well: taken for a child that is still there,
    it was an error about a wait cut short, and a signal to a pid that this very call had just
    freed. What the kernel said is recorded here, to know which of the three each call got. The
    child is one of ``subprocess``: it has a pid as the kit's own has, and ``subprocess`` goes
    on working when something else has collected its child."""
    import rlm_harness.isolation as isolation_module

    real = os.waitpid
    kernel = []

    def waitpid_recorded(pid, options):
        try:
            answer = real(pid, options)
        except ChildProcessError:
            kernel.append("not a child")
            raise
        kernel.append("collected" if answer[0] else "still there")
        return answer

    monkeypatch.setattr(os, "waitpid", waitpid_recorded)
    runs_until_its_input_is_closed = [sys.executable, "-c", "import sys; sys.stdin.read()"]
    with subprocess.Popen(runs_until_its_input_is_closed, stdin=subprocess.PIPE) as child:
        assert isolation_module._no_longer_a_child(child) is False
        assert kernel == ["still there"]
        child.stdin.close()
        end = time.monotonic() + 60
        while True:
            said = isolation_module._no_longer_a_child(child)
            if kernel[-1] != "still there":
                break
            assert time.monotonic() < end, "the child did not exit"
            time.sleep(0.01)
        assert kernel[-1] == "collected"
        assert said is True, "a child this call collected was taken for one still there"
        assert isolation_module._no_longer_a_child(child) is True
        assert kernel[-1] == "not a child"


@_posix_only
def test_the_group_is_signalled_before_the_child_is_collected(tmp_path, monkeypatch):
    """Once the child is collected its pid is free for another process, and both signals go to
    the process GROUP of that number. So the grace period must not wait with ``join()``, which
    collects: this is what fails if it is "simplified" to one. ``_popen.returncode`` is
    ``multiprocessing``'s own record of having collected the child, read here because every
    public way to ask (``exitcode``, ``is_alive()``) collects it as a side effect."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    real = os.killpg
    sent = []

    def killpg(pgid, sig):
        sent.append((sig, processes[-1]._popen.returncode))
        return real(pgid, sig)

    monkeypatch.setattr(os, "killpg", killpg)
    _time_out_once_started(tmp_path, _report_pid_then_sleep)
    assert signal.SIGKILL in [sig for sig, _ in sent], "no SIGKILL went to the group, so this saw nothing"
    assert [collected for _, collected in sent if collected is not None] == [], (
        "a signal went to the group of a child that had already been collected"
    )


def _no_such_group(pgid, sig):
    raise ProcessLookupError


@_posix_only
def test_a_child_with_no_group_to_signal_is_still_asked_to_stop(tmp_path, monkeypatch):
    """A limit that expires while the child is still starting up finds no group, because the
    child has not made one yet. The SIGTERM then goes to the child by pid, as it always did:
    skipping it would take the grace period away from exactly the child that has none."""
    monkeypatch.setattr(os, "killpg", _no_such_group)
    started = _time_out_once_started(tmp_path, _sleep_then_clean_up)
    assert os.path.exists(f"{started}.cleaned_up"), "the child was killed without being asked first"


@_posix_only
def test_a_child_with_no_group_to_signal_is_still_killed(tmp_path, monkeypatch):
    """And the SIGKILL goes by pid too. Without it the final reap would wait for good on a
    child that ignores SIGTERM, which is a caller that never gets its TimeoutError: so the call
    runs on a thread here, and a call that does not come back fails instead of hanging the run."""
    processes = []
    _patch_process_capture(monkeypatch, processes)
    monkeypatch.setattr(os, "killpg", _no_such_group)
    outcome = []

    def timed_out_call():
        try:
            _time_out_once_started(tmp_path, _ignore_sigterm_then_report, grace_period_s=1.0)
        except BaseException as exc:  # a failure in it is this test's, not the thread's
            outcome.append(exc)
        else:
            outcome.append(None)

    call = threading.Thread(target=timed_out_call, daemon=True)
    call.start()
    call.join(150)
    try:
        assert outcome, "the call never came back: its child was not killed"
        if outcome[0] is not None:
            raise outcome[0]
        assert processes[-1].exitcode is not None
        assert not processes[-1].is_alive()
    finally:
        _kill_quietly(*(pid for started in tmp_path.glob("started-?") for pid in _pids(started)))


# ---- a caller that is gone (POSIX) ---------------------------------------------------------

# The call, made from a second process so that the caller can be ended. It finds the factory
# the way a spawned child does: by module name, on the path of the process that started it.
_CALLER = """
import functools, importlib, json, sys

sys.path[:] = json.loads(sys.argv[1])
from rlm_harness.isolation import run_in_subprocess

factory = getattr(importlib.import_module(sys.argv[2]), sys.argv[3])
run_in_subprocess(functools.partial(factory, sys.argv[4]), grace_period_s=float(sys.argv[5]))
"""


def _start_a_caller(tmp_path, factory, grace_period_s=5.0):
    """Run ``factory(started)`` with no ``timeout_s`` from a second process, and return that
    process and the path. What it prints goes to a file: ended by SIGKILL, it leaves
    ``multiprocessing``'s resource tracker to report leaked semaphores on the stderr it was
    given, and pytest's is where another test's output is being captured."""
    started = tmp_path / "started"
    with open(tmp_path / "caller.log", "w", encoding="utf-8") as log:
        caller = subprocess.Popen(
            [sys.executable, "-c", _CALLER, json.dumps(sys.path), __name__, factory.__name__,
             str(started), str(grace_period_s)],
            stdout=log, stderr=log,
        )
    return caller, started


def _end_the_caller_once_started(tmp_path, factory, grace_period_s=5.0):
    """SIGKILL the CALLER once ``factory(started)`` wrote ``started``, and return that path.
    SIGKILL because it is the end no code in the caller can do anything about, so whatever ends
    the child afterwards is the child's own doing."""
    caller, started = _start_a_caller(tmp_path, factory, grace_period_s)
    try:
        _wait_for(
            started.exists, timeout=120,
            what=f"the child to reach its factory (see {tmp_path / 'caller.log'})",
        )
    finally:
        caller.kill()
        caller.wait()
    return started


@_posix_only
def test_the_child_and_what_it_started_end_with_the_caller(tmp_path):
    """The caller is what enforces ``timeout_s``, and the child's own session keeps every signal
    sent to the caller's process group away from it: a few Ctrl-C at a call made off the main
    thread, a hangup, ``timeout(1)``. Each used to end the child with its caller. Left to the
    caller alone, each would now end the caller and leave the child and its sandbox running
    with nothing to stop them, which is the leak this module's timeout was changed to close.
    The process that ignores SIGTERM is why the child sends its group a SIGKILL on its way out:
    the thread that would have sent one ends with the child. The grace period is a minute so
    that the SIGKILL which follows it cannot be what this sees."""
    child, plain, deaf = pids = _pids(
        _end_the_caller_once_started(
            tmp_path, _start_two_processes_then_sleep, grace_period_s=60.0
        )
    )
    try:
        _assert_gone(child)
        _assert_gone(plain)
        _assert_gone(deaf)
    finally:
        _kill_quietly(*pids)


@_posix_only
def test_the_factory_gets_to_clean_up_when_the_caller_is_gone(tmp_path):
    """SIGTERM first, as on a timeout, and for the same reason: a process outside the group is
    ended by the ``except`` of the code that started it, or by nothing."""
    started = _end_the_caller_once_started(tmp_path, _sleep_then_clean_up)
    (child,) = _pids(started)
    try:
        _wait_for(
            lambda: os.path.exists(f"{started}.cleaned_up"), timeout=60,
            what="the factory's `finally` to run",
        )
        _assert_gone(child)
    finally:
        _kill_quietly(child)


@_posix_only
def test_a_child_that_ignores_sigterm_still_ends_with_the_caller(tmp_path):
    """And SIGKILL after the grace period, sent by the watching thread: a ``factory()`` that
    does not return on the SIGTERM never reaches the code that would send it."""
    (child,) = _pids(
        _end_the_caller_once_started(tmp_path, _ignore_sigterm_then_report, grace_period_s=1.0)
    )
    try:
        _assert_gone(child, timeout=60)
    finally:
        _kill_quietly(child)


@_posix_only
def test_a_caller_that_dies_after_its_own_sigterm_does_not_cut_the_cleanup_short(tmp_path):
    """Two rules met here, and each was right alone. A second SIGTERM ends the child where it
    stands, and the child's watch sends its group a SIGTERM when the caller is gone. So a caller
    that timed out, sent the first, and died inside the grace period had the watch send the
    child its second: the cleanup stopped half way, the watching thread died with the child,
    and the SIGKILL it was about to send never went, so a process that ignores SIGTERM ran on.
    The first SIGTERM below is what a caller's timeout sends. It is sent from here so that no
    timeout has to expire at the right moment."""
    caller, started = _start_a_caller(
        tmp_path, _clean_up_until_the_group_gets_a_second_sigterm, grace_period_s=60.0
    )
    pids = []
    try:
        _wait_for(
            started.exists, timeout=120,
            what=f"the child to reach its factory (see {tmp_path / 'caller.log'})",
        )
        pids = child, counter = _pids(started)
        os.killpg(child, signal.SIGTERM)
        _wait_for(
            lambda: os.path.exists(f"{started}.system_exit"), timeout=60,
            what="the factory to start cleaning up",
        )
        caller.kill()
        caller.wait()
        _wait_for(
            lambda: os.path.exists(f"{started}.cleaned_up"), timeout=30,
            what="the cleanup to finish after the child's own SIGTERM",
        )
        _assert_gone(child)
        _assert_gone(counter)
    finally:
        caller.kill()
        caller.wait()
        _kill_quietly(*pids)


@_posix_only
def test_a_caller_that_dies_while_the_child_is_on_its_way_out_still_gets_the_group_killed(tmp_path):
    """The same caller, dying a moment later: its SIGTERM has ended ``factory()``, and the child
    is waiting for a thread that has not finished. The child looked for its caller when
    ``factory()`` ended, and the caller was there. With the handler taken down at that point,
    the watch's SIGTERM ended the child where it stood, and the watch with it: the process that
    ignores SIGTERM never got its SIGKILL. So after a SIGTERM the handler stays."""
    caller, started = _start_a_caller(
        tmp_path, _leave_on_sigterm_with_a_thread_still_running, grace_period_s=1.0
    )
    pids = []
    try:
        _wait_for(
            started.exists, timeout=120,
            what=f"the child to reach its factory (see {tmp_path / 'caller.log'})",
        )
        pids = child, deaf = _pids(started)
        os.killpg(child, signal.SIGTERM)
        _wait_for(
            lambda: os.path.exists(f"{started}.exiting"), timeout=60,
            what="the child to start waiting for its thread",
        )
        caller.kill()
        caller.wait()
        _assert_gone(child, timeout=60)
        _assert_gone(deaf)
    finally:
        caller.kill()
        caller.wait()
        _kill_quietly(*pids)


def _end_the_caller_once_the_child_is_exiting(tmp_path, factory, grace_period_s):
    """SIGKILL the caller once ``factory(started)`` has returned and the child says what is
    keeping it from exiting has begun, and return the path."""
    caller, started = _start_a_caller(tmp_path, factory, grace_period_s)
    try:
        _wait_for(
            lambda: os.path.exists(f"{started}.exiting"), timeout=120,
            what=f"the child to say it is exiting (see {tmp_path / 'caller.log'})",
        )
    finally:
        caller.kill()
        caller.wait()
    return started


@_posix_only
def test_a_caller_that_dies_once_the_factory_has_returned_still_gets_the_group_killed(tmp_path):
    """And a child no SIGTERM had reached: ``factory()`` returned by itself, and the child is
    waiting for a thread that has not finished. The handler stayed after a SIGTERM and was still
    taken down here, so the watch's SIGTERM ended the child where it stood, and the watch with
    it: the process that ignores SIGTERM never got its SIGKILL. A review found that on macOS,
    and it was the same on Linux. So the handler stays here as well, and the child outlives its
    own SIGTERM for as long as the grace period."""
    child, deaf = pids = _pids(
        _end_the_caller_once_the_child_is_exiting(
            tmp_path, _return_with_a_thread_that_does_not_finish, grace_period_s=1.0
        )
    )
    try:
        _assert_gone(child, timeout=60)
        _assert_gone(deaf)
    finally:
        _kill_quietly(*pids)


@_posix_only
def test_a_child_that_exits_inside_the_grace_period_kills_its_group_first(tmp_path):
    """The watch is a thread of the child and ends with it. When the thread the child was
    waiting for finishes inside the grace period, the child exits before the watch has sent its
    SIGKILL, and a process that ignored the SIGTERM would be left with nobody to end it. So a
    child that exits with its caller gone sends the SIGKILL itself, as it exits. The grace
    period is ten minutes so that the watch's own SIGKILL cannot be what this sees."""
    child, deaf = pids = _pids(
        _end_the_caller_once_the_child_is_exiting(
            tmp_path, _return_with_a_thread_that_finishes_once_the_caller_is_gone,
            grace_period_s=600.0,
        )
    )
    try:
        _assert_gone(child, timeout=60)
        _assert_gone(deaf)
    finally:
        _kill_quietly(*pids)


@_posix_only
def test_a_caller_that_dies_after_the_child_would_have_sent_the_sigkill_still_gets_it(tmp_path):
    """The child sends that SIGKILL from an exit handler, and the handlers registered before it
    run after it. With the caller still there it sends nothing, and a caller that died while
    those ran found a child with nowhere left to send it from: the watch's SIGTERM ended what
    the child was waiting for, the child exited inside the grace period, and the process that
    ignores SIGTERM ran on. On Python 3.13 that took no handler but ``multiprocessing``'s own,
    which waits there for the processes ``factory()`` started through it. So for a child that
    far gone the watch sends the SIGKILL at once. Ten minutes of grace again, so that the
    SIGKILL at the end of it cannot be what this sees."""
    child, deaf, plain = pids = _pids(
        _end_the_caller_once_the_child_is_exiting(
            tmp_path, _return_then_wait_in_a_handler_registered_before_the_kits,
            grace_period_s=600.0,
        )
    )
    try:
        _assert_gone(child, timeout=60)
        _assert_gone(deaf)
        _assert_gone(plain)
    finally:
        _kill_quietly(*pids)


@_posix_only
def test_a_child_with_no_watch_still_ends_on_sigterm_once_its_caller_is_gone(tmp_path, monkeypatch):
    """A SIGTERM that finds the caller gone is ignored because it is the watch's own, with the
    watch's SIGKILL to follow. Where the watch could not start nothing follows. Ignored there
    as well, the SIGTERM left a child that only a SIGKILL from elsewhere would end, and after a
    ``factory()`` that had returned as much as after a first SIGTERM."""
    monkeypatch.setenv(_NO_WATCH, "1")
    (child,) = pids = _pids(
        _end_the_caller_once_the_child_is_exiting(
            tmp_path, _return_then_stay_in_an_exit_handler, grace_period_s=600.0
        )
    )
    try:
        os.kill(child, signal.SIGTERM)
        _assert_gone(child, timeout=60)
    finally:
        _kill_quietly(*pids)


@_posix_only
def test_a_child_with_nobody_left_to_read_its_result_exits_without_a_traceback(tmp_path):
    """The caller can be gone by the time the child sends its result, and the write then fails
    with ``BrokenPipeError``. The ``Queue`` dropped that error in its feeder thread. Raised out
    of the child, it was a traceback on the stderr of a child whose caller had just been killed.
    The child ended either way. What the caller and the child print goes to one file here."""
    caller, started = _start_a_caller(tmp_path, _return_once_its_caller_is_gone, grace_period_s=1.0)
    try:
        caller.wait(timeout=120)
        (child,) = _pids(started)
        _assert_gone(child, timeout=60)
        printed = (tmp_path / "caller.log").read_text(encoding="utf-8")
        assert "Traceback" not in printed and "BrokenPipeError" not in printed, printed
    finally:
        caller.kill()
        caller.wait()
        if started.exists():
            _kill_quietly(*_pids(started))


@_posix_only
def test_a_process_forked_from_the_child_ends_nothing_for_a_caller_that_is_gone(tmp_path):
    """What the child does once its caller is gone is the child's to do. A process forked from
    it is a copy of the child, with the caller's pipe, the handlers registered for the child's
    exit, and no watch: left to answer that the caller is gone, it would send the SIGKILL to a
    group of its own as it exits, which is every process it has started. The child itself is
    ended with its caller, as always."""
    child, forked, sleeper = pids = _pids(
        _end_the_caller_once_started(
            tmp_path, _fork_a_group_leader_that_leaves_once_the_caller_is_gone
        )
    )
    try:
        _assert_gone(child)
        _assert_gone(forked, timeout=60)
        assert _alive(sleeper), "the forked process killed the group it led as it exited"
    finally:
        _kill_quietly(*pids)


@_posix_only
@pytest.mark.parametrize("error", [RuntimeError("can't start new thread"), MemoryError()])
def test_a_watch_that_cannot_start_does_not_fail_the_call(monkeypatch, error):
    """Under a ``max_memory_mb`` with no room for one more thread the watch cannot start. It is
    there for the day the caller dies, and the call it would have failed is here today."""
    import rlm_harness.isolation as isolation_module

    def no_thread(self):
        raise error

    monkeypatch.setattr(multiprocessing, "parent_process", object)
    monkeypatch.setattr(threading.Thread, "start", no_thread)
    isolation_module._end_with_the_caller(5.0)


def test_local_lambda_fails_with_a_clear_pickling_error_not_a_hang():
    started = time.monotonic()
    with pytest.raises(Exception, match="[Pp]ickl"):
        run_in_subprocess(lambda: 1, timeout_s=10)
    assert time.monotonic() - started < 5.0


def test_max_memory_mb_never_silently_unenforced():
    # POSIX-only. Three outcomes are accepted -- the ONE thing that must never happen is silently
    # succeeding with the cap unenforced, or hanging:
    #   1. MemoryError, relayed cleanly -- RLIMIT_AS is genuinely lowerable and enforced (Linux).
    #   2. ValueError, relayed cleanly -- the OS refuses to lower RLIMIT_AS at all (confirmed on
    #      macOS: setrlimit itself fails regardless of the requested value).
    #   3. The generic "child exited without delivering a result" RuntimeError: RLIMIT_AS IS
    #      enforced, the child hit MemoryError, and it could not relay it. This was the outcome
    #      on Linux CI while the relay went through a multiprocessing.Queue, whose own thread
    #      had no room to start under the cap ("RuntimeError: can't start new thread"). The
    #      child writes from its main thread now, and on Linux with Python 3.11 to 3.13 this
    #      was outcome 1 eight times of eight. Still accepted: how much room a platform leaves a
    #      child under a cap is the platform's business, and the cap was enforced either way.
    pytest.importorskip("resource")
    started = time.monotonic()
    with pytest.raises((MemoryError, ValueError, RuntimeError)):
        run_in_subprocess(functools.partial(_allocate_mb, 2000), max_memory_mb=50, timeout_s=30)
    assert time.monotonic() - started < 30.0


def test_cpu_time_limit_s_is_enforced():
    # Unlike max_memory_mb, RLIMIT_CPU is confirmed to actually enforce on every POSIX platform
    # tested (including macOS) -- the busy loop gets killed once it exceeds the CPU budget, well
    # before the generous timeout_s safety net.
    pytest.importorskip("resource")
    started = time.monotonic()
    with pytest.raises(Exception):
        run_in_subprocess(_busy_loop_cpu_bound, cpu_time_limit_s=1, timeout_s=30)
    assert time.monotonic() - started < 30.0


def test_two_sequential_calls_both_succeed_cleanly():
    assert run_in_subprocess(functools.partial(_add, 1, 1)) == 2
    assert run_in_subprocess(functools.partial(_add, 2, 2)) == 4


def _time_out_once_started(tmp_path, factory, **options):
    """Time ``factory(started)`` out AFTER it wrote ``started``, and return that path.

    A limit that expires while the child is still starting up measures nothing, and how long
    starting takes is the machine's business. So a run that ended before the file existed is
    repeated with a longer limit, instead of one number being trusted on every machine."""
    for attempt, timeout_s in enumerate((2.0, 10.0, 60.0)):
        started = tmp_path / f"started-{attempt}"
        with pytest.raises(TimeoutError):
            run_in_subprocess(functools.partial(factory, str(started)), timeout_s=timeout_s, **options)
        if started.exists():
            return started
    pytest.fail("the child never got as far as its factory, so nothing was measured")


def _back_from(factory, **options):
    """What ``run_in_subprocess(factory, **options)`` returned, and what it raised is raised
    here. The call is made on a thread: one that is not back after two and a half minutes fails
    the test, where made on this thread it would hang the whole run, and the child it was
    waiting for is killed."""
    outcome = []

    def call():
        try:
            outcome.append((True, run_in_subprocess(factory, **options)))
        except BaseException as exc:  # raised again below, on the test's thread
            outcome.append((False, exc))

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(150)
    if not outcome:
        for child in multiprocessing.active_children():
            child.kill()
        pytest.fail("the call never came back")
    returned, what = outcome[0]
    if not returned:
        raise what
    return what


class _Sender:
    """Runs ``send`` on a thread while the test's own thread is in the call. What ``send``
    raises is raised again by `finish`: left to the thread it would be a warning, and a signal
    that was never sent would leave the test asserting on a child nothing had touched."""

    def __init__(self, send):
        self._failures = []

        def run():
            try:
                send()
            except BaseException as exc:
                self._failures.append(exc)

        self._thread = threading.Thread(target=run)
        self._thread.start()

    def finish(self):
        self._thread.join()
        if self._failures:
            raise self._failures[0]


def _pids(started):
    return [int(pid) for pid in started.read_text(encoding="utf-8").split()]


def _wait_for(predicate, *, timeout, what):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, f"gave up waiting for {what}"
        time.sleep(0.02)


def _alive(pid):
    """POSIX only, like the tests that use it. A zombie counts as gone: it has exited, and an
    orphan is collected by whatever runs as pid 1, which in a container may never do it."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    if not os.path.isdir("/proc/self"):
        return True  # no procfs (macOS) to tell a zombie apart
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            return f.read().rsplit(")", 1)[-1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        # Collected while this looked: `open` raises the first once the process is gone, and
        # `read` raises the second when it was collected after the file was opened.
        return False


def _assert_gone(pid, timeout=5):
    end = time.monotonic() + timeout
    while _alive(pid):
        assert time.monotonic() < end, f"process {pid} is still running"
        time.sleep(0.05)


def _kill_quietly(*pids):
    """So a failing run does not leave its own processes behind for ten minutes. Only a pid
    that is still running is signalled: one that is gone may be another process's by now."""
    for pid in pids:
        if not _alive(pid):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _is_the_wait_for_the_exit(object_list, processes):
    """Whether a call of ``multiprocessing.connection.wait`` is the one for the child's sentinel
    alone. ``Connection.poll()`` calls it as well, with the connection alone."""
    return len(processes) == 1 and list(object_list) == [processes[0].sentinel]


def _patch_process_capture(monkeypatch, out_list):
    """Wraps the multiprocessing context's own Process() constructor so the test can inspect the
    real Process object afterward (exitcode, is_alive()) without run_in_subprocess itself needing
    to expose it -- a black-box-preserving way to check "no zombie left" from outside."""
    import rlm_harness.isolation as isolation_module

    real_get_context = isolation_module.multiprocessing.get_context

    def get_context(method):
        ctx = real_get_context(method)
        real_process = ctx.Process

        def process(*args, **kwargs):
            p = real_process(*args, **kwargs)
            out_list.append(p)
            return p

        ctx.Process = process
        return ctx

    monkeypatch.setattr(isolation_module.multiprocessing, "get_context", get_context)
