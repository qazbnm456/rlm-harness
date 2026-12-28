"""``run_in_subprocess``: a safe, isolated-subprocess primitive.

A small PRIMITIVE only: "safely run one picklable callable in an isolated OS process, get its
result or a clear error back, bounded by a timeout." Queue/scheduling logic (how a web server
actually schedules many of these: Celery, RQ, a plain thread/process pool) is explicitly the
CONSUMER's own concern, not shipped here: matching this kit's standing base/wrap posture
(``make_command_tool`` ships no executor, ``make_git_clone_tool`` ships no cloner) applied to
"run a whole task," not a REPL tool.

**Why this is a genuinely different gap than three things in this kit that already sound
similar**: ``interpreter="container"`` isolates the RLM's own REPL SANDBOX in a Docker
container, but the ROOT process still runs the RLM's own orchestration (LM calls, retries, tool
dispatch) directly: a hang/crash there is not covered. ``rlm_harness.tools.run_isolated``
bridges an async coroutine into a sync call site on a dedicated THREAD: same process, no OS-level
isolation, solves an event-loop-nesting problem, not a fault-isolation one. ``cancel_event``
stops an IN-FLIGHT run the calling code already owns and is watching: it doesn't hand a whole
task off to a separate process in the first place. The actual gap this closes: a web-facing
consumer whose request handler wants to run ONE task without that run's own crash, hang, or
resource usage taking down the request-handling process itself needs to run it in a SEPARATE OS
PROCESS.

**Fully generic: no `RLMTask` import, no dependency on this kit's own task machinery.** A
consumer uses it as ``run_in_subprocess(functools.partial(run_my_task, **inputs))`` where
``run_my_task`` is a plain, MODULE-LEVEL function (e.g. ``def run_my_task(**inputs): return
MyTask().run(**inputs)``) that itself constructs and runs the task: the kit's own task
machinery is entirely the consumer's business inside ``factory``, matching ``run_command``'s own
"the kit wraps, the consumer's callable does the real work" split.

**Why this lives at the top level, not under ``rlm_harness.tools``**: that package's own module
docstring scopes it as "Reusable tools that RLM tasks can expose to the model inside the REPL":
nothing here is ever placed in a ``tools=[...]`` list or invoked by the model; "run a whole
separate task in an isolated process" is a host-level orchestration decision a consumer's own
request-handling code makes.
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
import pickle
import queue as _queue_module
import signal
import threading
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

_RESULT_QUEUE_TIMEOUT_S = 5.0

#: POSIX. There the child makes its own session, so one signal to its process group reaches
#: every process it started that stayed in the group. Windows has neither call, and nothing
#: guarded by this changes what happens there.
_HAS_GROUPS = hasattr(os, "setsid") and hasattr(os, "killpg")


class _Terminated(SystemExit):
    """SIGTERM reached the child while ``factory()`` ran. A ``SystemExit`` so that ``finally``
    blocks run, an ``except Exception`` (a retry loop's) does not swallow it, and an asyncio
    loop lets it through; its own class so the child can tell it from a ``factory()`` that
    called ``sys.exit()`` itself, which is relayed like any other exception."""


def _wait_for_exit(sentinel, timeout: float | None = None) -> None:
    """Wait until the process behind ``sentinel`` is gone, for ``timeout`` seconds at most.
    Unlike ``join()`` this does not collect it. Imported here so that importing the kit does not
    load the module: by the time anything waits, the call's own ``Queue`` has."""
    from multiprocessing import connection

    connection.wait([sentinel], timeout=timeout)


def _call_until_sigterm(factory: Callable[[], object]) -> object:
    """``factory()``, with a SIGTERM that arrives while it runs raised in it as `_Terminated`.

    Python's default for SIGTERM ends the process where it stands, so nothing ``factory()`` owns
    is closed: a subprocess its code would have killed in an ``except`` runs on. Raised instead,
    the signal unwinds ``factory()`` the way Ctrl-C would. Only the first one is raised. A
    second ends the child where it stands, which is what the first did before this handler
    existed: it is how a ``factory()`` that swallowed the exception and carried on is still
    ended by SIGTERM. Unless the caller is gone. The second is then the one the child's own
    watch sends its group (`_end_with_the_caller`), after a caller that sent the first and died:
    ending the child there would cut short the cleanup the first one started, and would end the
    thread that was about to bound it. When ``factory()`` does return after the signal, the
    call ends in `_Terminated` whatever it returned or raised, so a caught one still ends the
    child.

    The handler is this process's alone. A process forked from this one gets back what SIGTERM
    did before the handler was set: inherited, the handler raised in a ``multiprocessing``
    worker whose ``terminate()`` had always ended it, and once this child was gone it read the
    worker's dead parent as the dead caller and ignored every SIGTERM after the first.

    The forked process is given that back by a hook, and SIGTERM is blocked in the forking
    thread from before the fork until that hook has run, because the hook is not what runs
    first there. Python drops a signal that a forked process was sent before it got as far as
    its hooks, when the signal has a Python handler (measured without this module: 89 of 90
    were never seen, on Python 3.11 to 3.13), and the hooks registered earlier run with the
    handler still set. ``terminate()`` straight after ``start()`` got to both. With the worker
    on the core its parent was on, so that it had not run yet, it was not ended in 30 tries of
    30, and then nothing ended it. Blocked, the signal waits in the kernel and is delivered
    once it means what it used to.

    The price is on this side of the fork. From the moment the main thread's fork is noted
    until the block is off again, a SIGTERM for this process is not raised: the child is told to
    stop, as by one ``factory()`` swallowed, and ``factory()`` is not unwound. Raised there, the
    exception could only land in a fork hook, and Python prints and drops what a hook raises,
    after skipping the rest of that hook. It landed at the top of the hook that takes the block
    off, with the signal taken by the watch thread while the main thread had it blocked: the
    main thread then kept SIGTERM blocked for good, and so did every process it forked from
    then on. Or it landed in the hook of ``logging``, which then never released the lock it had
    taken for the fork.

    Three things are left. A SIGTERM in the first steps of the hook, before the fork is noted,
    is raised in the hook, printed and dropped like any other: nothing is blocked yet, so that
    one fork goes unblocked and nothing stays on. The hooks that run inside the block are the
    ones registered before ``factory()`` was called: one registered since runs outside it, as
    those of ``logging`` do when ``factory()`` is the first to import it, and a SIGTERM just
    after the block came off was still raised in that hook, and left the lock held. And only
    this handler knows to keep quiet. One that ``factory()`` set for another signal, and that
    raises, was still raised at the top of the hook that takes the block off, and SIGTERM then
    stayed blocked as it had. (The last two on Python 3.11 to 3.13, with the signal's arrival
    arranged.)

    And the handler stays for the rest of the child's life: after a SIGTERM, and after a
    ``factory()`` that returned without one. A child on its way out can still lose its caller,
    with a thread that has not finished keeping it from exiting: the watch's SIGTERM then has to
    find the handler, or it ends the child and the watch before the SIGKILL has gone. Once
    ``factory()`` has returned there is nothing to unwind, so nothing is raised: a SIGTERM ends
    the child where it stands, as it did before the child had a handler, unless the caller is
    gone. (At the main thread's next step in the interpreter, where the default ended the
    process at once: a main thread held in a call that does not come back is left to the
    SIGKILL.) Only where SIGTERM was something else to begin with is that put back instead: the
    ignoring of a caller that ignores it, or a handler a module set as it was imported.

    A SIGTERM is only ever ignored because the watch's SIGKILL is on its way. A child whose
    watch could not start has none coming, so it ignores none: ignoring one for a caller that
    was gone left that child with nothing but a SIGKILL from elsewhere to end it.
    """
    if not _HAS_GROUPS:
        return factory()
    terminated = False
    # `factory()` is over and no SIGTERM came while it ran: there is nothing left to raise one in.
    returned = False
    # What SIGTERM did before, which is SIG_IGN when the caller's process ignores it.
    inherited = signal.getsignal(signal.SIGTERM)
    if inherited is None:  # set by something that is not Python, and so not ours to put back
        inherited = signal.SIG_DFL
    # The threads that are in a fork, each with the signal mask to give it back: a fork is one
    # thread's, and two threads can be in one at once.
    forking = {}

    def on_sigterm(signum, frame):
        nonlocal terminated
        if not (terminated or returned):
            terminated = True
            if threading.get_ident() in forking:  # a raise would land in one of the fork's hooks
                return
            raise _Terminated(128 + signum)
        if _watching and _caller_is_gone():
            return
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    def before_a_fork():
        # Noted before the block goes on and dropped after it has come off, so that there is no
        # moment at which the handler would raise with the block on.
        forking[threading.get_ident()] = signal.pthread_sigmask(signal.SIG_BLOCK, ())
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})

    def after_a_fork():
        thread = threading.get_ident()
        if thread in forking:  # not when a SIGTERM ended the hook before it had noted the fork
            signal.pthread_sigmask(signal.SIG_SETMASK, forking[thread])
            del forking[thread]

    def in_the_forked_process():
        if signal.getsignal(signal.SIGTERM) is on_sigterm:  # not one `factory()` set since
            signal.signal(signal.SIGTERM, inherited)
        after_a_fork()

    os.register_at_fork(
        before=before_a_fork, after_in_parent=after_a_fork, after_in_child=in_the_forked_process
    )
    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        return factory()
    finally:
        if terminated:
            raise _Terminated(128 + signal.SIGTERM)
        returned = True
        # Where SIGTERM ended the process, the handler stays and does that itself, so that it
        # can leave out the one SIGTERM that must not: the watch's own, once the caller is gone.
        signal.signal(signal.SIGTERM, on_sigterm if inherited is signal.SIG_DFL else inherited)


#: The child's pid, set by the child. A process forked from it has a copy of everything here.
_child_pid: int | None = None
#: The watch is running. Where it could not start, nothing follows a SIGTERM that the child
#: ignored for a caller that is gone, and nothing is ignored.
_watching = False
#: The child has got as far as `_kill_own_group_at_exit`, which says what the watch does then.
_exiting = False


def _caller_is_gone() -> bool:
    """Whether the caller's process has ended, for the child to ask. A process forked from the
    child has a copy of all this and no watch, so for it the answer is no: a yes would have it
    ignore a SIGTERM once it had returned from ``factory()``, and kill a group of its own as it
    exited."""
    caller = multiprocessing.parent_process()
    return os.getpid() == _child_pid and caller is not None and not caller.is_alive()


def _signal_own_group(sig: int) -> None:
    """Send ``sig`` to the process group this child leads, the child included. Never to a group
    it does not lead: that one is the caller's, with everything the caller's shell started."""
    if os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), sig)


def _kill_own_group_at_exit() -> None:
    """The SIGKILL of a watch that ends with the child before it has sent it. A child that was
    waiting for a thread when its caller died exits once the thread is done, which can be inside
    the grace period, and a process that ignored the watch's SIGTERM would then be left with
    nobody to end it. Registered with ``atexit`` before ``factory()`` runs, so the handlers
    ``factory()`` registers have run by then. The ones registered earlier, by the modules
    imported to find ``factory``, have not, and do not: the signal ends the child as well.

    With the caller still there those run next, and the child is not gone until they are done.
    On Python 3.13 one of them is ``multiprocessing``'s own, which waits for the processes
    ``factory()`` started through it, where 3.11 and 3.12 did that waiting before any of this.
    A caller that dies then finds the child past the one place it would have sent the SIGKILL
    from. So this also notes that the child has got this far, and the watch, finding the caller
    gone after that, sends the SIGKILL at once: a child that is leaving is not one a grace
    period can be counted from. Noted before the caller is asked after, so that a caller who
    goes in between is seen here or there."""
    global _exiting
    _exiting = True
    if _caller_is_gone():
        _signal_own_group(signal.SIGKILL)


def _end_with_the_caller(grace_period_s: float) -> None:
    """Start the thread that ends this child's process group once the caller's process is gone.

    The caller is what enforces ``timeout_s``, and a child in a session of its own is out of
    reach of every signal sent to the caller's process group: the terminal's Ctrl-C and hangup,
    ``timeout(1)``, a supervisor that signals the group. Each of those used to end the child
    along with its caller. Without this they would end the caller alone, and nothing would ever
    end the child. So the child does for itself what the caller would have done: SIGTERM to the
    group, ``grace_period_s``, SIGKILL. The SIGKILL here is for a ``factory()`` that does not
    return, and for a child that is on its way out and stays there, waiting for a thread: after
    an earlier SIGTERM, or after a ``factory()`` that returned by itself. This thread ends with
    the child, so a child that gets to its end sooner sends the SIGKILL itself: from
    `_child_entrypoint` when ``factory()`` returns on this SIGTERM, and from
    `_kill_own_group_at_exit` when it exits. A child that is already past that when the caller
    dies has nowhere left to send it from, and may be gone at any moment: for that one this
    thread sends the SIGKILL straight away, with no SIGTERM and no grace period before it.

    A thread and not a signal handler, so that it does not depend on what the main thread is
    doing. Its price is address space, which is what ``max_memory_mb`` bounds: see there.
    """
    global _watching
    caller = multiprocessing.parent_process()
    if caller is None:
        return

    def watch() -> None:
        _wait_for_exit(caller.sentinel)
        if not _exiting:
            _signal_own_group(signal.SIGTERM)
            threading.Event().wait(grace_period_s)
        _signal_own_group(signal.SIGKILL)

    try:
        threading.Thread(target=watch, name="rlm-harness-caller-watch", daemon=True).start()
    except (RuntimeError, MemoryError):
        # "can't start new thread", under a `max_memory_mb` with no room for one. The call goes
        # on without the watch.
        pass
    else:
        _watching = True


def _child_entrypoint(
    factory: Callable[[], object],
    result_queue,
    max_memory_mb: int | None,
    cpu_time_limit_s: float | None,
    grace_period_s: float,
) -> None:
    global _child_pid
    try:
        if _HAS_GROUPS:
            # Before factory() can start a process: one started from here on is in this child's
            # group, which is what the parent signals when it gives up on the child. (One
            # started earlier, by a module imported to unpickle `factory`, is in the caller's.)
            # Inside the try for the reason the resource caps are.
            os.setsid()
            _child_pid = os.getpid()
            atexit.register(_kill_own_group_at_exit)
        # Setting the resource caps runs INSIDE the same try/except as factory() itself: the
        # setrlimit() call can itself fail (e.g. a platform/OS rejecting a requested limit that's
        # already below the interpreter's own baseline virtual-memory footprint -- observed in
        # practice on macOS as `ValueError: current limit exceeds maximum limit`) -- without this,
        # such a failure would crash the child BEFORE anything reaches the relay queue, and the
        # parent would see only the generic "child exited without delivering a result" message,
        # obscuring the real, fixable cause (an unsatisfiable requested limit, not an OOM kill).
        if max_memory_mb is not None or cpu_time_limit_s is not None:
            try:
                import resource
            except ImportError:
                pass  # Windows: silently a no-op, documented as such -- never a crash on import.
            else:
                if max_memory_mb is not None:
                    limit = max_memory_mb * 1024 * 1024
                    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
                if cpu_time_limit_s is not None:
                    limit = int(cpu_time_limit_s)
                    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))

        if _HAS_GROUPS:
            # After the caps, not before: see `max_memory_mb` in the docstring.
            _end_with_the_caller(grace_period_s)
        result = _call_until_sigterm(factory)
    except _Terminated:
        # Nothing is relayed: whoever sent the signal is not waiting for a result, and relaying
        # this would raise SystemExit in the CALLER's process when the signal came from
        # elsewhere. The caller gets what it got before: a timeout, or "exited without
        # delivering a result".
        if _caller_is_gone():
            # Nobody is left to send the SIGKILL that follows a caller's SIGTERM, and a process
            # this child started may have ignored the SIGTERM. Ends this child as well.
            _signal_own_group(signal.SIGKILL)
        raise
    except BaseException as exc:  # never swallowed -- always relayed, same posture run_isolated
        # takes for its own thread-bridged call.
        payload = ("error", exc)
        try:
            pickle.dumps(payload)
        except BaseException:
            # The real exception isn't picklable (e.g. it holds an open file handle or a lock as
            # an attribute) -- proven SYNCHRONOUSLY, right here, by the same operation that will
            # actually pickle it, rather than discovering this asynchronously in Queue's feeder
            # thread (where a pickling failure is logged and silently DROPPED, never raised back
            # to the put() caller -- the parent would then hang on get() forever, having no way
            # to know the child "succeeded" at nothing). The fallback is built from plain strings,
            # always picklable.
            payload = ("error", RuntimeError(f"{type(exc).__name__}: {exc}"))
        result_queue.put(payload)
        return

    payload = ("ok", result)
    try:
        pickle.dumps(payload)
    except BaseException:
        payload = (
            "error",
            RuntimeError(
                f"factory() succeeded but its result of type {type(result).__name__!r} is not "
                "picklable, so it cannot be relayed back to the parent process"
            ),
        )
    result_queue.put(payload)


def _signal_group(process, sig: int) -> bool:
    """Send ``sig`` to the child's process group. False when there is no such group to signal:
    the child has not reached its ``os.setsid()`` yet, or nothing is left in the group."""
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _stop(process, grace_period_s: float) -> None:
    """End a child that is still running: SIGTERM, ``grace_period_s`` to act on it, SIGKILL,
    and a final reap. On POSIX both signals go to the child's process group.

    The SIGKILL goes to the group even when the child itself left on the SIGTERM, because a
    process it started may not have. And it goes BEFORE the child is collected: a collected
    pid can be given to another process, and a signal sent to the group of that number would
    then reach a stranger. So the grace period waits on the child's sentinel, which does not
    collect it, where ``join()`` would. (Something else in the caller's process can still
    collect it first: ``multiprocessing`` polls every child in ``Process.start()`` and
    ``active_children()``, and so does any ``os.waitpid(-1, ...)``.)
    """
    if not _HAS_GROUPS:
        process.terminate()
        process.join(grace_period_s)
        if process.is_alive():
            process.kill()
            process.join()
        return
    try:
        if not _signal_group(process, signal.SIGTERM):
            process.terminate()
        _wait_for_exit(process.sentinel, grace_period_s)
    finally:
        # Also reached by a second interrupt during the wait, which ends the grace period.
        _signal_group(process, signal.SIGKILL)
        process.kill()
        process.join()


def run_in_subprocess(
    factory: Callable[[], T],
    *,
    timeout_s: float | None = None,
    grace_period_s: float = 5.0,
    max_memory_mb: int | None = None,
    cpu_time_limit_s: float | None = None,
) -> T:
    """Run ``factory()`` to completion in a fresh, isolated OS process and return its result,
    or raise the same exception ``factory()`` raised (or a clear synthesized one), never swallow.

    **``factory`` MUST be picklable**: a real, easy-to-get-wrong gotcha. A local closure or a
    ``lambda`` is NOT picklable across the ``"spawn"`` boundary this uses; ``functools.partial(
    module_level_function, **kwargs)`` (or a bare module-level function with no arguments) IS,
    but only if every value bound into ``args``/``kwargs`` is ALSO picklable, not merely the
    function reference itself: a live socket, open file handle, DB connection, or lock bound as
    one of the ``partial``'s own arguments hits the same class of pickling failure the
    "avoid closures" advice was supposed to prevent.

    Uses ``multiprocessing.get_context("spawn")``: never ``"fork"``. On POSIX, ``spawn`` is
    itself still fork()+exec() internally, but exec runs BEFORE any user code executes in the
    freshly-forked child, which is what actually avoids the corruption class a bare ``fork``
    risks (a forked child inheriting a lock held by a parent thread that doesn't exist in the
    child, half-open sockets, etc.): the parent calling this is very plausibly a web server
    already running an event loop / thread pool / open file descriptors / a live LM client.
    ``spawn`` also requires ``factory``'s entire import chain to be safely re-importable in the
    fresh interpreter (any module-level side effect re-runs in the child); if ``factory`` is
    defined in a script run as ``__main__``, guard it with ``if __name__ == "__main__":``:
    ``multiprocessing``'s own spawn bootstrap has special, fragile handling for that case.

    ``timeout_s`` (default ``None`` = no limit): on expiry the child gets SIGTERM, then
    ``grace_period_s`` (default ``5.0``) to act on it, then SIGKILL, followed by a final reap so
    no zombie of the child is left. Raises ``TimeoutError``, once the child is gone.

    **On POSIX a timeout ends what the child started, not only the child.** The child makes its
    own session before ``factory()`` runs (``os.setsid()``), and both signals go to its process
    group, the SIGKILL even when the child itself has already left on the SIGTERM. Only the
    child used to be signalled, and an RLM run timed out inside a sandbox cell that did not end
    left its Deno running on a whole CPU, with nothing that would ever stop it. The child is a
    session leader from then on, so a ``factory()`` that calls ``os.setsid()`` or
    ``os.setpgrp()`` itself gets ``PermissionError`` from that call.

    **SIGTERM reaches ``factory()`` as ``SystemExit``**, raised in the child's main thread, so
    its ``except`` and ``finally`` code runs, and ``atexit`` handlers after it, inside the grace
    period. That is what ends a process the group signal cannot reach: one started in a session
    of its own (``AntigravityLM`` starts `agy` that way, and ``CodexLM`` the Codex CLI) is
    outside the group, and only the code that started it can end it. A child stopped this way
    relays nothing, whatever ``factory()`` returned or raised after the signal, so a SIGTERM
    sent to the child from elsewhere is, for the caller, the "exited without delivering a
    result" error it always was. Only the first SIGTERM is raised. A second ends the child
    where it stands, as the first used to, which is what ends a ``factory()`` that swallowed
    the exception and carried on.

    The child then exits as any Python process does, which is after the non-daemon threads
    ``factory()`` left running have finished, where SIGTERM used to end it at once. On a
    timeout the SIGKILL bounds that wait, so with such a thread ``TimeoutError`` comes
    ``grace_period_s`` later than it did (measured: 8.0 s where it was 3.0, with
    ``timeout_s=3`` and the default grace period). After a SIGTERM from elsewhere nothing
    bounds it: the caller waits for the thread, or for ``timeout_s``, or for a second SIGTERM.

    The handler is set when ``factory()`` is called, and is the child's alone. A ``factory()``
    that installs its own SIGTERM handler replaces it. It replaces in turn what SIGTERM did when
    ``factory()`` was called, so a handler a module set as it was imported is not called, and a
    child whose caller ignores SIGTERM no longer ignores it. A process that ``factory()`` forks
    does not have it: there SIGTERM does what it did before.

    **The child does not outlive its caller.** Once the caller's process is gone, however it
    went, the child sends its own group SIGTERM, which ``factory()`` gets as above, and then
    SIGKILL: ``grace_period_s`` later, or as soon as the child is done, if that comes first:
    when a ``factory()`` that was still running has ended, or when a child that was already past
    ``factory()`` has run the exit handlers ``factory()`` registered. A child that is further on
    than that when the caller dies gets the SIGKILL at once, with no SIGTERM before it. That
    SIGKILL ends the child too, since nothing outlives the child to send it. So ``atexit``
    handlers do not run on this path, except that a child which was past ``factory()`` first
    runs the ones registered while ``factory()`` ran, and a second SIGTERM is ignored on it. The
    one caller this does not see is one that dies after the child's last exit handler has run,
    in the moment the interpreter takes to close down. The caller is what enforces
    ``timeout_s``, and a child in a session of its own is out of reach of what used to end the
    two together: a signal sent to the caller's process group, which is what a terminal's Ctrl-C
    and hangup, ``timeout(1)`` and a supervisor stopping a job all send. A thread in the child
    does the watching, from before ``factory()`` starts until the child exits, and
    ``max_memory_mb`` below says what that costs. The caller counts as gone when the last
    process holding its end of a pipe has ended, so a process the caller forked keeps the child
    running for as long as it lives itself.

    What that does not cover, on POSIX:

    - **A process outside the group is ended only if the child's main thread reaches the code
      that ends it within the grace period.** The exception is raised in the main thread alone.
      A call that is waiting on a WORKER thread is not interrupted, the main thread then waits
      for that thread, and the SIGKILL ends the child first (measured with two workers of a
      ``ThreadPoolExecutor``, each waiting on a process it had started in a session of its own
      and would have killed in an ``except``: both processes were left running, as both `agy`
      were with two ``AntigravityLM`` calls in their place). ``dspy.RLM``'s
      ``llm_query_batched`` waits that way for one prompt as for many, where ``llm_query`` calls
      the sub-LM on the thread the run is on: with a ``CodexLM`` for a sub-LM and the run on the
      main thread, a timeout ended the CLI under ``llm_query`` and left it running under
      ``llm_query_batched`` (dspy 3.5.0, a scripted CLI in place of Codex;
      ``tests/test_codex_lm.py`` pins both). A child that ignores SIGTERM leaves such a process
      behind the same way.
    - **Nothing is ended when ``factory()`` returns or raises by itself.** A process it left
      running is left running, unless the caller is gone before the child's last exit handler
      has run: the group is then ended as in the paragraph above. Nor is anything ended when
      something else kills the child, as the kernel does when memory runs out. Either way what
      it started is in a session nobody is left to signal, and a signal to the caller's process
      group, which used to reach it, no longer does.
    - **A limit that expires while the child is still starting up** finds no group, because
      the child has not made its session yet. The child is then signalled by pid alone.
    - **The terminal's Ctrl-C no longer reaches the child**, which has no controlling terminal.
      A call on the main thread still ends its child, because any exception raised in the thread
      that is waiting (``KeyboardInterrupt`` included) stops the child the way a timeout does
      before it propagates. A call on any other thread never sees the interrupt: its child runs
      on, and the program waits for it, until ``factory()`` finishes, ``timeout_s`` passes, or
      more interrupts end the program, which ends the child as above (two to five in all where
      it was measured, by the Python version, 3.11 to 3.13, and by what the main thread was
      doing). And neither ``factory()`` nor a process it starts can open ``/dev/tty``, which
      is where a password prompt would go: the ``open`` fails with ``ENXIO``.
    - **The child has a second thread from the start**, the one that watches the caller. On
      Python 3.12 and 3.13 a ``factory()`` that calls ``os.fork()`` gets the interpreter's
      ``DeprecationWarning`` about forking a multi-threaded process, where it got none.

    **On Windows none of this applies.** There is no process group to signal and no SIGTERM a
    child can catch: a timeout ends the child alone, through ``TerminateProcess``, as it always
    did, and what the child started runs on. That is from the documentation of
    ``Process.terminate()`` and of ``TerminateProcess``, not from a run: all of the above was
    measured on Linux.

    ``max_memory_mb``/``cpu_time_limit_s`` (default ``None`` = no cap): OPT-IN, POSIX-only,
    best-effort resource caps applied inside the child via ``resource.setrlimit`` before
    ``factory()`` runs: silent no-ops on a platform without ``resource`` (Windows), never a
    crash. ``cpu_time_limit_s`` (``RLIMIT_CPU``) works as expected on every POSIX platform tested,
    including macOS. ``max_memory_mb`` bounds VIRTUAL address space (``RLIMIT_AS``), NOT resident/
    physical memory: a Python process's baseline VSZ plus ordinary overcommitted allocations can
    overshoot a physical-memory intent by a real margin, and exceeding it (where the OS honors the
    limit at all) does not trigger an OS-level kill: the next allocation simply fails, typically
    surfacing as an ordinary ``MemoryError`` raised INSIDE the child's own code, relayed through
    the same exception path as any other error. **A real, empirically-confirmed platform gap,
    disclosed rather than silently discovered**: on macOS, the kernel refuses to LOWER
    ``RLIMIT_AS`` from its default of unlimited at all: every ``resource.setrlimit(RLIMIT_AS,
    ...)`` call, regardless of the requested value, raises ``ValueError: current limit exceeds
    maximum limit`` outright (confirmed directly: tried 50, 200, 500, and 1000 MB on macOS
    14.2.1/arm64, all failed identically; `RLIMIT_CPU` on the same platform succeeded normally).
    Setting the resource caps happens INSIDE the same try/except as ``factory()`` itself, so this
    failure is relayed to the caller as a clear ``ValueError`` (via the same test-pickle-then-
    relay path as any other error): a caller passing ``max_memory_mb`` on macOS should expect
    this raised outright, NOT a silently-unenforced cap and NOT actual memory enforcement.
    Effectively, `max_memory_mb` is Linux-only in practice today; `cpu_time_limit_s` is not.

    **A second real, empirically-confirmed edge case (found via a real Linux CI run, not
    reasoning alone): an aggressively low ``max_memory_mb`` can starve the relay mechanism
    itself.** On a platform where ``RLIMIT_AS`` genuinely enforces (Linux), the child correctly
    hits ``MemoryError``, but by that point it may be so memory-constrained that
    ``multiprocessing.Queue.put()``'s own internal feeder thread fails to even START
    (``RuntimeError: can't start new thread``), crashing the child before ANYTHING can be
    relayed. There is no viable fallback for this: a resource-exhausted process cannot reliably
    report its own resource exhaustion through a mechanism (spawning a thread) that itself needs
    spare resources. This is handled correctly, not silently: it degrades to the exact same
    safety net an external kill would (the parent's own bounded ``queue.get()`` times out and
    raises the generic "child exited without delivering a result" error), but a caller should
    expect THIS outcome, not a specific ``MemoryError``, as one real possibility when
    ``max_memory_mb`` is set low enough to matter.

    **The thread that watches for the caller's death counts toward ``max_memory_mb``**, as any
    thread ``factory()`` starts does. Measured on Linux x86-64 with glibc 2.39: 72 MB under a
    cap with about 140 MB or more to spare when the thread starts, 64 of them address space
    the allocator reserves for a second thread, and 8 MB, the thread's stack, under a tighter
    one, where the allocator is refused and does without (in 2 runs of 90 it got its 64 MB
    there as well). The thread is started after the cap is set for that reason. So a cap
    needs that much more room than it did. The smallest one a ``factory()`` that does nothing
    returns under went up by 7 to 9 MB on Python 3.11, 3.12 and 3.13, and a
    cap in between now gets the "exited without delivering a result" error above: the watch
    took the one stack there was room for, and the relay's thread could not start. A cap with no
    room for the watch's stack leaves the child without the watch, and so with nothing that ends
    it when its caller dies.
    """
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(
        target=_child_entrypoint,
        args=(factory, result_queue, max_memory_mb, cpu_time_limit_s, grace_period_s),
    )
    try:
        process.start()
        process.join(timeout_s)
    except BaseException:
        # Ctrl-C on this thread, or anything else raised in it while it waits. On POSIX the
        # child is in its own session, so the terminal's SIGINT reached this process and not
        # the child: left alone it would run on, and the interpreter would wait for it on exit.
        # `start()` is in here for an interrupt that lands after the child exists and before
        # the wait begins; `is_alive()` is False for a process that never started.
        if _HAS_GROUPS and process.is_alive():
            _stop(process, grace_period_s)
        raise

    if process.is_alive():
        _stop(process, grace_period_s)
        raise TimeoutError(
            f"run_in_subprocess: factory() did not finish within {timeout_s}s "
            f"(terminated, then killed after a {grace_period_s}s grace period)"
        )

    try:
        status, payload = result_queue.get(timeout=_RESULT_QUEUE_TIMEOUT_S)
    except _queue_module.Empty:
        # The process already exited (we're past the join() above) but left nothing on the
        # queue -- an out-of-band kill (e.g. the host OOM-killing it) that bypassed this
        # function's own signal-based escalation entirely. Never hang; synthesize a clear error.
        raise RuntimeError(
            "run_in_subprocess: child process exited without delivering a result -- likely "
            "killed by an external signal (OOM) or crashed before the result could be relayed"
        ) from None

    if status == "error":
        raise payload
    return payload
