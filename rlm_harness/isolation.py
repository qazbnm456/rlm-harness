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
import signal
import struct
import threading
import time
from collections.abc import Callable
from multiprocessing.reduction import ForkingPickler
from typing import TypeVar

T = TypeVar("T")

#: How often a wait asks the child itself whether it is still there. What wakes the wait is the
#: child's sentinel, and a process that holds the child's descriptors can keep the sentinel
#: quiet: see `_wait_for_a_result`.
_LIVENESS_CHECK_S = 0.5

#: Whether the result crosses as bytes this module frames itself: a length, then the pickle.
#: On POSIX the caller reads them as they come and never waits inside a read, which is what
#: keeps ``timeout_s`` in force while a result is arriving. On Windows a pipe's handle cannot
#: be read that way, and the result stays one message of a ``Connection``. See `_Reader`.
_OWN_FRAMING = os.name == "posix"

#: The length that goes before the pickle, and how much is asked of the pipe at a time.
_LENGTH = struct.Struct("!Q")
_READ_SIZE = 1 << 20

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
    load the module: by the time anything waits, the call's own ``Pipe`` has."""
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
    sender,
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
        # such a failure would crash the child BEFORE anything is relayed, and the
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
        try:
            relayed = _pickled(("error", exc))
        except BaseException:
            # The real exception isn't picklable (e.g. it holds an open file handle or a lock as
            # an attribute). The fallback is built from plain strings, always picklable.
            relayed = _pickled(("error", RuntimeError(f"{type(exc).__name__}: {exc}")))
    else:
        try:
            relayed = _pickled(("ok", result))
        except MemoryError:
            # The pickle takes room for more copies of the result, under the same ``max_memory_mb``.
            # A result that fits and a copy that does not is a shortage of memory, and said to
            # be one: the message below would send the caller looking for what cannot be pickled.
            relayed = _pickled(
                (
                    "error",
                    MemoryError(
                        "factory() succeeded but there was no memory left to pickle its result "
                        f"of type {type(result).__name__!r} for the caller"
                    ),
                )
            )
        except BaseException:
            relayed = _pickled(
                (
                    "error",
                    RuntimeError(
                        f"factory() succeeded but its result of type {type(result).__name__!r} "
                        "is not picklable, so it cannot be relayed back to the parent process"
                    ),
                )
            )
    # Pickled here and written by this thread, so a failure of either is raised here. Through a
    # ``multiprocessing.Queue``, which this used, both were a second thread's: one more stack
    # under ``max_memory_mb``, and a pickling failure that was logged and dropped while the
    # caller waited. The write returns once the last byte is in the pipe, which for a message
    # larger than the pipe holds is not before the caller reads.
    try:
        _send(sender, relayed)
    except BrokenPipeError:
        # Nobody is left to read it: the caller is gone. Left to rise, this was a traceback on
        # the stderr of a child whose caller had just been killed. The ``Queue`` dropped the
        # same error in its feeder thread.
        pass


def _send(sender, relayed) -> None:
    """Write the child's message into the pipe: its length, then the pickle. See `_Reader`."""
    if not _OWN_FRAMING:
        sender.send_bytes(relayed)
        return
    descriptor = sender.fileno()
    for part in (_LENGTH.pack(len(relayed)), relayed):
        left = memoryview(part)
        while left:
            left = left[os.write(descriptor, left) :]


def _pickled(payload) -> memoryview:
    """What the child sends for ``payload``: what the ``multiprocessing.Queue`` this replaced
    sent for it, after the check the child made before it.

    Two picklers, as there were, because they differ on what ``multiprocessing`` itself hands
    between processes. Plain ``pickle`` copies a ``Connection`` as the NUMBER of its descriptor.
    Sent that way, the caller was handed a result holding a descriptor of its own, and closed it
    when the result was dropped. ``ForkingPickler``, which the ``Queue`` wrote with, sends an
    offer to hand the descriptor over; the child is gone before the caller can take it up, so
    the caller's unpickling raises (an ``OSError``: ``FileNotFoundError`` where it was
    measured, on Linux, and ``ConnectionRefusedError`` through the ``Queue``). The check comes
    first because it refuses more than ``ForkingPickler`` does. A ``socket`` is that same offer
    to ``ForkingPickler``, and an exception that holds one would reach the caller as the
    ``OSError`` in place of itself. Plain ``pickle`` refuses both, and so the caller is told
    that the result "is not picklable", or gets the exception's own text.
    """
    pickle.dumps(payload)
    return ForkingPickler.dumps(payload)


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


class _Reader:
    """What has arrived of the child's message. It is taken as it comes and never waited for.

    The result used to be read with ``recv_bytes()``, which comes back when the whole message
    has. A child that had begun to send and then stopped (SIGSTOP, a frozen cgroup, a sender
    held up after the length of its message) kept the caller in that read past ``timeout_s``:
    with ``timeout_s=1``, a sender paused for 2.4 s held the call for 2.69 s (a review, on
    macOS). So on POSIX the pipe is read without waiting, as much as is there, and all the
    waiting is `_wait_for_a_result`'s, which has the deadline. That takes a framing of this
    module's own, since a ``Connection``'s is not ours to read part of: `_send` writes a length
    and then the pickle.

    On Windows a pipe's handle cannot be read that way, so the result is still one message of
    the ``Connection``, read whole by ``recv_bytes()``: a sender that stalls part way through
    it holds the call there, ``timeout_s`` or not. ``poll()`` is inside the ``try`` because it
    asks ``PeekNamedPipe`` with nothing around the call to catch the ``BrokenPipeError`` of a
    pipe whose other end is closed. (Both from the source of ``multiprocessing.connection``,
    not from a run. The Windows job of ``ci.yml`` settles the second: a child that exits
    without a result leaves such a pipe, and
    ``test_child_exiting_without_relaying_raises_a_clear_error_not_a_hang`` reads it.)

    Only what the pipe itself says is taken for "nothing yet" or "no more": ``BlockingIOError``
    on POSIX, ``EOFError`` and ``BrokenPipeError`` on Windows, and not ``OSError`` as a class.
    The read runs in the caller's thread, where a signal handler of the caller's can raise, and
    what a watchdog raises is ``TimeoutError``, an ``OSError``. Caught here it was lost: the
    call returned the result as if nothing had been raised, or waited out ``timeout_s`` for a
    child whose message nobody was reading. It goes on to the caller, which stops the child
    first, as it does for an interrupt.
    """

    def __init__(self, receiver) -> None:
        self.receiver = receiver
        #: No sending end of the pipe is open any more: nothing else will come.
        self.ended = False
        self._arrived = bytearray()
        self._whole = None  # Windows: the message as ``recv_bytes()`` gave it
        if _OWN_FRAMING:
            os.set_blocking(receiver.fileno(), False)

    @property
    def started(self) -> bool:
        """Whether any of the message has arrived."""
        return bool(self._arrived) or self._whole is not None

    def pull(self) -> None:
        """Take what the pipe holds now."""
        if not _OWN_FRAMING:
            try:
                if self._whole is None and not self.ended and self.receiver.poll():
                    self._whole = self.receiver.recv_bytes()
            except (EOFError, BrokenPipeError):
                self.ended = True
            return
        descriptor = self.receiver.fileno()
        while not self.ended and self.message() is None:
            try:
                data = os.read(descriptor, _READ_SIZE)
            except BlockingIOError:
                return
            if data:
                self._arrived += data
            else:
                self.ended = True

    def message(self):
        """The child's message once all of it is here, and None until then."""
        if not _OWN_FRAMING:
            return self._whole
        have = len(self._arrived) - _LENGTH.size
        if have < 0:
            return None
        (length,) = _LENGTH.unpack_from(self._arrived)
        if have < length:
            return None
        return memoryview(self._arrived)[_LENGTH.size : _LENGTH.size + length]


def _wait_for_a_result(process, reader, deadline: float | None) -> None:
    """Read the child's message as it arrives, until all of it is here, the pipe has ended, the
    child has exited, or ``deadline`` (on ``time.monotonic()``'s clock) has passed, whichever
    comes first.

    The child's sentinel is one end of a pipe, and a process that inherited the child's
    descriptors holds the other end too, as it holds the sending end of the result's pipe: one
    the child forked, or started with ``os.system``. (Not one started with ``subprocess``, which
    closes them.) While such a process lives neither pipe says anything when the child exits. A
    child that had forked one and then died without a result kept a call with no ``timeout_s``
    waiting until that process ended. So the child itself is asked every `_LIVENESS_CHECK_S`,
    which collects it once it is gone.
    """
    from multiprocessing import connection

    while process.is_alive():
        reader.pull()
        if reader.ended or reader.message() is not None:
            return
        if deadline is None:
            wait_s = _LIVENESS_CHECK_S
        else:
            wait_s = min(deadline - time.monotonic(), _LIVENESS_CHECK_S)
            if wait_s <= 0:
                return
        # The sentinel says the child's descriptors are closed: it will send nothing more, and
        # what it did send is read by the look that follows this wait.
        if process.sentinel in connection.wait([reader.receiver, process.sentinel], wait_s):
            return


def _gone_by(process, deadline: float | None) -> bool:
    """Wait for the child to be gone, and give up at ``deadline``. True when it is gone, False
    when it is still there.

    The caller asks once and acts on the answer, for the second look at the pipe and for the
    timeout alike. Asked twice, a child that sends its result and exits between the two is
    alive to the first and gone to the second: no second look, no timeout, and a result left
    in the pipe behind "exited without delivering a result".

    Gone is something found out, and never that a wait has come back. ``multiprocessing``
    collects a child inside an ``except OSError`` that answers "no exit code yet", and what a
    signal handler of the caller's raises in the waiting thread is very often an ``OSError``:
    a watchdog's ``TimeoutError`` is one. So a ``join()`` that has come back says nothing by
    itself. With no ``timeout_s`` the whole wait was one ``join()``, and such an exception
    ended it without a trace: the call returned the result, and the child ran on.

    So the wait for a child that still holds its descriptors, however long, is on its sentinel,
    where an exception raised in this thread goes on to the caller. It is taken in slices of
    `_LIVENESS_CHECK_S` with the child asked between them, for the reason `_wait_for_a_result`
    asks it: a child that had answered and left a process holding its descriptors kept a call
    waiting until its ``timeout_s``. Each asking is an instant inside that same
    ``except OSError``, here and in `_wait_for_a_result`, and an exception that lands in one
    is lost.

    Once the sentinel says the descriptors are closed, a ``join()`` with no limit collects the
    child. No limit means not ``deadline`` either: a moment for a child that is exiting, and
    as long as it runs for one whose ``factory()`` closed the descriptors it inherited. Still
    ``join()``, and not ``is_alive()``: the descriptors are closed a moment before
    the child can be collected, and asked in that moment it is still alive. ``join()`` waits
    that moment out. When it comes back with nothing, the kernel is asked, by
    `_no_longer_a_child`, which of two things happened. The child is no longer this process's
    to collect: something else collected it (an ``os.waitpid(-1, ...)`` anywhere in the
    caller's process, a ``SIGCHLD`` ignored where `_refuse_a_caller_that_ignores_sigchld`
    cannot see it). That child is gone, and has to be known
    as gone, because ``is_alive()`` is true of it for ever: a loop on ``is_alive()`` spun a core
    until ``timeout_s``, and the pid the timeout then signalled had been free to become
    another process's for all that time. Or the child is still there, and then it was the
    ``join()`` that was cut short, by an exception that cannot be had back: an error that says
    so is raised in its place, and the caller stops the child as it does for any other.

    What this leaves is a child that something else collected while a process that holds its
    descriptors lives. The sentinel is quiet and ``multiprocessing`` knows nothing, so the
    call waits for that process, and with a ``timeout_s`` it runs to the limit, discards the
    result and signals the child's pid, which is no longer the child's.
    """
    from multiprocessing import connection

    while process.is_alive():
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is None:
            wait_s = _LIVENESS_CHECK_S
        else:
            wait_s = max(0.0, min(remaining, _LIVENESS_CHECK_S))
        # Looked at once even with no time left: a child whose descriptors are closed is on
        # its way out or already collected, and neither is a child to stop.
        if connection.wait([process.sentinel], wait_s):
            process.join()
            if process.is_alive() and not _no_longer_a_child(process):
                raise RuntimeError(
                    "run_in_subprocess: the wait for the child to exit was cut short, and the "
                    "child is still there. An OSError raised in the waiting thread, as a "
                    "signal handler's is (a watchdog's TimeoutError, for one), is discarded "
                    "inside multiprocessing's own wait and cannot be raised again: this "
                    "stands in for it"
                )
            return True
        if remaining is not None and remaining <= 0:
            return False
    return True


def _no_longer_a_child(process) -> bool:
    """Whether the kernel has nothing left of the child for this process to collect: asked
    directly, and only once ``multiprocessing`` has failed to collect a child whose descriptors
    are closed. Its own asking answers "no exit code yet" both for a child that something else
    collected and for a wait that an exception cut short, and one is a child that is gone and
    the other a child that is still running.

    True as well when this very call collects the child: it exited after a ``join()`` that was
    cut short. It is gone, and ``multiprocessing`` is left believing otherwise, as it is of a
    child that something else collected.
    """
    if os.name != "posix":
        # Not reached, from the source of ``multiprocessing.popen_spawn_win32`` and not from a
        # run: its wait has no ``except``, so a ``join()`` that comes back has the exit code.
        return True
    try:
        pid, _ = os.waitpid(process.pid, os.WNOHANG)
    except ChildProcessError:
        return True
    return pid != 0


def _refuse_a_caller_that_ignores_sigchld() -> None:
    """Raise, before any child is started, in a process that ignores ``SIGCHLD``.

    The kernel collects every child of such a process itself, and ``multiprocessing`` is never
    told that this one exited. The call used to raise ``TimeoutError`` there, for a
    ``factory()`` that had finished. Once it knew such a child from one that is still there
    (`_no_longer_a_child`), it returned the result, and every call left a ``Process`` and two
    descriptors behind that nothing public releases: under a limit of 1024 descriptors the
    508th call failed with ``Too many open files``, which names no cause. So the cause is named
    here, at the first call.

    What is asked is Python's own record of the signal, read when the call is made. Measured
    on Linux with Python 3.11 to 3.13: it knows a ``SIGCHLD`` that was already ignored when
    Python started, it answers from any thread, and it does not know one that C code set
    (``SIG_DFL`` was its answer). That one, and an ``os.waitpid(-1, ...)`` elsewhere in the
    caller's process, still reach `_no_longer_a_child`. Nor does it know that C code has set
    an inherited one back to the default: it went on answering ``SIG_IGN``, and the call was
    refused in a process that no longer ignored the signal. What the message says to do works
    there as well.
    """
    sigchld = getattr(signal, "SIGCHLD", None)  # Windows has none, and no such collecting
    if sigchld is not None and signal.getsignal(sigchld) is signal.SIG_IGN:
        raise RuntimeError(
            "run_in_subprocess: this process ignores SIGCHLD, so the kernel collects every "
            "child itself and multiprocessing is never told that one has exited: each call "
            "would leave a Process and two descriptors behind for good. Nothing was started. "
            "signal.signal(signal.SIGCHLD, signal.SIG_DFL) restores the default"
        )


def _received(reader):
    """The message the child sent, or None: it has sent nothing, or not all of it. What the
    pipe holds now is taken first, and nothing is waited for (on POSIX: see `_Reader`).

    A child that was killed part way through its message leaves a short one, and one that is
    held up part way through has sent a short one so far. Neither is a result.
    """
    reader.pull()
    return reader.message()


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
    no zombie of the child is left. Raises ``TimeoutError``, once the child is gone. The limit
    is on the wait for the result and, after it, on the wait for the child to exit, which comes
    after the threads ``factory()`` left running. A child still there at the limit is stopped
    and its result goes with it, as it always did: the caller has read that result by then, and
    the ``TimeoutError`` says that ``factory()`` finished. The limit holds while the result is
    arriving as well. A child that stops part way through sending one (SIGSTOP, a frozen
    cgroup) is ended at the limit like any other, and the ``TimeoutError`` says that the
    result had not arrived in full: with ``timeout_s=1`` and ``grace_period_s=0.15``, a sender
    stopped after the start of its message was ended after 1.16 s, resumed 2.4 s later or
    never. That is POSIX. On Windows the result is one message of a ``Connection``, which is
    read to its end, so a sender that stalls part way through it holds the call there (from
    the source of ``multiprocessing.connection``, not from a run). What the limit does not
    reach on POSIX is a child whose ``factory()`` closed the descriptors it inherited
    (``os.closerange``).
    Closed descriptors are how the call knows a child is on its way out, so it waits for that
    one to exit for as long as it runs (the 6 s one slept, with ``timeout_s=1``) and then says
    it exited without delivering a result. Stopped by an exception in the waiting thread, it
    gets no grace period either, because the grace period waits on the same descriptors:
    SIGKILL follows SIGTERM at once, and a ``finally`` in ``factory()`` did not run. Neither
    is new. (Linux, Python 3.13.)

    **A result of any size comes back, and so does an exception.** The child sends it through a
    pipe when ``factory()`` has finished, and the caller reads it before it waits for the child
    to exit. It used to wait for the exit first, and a child cannot exit with part of its result
    unwritten: past what the pipe holds, each waited for the other (65,536 bytes on Linux, which
    a ``str`` of 65,508 characters was the first to exceed). The call then ran until
    ``timeout_s`` and raised ``TimeoutError`` for a ``factory()`` that had finished long before,
    and with no ``timeout_s`` it did not come back. The caller keeps no sending end of the pipe
    either: a child killed while it was writing its result is the "exited without delivering a
    result" error below, where the read used to wait for the rest for good, ``timeout_s`` or
    not. A process that holds the child's descriptors holds the sending end as well: one the
    child forked, or started with ``os.system``, though not one started with ``subprocess``,
    which closes them, and one forked in the caller by another thread of it, in the moment
    between the pipe being made and the caller closing its copy. While such a process lives
    the pipe does not end, and the child's exit has to be asked for, which is done every half
    second. A child that exits without a result is noticed within that. So is one that was
    killed part way through its result (0.65 s with a process it had forked, 0.12 s with one
    forked in the caller, where the read used to last the 6 s that process slept). And so is
    one that has answered: with ``timeout_s=5`` such a call came back after 0.6 s, where it had
    taken the 5. Measured on Linux with Python 3.11 to 3.13. On Windows the wait is the same
    call and the read is not, and neither has been run there.

    What comes back is what the ``multiprocessing.Queue`` this went through would have sent,
    which is not everything. A result or an exception that plain ``pickle`` refuses is a
    ``RuntimeError`` that says so, or that carries the exception's type and text. One that
    holds a ``multiprocessing`` ``Connection`` pickles as an offer to hand a descriptor over,
    which a child that has exited cannot keep: the caller's unpickling raises an ``OSError``
    (``FileNotFoundError`` where it was measured, on Linux). And an exception that pickles but
    cannot be rebuilt from its pickle, as one whose ``__init__`` takes more than the message it
    passes on, is the ``TypeError`` of the rebuilding. All three are as they were.

    **A process that ignores ``SIGCHLD`` is refused**: the call raises ``RuntimeError`` before
    it starts anything. The kernel collects every child of such a process itself, and
    ``multiprocessing`` is never told that the child exited. The call used to raise
    ``TimeoutError`` there whatever the child had done. Let through, it returned the result and
    left a ``Process`` and two descriptors behind for good, which nothing public releases:
    under a limit of 1024 descriptors the 508th call failed with ``Too many open files``. What
    is asked is ``signal.getsignal``, which also knows a ``SIGCHLD`` that was ignored before
    Python started.

    **Something else in the caller's process can still collect the child first**, where the
    call cannot see it beforehand: an ``os.waitpid(-1, ...)`` anywhere, or a ``SIGCHLD`` that C
    code set to be ignored. The call then finds out from the kernel that the child is gone and
    returns what it sent, at the price above: a ``Process`` and two descriptors for every call
    so collected. And a child that leaves a process holding its descriptors is then not known
    to be gone while that process lives. The call waits for it (7 s for one that slept 7), and
    with a ``timeout_s`` it runs to the limit, discards the result and signals the child's pid,
    which is no longer the child's. So does an exception raised in the waiting thread while it
    waits. Measured on Linux with Python 3.13, with a thread of the caller in
    ``os.waitpid(-1, 0)``.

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
      before it propagates. That covers the read of the result and the wait for the child's
      exit, with or without a ``timeout_s``, and what a signal handler of the caller's raises
      there, a watchdog's ``TimeoutError`` for one. One place discards it:
      ``multiprocessing``'s own asking after the child, which answers "no exit code yet" to
      any ``OSError`` raised inside it, and a ``TimeoutError`` is one. The call is in there for
      an instant every half second, and what lands in one of those is lost: the call waits on.
      (Of 20000 raised into a loop of nothing but ``is_alive()``, about 9000 were lost. Linux,
      Python 3.11 to 3.13.) And it is in there from the child closing its descriptors to its
      exit, which is a moment, or as long as the child runs if ``factory()`` closed them
      itself. After that one the call asks the kernel: a child that is still there is stopped,
      and the call raises a ``RuntimeError`` that says its wait was cut short, since the
      exception itself cannot be had back. A child that has exited by then is a call that
      returns as if nothing had been raised. A call on any other
      thread never sees the interrupt: its child runs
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
    failure is relayed to the caller as a clear ``ValueError`` (pickled and relayed as any
    other error is): a caller passing ``max_memory_mb`` on macOS should expect
    this raised outright, NOT a silently-unenforced cap and NOT actual memory enforcement.
    Effectively, `max_memory_mb` is Linux-only in practice today; `cpu_time_limit_s` is not.

    **The relay needs no thread, so a low ``max_memory_mb`` no longer starves it.** The result
    used to go through a ``multiprocessing.Queue``, whose ``put()`` starts a thread, and under a
    cap with no room for one more stack that thread could not start (``RuntimeError: can't
    start new thread``, found by a Linux CI run): the child crashed before anything was
    relayed, and the caller got the generic "exited without delivering a result" error for a
    child that had hit ``MemoryError``. The child now pickles and writes from its main thread.
    Measured on Linux with Python 3.11, 3.12 and 3.13: a ``factory()`` that does nothing
    returned under every cap tried, from 2 MB up, where it had needed 64, 70 and 74 MB, and one
    that allocates 2000 MB under a cap of 50 raised ``MemoryError`` in the caller 8 times of 8,
    where it had been the generic error 8 times of 8. What the relay does need is the pickle,
    which takes room for more copies of the result under the same cap. A result that fits and
    a pickle that does not is raised in the caller as a ``MemoryError`` that says so (seen with
    a 20 MB ``str``: built from a cap of 80 or 90 MB, and back in the caller from one of 140 or
    150. The figures moved with the Python version, and they depend on what the child has
    imported). The generic error was not seen in any of those runs. It is still what a child
    ends as when it cannot pickle even the error.

    **The thread that watches for the caller's death counts toward ``max_memory_mb``**, as any
    thread ``factory()`` starts does. Measured on Linux x86-64 with glibc 2.39: 72 MB under a
    cap with about 140 MB or more to spare when the thread starts, 64 of them address space
    the allocator reserves for a second thread, and 8 MB, the thread's stack, under a tighter
    one, where the allocator is refused and does without (in 2 runs of 90 it got its 64 MB
    there as well). The thread is started after the cap is set for that reason. So
    ``factory()`` has that much less room under a cap than the cap says. A cap with no room for
    the watch's stack leaves the child without the watch, and so with nothing that ends it when
    its caller dies.
    """
    _refuse_a_caller_that_ignores_sigchld()
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    with receiver:
        process = ctx.Process(
            target=_child_entrypoint,
            args=(factory, sender, max_memory_mb, cpu_time_limit_s, grace_period_s),
        )
        reader = _Reader(receiver)
        gone = False
        try:
            # The caller's copy of the sending end is closed as soon as the child has its own.
            # Kept open, it would keep the pipe from ever ending: a child killed part way through
            # its message then left a read that waited for the rest for good. (On Windows the
            # copy made for the child stays in this process until the child takes it, as it
            # unpickles its arguments: from the source of ``multiprocessing.reduction``, not
            # from a run.)
            with sender:
                process.start()
            deadline = None if timeout_s is None else time.monotonic() + timeout_s
            # The result is read BEFORE the child is waited for. A child with more to send than
            # the pipe holds cannot exit until it has been read, so waiting for its exit first
            # was two processes waiting for each other.
            _wait_for_a_result(process, reader, deadline)
            relayed = _received(reader)
            gone = _gone_by(process, deadline)
            if relayed is None and gone:
                # A second look, now that the child is gone and has written all it ever will. A
                # wait that ended at the deadline found nothing to read, and a child that then
                # sent its result and exited before it was asked about was reported as one that
                # had exited without a result.
                relayed = _received(reader)
        except BaseException:
            # Ctrl-C on this thread, or anything else raised in it while it waits. On POSIX the
            # child is in its own session, so the terminal's SIGINT reached this process and not
            # the child: left alone it would run on, and the interpreter would wait for it on
            # exit. `start()` is in here for an interrupt that lands after the child exists and
            # before the wait begins; `is_alive()` is False for a process that never started.
            # The read is in here too, for what a signal handler of the caller's raises in it.
            if _HAS_GROUPS and not gone and process.is_alive():
                _stop(process, grace_period_s)
            raise

        if not gone:
            _stop(process, grace_period_s)
            # Said as what it is: "did not finish" sends the caller looking at a ``factory()``
            # that did, when its result was in hand here or on its way.
            if relayed is not None:
                what = (
                    f"factory() finished and its result was read, but the child had not exited "
                    f"within {timeout_s}s, so the result is discarded"
                )
            elif reader.started:
                what = f"factory() finished, but its result had not arrived in full within {timeout_s}s"
            else:
                what = f"factory() did not finish within {timeout_s}s"
            raise TimeoutError(
                f"run_in_subprocess: {what} (terminated, then killed after a {grace_period_s}s grace period)"
            )

    if relayed is None:
        # The child exited and sent nothing, or was killed before it had sent all of it: an
        # out-of-band kill (e.g. the host OOM-killing it) that bypassed this function's own
        # signal-based escalation entirely. Never hang; synthesize a clear error.
        raise RuntimeError(
            "run_in_subprocess: child process exited without delivering a result -- likely "
            "killed by an external signal (OOM) or crashed before the result could be relayed"
        )
    status, payload = ForkingPickler.loads(relayed)
    if status == "error":
        raise payload
    return payload
