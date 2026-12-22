"""A long input handed to a run as a FILE the sandbox may read, instead of a REPL variable.

**Why this exists, measured.** dspy injects an input field into the REPL as an inline Python
literal, and rebuilds it on every turn. For a multi-megabyte text that costs tens of copies' worth
of allocator and WebAssembly-heap growth: one consumer measured about 66x the payload in peak
process-tree RSS for an 11.6 MB text, and an independent 11-run corpus fits peak tree RSS at
446.8 + 81.4 per corpus MB. Mounting the same bytes as a file instead costs about ONE copy: paired
here against a tiny control, same code path, 318.4 MB against 326.2 MB of peak Deno RSS for an
11.6 MB payload, which is 0.71x the payload.

**What it is NOT.** The bytes still reach the sandbox: dspy's Deno side reads the whole file and
writes it into Pyodide's filesystem, so the payload does materialise once. The saving is the
difference between one copy and tens, not between one and none. A consumer who reported "no
measurable growth" for this approach had in fact passed the HOST path to sandbox code, which
cannot see it (see `sandbox_path` below), so that turn read nothing at all.

**The opening this requires, and why it cannot be reached from outside.** Granting the sandbox read
access to a host file widens the boundary that `docs/INVARIANTS.md` opens with, so every part of
the path is owned here and none of it is reachable by anything a model or an input can influence:

* The path is GENERATED. There is no name, prefix, directory or path argument on this class, so no
  caller value and no model output reaches the filename. The only argument is the text itself, and
  the text becomes the file's CONTENT, never any part of its location.
* The grant covers that ONE file, read-only, and only for a run whose inputs carry one of these
  objects. A task that never takes one is built exactly as before, with no read paths at all.
* A model cannot create one. Constructing this requires host Python; nothing in the REPL, in a
  tool argument, or in a model reply can produce an instance, so the model can neither open a new
  grant nor widen an existing one. It can only read the file the host already decided to give it,
  whose content it would otherwise have received in full as a variable.
* **Where this has actually been exercised.** The staging, the type-only discovery and every
  refusal above are tested offline on every platform CI runs. The MOUNT itself needs Deno, so it
  was exercised by hand on macOS and never in CI, and a Windows host has not been through it: a
  drive letter and backslashes reach Deno's `--allow-read` there and nothing here has watched that
  happen.
* A comma anywhere in the resolved path is REFUSED rather than tolerated. Deno's `--allow-read`
  takes a comma-separated list and silently misparses an entry containing one (dspy's own note,
  and `stanfordnlp/dspy#9749`), which would turn one grant into two of something else. The
  generated basename cannot contain a comma; `$TMPDIR` can, so the assembled path is checked.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import secrets
import shutil
import stat
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Self

#: What the sandbox sees. dspy mounts a read path at `/sandbox/<basename>` and the host path is
#: NOT visible inside the sandbox, so this prefix, not the host location, is what model code opens.
SANDBOX_MOUNT_DIR = "/sandbox"

logger = logging.getLogger(__name__)

#: How much of the text the model is shown up front. Enough to recognise the shape of the thing
#: (a log, a diff, a transcript) without paying for the whole of it in the prompt.
PREVIEW_CHARS = 500


class LargeTextRefused(RuntimeError):
    """Raised instead of granting a read path that Deno would misparse."""


class LargeText:
    """A long text staged as a file for the sandbox, addressed by `sandbox_path`.

    Pass one as an input value where the signature declares a `str`. The run reads the file by
    `sandbox_path`, and the kit substitutes that path for the text so the prompt never carries the
    payload. Delete the staged file with `close()`, or use it as a context manager.
    """

    __slots__ = ("_chars", "_dir", "_path", "_preview_chars", "_sha256")

    def __init__(self, text: str, *, preview_chars: int = PREVIEW_CHARS) -> None:
        """Stage `text`. `preview_chars` is how much of it the MODEL is shown up front.

        **Set it to 0 when the text is untrusted.** The preview goes into that run's instructions,
        which is the system message, so the head of the text sits in a more prominent injection
        position than a variable does. A consumer whose context is a client's raw request asked for
        this: their trust boundary held, but the position changed. Zero omits the quoted head
        entirely rather than quoting an empty string, and the rest of the line, the path and the
        size, still tells the model what the variable is.

        It is per OBJECT and not per run, because trust is a property of the particular input: a
        task can take a staged file it fetched itself and another one a caller sent, in the same run.
        """
        if not isinstance(text, str):
            raise TypeError(f"LargeText takes a str, not {type(text).__name__}")
        self._chars = len(text)
        self._preview_chars = max(0, preview_chars)
        # The digest a trace records for this input (`rlm_setup.inputs_sha256`). Taken from the
        # text, not the staged file, because `write_text` translates newlines on Windows and the
        # digest must match what the same text gets inline (`prompt_record.input_sha256`).
        self._sha256 = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        # mkdtemp, not a shared directory: the grant is per object, and a directory nothing else
        # writes into cannot have a sibling file appear in it between staging and mounting. It is
        # created at 0700 by mkdtemp itself, so there is no isolation reason for a caller to pass a
        # directory, and no directory argument exists: that is the shape that would let a caller
        # value reach the granted path.
        name = f"context_{secrets.token_hex(8)}.txt"
        self._dir = Path(tempfile.mkdtemp(prefix="rlm-largetext-"))
        self._path = self._dir / name
        try:
            resolved = str(self._path.resolve())
            if "," in resolved:
                raise LargeTextRefused(
                    f"the staged path would contain a comma ({resolved!r}), and Deno's --allow-read "
                    "parses its entries as a comma-separated list, so granting it would not grant "
                    "this one file. Point $TMPDIR at a directory whose path has no comma."
                )
            self._path.write_text(text, encoding="utf-8")
            os.chmod(self._path, 0o400)
        except BaseException:
            # The caller has no object to close, even inside a with statement.
            self.close()
            raise

    @property
    def host_path(self) -> str:
        """Where the file is on this machine. Granted to the sandbox; invisible INSIDE it."""
        return str(self._path)

    @property
    def sandbox_path(self) -> str:
        """The only path that works in sandbox code. The host path does not resolve there."""
        return f"{SANDBOX_MOUNT_DIR}/{self._path.name}"

    @property
    def chars(self) -> int:
        return self._chars

    @property
    def preview_chars(self) -> int:
        """How much of the text the model is shown. 0 means none of it reaches the prompt."""
        return self._preview_chars

    def preview(self, max_chars: int = PREVIEW_CHARS) -> str:
        """The head of the text, for the variable description the model reads.

        Reads only the head. `read_text()[:max_chars]` pulled the WHOLE file back into Python to
        show its first few hundred characters, which for a 20 MB text measured a 40 MB allocation
        peak, two copies of a file this class exists to avoid copying. A consumer found it. A text
        stream's `read(n)` consumes only the bytes those n characters need.
        """
        if max_chars <= 0:
            return ""
        with self._path.open(encoding="utf-8") as handle:
            return handle.read(max_chars)

    def close(self) -> None:
        """Delete the staged file. Safe to call twice.

        The staged file is read-only, and on Windows a read-only file cannot be unlinked, so the
        bit is cleared before the remove. `shutil.rmtree(ignore_errors=True)` alone LEFT THE FILE
        THERE and said nothing, which for a file holding the payload is the wrong kind of quiet;
        the Windows CI leg is what opened that question, and only because the assertion above it
        had already failed for a different reason and never reached this.

        Still best-effort, because this runs from `__exit__` where raising would mask whatever
        sent us here, but a leftover is logged rather than swallowed.
        """

        # No `rmtree` error callback: `onexc` is 3.12+ and `onerror` is deprecated there, and
        # this package's floor is 3.11. Clearing the one file's read-only bit before the remove
        # covers the one case that needed a callback.
        with contextlib.suppress(OSError):
            os.chmod(self._path, stat.S_IWRITE | stat.S_IREAD)
        shutil.rmtree(self._dir, ignore_errors=True)
        if self._dir.exists():
            logger.warning(
                "could not delete the staged file at %s; it holds this run's input text", self._dir
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:  # no content, so a trace or a log cannot leak the payload
        return f"LargeText(chars={self._chars}, sandbox_path={self.sandbox_path!r})"


def stage_inputs(inputs: dict[str, object]) -> tuple[dict[str, object], dict[str, LargeText]]:
    """Split a run's inputs into what dspy receives and which fields were staged as files.

    Discovery is BY TYPE and nothing else. A model reply, a tool result, a string that happens to
    look like a path: none of them can be an instance, so none of them can put a path into the
    grant. A task whose inputs carry no :class:`LargeText` returns the inputs unchanged and an
    empty map, which is the path every existing run takes.

    The value dspy receives is :attr:`LargeText.sandbox_path`, because that is the only path that
    resolves inside the sandbox, so model code can ``open()`` it directly.
    """
    staged = {name: value for name, value in inputs.items() if isinstance(value, LargeText)}
    if not staged:
        return inputs, {}
    clean = dict(inputs)
    for name, value in staged.items():
        clean[name] = value.sandbox_path
    return clean, staged


def staged_instructions(staged: dict[str, LargeText]) -> str:
    """The lines appended to a run's instructions for each field staged as a file.

    Prompt text, so it names the mechanism and what to do with it rather than describing the
    kit: the model is told the variable holds a path, that the file is large, and to read it in
    pieces. The character count is the text's own, measured, not a budget the kit imposes.

    Two sentences each answer a failure reproduced in a real sandbox, and both are silent:

    * **Keep the text under a NEW name.** dspy re-assigns every input at the top of every step, so
      `log = open(log).read()` holds the text for one step and the path again on the next, where
      `log.find(...)` returns -1 rather than raising. dspy's own prompt says "State persists between
      iterations", which is true of every name except an input's, so the model has every reason to
      reuse the name unless told otherwise.
    * **Seek by BYTE, in binary mode.** A text-mode `seek` takes a byte position, so a character
      offset lands earlier than meant in multi-byte text, and one inside a character raises
      `UnicodeDecodeError` on the next read: 59 of 120 offsets into Chinese text did. The size is
      given in both units for the same reason. None of it shows on ASCII, which is all the 1.23.0
      measurement used. It is conditional on JUMPING because sequential `read(n)` in text mode is
      safe, and a consumer's own instructions already tell the model to open the file in text
      mode with `newline=""`: an unconditional "open it with 'rb'" contradicted them in the same
      prompt.

    How much of each text is quoted comes from that object's own `preview_chars`, NOT from an
    argument here, so one untrusted input can keep its head out of the system message while a
    trusted one beside it still shows a preview.
    """
    if not staged:
        return ""
    lines = []
    for name, value in sorted(staged.items()):
        size = os.path.getsize(value.host_path)
        line = (
            f"`{name}` holds the PATH to a UTF-8 file of {value.chars:,} characters "
            f"({size:,} bytes), not the text itself, and it is reset to that path before every "
            f"step: keep any text you read under a new name, never `{name}`. Read only the part "
            f"you need, in slices, rather than reading the file whole or splitting it into lines; "
            f"it may be one long line. To jump to a position, open it with 'rb', seek to a byte "
            f"offset and decode the slice with errors='replace'."
        )
        if value.preview_chars:
            head = value.preview(value.preview_chars).replace("\n", " ")
            line = f"{line} It begins: {head!r}"
        lines.append(line)
    return "\n".join(lines)
