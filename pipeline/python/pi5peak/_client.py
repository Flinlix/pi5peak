"""The adapter: starts the pi5peak daemon, configures it and dispatches its events."""

from __future__ import annotations

import base64
import inspect
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any, TypeVar, overload

from ._paths import default_binary, home
from ._tools import ToolSpec, convert_arguments, tool_spec
from ._voices import LANGUAGES, Voice, find_voice, list_voices

Event = dict[str, Any]
"""One event of the daemon: ``{"type": ..., ...}`` (the types are listed at :meth:`Pi5peak.on`)."""

Handler = Callable[[Event], Any]
"""A function called with each event of a type (:meth:`Pi5peak.on`); its return value is unused."""

F = TypeVar("F", bound=Callable[..., Any])

# the options that are arguments of Pi5peak as well as config keys, with their defaults
_OPTIONS: dict[str, Any] = {"tool_policy": "registry", "max_calls": 10, "tool_timeout_s": 60.0}

# the config keys that are paths: the daemon runs in another working directory than the caller
_PATH_KEYS = ("stt_model", "llm_model", "tts_models")


def _pipeline_dir(binary: Path) -> Path:
    """The folder the daemon runs in, where its default model paths (``../engines/stt/models/nemo``,
    ``../engines/llm/models/...``, ``../engines/tts/models``) point: a checkout's ``pipeline/``. That is the
    binary's own checkout when it is one's ``pipeline/build/pi5peak``, else :func:`home`'s, else
    the binary's parent's parent (then the model paths have to be configured)."""
    own = binary.parent.parent
    if (own / "Makefile").is_file():
        return own
    root = home()
    return root / "pipeline" if root is not None else own


def _result_text(r: Any) -> str:
    """A tool's result as the daemon takes it: a str as it is, anything else as JSON text.

    Raises:
        TypeError, ValueError: JSON cannot write it (an object it does not know, NaN).
    """
    return r if isinstance(r, str) else json.dumps(r, allow_nan=False)


class Pi5peak:
    """The push-to-talk pipeline (STT, LLM, TTS) in the daemon this object starts.

    Args:
        config: the daemon's configuration, every key optional (``docs/reference/protocol.md``):
            ``system_prompt``, ``voice`` (a catalog name, voice id or ``.safetensors`` path),
            ``language`` (the speech model and text normalization; default: the voice's),
            ``max_reply_tokens``, ``cut_mark``, the devices ``playback``, ``capture`` and
            ``button``, the model paths ``stt_model``, ``llm_model`` and ``tts_models``, and the
            pipeline's tuning keys. The tools are not a key: :meth:`tool` and :meth:`declare`.
        tool_policy: ``"registry"`` (the functions declared with :meth:`tool` run here, the
            default), ``"yield"`` (each call is a ``tool_call`` event that the program answers
            with :meth:`tool_result`), ``"withhold"`` or ``"refuse"``.
        max_calls: tool calls allowed per reply (default 10); under ``yield`` the daemon answers a
            call past it as ``tool_limit_reached`` without a ``tool_call`` event.
        tool_timeout_s: how long the daemon waits for a tool's result (default 60).
        binary: the daemon; default: ``pipeline/build/pi5peak`` of the checkout. It runs in a
            checkout's ``pipeline/`` folder, where its default model paths point: the binary's
            own checkout, else that of :func:`home`; a binary outside any checkout needs
            ``stt_model``, ``llm_model`` and ``tts_models`` in the config.
        socket_path: the Unix socket between the two; default: one in a private temporary
            folder, new for each :meth:`open`.
        voice_dir: where voice names are looked up; default: the checkout's voice catalog.
        log: called with a line of text when an event handler or a tool raises; default: the
            line goes to stderr.

    ``tool_policy``, ``max_calls`` and ``tool_timeout_s`` may be config keys instead, not both.
    A relative path (``binary``, ``socket_path``, ``voice_dir``, a path in the config) is taken
    from the caller's working directory.
    Without ``capture``, feed audio with :meth:`send_audio`; without ``button``, use
    :meth:`press` and :meth:`release`; without ``playback``, ``audio_out`` events carry the
    reply's PCM. After :meth:`close`, :meth:`open` starts a new daemon.

    Raises:
        ValueError: an option is given both as an argument and in ``config``.
    """

    def __init__(self, config: dict[str, Any] | None = None, *, tool_policy: str | None = None,
                 max_calls: int | None = None, tool_timeout_s: float | None = None,
                 binary: str | os.PathLike[str] | None = None, socket_path: str | None = None,
                 voice_dir: str | os.PathLike[str] | None = None,
                 log: Callable[[str], Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config or {})
        given = {"tool_policy": tool_policy, "max_calls": max_calls, "tool_timeout_s": tool_timeout_s}
        for key, default in _OPTIONS.items():
            if given[key] is not None and key in self.config:
                raise ValueError(f"{key} is given twice: as an argument and in config")
            self.config.setdefault(key, default if given[key] is None else given[key])
        self.binary = Path(binary) if binary is not None else None
        self.socket_path = socket_path
        self.log = log
        self.voice: Voice | None = None
        """The catalog entry of the voice in use (after :meth:`open` and each ``voice`` event)."""
        self.language: str | None = None
        """The language of the voice in use, ``"de"``, ``"en"``, ``"fr"``, ``"es"`` or ``"pt"``, whose
        speech model and text normalization read the answer (after :meth:`open` and each ``voice``
        event). The language of the answer itself is the system prompt's and the question's."""
        self.voice_dir: Path | None = Path(voice_dir) if voice_dir is not None else None
        """Where voice names are looked up (the checkout's voice catalog when None)."""
        # name -> (function or None for a spec alone, its signature, the spec)
        self._tools: dict[str, tuple[Callable[..., Any] | None, inspect.Signature | None, ToolSpec]] = {}
        self._handlers: dict[str, list[Handler]] = {}
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._dir: str | None = None          # the private folder of the default socket
        self._policy = ""                     # the tool policy the daemon runs with
        self._wlock = threading.Lock()
        self._ready = threading.Event()
        self._settled = threading.Event()     # ready, an error before ready, or the end of the connection
        self._start_error: str | None = None
        self._closed = threading.Event()
        self._reader: threading.Thread | None = None

    # tools ------------------------------------------------------------
    @overload
    def tool(self, fn: F, *, name: str | None = None, description: str | None = None) -> F: ...
    @overload
    def tool(self, fn: None = None, *, name: str | None = None, description: str | None = None) -> Callable[[F], F]: ...

    def tool(self, fn: F | None = None, *, name: str | None = None, description: str | None = None) -> F | Callable[[F], F]:
        """Declare a tool (usable as ``@v.tool`` or ``@v.tool(name=...)``). Its spec comes from
        the signature and docstring (:func:`tool_spec`). Under the ``registry`` policy the
        daemon calls it with the model's arguments (an ``Enum`` parameter gets its member, a
        ``tuple`` a tuple) and its result goes into the model's context: a str as it is,
        anything else as JSON. A dict with an ``"error"`` key is a failure, its ``"message"``
        told to the model; so is an exception, which is also logged. Under ``yield`` the
        program answers the calls (:meth:`tool_result`).

        The daemon learns the tools at :meth:`open` and :meth:`new_conversation`: a tool
        declared while running is offered to the model from the next :meth:`new_conversation`.

        A press while the function runs, or ``tool_timeout_s`` passing, answers the call without
        its result; the function still runs to its end (a thread cannot be stopped), so its
        effect happens, and its result is not seen by the model.

        Raises:
            TypeError: the function cannot be a tool (async, no description, a parameter that
                is not named or not annotated, a type :func:`tool_spec` does not take).
            ValueError: a tool of this name is declared already.
        """
        def reg(f: F) -> F:
            spec = tool_spec(f, name, description)
            self._add(spec, f, inspect.signature(f, eval_str=True))
            return f
        return reg(fn) if fn is not None else reg

    def declare(self, spec: ToolSpec) -> None:
        """Declare a tool by its spec alone, ``{"name", "description", "parameters"}`` (a JSON
        schema of an object, as :func:`tool_spec` writes it), for the ``yield`` policy: the
        program answers its calls with :meth:`tool_result`.

        Raises:
            ValueError: the spec has no name or description, the name is declared already, or
                the daemon runs under the ``registry`` policy (:meth:`open` refuses it too).
        """
        if not isinstance(spec.get("name"), str) or not spec["name"] or not isinstance(spec.get("description"), str):
            raise ValueError("a tool spec needs a name and a description (strings)")
        if self._sock and self._policy == "registry":
            raise ValueError(f"tool {spec['name']} has no function to run under the registry policy")
        self._add(dict(spec), None, None)

    def tool_result(self, call_id: str, result: Any) -> None:
        """Answer a ``tool_call`` event (``id``) under the ``yield`` policy, from any thread: a str
        result goes into the model's context as it is, anything else as JSON. A dict with an
        ``"error"`` key is a failure, its ``"message"`` told to the model. The first answer to a
        call counts; a call not answered within ``tool_timeout_s`` is told to the model as timed
        out. An answer to a call that ended without it (a press, the timeout) is dropped quietly;
        one to an unknown id, or a second one, is dropped with an ``error`` event (``request``
        ``"tool_result"``).

        Raises:
            TypeError, ValueError: JSON cannot write the result.
            RuntimeError: not open.
        """
        self._send({"type": "tool_result", "id": call_id, "result": _result_text(result)})

    # events -----------------------------------------------------------
    @overload
    def on(self, event_type: str, fn: Handler) -> Handler: ...
    @overload
    def on(self, event_type: str, fn: None = None) -> Callable[[Handler], Handler]: ...

    def on(self, event_type: str, fn: Handler | None = None) -> Handler | Callable[[Handler], Handler]:
        """Call ``fn(event)`` for each event of this type, on the adapter's reader thread (usable
        as a decorator). Types: ``ready``, ``partial``, ``final``, ``sentence``, ``tool_call``,
        ``turn``, ``voice``, ``press``, ``release``, ``mode``, ``wake_word``, ``audio_out``, ``error``; ``"*"`` for
        all.
        A handler that raises is logged, the others still run. A handler holds up the events
        after it: work that takes long belongs on a thread of its own."""
        def reg(f: Handler) -> Handler:
            self._handlers.setdefault(event_type, []).append(f)
            return f
        return reg(fn) if fn is not None else reg

    # lifecycle --------------------------------------------------------
    def open(self, timeout: float = 180.0) -> Pi5peak:
        """Start the daemon, send the configuration and the tools, and wait until the engines are
        loaded (about 1 s once the weight files exist). On a failure the daemon is stopped.

        Raises:
            RuntimeError: already open; or the daemon refused the configuration (with its
                message), exited, or did not become ready within ``timeout`` seconds.
            FileNotFoundError: the binary or the configured voice is missing.
            KeyError: no voice of the catalog has the configured name.
            ValueError: a tool declared by its spec alone under the ``registry`` policy, a
                ``tools`` key in the config, a config value JSON cannot write (NaN), or a
                ``socket_path`` longer than a Unix socket takes (107 bytes, made absolute).
        """
        if self._sock:
            raise RuntimeError("already open")
        if "tools" in self.config:
            raise ValueError("tools is not a config key of the adapter: declare them with tool() or declare()")
        if self._proc is not None:
            self._stop(graceful=False)   # the daemon before (closed, or ended on its own): reaped, its folder removed
        # absolute: the daemon runs in another working directory (a relative argv[0] too)
        binary = (self.binary or default_binary()).resolve()
        if not binary.is_file():
            raise FileNotFoundError(f"no pi5peak binary at {binary}: build it with make (or run install.sh)")
        voice = find_voice(self.config.get("voice") or "Jette", self.voice_dir)
        policy = str(self.config.get("tool_policy"))
        bare = [n for n, (f, _, _) in self._tools.items() if f is None]
        if policy == "registry" and bare:
            raise ValueError(f"tool {bare[0]} has no function to run under the registry policy: "
                             "declare it with tool(), or use tool_policy='yield'")
        deadline = time.monotonic() + timeout
        for e in (self._ready, self._settled, self._closed):
            e.clear()
        self._start_error = None
        self._policy = policy
        if self.socket_path:
            path = os.path.abspath(self.socket_path)
            if len(os.fsencode(path)) > 107:   # sun_path holds 108 bytes with the closing zero
                raise ValueError(f"the socket path {path} is too long for a Unix socket (at most 107 bytes)")
        else:
            # a folder only this user can enter: nobody else can take the path or connect
            self._dir = tempfile.mkdtemp(prefix="pi5peak-")
            path = os.path.join(self._dir, "sock")
        try:
            self._proc = subprocess.Popen([str(binary), "serve", "--socket", path],
                                          cwd=_pipeline_dir(binary))
            self._sock = self._connect(path, deadline)
            if self._dir:   # connected, so the socket's name is not needed, and nothing is left behind if this program is killed
                shutil.rmtree(self._dir, ignore_errors=True)
                self._dir = None
            self._reader = threading.Thread(target=self._read_loop, args=(self._sock,), daemon=True)
            self._reader.start()
            self.voice = voice
            cfg = dict(self.config)
            cfg["type"] = "config"
            cfg["voice"] = voice["path"]
            # a language given in the config wins (a voice may speak another language than its own)
            cfg["language"] = self.config.get("language") or voice.get("language") or "de"
            self.language = cfg["language"]
            for key in _PATH_KEYS:
                if isinstance(cfg.get(key), str) and cfg[key]:
                    cfg[key] = os.path.abspath(cfg[key])
            cfg["tools"] = [spec for _, _, spec in self._tools.values()]
            try:
                self._send(cfg)
            except RuntimeError:
                pass   # the daemon ended before it read the config: the wait below names how
            while not self._settled.wait(0.05):
                if self._proc.poll() is not None:
                    raise RuntimeError(f"pi5peak exited with code {self._proc.returncode} while loading")
                if time.monotonic() > deadline:
                    raise RuntimeError(f"pi5peak did not become ready within {timeout:g} s")
            if not self._ready.is_set():
                if self._start_error is not None:
                    raise RuntimeError(f"pi5peak: {self._start_error}")
                try:
                    code = self._proc.wait(2)
                    raise RuntimeError(f"pi5peak exited with code {code} while loading")
                except subprocess.TimeoutExpired:
                    raise RuntimeError("pi5peak closed the connection while loading") from None
        except BaseException:
            self._stop(graceful=False)
            raise
        return self

    def _connect(self, path: str, deadline: float) -> socket.socket:
        """Connect to the daemon just started, and only to it (checked by the peer's pid)."""
        assert self._proc is not None
        while True:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                cred = s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                pid = struct.unpack("3i", cred)[0]
                if pid == self._proc.pid:
                    return s
                # a stale daemon still listening there: ours replaces the path when it binds
                s.close()
                if time.monotonic() > deadline:
                    raise RuntimeError(f"another process (pid {pid}) answers on {path}") from None
            except OSError:
                s.close()
                if self._proc.poll() is not None:
                    raise RuntimeError(f"pi5peak exited with code {self._proc.returncode}") from None
                if time.monotonic() > deadline:
                    raise RuntimeError("pi5peak did not open its socket") from None
            time.sleep(0.05)

    def close(self) -> None:
        """Shut the daemon down and wait for it (killed after 10 s)."""
        self._stop(graceful=True)

    def _stop(self, graceful: bool) -> None:
        """End the connection, the reader and the daemon: asked to shut down (graceful), or
        terminated (it may be loading and not reading); killed if it does not end."""
        # a daemon that does not read can hold up a command, which holds the lock: after a second the
        # connection ends without it, and that wakes the command (and ends the daemon, like "shutdown")
        free = self._wlock.acquire(timeout=1.0)
        if not free:
            if (stuck := self._sock) is not None:
                try:
                    stuck.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            self._wlock.acquire()
        sock, self._sock = self._sock, None
        self._wlock.release()
        if sock:
            if graceful and free:
                try:
                    sock.send(b'{"type": "shutdown"}\n', socket.MSG_DONTWAIT)
                except OSError:
                    pass
            try:
                sock.shutdown(socket.SHUT_RDWR)   # wakes the reader blocked in recv
            except OSError:
                pass
            sock.close()
        if self._reader and self._reader is not threading.current_thread():
            self._reader.join(5)
        if self._proc:
            if not graceful and self._proc.poll() is None:
                self._proc.terminate()
            try:
                self._proc.wait(10 if graceful else 5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
        self._closed.set()

    def wait(self) -> None:
        """Block until :meth:`close`, or until the daemon ends on its own (it exited or crashed;
        an ``error`` event may have named why): then this object is closed, commands raise
        ``RuntimeError("not open")``, and :meth:`open` starts a new daemon.

        Raises:
            RuntimeError: no daemon was started (:meth:`open` was not called).
        """
        if self._proc is None:
            raise RuntimeError("not open: wait() has no daemon to wait for before open()")
        self._closed.wait()

    def __enter__(self) -> Pi5peak:
        return self.open()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()

    # commands ---------------------------------------------------------
    def press(self) -> None:
        """Push-to-talk pressed (when no ``button`` is configured): playback and the reply stop at
        once, the part not heard is cut from the context, and listening starts."""
        self._send({"type": "press"})

    def release(self) -> None:
        """Push-to-talk released: the final transcript, then the reply (ignored hands-free, where
        the silence ends a turn)."""
        self._send({"type": "release"})

    def set_mode(self, mode: str) -> None:
        """``"push_to_talk"`` or ``"vad"`` (hands-free: speech starts a turn and ``vad_end_ms`` of
        silence ends it; the microphone is not listened to while the reply plays, and
        :meth:`press` interrupts). Takes effect at once; a ``mode`` event confirms it, and in the
        hands-free mode ``press`` and ``release`` events with ``"source": "vad"`` mark each turn."""
        if mode not in ("push_to_talk", "vad"):
            raise ValueError(f"mode must be 'push_to_talk' or 'vad', not {mode!r}")
        self._send({"type": "mode", "mode": mode})

    def set_wake_word(self, wake_word: str) -> None:
        """Hands-free, answer only the questions that contain this word, or these words in a row
        (capitals and punctuation do not matter; commas separate alternatives, such as the
        spellings the transcriber gives a name; ``""``: answer every question). A turn that a
        press began is always answered. Takes effect at once; a ``wake_word`` event confirms it.
        A question without the word ends with a ``turn`` event whose ``stop`` is
        ``"no_wake_word"`` and stays out of the conversation."""
        self._send({"type": "wake_word", "wake_word": wake_word})

    def send_audio(self, pcm16: bytes) -> None:
        """Microphone audio, 16 kHz mono signed 16-bit little-endian (when no ``capture`` device is
        configured). Send it continuously: the daemon keeps 300 ms before a press."""
        self._send({"type": "audio", "pcm": base64.b64encode(pcm16).decode("ascii")})

    def inject(self, text: str) -> None:
        """A system message for the model, without a reply (written between turns)."""
        self._send({"type": "inject", "text": text})

    def voices(self, *, language: str | None = None, gender: str | None = None,
               available_only: bool = True) -> list[Voice]:
        """The voices this assistant can use: those of its :attr:`voice_dir` (default: the
        checkout's catalog), the names :meth:`set_voice` accepts. With ``available_only``, a
        voice needs its file and its language's speech model (``./install.sh --languages`` may
        have left some out). Without an assistant: :func:`list_voices`."""
        out = list_voices(self.voice_dir, language=language, gender=gender, available_only=available_only)
        if available_only:
            models: dict[str, bool] = {}
            for v in out:
                lang = v.get("language", "")
                if lang not in models:
                    models[lang] = not lang or self._missing_model(lang) is None   # no language: the current one
            out = [v for v in out if models[v.get("language", "")]]
        return out

    def set_voice(self, voice: str, language: str | None = None) -> Voice:
        """Switch to another voice (name, voice id or path) while running: the daemon changes it
        before the next sentence and confirms with a ``voice`` event (on a failure: an ``error``,
        and the voice stays). A voice's first use primes it (0.1 to 0.3 s, then cached on disk).

        The voice speaks ``language``, by default its own (the catalog's), else the current one.
        Another language loads its speech model before the next sentence (well under 0.1 s once
        its weights are converted, which the installer does). The language model is not told:
        the language of the answer stays the system prompt's and the question's.

        Returns:
            The catalog entry of the voice.

        Raises:
            KeyError: no voice of the catalog (:attr:`voice_dir`) has this name or id.
            FileNotFoundError: the voice file, or the language's speech model, is missing (with
                the command that downloads it).
            ValueError: not one of the languages ``de``, ``en``, ``fr``, ``es``, ``pt``.
            RuntimeError: not open.
        """
        v = find_voice(voice, self.voice_dir)
        lang = language or v.get("language")
        if lang is not None and lang not in LANGUAGES:
            raise ValueError(f"language must be one of {', '.join(LANGUAGES)}, not {lang!r}")
        if lang:
            # the daemon refuses it too, but only as an error event after this returned
            missing = self._missing_model(lang)
            if missing is not None:
                raise FileNotFoundError(missing)
        msg: dict[str, Any] = {"type": "voice", "voice": v["path"]}
        if lang:
            msg["language"] = lang
        self._send(msg)
        return v

    def new_conversation(self, system_prompt: str | None = None) -> None:
        """A new conversation with this system prompt (default: the configured one) and the
        declared tools (also those declared since :meth:`open`)."""
        self._send({"type": "begin", "system_prompt": system_prompt if system_prompt is not None else self.config.get("system_prompt", ""),
                    "tools": [spec for _, _, spec in self._tools.values()]})

    # internals --------------------------------------------------------
    def _add(self, spec: ToolSpec, fn: Callable[..., Any] | None, sig: inspect.Signature | None) -> None:
        if spec["name"] in self._tools:
            raise ValueError(f"two tools are named {spec['name']}")
        self._tools[spec["name"]] = (fn, sig, spec)

    def _tts_models(self) -> Path | None:
        """The folder with one speech model per language, as the daemon looks it up (the
        ``tts_models`` config key, else ``../engines/tts/models`` from where it runs); None when there is
        no binary to tell."""
        t = self.config.get("tts_models")
        if isinstance(t, str) and t:
            return Path(os.path.abspath(t))
        try:
            binary = (self.binary or default_binary()).resolve()
        except FileNotFoundError:
            return None
        return _pipeline_dir(binary).parent / "engines" / "tts" / "models"

    def _missing_model(self, language: str) -> str | None:
        """Why the daemon would refuse this language, worded as it words it, or None (also when
        the folder cannot be told: the daemon then decides)."""
        models = self._tts_models()
        if models is None:
            return None
        d = models / language
        if all((d / f).is_file() for f in ("tokenizer.json", "model.safetensors")):
            return None
        return f"no TTS model for {language} in {d}: run engines/tts/scripts/fetch-models.sh {language}"

    def _warn(self, line: str) -> None:
        if self.log:
            self.log(line)
        else:
            print(f"pi5peak: {line}", file=sys.stderr, flush=True)

    def _send(self, obj: dict[str, Any], to: socket.socket | None = None) -> None:
        """Send a message to the daemon; with ``to``, only if that is still its connection."""
        # no NaN or Infinity: the daemon's JSON has neither, and its error would not name the value
        data = (json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        with self._wlock:
            if not self._sock or (to is not None and self._sock is not to):
                raise RuntimeError("not open")
            try:
                self._sock.sendall(data)
            except OSError as e:   # the daemon ended a moment ago, before the reader saw it
                raise RuntimeError(f"not open: the connection to pi5peak broke ({e})") from e

    def _emit(self, ev: Event) -> None:
        for f in self._handlers.get(ev.get("type", ""), []) + self._handlers.get("*", []):
            try:
                f(ev)
            except Exception as e:  # a handler's failure must not stop the event loop
                self._warn(f"handler for {ev.get('type')} raised {type(e).__name__}: {e}")

    def _read_loop(self, sock: socket.socket) -> None:
        # reads its own socket: after a close() and a new open(), a late reader never sees the new one
        try:
            buf = b""
            while True:
                try:
                    chunk = sock.recv(65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        self._dispatch(line, sock)
        except Exception as e:  # the reader must not die and leave open(), wait() and the commands hanging
            self._warn(f"the event reader stopped: {type(e).__name__}: {e}")
        finally:
            with self._wlock:
                mine = self._sock is sock     # the daemon ended on its own, or the reader failed
                if mine:
                    self._sock = None         # closed: commands raise "not open", open() starts anew
                newer = self._sock is not None   # a later open() has its own connection and events
            if mine:
                sock.close()                  # the daemon ends with its connection; open() or close() reaps it
            if not newer:
                self._settled.set()
                self._closed.set()

    def _dispatch(self, line: bytes, sock: socket.socket) -> None:
        """One line of the daemon: its event's effect here, then the handlers."""
        try:
            ev: Event = json.loads(line)
        except ValueError as e:   # also a UnicodeDecodeError
            self._warn(f"pi5peak sent a line that is not JSON ({e}): {line[:120]!r}")
            return
        if not isinstance(ev, dict):
            self._warn(f"pi5peak sent a line that is not an event (a JSON object): {line[:120]!r}")
            return
        t = ev.get("type")
        if t == "ready":
            self._ready.set()
            self._settled.set()
        elif t == "error" and not self._ready.is_set():
            # before ready, the only request is the config: this is why it failed
            if self._start_error is None:
                self._start_error = str(ev.get("message"))
            self._settled.set()
        elif t == "voice":
            path = str(ev.get("voice", ""))
            try:
                self.voice = find_voice(path, self.voice_dir)
            except (OSError, KeyError, ValueError):
                self.voice = {"name": path, "path": path}
            ev["name"] = self.voice.get("name")
            self.language = ev.get("language", self.language)
        elif t == "tool_call" and self._policy == "registry":
            threading.Thread(target=self._run_tool, args=(ev, sock), daemon=True).start()
        self._emit(ev)

    def _run_tool(self, ev: Event, sock: socket.socket) -> None:
        name, args, cid = ev["name"], ev.get("arguments") or {}, ev["id"]
        result = self._call(name, args)
        try:
            # only to the daemon that called: the next one's calls have the same ids
            self._send({"type": "tool_result", "id": cid, "result": result}, sock)
        except (OSError, RuntimeError):
            pass

    def _call(self, name: str, args: dict[str, Any]) -> str:
        """Run a tool; its result as text (a str as is, anything else as JSON), or a failure
        object {"error", "message"} as JSON text, worded as llama-cpp-conversation words them."""
        fn, sig, _ = self._tools.get(name) or (None, None, None)
        if fn is None or sig is None:
            return json.dumps({"error": "unknown_tool", "message": f"no tool named '{name}' is registered"})
        try:
            # only binding and converting are the arguments' fault; a TypeError of the body is not
            kwargs = convert_arguments(sig, args)
        except (TypeError, ValueError) as e:
            return json.dumps({"error": "wrong_arguments", "message": str(e)})
        try:
            r = fn(**kwargs)
        except Exception as e:  # only Exception becomes a result; KeyboardInterrupt etc. propagate
            self._warn(f"tool {name} raised {type(e).__name__}: {e}")
            return json.dumps({"error": "tool_raised", "message": f"{type(e).__name__}: {e}"})
        try:
            text = _result_text(r)
            text.encode("utf-8")   # a lone surrogate (as in a file name that is not UTF-8) cannot be sent
            return text
        except (TypeError, ValueError) as e:
            self._warn(f"tool {name} returned what JSON cannot write: {type(e).__name__}: {e}")
            return json.dumps({"error": "unwritable_result", "message": f"a tool result must be text or what JSON can write: {type(e).__name__}: {e}"})
