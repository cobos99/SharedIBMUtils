from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from collections import deque
from datetime import datetime
from typing import IO, Any
import pandas as pd
import subprocess
import psutil
import pickle
import shutil
import signal
import json
import sys
import io
import os

# The child puts the launching interpreter's import paths first, so it resolves every module as the notebook does
_BOOTSTRAP = f"import sys; sys.path[:0] = sys.argv[2:]; from {__name__} import _run; _run(sys.argv[1])"

# Run by _detach in an intermediate process, which starts the command in its own session with the intermediate's stderr
# as its stdout and stderr, and prints the command's pid and creation time
_DETACH = "import subprocess, psutil, sys; pid = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, stdout=2, stderr=2, start_new_session=True).pid; print(pid, psutil.Process(pid).create_time())"

def _detach(command: list[str], output: int | IO[bytes]) -> tuple[int, float]:
    # Starts command, with its stdout and stderr in output, and returns its pid and creation time. The intermediate
    # process exits at once, so the command is reparented to launchd instead of being a descendant of the kernel.
    # Jupyter frontends such as VS Code signal every descendant of the kernel, whatever its session, when the kernel is
    # interrupted, restarted or shut down. Jupyter kernels force colored output, which would fill output with escape codes
    result = subprocess.run([sys.executable, "-c", _DETACH, *command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=output, check=True, env=os.environ | {"PYTHON_COLORS": "0"})
    pid, create_time = result.stdout.split()
    return int(pid), float(create_time)

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")

def _write_json(path: str, data: dict[str, Any]) -> None:
    temporary_path = path + ".tmp"
    with open(temporary_path, "w") as f:
        json.dump(data, f, indent=4)
    os.replace(temporary_path, path)

def _read_json(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)

def _tail(path: str, lines: int | None) -> list[str]:
    with open(path, "r", errors="replace") as f:
        return list(deque(f, maxlen=lines))

class _Pickler(pickle.Pickler):
    # Functions and classes are pickled by reference, which the run cannot resolve for those defined in the notebook
    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, (type, FunctionType)) and getattr(obj, "__module__", None) == "__main__":
            raise pickle.PicklingError(f"{obj.__qualname__} is defined in the notebook, so the run cannot import it. Define it in a module instead")
        return NotImplemented

def _is_alive(pid: int, create_time: float) -> bool:
    try:
        process = psutil.Process(pid)
        # The creation time tells the run's process apart from a later process that reused its pid
        return abs(process.create_time() - create_time) < 1 and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False

def _run(run_dir: str) -> None:
    # Entry point of the child process. Its outcome is written before it exits, so a run that is neither alive nor
    # has an outcome was killed by a signal
    signal.signal(signal.SIGINT, signal.default_int_handler)
    status = "failed"
    try:
        payload_path = os.path.join(run_dir, "payload.pkl")
        with open(payload_path, "rb") as f:
            target, args, kwargs = pickle.load(f)
        # The arguments may hold credentials, such as those inside a runtime service, so they are not left on disk
        os.remove(payload_path)
        target(*args, **kwargs)
        status = "done"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        _write_json(os.path.join(run_dir, "outcome.json"), {"status": status, "ended": _now()})

class BackgroundRuns:
    # Each run calls a function in its own process and session, which is not a descendant of the kernel that launched it,
    # so the run is neither interrupted nor killed with the kernel. Its files are in folder/<id>: run.json, output.log
    # with its stdout and stderr, and outcome.json once the function returns
    def __init__(self, folder: str | os.PathLike) -> None:
        self.folder = os.fspath(folder)
        os.makedirs(self.folder, exist_ok=True)

    def _file(self, run_id: int, name: str) -> str:
        return os.path.join(self.folder, str(run_id), name)

    def _ids(self) -> list[int]:
        return sorted(int(name) for name in os.listdir(self.folder) if name.isdigit())

    def launch(self, target: Callable[..., Any], args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None, name: str | None = None, caffeinate: bool = False) -> int:
        # target, args and kwargs are pickled here, so a value that cannot be pickled raises in the notebook and later
        # changes to the notebook variables do not reach the run. Functions are pickled by reference, so they must be
        # defined in a module, whose source the run imports as it is on disk when it starts. With caffeinate the system
        # does not idle sleep, which would pause the run, until the run exits. Closing the lid still sleeps it
        if caffeinate and shutil.which("caffeinate") is None:
            raise ValueError("caffeinate is only available on macOS")
        payload = io.BytesIO()
        _Pickler(payload).dump((target, tuple(args), dict(kwargs or {})))
        ids = self._ids()
        run_id = ids[-1] + 1 if ids else 0
        run_dir = os.path.abspath(os.path.join(self.folder, str(run_id)))
        os.makedirs(run_dir)
        try:
            with open(os.path.join(run_dir, "payload.pkl"), "wb") as f:
                f.write(payload.getbuffer())
            with open(os.path.join(run_dir, "output.log"), "wb") as log:
                pid, create_time = _detach([sys.executable, "-u", "-c", _BOOTSTRAP, run_dir, *sys.path], log)
        except BaseException:
            shutil.rmtree(run_dir)
            raise
        _write_json(self._file(run_id, "run.json"), {
            "name": name if name is not None else getattr(target, "__qualname__", repr(target)),
            "pid": pid,
            "create_time": create_time,
            "started": _now(),
        })
        if caffeinate:
            _detach(["caffeinate", "-i", "-w", str(pid)], subprocess.DEVNULL)
        return run_id

    def state(self, run_id: int) -> dict[str, Any]:
        # status is one of running, done, failed, interrupted (by stop) or died (killed by a signal)
        info = _read_json(self._file(run_id, "run.json"))
        outcome_path = self._file(run_id, "outcome.json")
        if _is_alive(info["pid"], info["create_time"]):
            return info | {"status": "running", "ended": None}
        if os.path.exists(outcome_path):
            return info | _read_json(outcome_path)
        return info | {"status": "died", "ended": None}

    def status(self, last: int | None = 10, ascending: bool = False) -> pd.DataFrame:
        # One row for each of the last runs, all of them if last is None, newest first unless ascending
        ids = self._ids()
        ids = ids if last is None else ids[max(len(ids) - last, 0):]
        rows = []
        for run_id in ids:
            state = self.state(run_id)
            ended = state["ended"] if state["status"] != "running" else _now()
            runtime = str(datetime.fromisoformat(ended) - datetime.fromisoformat(state["started"])) if ended is not None else None
            last_line = next((line.strip() for line in reversed(_tail(self._file(run_id, "output.log"), 5)) if line.strip()), "")
            rows.append([run_id, state["name"], state["status"], state["pid"], state["started"], runtime, last_line])
        return pd.DataFrame(rows, columns=["id", "name", "status", "pid", "started", "runtime", "last line"]).set_index("id").sort_index(ascending=ascending)

    def log(self, run_id: int | None = None, lines: int | None = 20) -> None:
        # Prints the last lines of the run's output, all of it if lines is None, of the most recent run if run_id is None
        if run_id is None:
            ids = self._ids()
            if not ids:
                raise ValueError(f"There are no runs in {self.folder}")
            run_id = ids[-1]
        print("".join(_tail(self._file(run_id, "output.log"), lines)), end="")

    def stop(self, run_id: int, force: bool = False) -> None:
        # Without force the run gets a KeyboardInterrupt, so its context managers, such as a runtime Session, exit
        # cleanly. With force it is killed at once. Either way the signal reaches every process the run started
        state = self.state(run_id)
        if state["status"] != "running":
            raise ValueError(f"Run {run_id} is not running, its status is {state['status']}")
        os.killpg(state["pid"], signal.SIGKILL if force else signal.SIGINT)
