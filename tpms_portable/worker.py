"""Run heavy Gmsh work in a child process, from source or from the packed program.
A crash or a memory spike there cannot take down the window."""
import os
import subprocess
import sys

_running = []


def worker_command(name, args):
    if getattr(sys, "frozen", False):                  # packed program: the console twin next to it
        folder = os.path.dirname(sys.executable)
        exe = os.path.join(folder, "tpms_cli" + (".exe" if os.name == "nt" else ""))
        return [exe, "--worker", name, *args], None, None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    return [sys.executable, "-m", "tpms_portable", "--worker", name, *args], env, root


class WorkerCrash(RuntimeError):
    """The child process died inside a library (memory error), it did not stop with a message of its own."""


def run_worker(name, args, log=print, progress=None):
    cmd, env, cwd = worker_command(name, args)
    env = dict(env or os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=env, cwd=cwd,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _running.append(proc)
    tail = []
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("@progress "):
                _, f, msg = line.split(" ", 2)
                if progress:
                    progress(float(f), msg)
            elif line.startswith("**") or "Step File Name" in line:
                continue                               # banner of the STEP writer
            elif line:
                tail = (tail + [line])[-12:]
                log(line)
        proc.wait()
    finally:
        _running.remove(proc)
    if proc.returncode:
        if proc.returncode >= 0xC0000000 or proc.returncode in (-4, -6, -7, -8, -11):
            raise WorkerCrash(f"Gmsh crashed (exit code {proc.returncode})")
        errs = [l for l in tail if "Error" in l or "error" in l]
        raise RuntimeError((errs or tail or [f"exit code {proc.returncode}"])[-1])


def stop_workers():
    for p in list(_running):
        p.kill()
    return bool(_running)


def dispatch(name, args):
    if name == "volume":
        from .volume import main
    elif name == "cad":
        from .cad import main
    else:
        raise SystemExit(f"unknown worker {name}")
    main(args)
