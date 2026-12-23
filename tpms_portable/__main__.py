"""python -m tpms_portable            the window
python -m tpms_portable cli ...    command line (see cli.py)"""
import sys


def main():
    a = sys.argv[1:]
    if a[:1] == ["--worker"]:
        from tpms_portable.worker import dispatch
        return dispatch(a[1], a[2:])
    if a[:1] == ["cli"]:
        from tpms_portable.cli import main as cli
        return cli(a[1:])
    from tpms_portable.app import main as app
    return app(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
