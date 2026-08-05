import logging
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path


def configure_base_logging(log_file: Path | str, level=logging.DEBUG):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
        force=True,  # CRITICAL: overrides any previous logging config
    )


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


@contextmanager
def log_stdout_stderr(logdir: Path, reraise: bool = True):
    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    std_path = logdir / "std_out_err.log"

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with open(std_path, "w") as stdf:
        try:
            # Tee stdout/stderr
            sys.stdout = Tee(orig_stdout, stdf)
            sys.stderr = Tee(orig_stderr, stdf)
            yield

        except Exception:
            # Capture full traceback in stderr/log file
            traceback.print_exc()
            if reraise:
                raise

        finally:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
