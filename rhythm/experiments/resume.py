"""Run a saved experiment using its source snapshot and the current workspace data."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


MODULES = ("rhythm.train", "rhythm.mobile_evaluate", "rhythm.experiments.paired", "rhythm.experiments.mechanics_bank")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Saved source directory or evaluation manifest")
    parser.add_argument("module", nargs="?", choices=MODULES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    snapshot, module, argv = args.snapshot, args.module, args.arguments
    if snapshot.is_file() and snapshot.name.endswith(".manifest.json"):
        if module or argv:
            parser.error("The manifest already contains the original command.")
        try:
            _, mode, module, *argv = shlex.split(json.loads(snapshot.read_text())["command"])
        except (ValueError, KeyError, TypeError) as error:
            parser.error(f"Cannot read the manifest command: {error}")
        if mode != "-m" or module not in MODULES:
            parser.error("The manifest must select a supported experiment module.")
        snapshot = snapshot.parent / "source"
    if not module:
        parser.error("Choose an experiment module when passing a source directory.")
    sources = sorted(snapshot.glob("*.py"))
    if not sources:
        parser.error("The source snapshot must contain the saved Python modules.")
    root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory(prefix="touch-circuit-resume-") as temporary:
        directory = Path(temporary)
        (directory / "vendor").symlink_to(root / "vendor", target_is_directory=True)
        copied = {}
        for subdir in (Path("rhythm"), Path("rhythm/experiments")):
            (directory / subdir).mkdir(parents=True, exist_ok=True)
            for path in (root / subdir).glob("*.py"):
                target = directory / subdir / path.name
                shutil.copy2(path, target)
                if path.name != "__init__.py":
                    copied[path.name] = target
        for checkpoint in (root / "rhythm").glob("checkpoint*.json"):
            shutil.copy2(checkpoint, directory / "rhythm" / checkpoint.name)
        for path in sources:
            if path.name not in copied:
                parser.error(f"Cannot locate snapshot module {path.name} in the project.")
            shutil.copy2(path, copied[path.name])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(directory), str(root)))}
        argv = argv[1:] if argv[:1] == ["--"] else argv
        result = subprocess.run([sys.executable, "-P", "-m", module, *argv], cwd=root, env=env, check=False)
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
