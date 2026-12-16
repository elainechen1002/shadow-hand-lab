"""Run a saved experiment using its source snapshot and the current workspace data."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


MODULES = ("rhythm.train", "rhythm.experiments.paired", "rhythm.experiments.mechanics_bank")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="The experiment's saved source directory")
    parser.add_argument("module", choices=MODULES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sources = sorted(args.snapshot.glob("*.py"))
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
        shutil.copy2(root / "rhythm/checkpoint.json", directory / "rhythm/checkpoint.json")
        for path in sources:
            if path.name not in copied:
                parser.error(f"Cannot locate snapshot module {path.name} in the project.")
            shutil.copy2(path, copied[path.name])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(directory), str(root)))}
        argv = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        result = subprocess.run([sys.executable, "-P", "-m", args.module, *argv], cwd=root, env=env, check=False)
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
