#!/usr/bin/env python3
"""Check the HDF5 fields expected by the upstream training loader."""
import argparse
import json
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
FIELDS = ("obs/agentview_rgb", "obs/eye_in_hand_rgb", "obs/ee_pos", "obs/gripper_states", "obs/joint_states", "actions")


def check(root: Path) -> list[str]:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("Install h5py in the selected Python environment first.") from exc
    errors = []
    for suite in SUITES:
        paths = sorted((root / suite).glob("*.hdf5"))
        print(f"{suite}: {len(paths)} files")
        if len(paths) != 10:
            errors.append(f"{suite}: expected 10 files")
        for path in paths:
            try:
                with h5py.File(path, "r") as f:
                    data = f["data"]
                    info = json.loads(data.attrs["problem_info"])
                    if not info.get("language_instruction"):
                        errors.append(f"{path}: missing language_instruction")
                    demos = sorted(data.keys())
                    if len(demos) < 24:
                        errors.append(f"{path}: expected at least 24 demonstrations, got {len(demos)}")
                    for demo in demos[:24]:
                        group = data[demo]
                        for field in FIELDS:
                            if field not in group:
                                errors.append(f"{path}:{demo} missing {field}")
            except (OSError, KeyError, ValueError, TypeError) as exc:
                errors.append(f"{path}: {exc}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    errors = check(args.data_root)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print("Required fields found; data quality and runtime compatibility are not checked.")


if __name__ == "__main__":
    main()
