#!/usr/bin/env python3
"""Run a selected experiment script from one of the test folders."""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
TEST_FOLDERS = ("cross_device", "cross_firmware", "seen_data")
FOLDER_ALIASES = {
    "croos_device": "cross_device",
    "cross-device": "cross_device",
    "cross_firmware": "cross_firmware",
    "cross-firmware": "cross_firmware",
    "seen_data": "seen_data",
    "seen-data": "seen_data",
}


def discover_tests(folder: str) -> list[str]:
    """Return available test module names in a test folder."""
    folder_path = ROOT_DIR / folder
    return sorted(path.stem for path in folder_path.glob("test_*.py") if path.is_file())


def normalize_folder(folder: str) -> str:
    normalized = folder.strip()
    normalized = FOLDER_ALIASES.get(normalized, normalized)

    if normalized not in TEST_FOLDERS:
        valid = ", ".join(TEST_FOLDERS)
        raise ValueError(f"Unknown folder '{folder}'. Choose one of: {valid}")

    return normalized


def normalize_test_name(test_name: str, available_tests: list[str]) -> str:
    normalized = test_name.strip()

    if normalized.endswith(".py"):
        normalized = normalized[:-3]

    candidates = [normalized]
    if not normalized.startswith("test_"):
        candidates.append(f"test_{normalized}")

    for candidate in candidates:
        if candidate in available_tests:
            return candidate

    valid = ", ".join(available_tests)
    raise ValueError(f"Unknown test '{test_name}'. Choose one of: {valid}")


def choose_from_menu(title: str, options: list[str]) -> str:
    print(title)
    for index, option in enumerate(options, start=1):
        print(f"  {index}. {option}")

    while True:
        answer = input("Enter number or name: ").strip()
        if not answer:
            print("Please enter a choice.")
            continue

        if answer.isdigit():
            selected_index = int(answer)
            if 1 <= selected_index <= len(options):
                return options[selected_index - 1]

        if answer in options:
            return answer

        print("That choice was not found. Try again.")


def resolve_selection(folder: str | None, test_name: str | None) -> Path:
    if folder is None:
        folder = choose_from_menu("Select a folder:", list(TEST_FOLDERS))

    selected_folder = normalize_folder(folder)
    available_tests = discover_tests(selected_folder)

    if not available_tests:
        raise ValueError(f"No test_*.py files were found in {selected_folder}.")

    if test_name is None:
        test_name = choose_from_menu("Select a test:", available_tests)

    selected_test = normalize_test_name(test_name, available_tests)
    return ROOT_DIR / selected_folder / f"{selected_test}.py"


def configure_imports() -> None:
    if not SRC_DIR.is_dir():
        raise FileNotFoundError(f"Expected src directory at: {SRC_DIR}")

    src_path = str(SRC_DIR)
    if src_path in sys.path:
        sys.path.remove(src_path)
    sys.path.insert(0, src_path)


def run_test(script_path: Path) -> None:
    configure_imports()

    original_argv = sys.argv[:]
    original_cwd = Path.cwd()
    try:
        os.chdir(ROOT_DIR)
        sys.argv = [str(script_path)]
        print(f"Running {script_path.relative_to(ROOT_DIR)}")
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = original_argv
        os.chdir(original_cwd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a test from cross_device, cross_firmware, or seen_data."
    )
    parser.add_argument(
        "folder",
        nargs="?",
        help="Folder name: cross_device, cross_firmware, or seen_data.",
    )
    parser.add_argument(
        "test",
        nargs="?",
        help="Test name, with or without the test_ prefix and .py extension.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available folders and tests, then exit.",
    )
    return parser.parse_args()


def list_available_tests() -> None:
    for folder in TEST_FOLDERS:
        print(folder)
        for test_name in discover_tests(folder):
            print(f"  - {test_name}")


def main() -> None:
    args = parse_args()

    if args.list:
        list_available_tests()
        return

    script_path = resolve_selection(args.folder, args.test)
    run_test(script_path)


if __name__ == "__main__":
    main()
