import json
import os
import csv
from datetime import datetime


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


CSV_HEADER = [
    "model",
    "task",
    "accuracy",
    "f1",
    "macro_f1",
    "invalid_rate",
    "num_samples",
    "timestamp",
]


def append_leaderboard_row(csv_path, row: dict):
    """
    Append one result row to leaderboard CSV.
    Auto-create file with header if not exists.
    """

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)

        if not file_exists:
            writer.writeheader()

        # đảm bảo đủ key
        for key in CSV_HEADER:
            row.setdefault(key, None)

        writer.writerow(row)


def now():
    return datetime.now().isoformat(timespec="seconds")


def write_summary_csv(csv_path, rows: list):
    """
    Overwrite summary CSV for the current run.
    rows: list of dicts (one per task)
    """

    if not rows:
        return

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
