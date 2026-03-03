import os
import glob
import re
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional, List, Dict, Tuple

import pandas as pd
import numpy as np

# -----------------------------
# CONFIG
# -----------------------------
IDENTITY_COLS = [
    "Student",
    "ID",
    "SIS User ID",
    "SIS Login ID",
    "Integration ID",
    "Section",
]

# Add Sheet Name back (as requested)
META_COLS = ["Gradebook", "Cohort Folder", "File Name", "Sheet Name"]

OUTPUT_COLS = META_COLS + IDENTITY_COLS + ["CA", "Exam", "Final Score"]

# Acceptable "Points Possible" spreads when label isn't present
# (CA sums to 40; Exam is 60)
VALID_POINTS_SETS = [
    [10, 10, 20, 60],
    [20, 20, 60],
    [40, 60],
]


# -----------------------------
# LOGGING
# -----------------------------
def setup_logger(log_level: str = "INFO") -> logging.Logger:
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"gradebook_{timestamp}.log")

    logger = logging.getLogger("gradebook_consolidator")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=5)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.info("Logging initialized | Log file: %s", log_file)
    return logger


# -----------------------------
# HELPERS
# -----------------------------
def to_number(x) -> float:
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip()
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def find_points_possible_row(meta: pd.DataFrame, search_rows: int = 4) -> Optional[int]:
    """Return 0-based row index if 'Points Possible' is found in first rows 1..search_rows, else None."""
    needle = "points possible"
    for r in range(min(search_rows, len(meta))):
        row_vals = meta.iloc[r].astype(str).str.strip().str.lower()
        if row_vals.str.contains(needle, na=False).any():
            return r
    return None


def infer_points_row_index(meta: pd.DataFrame, search_rows: int = 4) -> Optional[int]:
    """
    If 'Points Possible' label isn't found, infer which row (1..4) looks like the points row
    by checking for known patterns like:
      10 10 20 60, 20 20 60, 40 60
    and a fallback rule: contains 60 and others sum to 40.
    """
    max_r = min(search_rows, len(meta))
    valid_sets_sorted = [sorted(v) for v in VALID_POINTS_SETS]

    # Exact match first
    for r in range(max_r):
        nums = [to_number(v) for v in meta.iloc[r].tolist()]
        nums = [int(n) for n in nums if not np.isnan(n)]
        if not nums:
            continue
        if 60 not in nums:
            continue

        nums_sorted = sorted(nums)
        for target in valid_sets_sorted:
            if nums_sorted == target:
                return r

    # Weaker inference: row contains 60 and sum(other numeric points) == 40
    for r in range(max_r):
        nums = [to_number(v) for v in meta.iloc[r].tolist()]
        nums = [n for n in nums if not np.isnan(n)]
        if 60 not in nums:
            continue
        others = [n for n in nums if n != 60]
        if others and abs(sum(others) - 40.0) < 1e-6 and all(0 < n <= 40 for n in others):
            return r

    return None


def detect_columns_from_points_row(points_row: List[object]) -> Tuple[List[int], int]:
    """
    From a points row list, return (ca_idxs, exam_idx).
    Exam idx = points == 60
    CA idxs = numeric points != 60
    """
    points = [to_number(v) for v in points_row]
    exam_idx = None
    ca_idxs: List[int] = []

    for idx, p in enumerate(points):
        if np.isnan(p):
            continue
        if p == 60:
            exam_idx = idx
        else:
            ca_idxs.append(idx)

    if exam_idx is None:
        raise ValueError("No Exam column found (expected a 60 in the points row).")

    return ca_idxs, exam_idx


def cohort_folder_name(input_dir: str) -> str:
    return os.path.basename(os.path.normpath(input_dir))


def is_copy_of_file(filename: str) -> bool:
    return filename.strip().lower().startswith("copy of")


def is_grades_dash_file(filename: str) -> bool:
    # For this iteration: files start with "Grades -"
    return filename.strip().lower().startswith("grades -")


def sheet_is_grades_only(sheet_name: str) -> bool:
    return str(sheet_name).strip().lower() == "grades"


def sheet_is_valid_paren_sheet(sheet_name: str) -> bool:
    """
    Valid sheet:
    - Starts with "("
    - Ends with ")"
    - Does NOT end with ")1" or ")2"
    """
    s = str(sheet_name).strip()
    if not s.startswith("("):
        return False
    if s.endswith(")1") or s.endswith(")2"):
        return False
    return s.endswith(")")


def pick_best_sheet(sheet_names: List[str]) -> Optional[str]:
    """
    Sheet selection rules (this iteration):

    1) If a sheet named "NEW" exists (case-insensitive), use it.
    2) Else, pick a sheet that starts with "(" AND ends with ")"
       - ignore those that end with ")1" or ")2"
    3) Never use sheet named exactly "Grades"
    """
    # 1) NEW (case-insensitive)
    for s in sheet_names:
        if str(s).strip().lower() == "new":
            return s

    # 2) Valid '(' sheet ending with ')', excluding Grades
    for s in sheet_names:
        ss = str(s).strip()
        if sheet_is_grades_only(ss):
            continue
        if sheet_is_valid_paren_sheet(ss):
            return s

    return None


# -----------------------------
# MAIN
# -----------------------------
def consolidate_gradebooks(
    input_dir: str,
    output_path: str = "consolidated_gradebook.csv",
    skipped_report_path: str = "skipped_workbooks.csv",
    gradebook_name: str = "April 2025 Exams Grade Book",
    log_level: str = "INFO",
) -> pd.DataFrame:
    logger = setup_logger(log_level)

    all_xlsx = sorted(glob.glob(os.path.join(input_dir, "*.xlsx")))

    # Apply filename filters:
    # - ignore "Copy of ..."
    # - only include "Grades - ..."
    eligible = []
    for p in all_xlsx:
        fname = os.path.basename(p)
        if is_copy_of_file(fname):
            continue
        if not is_grades_dash_file(fname):
            continue
        eligible.append(p)

    if not eligible:
        raise FileNotFoundError("No eligible .xlsx files found in: {}".format(input_dir))

    cohort_name = cohort_folder_name(input_dir)

    logger.info("Starting consolidation")
    logger.info("Input directory: %s", input_dir)
    logger.info("All .xlsx found: %d | Eligible: %d", len(all_xlsx), len(eligible))
    logger.info("Gradebook: %s | Cohort Folder: %s", gradebook_name, cohort_name)

    all_rows: List[pd.DataFrame] = []
    skipped: List[Dict[str, str]] = []

    for i, path in enumerate(eligible, start=1):
        fname = os.path.basename(path)
        logger.info("[%d/%d] Processing: %s", i, len(eligible), fname)

        try:
            xls = pd.ExcelFile(path)
        except Exception as e:
            reason = "Failed to open workbook: {}".format(e)
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        chosen_sheet = pick_best_sheet(xls.sheet_names)
        if not chosen_sheet:
            reason = "No usable sheet found (need NEW or '(' sheet ending with ')' and not 'Grades'; skip ')1' ')2')"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        logger.info("Using sheet: %s", chosen_sheet)

        try:
            # Read rows 1–4 for header + points detection/inference
            meta = pd.read_excel(
                path,
                sheet_name=chosen_sheet,
                header=None,
                nrows=4,
                dtype=object,
                engine="openpyxl",
            )

            header_row = meta.iloc[0].tolist()

            # Points row: label first, else infer
            pp_row_idx = find_points_possible_row(meta, search_rows=4)
            inferred = False
            if pp_row_idx is None:
                pp_row_idx = infer_points_row_index(meta, search_rows=4)
                inferred = True

            if pp_row_idx is None:
                raise ValueError("Could not find or infer Points Possible row within rows 1–4.")

            points_row = meta.iloc[pp_row_idx].tolist()
            logger.info(
                "Points row at row %d (1-based %d)%s",
                pp_row_idx,
                pp_row_idx + 1,
                " [INFERRED]" if inferred else "",
            )

            # Map headers to indices (identity exact match)
            col_index = {}
            for idx, h in enumerate(header_row):
                if pd.isna(h):
                    continue
                hs = str(h).strip()
                if hs:
                    col_index[hs] = idx

            missing = [c for c in IDENTITY_COLS if c not in col_index]
            if missing:
                raise ValueError("Missing identity columns {}".format(missing))

            identity_idxs = [col_index[c] for c in IDENTITY_COLS]

            # Final Score column (header starts with "Final Score")
            final_score_idx = None
            for idx, h in enumerate(header_row):
                if pd.isna(h):
                    continue
                hs = str(h).strip()
                if hs.startswith("Final Score"):
                    final_score_idx = idx
                    break
            if final_score_idx is None:
                raise ValueError("No column header starts with 'Final Score'")

            # CA + Exam columns from points row
            ca_idxs, exam_idx = detect_columns_from_points_row(points_row)

            logger.info(
                "Detected — CA cols: %d | Exam idx: %d | Final Score idx: %d",
                len(ca_idxs),
                exam_idx,
                final_score_idx,
            )

            # Read full sheet raw; student data starts after points row
            full = pd.read_excel(
                path,
                sheet_name=chosen_sheet,
                header=None,
                dtype=object,
                engine="openpyxl",
            )

            data = full.iloc[pp_row_idx + 1:].dropna(how="all").reset_index(drop=True)
            if data.empty:
                reason = "No student rows found after header"
                logger.warning("Skipping %s — %s", fname, reason)
                skipped.append({"File Name": fname, "Reason": reason})
                continue

            out = pd.DataFrame(index=data.index)

            # Metadata
            out["Gradebook"] = gradebook_name
            out["Cohort Folder"] = cohort_name
            out["File Name"] = fname
            out["Sheet Name"] = chosen_sheet

            # Identity columns
            for col_name, col_idx in zip(IDENTITY_COLS, identity_idxs):
                out[col_name] = data.iloc[:, col_idx].astype(object)

            # CA
            if ca_idxs:
                ca_numeric = pd.concat(
                    [pd.to_numeric(data.iloc[:, idx], errors="coerce") for idx in ca_idxs],
                    axis=1,
                )
                out["CA"] = ca_numeric.sum(axis=1, min_count=1)
            else:
                out["CA"] = np.nan

            # Exam + Final Score
            out["Exam"] = pd.to_numeric(data.iloc[:, exam_idx], errors="coerce")
            out["Final Score"] = pd.to_numeric(data.iloc[:, final_score_idx], errors="coerce")

            out = out[OUTPUT_COLS]
            out = out.dropna(subset=["Student", "ID"], how="all")

            logger.info("Extracted rows: %d", len(out))
            all_rows.append(out)

        except Exception as e:
            reason = "Processing error: {}".format(e)
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

    # Write skipped report
    if skipped:
        skipped_df = pd.DataFrame(skipped).drop_duplicates()
        skipped_df.to_csv(skipped_report_path, index=False)
        logger.warning("Skipped report written: %s (%d files)", skipped_report_path, len(skipped_df))
    else:
        logger.info("No workbooks were skipped.")

    if not all_rows:
        raise ValueError("No valid student rows extracted across all processed files.")

    consolidated = pd.concat(all_rows, ignore_index=True)
    consolidated.to_csv(output_path, index=False)

    logger.info("✅ Consolidation complete. Output rows: %d | Output: %s", len(consolidated), output_path)
    return consolidated


if __name__ == "__main__":
    INPUT_DIR = r"/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/August 2024 Exams Grade book"

    consolidate_gradebooks(
        input_dir=INPUT_DIR,
        output_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/August 2024 Exams Grade book/consolidated_gradebook.csv",
        skipped_report_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/August 2024 Exams Grade book/skipped_workbooks.csv",
        gradebook_name="August 2024 Exams Grade Book",
        log_level="INFO",
    )