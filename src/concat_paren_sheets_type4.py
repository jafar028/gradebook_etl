import os
import glob
import re
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional, List, Dict, Tuple

import pandas as pd
import numpy as np

IDENTITY_COLS = [
    "Student",
    "ID",
    "SIS User ID",
    "SIS Login ID",
    "Integration ID",
    "Section",
]

META_COLS = ["Gradebook", "Cohort Folder", "File Name"]
OUTPUT_COLS = META_COLS + IDENTITY_COLS + ["CA", "Exam", "Final Score"]

# Acceptable "Points Possible" patterns when the label isn't present
# (CA sums to 40; Exam is 60)
VALID_POINTS_SETS = [
    [10, 10, 20, 60],
    [20, 20, 60],
    [40, 60],
]


# ---------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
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
    """Return 0-based row index if 'Points Possible' is found in first 1..search_rows, else None."""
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
    """
    max_r = min(search_rows, len(meta))
    valid_sets_sorted = [sorted(v) for v in VALID_POINTS_SETS]

    for r in range(max_r):
        nums = [to_number(v) for v in meta.iloc[r].tolist()]
        nums = [int(n) for n in nums if not np.isnan(n)]
        if not nums:
            continue

        # quick filter: must contain 60
        if 60 not in nums:
            continue

        # Match against any known valid set (order-independent) as a subset of row numbers
        # Example: row may contain extra non-assessment numbers; we prefer exact match.
        nums_sorted = sorted(nums)

        for target in valid_sets_sorted:
            if nums_sorted == target:
                return r

    # If no exact match, try a weaker inference:
    # pick a row that contains 60 and (sum of other numbers == 40) AND looks like small assessment points
    for r in range(max_r):
        nums = [to_number(v) for v in meta.iloc[r].tolist()]
        nums = [n for n in nums if not np.isnan(n)]
        if 60 not in nums:
            continue
        others = [n for n in nums if n != 60]
        if others and abs(sum(others) - 40.0) < 1e-6:
            # ensure the "others" are plausible assessment points
            if all(0 < n <= 40 for n in others):
                return r

    return None


def cohort_folder_name(input_dir: str) -> str:
    return os.path.basename(os.path.normpath(input_dir))


def is_copy_of_file(filename: str) -> bool:
    return filename.strip().lower().startswith("copy of")


def is_grades_dash_file(filename: str) -> bool:
    # For this iteration: only process files starting with "Grades -"
    return filename.strip().lower().startswith("grades -")


def sheet_is_grades_only(sheet_name: str) -> bool:
    return str(sheet_name).strip().lower() == "grades"


def sheet_is_paren_end_paren_1(sheet_name: str) -> bool:
    """
    Skip if sheet starts with '(' and ends with ')1' e.g. '(Course Name)1'
    """
    s = str(sheet_name).strip()
    return s.startswith("(") and s.endswith(")1")


def pick_best_sheet(sheet_names: List[str]) -> Optional[str]:
    """
    Sheet selection rules (this iteration):

    1) If a sheet named "NEW" exists (case-insensitive), use it.
       - But do not use it if it's literally named "Grades" (won't happen typically, but keep consistent).
    2) Else, pick a sheet starting with "(" AND NOT ending with ")1"
       - Also skip sheet named exactly "Grades"
    3) Else, no usable sheet.
    """
    # 1) NEW (case-insensitive)
    for s in sheet_names:
        ss = str(s).strip()
        if ss.lower() == "new" and not sheet_is_grades_only(ss):
            return s

    # 2) Sheets starting with "(" but skip "(...)1" and skip "Grades"
    for s in sheet_names:
        ss = str(s).strip()
        if sheet_is_grades_only(ss):
            continue
        if ss.startswith("(") and not sheet_is_paren_end_paren_1(ss):
            return s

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
        raise ValueError("No Exam column found (expected a 60 in the inferred points row).")

    return ca_idxs, exam_idx


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def consolidate_gradebooks(
    input_dir: str,
    output_path: str = "consolidated_gradebook.csv",
    skipped_report_path: str = "skipped_workbooks.csv",
    gradebook_name: str = "April 2025 Exams Grade Book",
    log_level: str = "INFO",
) -> pd.DataFrame:
    logger = setup_logger(log_level)

    all_xlsx = sorted(glob.glob(os.path.join(input_dir, "*.xlsx")))

    # Ignore "Copy of ..." and enforce this iteration's filename rule: starts with "Grades -"
    eligible = []
    for p in all_xlsx:
        fname = os.path.basename(p)
        if is_copy_of_file(fname):
            continue
        if not is_grades_dash_file(fname):
            continue
        eligible.append(p)

    if not eligible:
        raise FileNotFoundError(f"No eligible .xlsx files found in: {input_dir}")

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
            reason = f"Failed to open workbook: {e}"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        chosen_sheet = pick_best_sheet(xls.sheet_names)
        if not chosen_sheet:
            reason = "No usable sheet found (need NEW or '(' sheet not ending with ')1', and not 'Grades')"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        logger.info("Using sheet: %s", chosen_sheet)

        try:
            # Read rows 1–4 (top 4) for header + points detection/inference
            meta = pd.read_excel(
                path,
                sheet_name=chosen_sheet,
                header=None,
                nrows=4,
                dtype=object,
                engine="openpyxl",
            )

            header_row = meta.iloc[0].tolist()

            # Points Possible row: try label first, else infer via patterns
            pp_row_idx = find_points_possible_row(meta, search_rows=4)
            inferred = False
            if pp_row_idx is None:
                pp_row_idx = infer_points_row_index(meta, search_rows=4)
                inferred = True

            if pp_row_idx is None:
                raise ValueError("Could not find or infer Points Possible row within rows 1–4.")

            points_row = meta.iloc[pp_row_idx].tolist()
            logger.info("Points row detected at row %d (1-based %d)%s",
                        pp_row_idx, pp_row_idx + 1, " [INFERRED]" if inferred else "")

            # Map header names -> indices (identity exact)
            col_index = {}
            for idx, h in enumerate(header_row):
                if pd.isna(h):
                    continue
                hs = str(h).strip()
                if hs:
                    col_index[hs] = idx

            missing = [c for c in IDENTITY_COLS if c not in col_index]
            if missing:
                raise ValueError(f"Missing identity columns {missing}")

            identity_idxs = [col_index[c] for c in IDENTITY_COLS]

            # Final Score column: header starts with "Final Score"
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

            # CA and Exam columns based on points row
            ca_idxs, exam_idx = detect_columns_from_points_row(points_row)

            logger.info(
                "Detected — CA cols: %d | Exam idx: %d | Final Score idx: %d",
                len(ca_idxs), exam_idx, final_score_idx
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

            # Identity columns
            for col_name, col_idx in zip(IDENTITY_COLS, identity_idxs):
                out[col_name] = data.iloc[:, col_idx].astype(object)

            # CA sum
            if ca_idxs:
                ca_numeric = pd.concat(
                    [pd.to_numeric(data.iloc[:, idx], errors="coerce") for idx in ca_idxs],
                    axis=1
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
            reason = f"Processing error: {e}"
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
    INPUT_DIR = r"/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/April 2024 Exams Grade book"

    consolidate_gradebooks(
        input_dir=INPUT_DIR,
        output_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/April 2024 Exams Grade book/consolidated_gradebook.csv",
        skipped_report_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/April 2024 Exams Grade book/skipped_workbooks.csv",
        gradebook_name="April 2024 Exams Grade book",
        log_level="INFO",
    )