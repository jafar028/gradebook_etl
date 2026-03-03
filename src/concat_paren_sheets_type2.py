import os
import glob
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional, List, Dict

import pandas as pd
import numpy as np

# New identity columns (must appear first, exactly as listed)
IDENTITY_COLS = [
    "First name",
    "Last name",
    "ID number",
    "Institution",
    "Department",
    "SIS Login ID",
]

META_COLS = ["Gradebook", "Cohort Folder", "File Name"]
OUTPUT_COLS = META_COLS + IDENTITY_COLS + ["CA", "Examination", "Final Score"]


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


def canonical(s) -> str:
    """Canonicalize strings for matching (case-insensitive, trimmed, collapsed spaces)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return " ".join(str(s).strip().lower().split())


def cohort_folder_name(input_dir: str) -> str:
    return os.path.basename(os.path.normpath(input_dir))


def is_copy_of_file(filename: str) -> bool:
    return filename.strip().lower().startswith("copy of")


def pick_best_sheet(sheet_names: List[str]) -> Optional[str]:
    """
    Preference:
    1) If sheet named 'NEW' exists (case-insensitive), use it.
    2) Else, use a sheet starting with '(' if present.
    3) If workbook contains 'Grades' and other sheets, use ANY other sheet (not 'Grades').
       (Also applies as general fallback.)
    """
    # 1) NEW (case-insensitive)
    for s in sheet_names:
        if canonical(s) == "new":
            return s

    # 2) Starts with "("
    for s in sheet_names:
        ss = str(s).strip()
        if ss.startswith("("):
            return s

    # 3) Fallback: any sheet that isn't exactly "Grades"
    for s in sheet_names:
        if canonical(s) != "grades":
            return s

    return None


def find_final_score_column(headers: List[object]) -> int:
    """
    Final Score is the last column, but we still locate it by header startswith "Final Score"
    for safety (as you requested earlier).
    """
    for idx, h in enumerate(headers):
        hs = str(h).strip() if pd.notna(h) else ""
        if hs.startswith("Final Score"):
            return idx

    # If not found by name, assume last non-empty header column
    non_empty = [i for i, h in enumerate(headers) if pd.notna(h) and str(h).strip() != ""]
    if not non_empty:
        raise ValueError("Could not determine Final Score column (no headers).")
    return non_empty[-1]


def find_examination_column(headers: List[object], final_score_idx: int) -> int:
    """
    The column immediately before Final Score contains 'Examination' or 'Seminar'.
    Canonically match it. Regardless of which is present, output column name is 'Examination'.
    """
    if final_score_idx <= 0:
        raise ValueError("Final Score column is at index 0; cannot locate preceding Examination/Seminar column.")

    idx = final_score_idx - 1
    h = headers[idx]
    hcan = canonical(h)

    # must contain either keyword in that preceding column header
    if ("examination" not in hcan) and ("seminar" not in hcan):
        raise ValueError(
            f"Expected 'Examination' or 'Seminar' in the column before Final Score, "
            f"but got header '{h}'."
        )
    return idx


def validate_identity_headers(headers: List[object]) -> Dict[str, int]:
    """
    Identity columns are expected to exist, exact names per spec.
    Return mapping name -> index.
    """
    index = {}
    for i, h in enumerate(headers):
        if pd.isna(h):
            continue
        hs = str(h).strip()
        if hs:
            index[hs] = i

    missing = [c for c in IDENTITY_COLS if c not in index]
    if missing:
        raise ValueError(f"Missing identity columns: {missing}")
    return index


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
    xlsx_files = [p for p in all_xlsx if not is_copy_of_file(os.path.basename(p))]

    if not xlsx_files:
        raise FileNotFoundError(f"No eligible .xlsx files found in: {input_dir}")

    cohort_name = cohort_folder_name(input_dir)

    logger.info("Starting consolidation")
    logger.info("Input directory: %s", input_dir)
    logger.info("All .xlsx found: %d | Eligible after filtering: %d", len(all_xlsx), len(xlsx_files))
    logger.info("Gradebook: %s | Cohort Folder: %s", gradebook_name, cohort_name)

    all_rows: List[pd.DataFrame] = []
    skipped: List[Dict[str, str]] = []

    for i, path in enumerate(xlsx_files, start=1):
        fname = os.path.basename(path)
        logger.info("[%d/%d] Processing: %s", i, len(xlsx_files), fname)

        try:
            xls = pd.ExcelFile(path)
        except Exception as e:
            reason = f"Failed to open workbook: {e}"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        sheet = pick_best_sheet(xls.sheet_names)
        if not sheet:
            reason = "No usable sheet found"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        logger.info("Using sheet: %s", sheet)

        try:
            # Header is only line 1
            df = pd.read_excel(
                path,
                sheet_name=sheet,
                header=0,
                dtype=object,
                engine="openpyxl",
            )

            # Drop completely empty rows
            df = df.dropna(how="all").reset_index(drop=True)
            if df.empty:
                reason = "Sheet is empty after removing blank rows"
                logger.warning("Skipping %s — %s", fname, reason)
                skipped.append({"File Name": fname, "Reason": reason})
                continue

            headers = list(df.columns)

            # Identity mapping (exact required headers)
            id_map = validate_identity_headers(headers)
            identity_idxs = [id_map[c] for c in IDENTITY_COLS]

            # Final Score column (still located by startswith, otherwise last non-empty)
            final_score_idx = find_final_score_column(headers)

            # Column before Final Score must be Examination or Seminar; output name must be "Examination"
            exam_idx = find_examination_column(headers, final_score_idx)

            # CA columns = all other score columns excluding identity columns, exam_idx, final_score_idx
            excluded = set(identity_idxs + [exam_idx, final_score_idx])

            score_cols = [j for j in range(len(headers)) if j not in excluded]

            logger.info(
                "Detected columns — Identity: %d | CA cols: %d | Examination idx: %d | Final Score idx: %d",
                len(identity_idxs), len(score_cols), exam_idx, final_score_idx
            )

            out = pd.DataFrame(index=df.index)

            # Metadata
            out["Gradebook"] = gradebook_name
            out["Cohort Folder"] = cohort_name
            out["File Name"] = fname

            # Identity columns (preserve names exactly)
            for col_name, col_idx in zip(IDENTITY_COLS, identity_idxs):
                out[col_name] = df.iloc[:, col_idx].astype(object)

            # CA: sum all other score columns (if any)
            if score_cols:
                ca_numeric = pd.concat(
                    [pd.to_numeric(df.iloc[:, j], errors="coerce") for j in score_cols],
                    axis=1,
                )
                out["CA"] = ca_numeric.sum(axis=1, min_count=1)
            else:
                out["CA"] = np.nan

            # Examination: from the column before Final Score (Examination or Seminar)
            out["Examination"] = pd.to_numeric(df.iloc[:, exam_idx], errors="coerce")

            # Final Score: header starts with Final Score (or fallback last)
            out["Final Score"] = pd.to_numeric(df.iloc[:, final_score_idx], errors="coerce")

            # Keep required order
            out = out[OUTPUT_COLS]

            # Drop obvious trailing blanks (no First name and no ID number)
            out = out.dropna(subset=["First name", "ID number"], how="all")

            logger.info("Extracted rows: %d", len(out))
            all_rows.append(out)

        except Exception as e:
            reason = f"Processing error: {e}"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

    # Skipped report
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