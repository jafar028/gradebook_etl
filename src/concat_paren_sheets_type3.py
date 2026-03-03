import os
import glob
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional, List, Dict

import pandas as pd
import numpy as np

# New identity columns (must be preserved exactly and appear first)
IDENTITY_COLS = [
    "First name",
    "Last name",
    "ID number",
    "Institution",
    "Department",
    "SIS Login ID",
]

# Metadata + output columns
META_COLS = ["Gradebook", "Cohort Folder", "File Name"]
OUTPUT_COLS = META_COLS + IDENTITY_COLS + ["CA", "Examination", "Final Score"]


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------
def setup_logger(log_level: str = "INFO") -> logging.Logger:
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"gradebook_{timestamp}.log")

    logger = logging.getLogger("gradebook_consolidator_v2")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=5)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    logger.info("Logging initialized | Log file: %s", log_file)
    return logger


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
def cohort_folder_name(input_dir: str) -> str:
    return os.path.basename(os.path.normpath(input_dir))


def is_copy_of_file(filename: str) -> bool:
    return filename.strip().lower().startswith("copy of")


def canonical(s) -> str:
    return str(s).strip().lower() if s is not None else ""


def pick_best_sheet(sheet_names: List[str]) -> Optional[str]:
    """
    Sheet selection preference:

    1) If "NEW" exists (case-insensitive), use it.
    2) Else, if any sheet starts with "(" (and is not the sheet named "Grades"), use the first one.
    3) Else, if workbook has "Grades" and other sheets, use any other sheet (not "Grades").
    4) Else, if no other option, return None.

    Note: The sheet *named* exactly "Grades" must not be used.
    """
    # 1) NEW (case-insensitive)
    for s in sheet_names:
        if canonical(s) == "new":
            return s

    # 2) First "(" sheet that isn't "Grades"
    for s in sheet_names:
        if canonical(s) == "grades":
            continue
        if str(s).strip().startswith("("):
            return s

    # 3) Any non-"Grades" sheet
    for s in sheet_names:
        if canonical(s) != "grades":
            return s

    return None


def find_required_columns(headers: List[str], required: List[str]) -> Dict[str, int]:
    """Exact-match required columns; returns mapping col_name -> index."""
    idx = {}
    for i, h in enumerate(headers):
        if h is None or (isinstance(h, float) and np.isnan(h)):
            continue
        hs = str(h).strip()
        if hs:
            idx[hs] = i

    missing = [c for c in required if c not in idx]
    if missing:
        raise ValueError(f"Missing required identity columns: {missing}")
    return {c: idx[c] for c in required}


def find_final_score_col(headers: List[str]) -> int:
    """
    Final Score is the last column, but we also enforce that it starts with 'Final Score'
    per your constraint that 'Final Score' remains the same.
    """
    # pick the right-most non-empty header
    last_idx = None
    for i in reversed(range(len(headers))):
        h = headers[i]
        if h is None or (isinstance(h, float) and np.isnan(h)):
            continue
        if str(h).strip() != "":
            last_idx = i
            break

    if last_idx is None:
        raise ValueError("Could not determine last (Final Score) column—header row looks empty.")

    h_last = str(headers[last_idx]).strip()
    if not h_last.startswith("Final Score"):
        raise ValueError(f"Last column is '{h_last}', expected it to start with 'Final Score'.")

    return last_idx


def find_exam_col(headers: List[str], final_score_idx: int) -> int:
    """
    The column immediately before Final Score contains 'Examination' or 'Seminar' (case-insensitive).
    We canonically match it, but regardless, the output column is named 'Examination'.
    """
    exam_idx = final_score_idx - 1
    if exam_idx < 0:
        raise ValueError("Final Score is the first column; cannot locate Examination/Seminar column.")

    h = str(headers[exam_idx]).strip()
    h_can = canonical(h)
    if ("examination" not in h_can) and ("seminar" not in h_can):
        raise ValueError(
            f"Expected column before Final Score to contain 'Examination' or 'Seminar', got '{h}'."
        )
    return exam_idx


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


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

    logger.info("Starting consolidation (header = row 1 only)")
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
            reason = "No usable sheet found (NEW / '(' / any non-'Grades' sheet)"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        if canonical(sheet) == "grades":
            reason = "Chosen sheet resolved to 'Grades' which is not allowed"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        logger.info("Using sheet: %s", sheet)

        try:
            # Read full sheet with HEADER = row 1 only
            df = pd.read_excel(
                path,
                sheet_name=sheet,
                header=0,
                dtype=object,
                engine="openpyxl",
            )
            df = df.dropna(how="all")
            if df.empty:
                reason = "Sheet has no rows"
                logger.warning("Skipping %s — %s", fname, reason)
                skipped.append({"File Name": fname, "Reason": reason})
                continue

            headers = list(df.columns)

            # Identity columns (exact)
            id_map = find_required_columns(headers, IDENTITY_COLS)

            # Final Score is last column (must start with "Final Score")
            final_score_idx = find_final_score_col(headers)

            # Examination/Seminar col is immediately before Final Score
            exam_idx = find_exam_col(headers, final_score_idx)

            # CA = sum of all other score columns (excluding identity, exam, final score)
            identity_idxs = set(id_map.values())
            excluded = set(identity_idxs) | {exam_idx, final_score_idx}

            ca_candidate_idxs = [j for j in range(len(headers)) if j not in excluded]

            logger.info(
                "Detected indices — Identity: %d cols | CA candidates: %d | Exam idx: %d | Final Score idx: %d",
                len(identity_idxs), len(ca_candidate_idxs), exam_idx, final_score_idx
            )

            out = pd.DataFrame(index=df.index)

            # Metadata
            out["Gradebook"] = gradebook_name
            out["Cohort Folder"] = cohort_name
            out["File Name"] = fname

            # Identity columns in required order
            for col_name in IDENTITY_COLS:
                out[col_name] = df.iloc[:, id_map[col_name]].astype(object)

            # CA
            if ca_candidate_idxs:
                ca_numeric = pd.concat(
                    [safe_numeric(df.iloc[:, j]) for j in ca_candidate_idxs],
                    axis=1
                )
                out["CA"] = ca_numeric.sum(axis=1, min_count=1)
            else:
                out["CA"] = np.nan

            # Examination (from the exam_idx; regardless of header being "Seminar" or "Examination")
            out["Examination"] = safe_numeric(df.iloc[:, exam_idx])

            # Final Score
            out["Final Score"] = safe_numeric(df.iloc[:, final_score_idx])

            out = out[OUTPUT_COLS]

            # Drop trailing blanks: no First name AND no ID number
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
    INPUT_DIR = r"/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/December 2025 Exam Grade Book/KOLA"

    consolidate_gradebooks(
        input_dir=INPUT_DIR,
        output_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/December 2025 Exam Grade Book/KOLA/consolidated_gradebook.csv",
        skipped_report_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/December 2025 Exam Grade Book/KOLA/skipped_workbooks.csv",
        gradebook_name="December 2025 Exam Grade Book",
        log_level="INFO",
    )