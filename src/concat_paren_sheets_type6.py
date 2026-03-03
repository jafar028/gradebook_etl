import os
import glob
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional, List, Dict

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

# ✅ Added Sheet Name
META_COLS = ["Gradebook", "Cohort Folder", "File Name", "Sheet Name"]
OUTPUT_COLS = META_COLS + IDENTITY_COLS + ["CA", "Exam", "Final Score"]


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


def find_points_possible_row_by_text(meta: pd.DataFrame, search_rows: int = 4) -> int:
    """Find 0-based row index within `meta` containing 'Points Possible' within first search_rows rows."""
    needle = "points possible"
    for r in range(min(search_rows, len(meta))):
        row_vals = meta.iloc[r].astype(str).str.strip().str.lower()
        if row_vals.str.contains(needle, na=False).any():
            return r
    raise ValueError("Could not find 'Points Possible' text within rows 1–4.")


def infer_points_row_by_pattern(meta: pd.DataFrame, search_rows: int = 4) -> int:
    """
    If 'Points Possible' text is missing, infer which header row (1–4) contains:
      - a 60 (Exam)
      - and the other numeric values sum to 40 (CA total)
    """
    best_row = None

    for r in range(min(search_rows, len(meta))):
        row = meta.iloc[r].tolist()
        nums = [to_number(v) for v in row]
        nums = [n for n in nums if not np.isnan(n)]

        if not nums:
            continue

        has_60 = any(abs(n - 60.0) < 1e-9 for n in nums)
        if not has_60:
            continue

        ca_sum = sum(n for n in nums if abs(n - 60.0) >= 1e-9)
        if abs(ca_sum - 40.0) < 1e-6:
            best_row = r
            break

    if best_row is None:
        raise ValueError("Could not infer points row by pattern (need 60 plus CA sum=40) within rows 1–4.")

    return best_row


def cohort_folder_name(input_dir: str) -> str:
    return os.path.basename(os.path.normpath(input_dir))


def is_copy_of_file(filename: str) -> bool:
    return filename.strip().lower().startswith("copy of")


def _is_numbered_paren_sheet(name: str) -> bool:
    """
    True for sheets like '(Course)1', '(Course)2', '(Course)10', etc.
    """
    s = str(name).strip()
    return bool(s.startswith("(") and s.endswith(tuple(str(i) for i in range(10))) and ")" in s and s.rfind(")") < len(s) - 1)


def _is_clean_paren_sheet(name: str) -> bool:
    """
    True for sheets like '(Course)' (ends exactly with ')')
    """
    s = str(name).strip()
    return s.startswith("(") and s.endswith(")")


def pick_best_sheet(sheet_names: List[str], logger: Optional[logging.Logger] = None) -> Optional[str]:
    """
    Updated sheet selection rules:

    1) If sheet named 'NEW' exists (case-insensitive), use it.
    2) Else among sheets that start with '(' (excluding 'Grades'):
         - Prefer the one that ends exactly with ')'
         - If there are only numbered variants like ')1' ')2', fallback to one of them (log warning)
    3) If no usable sheet, return None.
    """
    # 1) NEW
    for s in sheet_names:
        if str(s).strip().lower() == "new":
            return s

    # Exclude "Grades"
    candidates = []
    for s in sheet_names:
        ss = str(s).strip()
        if ss.lower() == "grades":
            continue
        if ss.startswith("("):
            candidates.append(s)

    if not candidates:
        return None

    # 2a) Prefer clean "(...)"
    clean = [s for s in candidates if _is_clean_paren_sheet(s) and not _is_numbered_paren_sheet(s)]
    if clean:
        return clean[0]

    # 2b) Fallback to numbered "(...)1", "(...)2" if no clean exists
    numbered = [s for s in candidates if _is_numbered_paren_sheet(s)]
    if numbered:
        if logger:
            logger.warning(
                "No clean '(...)' sheet ending with ')'. Falling back to numbered sheet: %s",
                str(numbered[0]).strip(),
            )
        return numbered[0]

    return None


def detect_points_row(meta: pd.DataFrame, logger: logging.Logger) -> int:
    """
    Primary: find 'Points Possible' text within rows 1–4.
    Fallback: infer by pattern: contains 60 and other numeric values sum to 40.
    """
    try:
        r = find_points_possible_row_by_text(meta, search_rows=4)
        logger.info("Points row detected by text at header-row index: %d (1-based row: %d)", r, r + 1)
        return r
    except Exception as e:
        logger.warning("Points Possible text not found. Attempting pattern inference. (%s)", e)

    r = infer_points_row_by_pattern(meta, search_rows=4)
    logger.info("Points row inferred by pattern at header-row index: %d (1-based row: %d)", r, r + 1)
    return r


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

        chosen_sheet = pick_best_sheet(xls.sheet_names, logger=logger)
        if not chosen_sheet:
            reason = "No usable sheet found (need NEW or '(' sheet; excluding 'Grades')"
            logger.warning("Skipping %s — %s", fname, reason)
            skipped.append({"File Name": fname, "Reason": reason})
            continue

        logger.info("Using sheet: %s", chosen_sheet)

        try:
            meta = pd.read_excel(
                path,
                sheet_name=chosen_sheet,
                header=None,
                nrows=4,
                dtype=object,
                engine="openpyxl",
            )

            header_row = meta.iloc[0].tolist()

            pp_row_idx = detect_points_row(meta, logger)
            points_row = meta.iloc[pp_row_idx].tolist()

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

            # Final Score column (unchanged)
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

            # CA / Exam columns based on points row
            points = [to_number(v) for v in points_row]

            exam_idx = None
            ca_idxs = []
            for idx, p in enumerate(points):
                if np.isnan(p):
                    continue
                if abs(p - 60.0) < 1e-9:
                    exam_idx = idx
                else:
                    ca_idxs.append(idx)
            if exam_idx is None:
                raise ValueError("No Exam column found (60) in detected/inferred points row")

            logger.info(
                "Detected — CA cols: %d | Exam idx: %d | Final Score idx: %d",
                len(ca_idxs), exam_idx, final_score_idx
            )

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

            # ✅ Metadata includes Sheet Name now
            out["Gradebook"] = gradebook_name
            out["Cohort Folder"] = cohort_name
            out["File Name"] = fname
            out["Sheet Name"] = str(chosen_sheet)

            for col_name, col_idx in zip(IDENTITY_COLS, identity_idxs):
                out[col_name] = data.iloc[:, col_idx].astype(object)

            if ca_idxs:
                ca_numeric = pd.concat(
                    [pd.to_numeric(data.iloc[:, idx], errors="coerce") for idx in ca_idxs],
                    axis=1
                )
                out["CA"] = ca_numeric.sum(axis=1, min_count=1)
            else:
                out["CA"] = np.nan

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
        output_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/August 2024 Exams Grade book/consolidated_gradebook_2.csv",
        skipped_report_path="/Users/researchanddevelopment4/Documents/unifying_gradebook/drive-download-20260224T130230Z-1-001/August 2024 Exams Grade book/skipped_workbooks.csv",
        gradebook_name="August 2024 Exams Grade Book",
        log_level="INFO",
    )