import csv
import pandas as pd
from pathlib import Path

ERROR_MARKER = "[ERROR"

def load_csv_safely(file_path):
    """Load CSV with proper handling of quoted fields with newlines"""
    try:
        # Try with different engines and quoting options
        return pd.read_csv(file_path, engine='python', quoting=1)
    except Exception:
        try:
            return pd.read_csv(file_path, engine='c', quoting=1)
        except Exception:
            # Last resort: read manually
            return read_csv_manually(file_path)

def read_csv_manually(file_path):
    """Manual CSV reading for problematic files (handles quoted fields spanning lines)"""
    with open(file_path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return pd.DataFrame()
        rows = [row for row in reader if len(row) == len(header)]
    return pd.DataFrame(rows, columns=header)

def load_training_data(file_path):
    """Load refinement outputs and keep only rows usable for training/evaluation.

    Drops rows with missing or empty answers, rows where a Gemini call failed
    ("[ERROR..." placeholders), and rows whose label is not 0/1.
    """
    df = load_csv_safely(file_path)
    required = ['original_answer', 'revised_answer', 'needs_improvement']
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{file_path} is missing columns: {missing}")

    df = df.dropna(subset=required)
    for col in ['original_answer', 'revised_answer', 'feedback']:
        if col in df.columns:
            df[col] = df[col].fillna('').astype(str)
    df = df[df['original_answer'].str.strip().astype(bool)]
    df = df[df['revised_answer'].str.strip().astype(bool)]

    text_cols = [col for col in ['original_answer', 'feedback', 'revised_answer'] if col in df.columns]
    has_error = df[text_cols].apply(lambda col: col.str.startswith(ERROR_MARKER)).any(axis=1)
    df = df[~has_error]

    df['needs_improvement'] = pd.to_numeric(df['needs_improvement'], errors='coerce')
    df = df[df['needs_improvement'].isin([0, 1])]
    df['needs_improvement'] = df['needs_improvement'].astype(int)
    return df.reset_index(drop=True)

def load_all_results(logs_dir):
    """Load all result files from logs directory"""
    results = {}

    files_to_load = [
        "test_refine_outputs.csv",
        "evaluated_outputs.csv",
    ]

    for file in files_to_load:
        file_path = Path(logs_dir) / file
        if file_path.exists():
            try:
                results[file.replace('.csv', '')] = load_csv_safely(file_path)
                print(f"✅ Loaded {file}")
            except Exception as e:
                print(f"⚠️  Could not load {file}: {str(e)}")
        else:
            print(f"⚠️  {file} not found")

    return results
