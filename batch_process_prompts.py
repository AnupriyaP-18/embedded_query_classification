import os
import json
import datetime as dt
from typing import Any, Dict, List

import pandas as pd

# Ensure local imports work when run from project root
from activities import (
    query_classifier,
    location_mode_classifier,
    city_extractor,
)


def classify_prompt_from_excel(prompt: str, excel_classification: str) -> str:
    label = (excel_classification or "").strip().lower()

    def is_any(subs: list[str]) -> bool:
        return any(s in label for s in subs)

    # Restaurant: Nearby / Local
    if is_any(["nearby", "near me", "near-me", "local"]):
        return f"[Stub] Restaurant Recommendation (near_me) for: {prompt}"

    # Restaurant: City-based
    if "city" in label:
        cities = city_extractor.extract_cities(prompt)
        if cities:
            return f"[Stub] Restaurant Recommendation (city: {', '.join(cities)}) for: {prompt}"
        return f"[Stub] Restaurant Recommendation (city: unknown) for: {prompt}"

    # POI related
    if "poi" in label or "places to visit" in label or "things to do" in label:
        return f"[Stub] POI Related for: {prompt}"

    # Itineraries
    if "multi" in label and "itinerary" in label:
        return f"[Stub] Multi-Day Itinerary for: {prompt}"
    if "day" in label and "itinerary" in label:
        return f"[Stub] Day Itinerary for: {prompt}"

    # Default
    return f"[Stub] Other for: {prompt}"


def load_prompts(excel_path: str) -> pd.DataFrame:
    df = pd.read_excel(excel_path)
    # Expected columns: '#', 'Prompt', 'Classification', 'Reasoning'
    # Normalize column names casing/whitespace
    df.columns = [str(c).strip() for c in df.columns]

    if "Prompt" not in df.columns:
        raise ValueError("Expected a 'Prompt' column in the Excel file.")

    # Optional columns
    if "#" not in df.columns:
        df["#"] = range(1, len(df) + 1)
    if "Classification" not in df.columns:
        df["Classification"] = ""
    if "Reasoning" not in df.columns:
        df["Reasoning"] = ""

    # Drop rows with empty Prompt
    df = df[~df["Prompt"].astype(str).str.strip().eq("")].copy()
    return df


def process_excel(excel_path: str, output_dir: str = "results") -> str:
    os.makedirs(output_dir, exist_ok=True)

    df = load_prompts(excel_path)

    # Build output by duplicating original columns and appending one 'Output' column
    out_rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        user_prompt = str(row["Prompt"]).strip()
        excel_class = str(row.get("Classification", "")).strip()
        output_str = classify_prompt_from_excel(user_prompt, excel_class)

        base = {col: row[col] for col in df.columns if col in row}
        base["Output"] = output_str
        out_rows.append(base)

    out_df = pd.DataFrame(out_rows)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"prompts_results_{timestamp}.csv")
    xlsx_path = os.path.join(output_dir, f"prompts_results_{timestamp}.xlsx")

    out_df.to_csv(csv_path, index=False, encoding="utf-8")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="Results", index=False)

    return csv_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch process prompts from an Excel file")
    parser.add_argument("--excel", type=str, default=os.path.join(os.getcwd(), "Prompt Library.xlsx"), help="Path to the Excel file with prompts")
    parser.add_argument("--outdir", type=str, default="results", help="Directory to write output files")
    args = parser.parse_args()

    excel_path = args.excel
    if not os.path.exists(excel_path):
        raise SystemExit(
            f"Excel file not found at: {excel_path}. Place 'Prompt Library.xlsx' in the project root or pass the correct path with --excel."
        )

    output_csv = process_excel(excel_path, output_dir=args.outdir)
    print(f"Saved results to: {output_csv}") 