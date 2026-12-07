import re

import pandas as pd

SECTION_RE = re.compile(r"(\d{4})/(\d{2})/(.+)")


def prepare_tator_csv(df: pd.DataFrame, site: str) -> pd.DataFrame:
    assert {"$name", "$section_name"} <= set(df.columns), "CSV must have $name and $section_name columns"
    assert site, "site must be non-empty"
    filtered = df[df["$section_name"].str.contains(site, na=False, regex=False)].copy()
    match = filtered["$section_name"].str.extract(SECTION_RE)
    valid = match.notna().all(axis=1)
    skipped = int((~valid).sum())
    if skipped:
        print(f"Skipped {skipped} rows with unrecognised $section_name")
    filtered, match = filtered[valid], match[valid]
    filtered["$name"] = match[2] + "_" + match[0] + match[1] + "_" + filtered["$name"]
    return filtered


def prepare_tator_csv_file(export_csv: str, site: str, output_csv: str) -> int:
    assert export_csv != output_csv, "output must not overwrite the export"
    assert output_csv.endswith(".csv"), "output must be a .csv file"
    prepared = prepare_tator_csv(pd.read_csv(export_csv, low_memory=False), site)
    prepared.to_csv(output_csv, index=False)
    print(f"Wrote {len(prepared)} rows to {output_csv}")
    return len(prepared)
