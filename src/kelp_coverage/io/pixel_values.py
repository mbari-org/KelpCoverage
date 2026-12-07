import os
from typing import TYPE_CHECKING, Dict, Optional, Tuple
if TYPE_CHECKING:
    pass


LabColor = Tuple[int, int, int]


def load_pixel_values(csv_path: str) -> Dict[str, LabColor]:
    assert csv_path.endswith(".csv"), "pixel data must be a .csv file"
    import pandas as pd
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    assert {"location", "L", "A", "B"} <= set(df.columns), f"{csv_path} must have location,L,A,B columns"
    return {row["location"]: (int(row["L"]), int(row["A"]), int(row["B"])) for _, row in df.iterrows()}


def save_pixel_values(loc_to_pixel: Optional[Dict[str, Optional[LabColor]]], csv_path: str) -> None:
    assert loc_to_pixel is None or isinstance(loc_to_pixel, dict), "loc_to_pixel must be a dict"
    import pandas as pd
    assert csv_path.endswith(".csv"), "csv_path must be a .csv file"
    rows = [{"location": loc, "L": p[0], "A": p[1], "B": p[2]} for loc, p in (loc_to_pixel or {}).items() if p]
    if not rows:
        return
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Pixel values saved to {csv_path}")
