import os
from typing import Any, Dict, Optional, Set, Tuple

import pandas as pd

from kelp_coverage.io.pixel_analysis import extract_location, find_representative_lab_color

TATOR_HOST = "https://drone.mbari.org"
LabColor = Optional[Tuple[int, int, int]]


def _make_api(tator_token: str) -> Any:
    import urllib3
    from tator.openapi import tator_openapi

    assert tator_token, "tator_token must be non-empty"
    # The MBARI Tator server uses a certificate that does not verify.
    urllib3.disable_warnings()
    cfg = tator_openapi.Configuration()
    cfg.host = TATOR_HOST
    cfg.verify_ssl = False
    cfg.api_key["Authorization"] = tator_token
    cfg.api_key_prefix["Authorization"] = "Token"
    api = tator_openapi.TatorApi(tator_openapi.ApiClient(cfg))
    assert api is not None
    return api


def _select_rows(group_df: pd.DataFrame, images: int, start_idx: Optional[int], end_idx: Optional[int]) -> pd.DataFrame:
    assert images == -1 or images > 0, "images must be -1 or positive"
    assert "$id" in group_df.columns, "metadata must have an '$id' column"
    group_df = group_df.sort_values(by="$id").reset_index(drop=True)
    start = start_idx if start_idx is not None else 0
    end = (end_idx + 1) if end_idx is not None else len(group_df)
    subset = group_df.iloc[start:end]
    if images == -1 or images >= len(subset):
        return subset
    return subset.sample(n=images, replace=False)


def _download_one(api: Any, media_id: int, out_path: str) -> bool:
    import tator

    assert media_id >= 0, "media_id must be non-negative"
    assert out_path, "out_path must be non-empty"
    try:
        media = api.get_media(media_id)
        for progress in tator.util.download_media(api, media, out_path):
            if progress % 50 == 0:
                print(f"  Progress: {progress}%")
    except Exception as ex:
        print(f"  ERROR downloading {os.path.basename(out_path)}: {ex}")
        return False
    return os.path.exists(out_path)


def _download_location(api: Any, rows: pd.DataFrame, location_path: str) -> None:
    assert os.path.isdir(location_path), f"not a directory: {location_path}"
    assert "$name" in rows.columns, "metadata must have a '$name' column"
    existing: Set[str] = set(os.listdir(location_path))
    for _, row in rows.iterrows():
        name = row["$name"]
        if name in existing:
            print(f"  Skipping {name}, already exists.")
            continue
        print(f"  Downloading {name} (ID: {row['$id']})")
        if _download_one(api, int(row["$id"]), os.path.join(location_path, name)):
            existing.add(name)


def download_images_and_get_pixels(
    file_path: str,
    tator_token: str,
    images_dir: str = "images",
    images_per_location: int = -1,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    visualize: bool = False,
) -> Optional[Dict[str, LabColor]]:
    assert images_per_location == -1 or images_per_location > 0, "images_per_location must be -1 or positive"
    assert os.path.isfile(file_path), f"Tator CSV not found: {file_path}"
    if not tator_token:
        print("Warning: No Tator token provided.")
        return None
    df = pd.read_csv(file_path, low_memory=False)
    df["location"] = df["$name"].apply(extract_location)
    api = _make_api(tator_token)

    loc_to_pixel: Dict[str, LabColor] = {}
    for location, group_df in df.dropna(subset=["location"]).groupby("location"):
        print(f"Processing location: {location}")
        site_part, date_part = str(location).rsplit("_", 1)
        location_path = os.path.join(images_dir, site_part, date_part)
        os.makedirs(location_path, exist_ok=True)
        _download_location(api, _select_rows(group_df, images_per_location, start_idx, end_idx), location_path)
        loc_to_pixel[str(location)] = find_representative_lab_color(location_path, visualize=visualize)
        print(f"  Representative pixel: {loc_to_pixel[str(location)]}")
    return loc_to_pixel
