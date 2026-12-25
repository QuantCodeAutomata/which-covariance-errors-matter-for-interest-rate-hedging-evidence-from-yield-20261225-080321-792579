"""Daily zero-coupon yield changes of the Discount Bond Database curves.

The kernel-ridge curves used in Section 5.1 of the paper are distributed with the
authors' replication package (Zenodo record 25585940). The archive is downloaded
once into a cache outside the repository and checked against its MD5 checksum.
"""

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src import config


class DataError(RuntimeError):
    """A failed download, checksum, or schema check of the curve data."""


def tenor_columns() -> list[str]:
    """Column names of the ten maturity nodes."""
    return [f"{years}y" for years in config.MATURITIES]


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(cache_dir: str = config.DATA_CACHE_DIR) -> Path:
    """Download the replication archive (cached) and verify its MD5 checksum."""
    path = Path(cache_dir) / "replication_package.zip"
    if path.exists() and _md5(path) == config.DATA_MD5:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with requests.get(config.DATA_URL, stream=True, timeout=600) as response:
        if response.status_code != 200:
            raise DataError(f"Archive download failed: HTTP {response.status_code}")
        with partial.open("wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
    if _md5(partial) != config.DATA_MD5:
        raise DataError("Downloaded archive does not match the published checksum")
    partial.replace(path)
    return path


def validate_changes(frame: pd.DataFrame, market: str) -> None:
    """Check ordering, interval direction and completeness of a change table."""
    if frame.empty:
        raise DataError(f"{market}: no observations")
    if frame[tenor_columns()].isna().any().any():
        raise DataError(f"{market}: missing shocks")
    if not frame.date.is_monotonic_increasing or frame.date.duplicated().any():
        raise DataError(f"{market}: dates are not strictly increasing")
    if not (frame.previous_date < frame.date).all():
        raise DataError(f"{market}: interval opening does not precede its end")


def load_changes(market: str, cache_dir: str = config.DATA_CACHE_DIR) -> pd.DataFrame:
    """Yield changes in bp between adjacent publication dates for one market.

    Args:
        market: "US", "DE" or "JP".
        cache_dir: directory holding the downloaded archive.

    Returns:
        Frame with ``previous_date`` (opening of the interval), ``date`` (end)
        and one column per maturity ("1y".."10y"), restricted to the input window.
    """
    if market not in config.MARKETS:
        raise ValueError(f"Unknown market {market!r}")
    member = f"{config.DATA_MEMBER_DIR}/{market}_changes_bp.csv"
    with zipfile.ZipFile(download_archive(cache_dir)) as archive, archive.open(member) as handle:
        frame = pd.read_csv(handle, parse_dates=["previous_date", "date"])
    columns = ["previous_date", "date", *tenor_columns()]
    missing = set(columns) - set(frame.columns)
    if missing:
        raise DataError(f"{market}: missing columns {sorted(missing)}")
    frame = frame[columns]
    frame = frame[(frame.date >= config.INPUT_START) & (frame.date <= config.INPUT_END)]
    frame = frame.reset_index(drop=True)
    validate_changes(frame, market)
    return frame


def load_reference_scores(market: str, cache_dir: str = config.DATA_CACHE_DIR) -> pd.DataFrame:
    """Authors' published monthly validation scores and hedge positions of one market.

    Columns: month (decision number from zero), portfolio, model, the score columns and the positions h2, h5, h10.
    """
    with zipfile.ZipFile(download_archive(cache_dir)) as archive:
        with archive.open(config.REFERENCE_SCORES_MEMBER) as handle:
            frame = pd.read_csv(handle, compression="gzip")
    missing = {"market", "month", "portfolio", "model", "h2", "h5", "h10"} - set(frame.columns)
    if missing:
        raise DataError(f"Reference scores: missing columns {sorted(missing)}")
    frame = frame[frame.market == market]
    if frame.empty:
        raise DataError(f"{market}: no reference scores")
    return frame.reset_index(drop=True)
