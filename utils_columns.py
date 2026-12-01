# -*- coding: utf-8 -*-
"""Utility helpers for locating TWSE/TPEX column names robustly."""
from typing import Iterable, Optional
import pandas as pd


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame column names."""
    df = df.copy()
    cols = df.columns
    if isinstance(cols, pd.MultiIndex):
        new_cols = []
        for col in cols:
            parts = [str(x).strip() for x in col if x is not None and str(x).strip() != ""]
            new_cols.append("".join(parts))
        df.columns = new_cols
    else:
        df.columns = [str(c).strip() for c in cols]
    return df


def find_col_any(
    df: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
    exclude: Iterable[str] = (),
) -> Optional[str]:
    """Return the first matching column name.

    1. 優先做完全相符比對（避免 '自營商買賣超股數' 誤中 '外資自營商買賣超股數'）。
    2. 再做子字串包含比對，並跳過含 exclude 關鍵字的欄位。
    """
    cols = [str(c).strip() for c in df.columns]
    excludes = list(exclude)

    def is_excluded(col_name: str) -> bool:
        return any(ex in col_name for ex in excludes)

    for kw in candidates:
        for c in cols:
            if not is_excluded(c) and c == kw:
                return c

    for kw in candidates:
        for c in cols:
            if not is_excluded(c) and kw in c:
                return c

    if required:
        raise KeyError(f"找不到欄位，候選關鍵字={list(candidates)}, 實際欄位={cols}")
    return None
