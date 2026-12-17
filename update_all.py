# -*- coding: utf-8 -*-
"""Update & export Taiwan institutional (三大法人) holdings data.

功能重點：
- 自動抓 TWSE/TPEX 三大法人日交易 + 外資持股；
- 以 inst_baseline.csv 為基準點，校正投信 / 自營商持股；
- 計算三大法人持股比重；
- 計算多視窗變化：5 / 20 / 60 / 120 日；
- 輸出 ranking JSON + 每檔股票時序 JSON。
"""
import csv
import json
import math
import os
import sys
import time
from datetime import date, datetime, timedelta
from io import StringIO
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from utils_columns import find_col_any, normalize_columns

DATA_DIR = "data"
DOCS_DIR = os.path.join("docs", "data")
TIMESERIES_DIR = os.path.join(DOCS_DIR, "timeseries")
INST_BASELINE_PATH = os.path.join(DATA_DIR, "inst_baseline.csv")

WINDOWS = [5, 10, 20, 30, 60, 120]
FLOW_COLUMNS = ["date", "code", "name", "foreign_net", "trust_net", "dealer_net", "market"]
FOREIGN_COLUMNS = ["date", "code", "name", "market", "total_shares", "foreign_shares", "foreign_ratio"]
INIT_FETCH_DAYS = 60
BACKFILL_LOOKBACK_DAYS = 120

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}


# ---------- generic helpers ----------

def ensure_dirs():
    for p in (DATA_DIR, DOCS_DIR, TIMESERIES_DIR):
        os.makedirs(p, exist_ok=True)


def http_get_with_retry(
    url: str,
    params: dict,
    timeout: int = 40,
    retries: int = 3,
    pause: float = 1.5,
) -> requests.Response:
    """帶 User-Agent、節流與指數退避重試的 GET 請求。"""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            time.sleep(pause)
            resp = requests.get(
                url, params=params, headers=HTTP_HEADERS, timeout=timeout
            )
            resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            last_err = e
            if attempt < retries:
                time.sleep(3.0 * attempt)
    raise last_err


def get_taipei_today() -> date:
    tz = ZoneInfo("Asia/Taipei")
    return datetime.now(tz).date()


def is_weekend(d: date) -> bool:
    return d.weekday() >= 5  # 5=Sat, 6=Sun


def get_target_trade_date() -> date:
    """台北時間 16:30 後抓當天，16:30 前抓昨天；週末往前推到週五。"""
    now = datetime.now(ZoneInfo("Asia/Taipei"))
    target = now.date()
    if now.hour < 16 or (now.hour == 16 and now.minute < 30):
        target -= timedelta(days=1)
    while is_weekend(target):
        target -= timedelta(days=1)
    return target


def get_last_date_from_csv(path: str):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=["date"])
    if df.empty:
        return None
    return pd.to_datetime(df["date"]).dt.date.max()


def iter_trading_days(start: date, end: date):
    cur = start
    while cur <= end:
        if not is_weekend(cur):
            yield cur
        cur += timedelta(days=1)


def normalize_code_series(series: pd.Series) -> pd.Series:
    """統一股票代號為去除空白與異常字元之字串，保留缺值為 pd.NA。"""
    s = series.copy()
    valid = s.notna()
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    if valid.any():
        cleaned = (
            s.loc[valid]
            .astype(str)
            .str.replace("=", "", regex=False)
            .str.replace('"', "", regex=False)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )
        cleaned = cleaned.where(
            ~cleaned.isin({"", "nan", "NaN", "None", "<NA>"}), pd.NA
        )
        non_empty = cleaned.notna()
        cleaned.loc[non_empty] = cleaned.loc[non_empty].astype(str).str.zfill(4)
        out.loc[valid] = cleaned
    return out


def numeric_series(series: pd.Series, to_float: bool = False) -> pd.Series:
    s = series.astype(str)

    # 1. 去掉千分位
    s = s.str.replace(",", "", regex=False)

    # 2. 統一各種 minus / plus 符號
    s = (
        s.str.replace("\u2212", "-", regex=False)  # ‘−’
         .str.replace("\uFF0D", "-", regex=False)  # 全形『－』
         .str.replace("\uFF0B", "+", regex=False)  # 全形『＋』
         .str.strip()
    )

    # 3. 括號負數: (1234) -> -1234
    mask_paren = s.str.match(r"^\([\d\.]+\)$", na=False)
    s.loc[mask_paren] = "-" + s.loc[mask_paren].str.strip("()")

    # 4. 純缺值 token -> 0
    missing_tokens = {"", "nan", "NaN", "None", "--"}
    s = s.where(~s.isin(missing_tokens), "0")

    if to_float:
        return pd.to_numeric(s, errors="coerce").fillna(0.0)

    return pd.to_numeric(s, errors="coerce").fillna(0).astype("Int64")


def empty_flows_df() -> pd.DataFrame:
    return pd.DataFrame(columns=FLOW_COLUMNS)


def empty_foreign_df() -> pd.DataFrame:
    return pd.DataFrame(columns=FOREIGN_COLUMNS)


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = pd.NA
    return out


def restore_column_from_index(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col in df.columns:
        return df
    if isinstance(df.index, pd.MultiIndex) and col in df.index.names:
        return df.reset_index(level=col)
    if df.index.name == col:
        return df.reset_index()
    return df


def read_csv_table_with_header(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    rows: list[list[str]] = []
    for line in lines:
        try:
            row = next(csv.reader([line]))
        except csv.Error:
            continue
        rows.append([str(x).replace("\ufeff", "").strip() for x in row])

    if not rows:
        return pd.DataFrame()

    header_idx = 0
    for idx, row in enumerate(rows[:40]):
        joined = "".join(row)
        has_code = ("代號" in joined) or ("證券代號" in joined)
        has_name = ("名稱" in joined) or ("證券名稱" in joined)
        if has_code and has_name:
            header_idx = idx
            break

    header = rows[header_idx]
    width = len(header)
    if width == 0:
        return pd.DataFrame()

    body: list[list[str]] = []
    for row in rows[header_idx + 1:]:
        if not any(str(x).strip() for x in row):
            continue
        if len(row) < width:
            row = row + [""] * (width - len(row))
        elif len(row) > width:
            row = row[:width]
        body.append(row)

    return pd.DataFrame(body, columns=header)


def _safe_span(val) -> int:
    try:
        n = int(val)
        return n if n >= 1 else 1
    except (TypeError, ValueError):
        return 1


def _expand_html_rows(trs) -> list[list[str]]:
    """展開 HTML 表格列（正確處理 colspan / rowspan）。"""
    grid: list[list[Optional[str]]] = []
    for r_idx, tr in enumerate(trs):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in tr.find_all(["th", "td"]):
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            text = cell.get_text(" ", strip=True)
            rowspan = _safe_span(cell.get("rowspan"))
            colspan = _safe_span(cell.get("colspan"))
            for dr in range(rowspan):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                row = grid[r_idx + dr]
                while len(row) < c_idx + colspan:
                    row.append(None)
                for dc in range(colspan):
                    row[c_idx + dc] = text
            c_idx += colspan
    width = max((len(r) for r in grid), default=0)
    return [
        [(v or "").strip() for v in r] + [""] * (width - len(r))
        for r in grid
    ]


def read_first_html_table(text: str) -> pd.DataFrame:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(text, "html.parser")
    table = soup.find("table")
    if table is None:
        return pd.DataFrame()

    thead = table.find("thead")
    tbody = table.find("tbody")

    if thead is not None:
        raw_header_rows = _expand_html_rows(thead.find_all("tr"))
        if not raw_header_rows:
            return pd.DataFrame()
        start_idx = 0
        for idx, row in enumerate(raw_header_rows):
            joined = "".join(row)
            if ("代號" in joined) or ("證券代號" in joined):
                start_idx = idx
                break
        header_rows = raw_header_rows[start_idx:]
        body_rows = _expand_html_rows(tbody.find_all("tr")) if tbody is not None else []
    else:
        all_rows = _expand_html_rows(table.find_all("tr"))
        if not all_rows:
            return pd.DataFrame()
        header_idx = 0
        for idx, row in enumerate(all_rows[:20]):
            joined = "".join(row)
            if (("代號" in joined) or ("證券代號" in joined)) and (
                ("名稱" in joined) or ("證券名稱" in joined)
            ):
                header_idx = idx
                break
        header_rows = [all_rows[header_idx]]
        next_idx = header_idx + 1
        if next_idx < len(all_rows):
            next_joined = "".join(all_rows[next_idx])
            if ("買進" in next_joined) or ("買賣超" in next_joined):
                header_rows.append(all_rows[next_idx])
                next_idx += 1
        body_rows = all_rows[next_idx:]

    width = max((len(r) for r in header_rows), default=0)
    if width == 0:
        return pd.DataFrame()

    header: list[str] = []
    for col_i in range(width):
        parts: list[str] = []
        for r in header_rows:
            val = r[col_i].strip() if col_i < len(r) else ""
            if val and (not parts or parts[-1] != val):
                parts.append(val)
        header.append("".join(parts))

    body: list[list[str]] = []
    for row in body_rows:
        if not any(str(x).strip() for x in row):
            continue
        if len(row) < width:
            row = row + [""] * (width - len(row))
        elif len(row) > width:
            row = row[:width]
        body.append(row)

    return pd.DataFrame(body, columns=header)


def get_existing_dates(path: str) -> set[date]:
    if not os.path.exists(path):
        return set()
    try:
        df = pd.read_csv(path, usecols=["date"])
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] failed reading date column from {path}: {e}")
        return set()

    if df.empty:
        return set()

    d = pd.to_datetime(df["date"], errors="coerce").dt.date.dropna()
    return set(d.tolist())


def calc_fetch_dates(
    path: str,
    target_date: date,
    init_fetch_days: int = INIT_FETCH_DAYS,
    lookback_days: int = BACKFILL_LOOKBACK_DAYS,
) -> list[date]:
    existing = get_existing_dates(path)

    if not existing:
        start = target_date - timedelta(days=init_fetch_days)
        while is_weekend(start):
            start += timedelta(days=1)
        return list(iter_trading_days(start, target_date))

    last_date = max(existing)
    forward_dates = set(iter_trading_days(last_date + timedelta(days=1), target_date))

    min_existing = min(existing)
    repair_start = max(min_existing, target_date - timedelta(days=lookback_days))
    missing_dates = {d for d in iter_trading_days(repair_start, target_date) if d not in existing}

    return sorted(forward_dates | missing_dates)


def assert_inst_holding_valid(
    merged: pd.DataFrame,
    code_col: str = "code",
    val_col: str = "three_inst_ratio_est",
    twse_anchors: tuple[str, ...] = ("2330", "2454", "2317"),
    max_zero_ratio: float = 0.25,
):
    """在輸出 docs/data 前檢核最新交易日兩市與權值股是否出現異常歸零。"""
    required_cols = {"date", "market", code_col, val_col, "total_shares", "foreign_ratio"}
    missing_cols = required_cols - set(merged.columns)
    if merged.empty or missing_cols:
        print(f"[ABORT] merged 為空或缺少欄位：{sorted(missing_cols)}")
        sys.exit(1)

    dates = pd.to_datetime(merged["date"], errors="coerce").dt.date
    latest_date = dates.max()
    if pd.isna(latest_date):
        print("[ABORT] merged 無法解析 latest_date")
        sys.exit(1)

    latest = merged[dates == latest_date].copy()
    latest[code_col] = normalize_code_series(latest[code_col])
    latest["market"] = latest["market"].astype(str).str.strip().str.upper()

    # 1. 分市場檢查最新一日是否缺漏、total_shares 與 total_inst 歸零比例是否異常
    for mkt in ("TWSE", "TPEX"):
        sub = latest[latest["market"] == mkt]
        if sub.empty:
            print(f"[ABORT] {latest_date} 缺少 {mkt} 市場資料")
            sys.exit(1)

        total_zero_ratio = (
            pd.to_numeric(sub["total_shares"], errors="coerce").fillna(0.0) <= 0
        ).mean()
        if total_zero_ratio > max_zero_ratio:
            print(
                f"[ABORT] {latest_date} {mkt} total_shares <= 0 比例過高："
                f"{total_zero_ratio:.1%}（外資持股檔可能漏抓或合併失配）"
            )
            sys.exit(1)

        val_zero_ratio = (
            pd.to_numeric(sub[val_col], errors="coerce").fillna(0.0) == 0
        ).mean()
        if val_zero_ratio > max_zero_ratio:
            print(
                f"[ABORT] {latest_date} {mkt} {val_col} == 0 比例過高："
                f"{val_zero_ratio:.1%}"
            )
            sys.exit(1)

    # 2. 檢查指標權值股是否存在且關鍵欄位皆非 0
    anchors = latest[latest[code_col].isin(twse_anchors)]
    missing = set(twse_anchors) - set(anchors[code_col].dropna())
    if missing:
        print(f"[ABORT] {latest_date} 缺少指標權值股：{sorted(missing)}")
        sys.exit(1)

    bad = anchors[
        (pd.to_numeric(anchors["total_shares"], errors="coerce").fillna(0.0) <= 0)
        | (pd.to_numeric(anchors["foreign_ratio"], errors="coerce").fillna(0.0) == 0)
        | (pd.to_numeric(anchors[val_col], errors="coerce").fillna(0.0) == 0)
    ]
    if not bad.empty:
        print(
            f"[ABORT] {latest_date} 權值股出現異常 0 或缺值：\n"
            f"{bad[[code_col, 'market', 'total_shares', 'foreign_ratio', val_col]]}"
        )
        sys.exit(1)

    print(f"[INFO] sanity check passed for {latest_date} (rows={len(latest)})")


# ---------- TWSE: T86 (daily flows) ----------

def fetch_twse_t86(trade_date: date) -> pd.DataFrame:
    """三大法人買賣超統計資訊 (T86) for TWSE."""
    datestr = trade_date.strftime("%Y%m%d")
    url = "https://www.twse.com.tw/rwd/zh/fund/T86"
    params = {
        "response": "csv",
        "date": datestr,
        "selectType": "ALLBUT0999",
    }
    resp = http_get_with_retry(url, params=params)
    csv_text = resp.content.decode("cp950", errors="ignore")
    if "證券代號" not in csv_text:
        utf8_text = resp.content.decode("utf-8-sig", errors="ignore")
        if "證券代號" in utf8_text:
            csv_text = utf8_text
        else:
            print(
                f"[WARN] TWSE T86 {trade_date} 找不到「證券代號」，"
                f"前 120 字：{csv_text[:120]!r}"
            )
            return empty_flows_df()

    try:
        df = pd.read_csv(StringIO(csv_text), header=1, dtype=str)
        if not any("證券代號" in str(c).replace(" ", "") for c in df.columns):
            raise ValueError("header=1 未包含「證券代號」欄位")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] TWSE T86 {trade_date} read_csv(header=1) 失敗，改用備援解析：{e}")
        df = read_csv_table_with_header(csv_text)

    df = df.dropna(how="all", axis=0)
    df = df.dropna(how="all", axis=1)
    df = normalize_columns(df)

    if df.empty or len(df.columns) == 0:
        return empty_flows_df()

    code_col = find_col_any(df, ["證券代號"])
    name_col = find_col_any(df, ["證券名稱"])
    col_foreign_ex_net = find_col_any(
        df,
        [
            "外陸資買賣超股數(不含外資自營商)",
            "外資及陸資(不含外資自營商)買賣超股數",
            "外資及陸資買賣超股數(不含外資自營商)",
        ],
    )
    col_foreign_self_net = find_col_any(df, ["外資自營商買賣超股數"])
    col_trust_net = find_col_any(df, ["投信買賣超股數"])
    col_dealer_net = find_col_any(
        df,
        ["自營商買賣超股數合計", "自營商買賣超股數"],
        exclude=["外資", "自行買賣", "避險"],
    )

    df["code"] = normalize_code_series(df[code_col])
    df["name"] = df[name_col].astype(str).str.strip()

    foreign_ex = numeric_series(df[col_foreign_ex_net])
    foreign_self = numeric_series(df[col_foreign_self_net])
    trust_net = numeric_series(df[col_trust_net])
    dealer_net = numeric_series(df[col_dealer_net])

    out = pd.DataFrame(
        {
            "date": trade_date,
            "code": df["code"],
            "name": df["name"],
            "foreign_net": (foreign_ex + foreign_self),
            "trust_net": trust_net,
            "dealer_net": dealer_net,
            "market": "TWSE",
        }
    )

    mask = out["code"].str.match(r"^\d{4,5}[A-Z]*$", na=False)
    out = out[mask]
    return out[FLOW_COLUMNS]


# ---------- TWSE: MI_QFIIS (foreign holdings) ----------

def fetch_twse_mi_qfiis(trade_date: date) -> pd.DataFrame:
    """外資及陸資投資持股統計 (MI_QFIIS) for TWSE."""
    datestr = trade_date.strftime("%Y%m%d")
    url = "https://www.twse.com.tw/rwd/zh/fund/MI_QFIIS"
    params = {
        "response": "csv",
        "date": datestr,
        "selectType": "ALLBUT0999",
    }
    resp = http_get_with_retry(url, params=params)
    csv_text = resp.content.decode("cp950", errors="ignore")
    if "證券代號" not in csv_text:
        utf8_text = resp.content.decode("utf-8-sig", errors="ignore")
        if "證券代號" in utf8_text:
            csv_text = utf8_text
        else:
            print(
                f"[WARN] TWSE MI_QFIIS {trade_date} 找不到「證券代號」，"
                f"前 120 字：{csv_text[:120]!r}"
            )
            return empty_foreign_df()

    try:
        df = pd.read_csv(StringIO(csv_text), header=1, dtype=str)
        if not any("證券代號" in str(c).replace(" ", "") for c in df.columns):
            raise ValueError("header=1 未包含「證券代號」欄位")
    except Exception as e:  # noqa: BLE001
        print(
            f"[WARN] TWSE MI_QFIIS {trade_date} read_csv(header=1) 失敗，"
            f"改用備援解析：{e}"
        )
        df = read_csv_table_with_header(csv_text)
        if df.empty:
            return empty_foreign_df()

    df = df.dropna(how="all", axis=0)
    df = df.dropna(how="all", axis=1)
    df = normalize_columns(df)

    if df.empty or len(df.columns) == 0:
        return empty_foreign_df()

    code_col = find_col_any(df, ["證券代號"])
    name_col = find_col_any(df, ["證券名稱"])
    issued_col = find_col_any(df, ["發行股數"])
    foreign_shares_col = find_col_any(df, ["全體外資及陸資持有股數"])
    foreign_ratio_col = find_col_any(df, ["全體外資及陸資持股比率"])

    out = pd.DataFrame(index=df.index)
    out["code"] = normalize_code_series(df[code_col])
    out["name"] = df[name_col].astype(str).str.strip()

    mask = out["code"].str.match(r"^\d{4,5}[A-Z]*$", na=False)
    out = out[mask].copy()
    if out.empty:
        print(f"[WARN] TWSE MI_QFIIS {trade_date} 過濾代號後無有效列。")
        return empty_foreign_df()

    out["total_shares"] = numeric_series(df.loc[mask, issued_col])
    out["foreign_shares"] = numeric_series(df.loc[mask, foreign_shares_col])
    out["foreign_ratio"] = numeric_series(df.loc[mask, foreign_ratio_col], to_float=True)
    out["date"] = trade_date
    out["market"] = "TWSE"
    return out[FOREIGN_COLUMNS]


# ---------- TPEX helpers ----------

def roc_date(d: date) -> str:
    y = d.year - 1911
    return f"{y:03d}/{d.month:02d}/{d.day:02d}"


# ---------- TPEX: 三大法人 daily flows ----------

def fetch_tpex_flows(trade_date: date) -> pd.DataFrame:
    """上櫃股票三大法人買賣明細."""
    roc = roc_date(trade_date)
    url = "https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php"
    params = {
        "d": roc,
        "l": "zh-tw",
        "o": "htm",
        "s": "0",
        "se": "EW",
        "t": "D",
    }
    resp = http_get_with_retry(url, params=params)
    resp.encoding = "utf-8"

    df = read_first_html_table(resp.text)
    df = normalize_columns(df)
    if df.empty or len(df.columns) == 0:
        return empty_flows_df()

    code_col = find_col_any(df, ["代號", "證券代號"])
    name_col = find_col_any(df, ["名稱", "證券名稱"])
    col_foreign_ex_net = find_col_any(
        df,
        [
            "外資及陸資(不含外資自營商)買賣超股數",
            "外資及陸資(不含外資自營商)買賣超",
            "外資及陸資買賣超股數(不含外資自營商)",
            "外資及陸資買賣超股數",
            "外資及陸資買賣超",
        ],
    )
    col_foreign_self_net = find_col_any(
        df, ["外資自營商買賣超股數", "外資自營商買賣超"]
    )
    col_trust_net = find_col_any(df, ["投信買賣超股數", "投信買賣超"])
    col_dealer_net = find_col_any(
        df,
        ["自營商買賣超股數合計", "自營商買賣超股數", "自營商買賣超"],
        exclude=["外資", "自行買賣", "避險"],
    )

    df["code"] = normalize_code_series(df[code_col])
    df["name"] = df[name_col].astype(str).str.strip()

    foreign_ex = numeric_series(df[col_foreign_ex_net])
    foreign_self = numeric_series(df[col_foreign_self_net])
    trust_net = numeric_series(df[col_trust_net])
    dealer_net = numeric_series(df[col_dealer_net])

    out = pd.DataFrame(
        {
            "date": trade_date,
            "code": df["code"],
            "name": df["name"],
            "foreign_net": (foreign_ex + foreign_self),
            "trust_net": trust_net,
            "dealer_net": dealer_net,
            "market": "TPEX",
        }
