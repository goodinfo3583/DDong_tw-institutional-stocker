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

    # 1. 去掉千分位與百分比符號（修正 TPEX QFII 持股比率帶 % 導致歸零）
    s = (
        s.str.replace(",", "", regex=False)
         .str.replace("%", "", regex=False)
         .str.replace("％", "", regex=False)
    )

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


# ======================== 替換區塊 1  ========================
def get_existing_dates(
    path: str,
    require_valid_shares: bool = False,
    min_valid_rows: int = 100,
) -> set[date]:
    if not os.path.exists(path):
        return set()
    try:
        if require_valid_shares:
            try:
                df = pd.read_csv(
                    path,
                    usecols=["date", "total_shares", "foreign_shares", "foreign_ratio"],
                )
            except Exception:  # noqa: BLE001
                df = pd.read_csv(path, usecols=["date", "total_shares", "foreign_ratio"])
                df["foreign_shares"] = 0.0
        else:
            df = pd.read_csv(path, usecols=["date"])
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] failed reading {path}: {e}")
        return set()

    if df.empty:
        return set()

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df = df.dropna(subset=["date"])
    if df.empty:
        return set()

    if require_valid_shares and "total_shares" in df.columns:
        ts = pd.to_numeric(df["total_shares"], errors="coerce").fillna(0.0)
        fs = pd.to_numeric(df.get("foreign_shares", 0.0), errors="coerce").fillna(0.0)
        fr = pd.to_numeric(df.get("foreign_ratio", 0.0), errors="coerce").fillna(0.0)
        valid_mask = (ts > 0) & ((fr > 0) | (fs > 0))
        valid_counts = df.loc[valid_mask].groupby("date").size()
        return set(valid_counts[valid_counts >= min_valid_rows].index.tolist())

    return set(df["date"].tolist())

def calc_fetch_dates(
    path: str,
    target_date: date,
    init_fetch_days: int = INIT_FETCH_DAYS,
    lookback_days: int = BACKFILL_LOOKBACK_DAYS,
    require_valid_shares: bool = False,
) -> list[date]:
    existing = get_existing_dates(path, require_valid_shares=require_valid_shares)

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
# ======================== 替換區塊 1 ========================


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

# ======================== 替換區塊 2 開始 ========================
    ts_col = "_raw_total_shares" if "_raw_total_shares" in latest.columns else "total_shares"

    # 1. 分市場檢查最新一日是否缺漏、total_shares、foreign_ratio 與 total_inst 歸零比例是否異常
    for mkt in ("TWSE", "TPEX"):
        sub = latest[latest["market"] == mkt]
        if sub.empty:
            print(f"[ABORT] {latest_date} 缺少 {mkt} 市場資料")
            sys.exit(1)

        total_zero_ratio = (
            pd.to_numeric(sub[ts_col], errors="coerce").fillna(0.0) <= 0
        ).mean()
        if total_zero_ratio > max_zero_ratio:
            print(
                f"[ABORT] {latest_date} {mkt} total_shares <= 0 比例過高："
                f"{total_zero_ratio:.1%}（外資持股檔可能漏抓或合併失配）"
            )
            sys.exit(1)

        # 新增：檢查外資持股比率是否異常歸零（防堵 TPEX QFII 帶 % 解析失敗）
        fr_zero_ratio = (
            pd.to_numeric(sub["foreign_ratio"], errors="coerce").fillna(0.0) <= 0
        ).mean()
        if fr_zero_ratio > 0.50:
            print(
                f"[ABORT] {latest_date} {mkt} foreign_ratio <= 0 比例過高："
                f"{fr_zero_ratio:.1%}（外資持股比率欄位可能解析失敗）"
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
        (pd.to_numeric(anchors[ts_col], errors="coerce").fillna(0.0) <= 0)
        | (pd.to_numeric(anchors["foreign_ratio"], errors="coerce").fillna(0.0) == 0)
        | (pd.to_numeric(anchors[val_col], errors="coerce").fillna(0.0) == 0)
    ]
    if not bad.empty:
        print(
            f"[ABORT] {latest_date} 權值股出現異常 0 或缺值：\n"
            f"{bad[[code_col, 'market', ts_col, 'foreign_ratio', val_col]]}"
        )
        sys.exit(1)
    # ======================== 替換區塊 2 結束 ========================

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
    )

    mask = out["code"].str.match(r"^\d{4,5}[A-Z]*$", na=False)
    out = out[mask]
    return out[FLOW_COLUMNS]


# ---------- TPEX: 外資持股比例 (QFII) ----------

def fetch_tpex_qfii(trade_date: date) -> pd.DataFrame:
    """僑外資及陸資持股統計 (上櫃)."""
    url = "https://www.tpex.org.tw/web/stock/3insti/qfii/qfii_result.php"
    params = {
        "d": roc_date(trade_date),
        "l": "zh-tw",
        "o": "data",
    }
    resp = http_get_with_retry(url, params=params)
    resp.encoding = "utf-8"
    try:
        df = read_csv_table_with_header(resp.text)
        if df.empty:
            df = pd.read_csv(
                StringIO(resp.text),
                engine="python",
                on_bad_lines="skip",
                dtype=str,
            )
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] TPEX QFII {trade_date} CSV 解析失敗：{e}")
        return empty_foreign_df()

    df = df.dropna(how="all", axis=0)
    df = df.dropna(how="all", axis=1)
    df = normalize_columns(df)
    if df.empty or len(df.columns) == 0:
        return empty_foreign_df()

    code_col = find_col_any(df, ["證券代號", "代號"])
    name_col = find_col_any(df, ["證券名稱", "名稱"])
    shares_col = find_col_any(df, ["發行股數"])
    foreign_shares_col = find_col_any(df, ["僑外資及陸資持有股數"])
    foreign_ratio_col = find_col_any(df, ["僑外資及陸資持股比率"])

    out = pd.DataFrame(index=df.index)
    out["code"] = normalize_code_series(df[code_col])
    out["name"] = df[name_col].astype(str).str.strip()

    mask = out["code"].str.match(r"^\d{4,5}[A-Z]*$", na=False)
    out = out[mask].copy()
    if out.empty:
        print(f"[WARN] TPEX QFII {trade_date} 過濾代號後無有效列。")
        return empty_foreign_df()

    out["total_shares"] = numeric_series(df.loc[mask, shares_col])
    out["foreign_shares"] = numeric_series(df.loc[mask, foreign_shares_col])
    out["foreign_ratio"] = numeric_series(df.loc[mask, foreign_ratio_col], to_float=True)

    # 備援：若外資持股比率為 0 但持有股數與發行股數皆大於 0，直接回算百分比
    need_calc = (out["foreign_ratio"] <= 0) & (out["foreign_shares"] > 0) & (out["total_shares"] > 0)
    if need_calc.any():
        out.loc[need_calc, "foreign_ratio"] = (
            out.loc[need_calc, "foreign_shares"].astype(float)
            / out.loc[need_calc, "total_shares"].astype(float)
            * 100.0
        )

    out["date"] = trade_date
    out["market"] = "TPEX"
    return out[FOREIGN_COLUMNS]


# ---------- history append helpers ----------

def append_history(df_new: pd.DataFrame, path: str, key_cols: list[str]) -> pd.DataFrame:
    if df_new.empty:
        if os.path.exists(path):
            return pd.read_csv(path, dtype={"code": str})
        return df_new.copy()

    df_new = ensure_columns(df_new, key_cols).copy()
    df_new["date"] = pd.to_datetime(df_new["date"], errors="coerce").dt.date
    if "code" in df_new.columns:
        df_new["code"] = normalize_code_series(df_new["code"])
        df_new = df_new.dropna(subset=["date", "code"])
    else:
        df_new = df_new.dropna(subset=["date"])

    if os.path.exists(path):
        df_old = pd.read_csv(path, dtype={"code": str})
        df_old = ensure_columns(df_old, key_cols)
        df_old["date"] = pd.to_datetime(df_old["date"], errors="coerce").dt.date
        if "code" in df_old.columns:
            df_old["code"] = normalize_code_series(df_old["code"])
            df_old = df_old.dropna(subset=["date", "code"])
        else:
            df_old = df_old.dropna(subset=["date"])
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all = (
        df_all.drop_duplicates(subset=key_cols, keep="last")
        .sort_values(["date", "code"])
    )
    df_all.to_csv(path, index=False, date_format="%Y-%m-%d")
    return df_all


# ---------- model: holdings estimation ----------
# ======================== 替換區塊 3 開始 ========================
def build_foreign_master(twse: pd.DataFrame, tpex: pd.DataFrame) -> pd.DataFrame:
    all_df = pd.concat([twse, tpex], ignore_index=True)
    if all_df.empty:
        return all_df
    all_df = restore_column_from_index(all_df, "code")
    all_df = ensure_columns(
        all_df, ["code", "date", "market", "total_shares", "foreign_shares", "foreign_ratio"]
    )
    all_df["date"] = pd.to_datetime(all_df["date"], errors="coerce").dt.date
    all_df["code"] = normalize_code_series(all_df["code"])
    all_df["market"] = all_df["market"].astype(str).str.strip().str.upper()
    all_df = all_df.dropna(subset=["code", "date", "market"])
    if all_df.empty:
        return all_df
    all_df = (
        all_df.drop_duplicates(subset=["code", "date", "market"], keep="last")
        .sort_values(["code", "date"])
    )

    ts = pd.to_numeric(all_df["total_shares"], errors="coerce")
    fs = pd.to_numeric(all_df["foreign_shares"], errors="coerce").fillna(0.0)
    fr = pd.to_numeric(all_df["foreign_ratio"], errors="coerce").fillna(0.0)

    # 自動修復歷史檔中「有外資持有股數，但 foreign_ratio 被誤寫為 0」的紀錄
    need_repair = (fr <= 0) & (fs > 0) & (ts > 0)
    if need_repair.any():
        fr = fr.where(~need_repair, (fs / ts) * 100.0)
        print(f"[INFO] 已從 foreign_shares/total_shares 自動修復 {int(need_repair.sum())} 筆外資持股比率")

    invalid = ts.isna() | (ts <= 0)
    all_df["total_shares"] = ts.where(~invalid)
    all_df["foreign_ratio"] = fr.where(~invalid)

    all_df = (
        all_df.set_index(["code", "date"])
        .sort_index()
        .groupby(level=0)
        .ffill()
        .reset_index()
    )
    return all_df

def build_estimated_holdings(
    flows: pd.DataFrame,
    foreign_master: pd.DataFrame,
    baseline: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """建立三大法人持股估計，支援 baseline 校正，並防堵休市列與單日股數歸零斷層。"""
    flows = restore_column_from_index(flows.copy(), "code")
    foreign_master = restore_column_from_index(foreign_master.copy(), "code")

    flows = ensure_columns(
        flows, ["date", "code", "market", "foreign_net", "trust_net", "dealer_net"]
    )
    foreign_master = ensure_columns(
        foreign_master, ["date", "code", "market", "total_shares", "foreign_ratio"]
    )

    flows["date"] = pd.to_datetime(flows["date"], errors="coerce").dt.date
    flows["code"] = normalize_code_series(flows["code"])
    flows["market"] = flows["market"].astype(str).str.strip().str.upper()

    foreign_master["date"] = pd.to_datetime(foreign_master["date"], errors="coerce").dt.date
    foreign_master["code"] = normalize_code_series(foreign_master["code"])
    foreign_master["market"] = foreign_master["market"].astype(str).str.strip().str.upper()

    flows = flows.dropna(subset=["date", "code", "market"])
    foreign_master = foreign_master.dropna(subset=["date", "code", "market"])
    if flows.empty:
        return flows

    foreign_master = foreign_master.drop_duplicates(
        subset=["date", "code", "market"], keep="last"
    )

    merged = flows.merge(
        foreign_master[
            [
                "date",
                "code",
                "market",
                "total_shares",
                "foreign_ratio",
            ]
        ],
        on=["date", "code", "market"],
        how="left",
    )

    if baseline is not None and not baseline.empty and "date" in baseline.columns:
        base = restore_column_from_index(baseline.copy(), "code")
        base = ensure_columns(base, ["date", "code", "trust_shares_base", "dealer_shares_base"])
        base["date"] = pd.to_datetime(
            base["date"], format="%Y-%m-%d", errors="coerce"
        )
        base["code"] = normalize_code_series(base["code"])
        base = base.dropna(subset=["date", "code"])
        if not base.empty:
            base["date"] = base["date"].dt.date
            base = base.drop_duplicates(subset=["date", "code"], keep="last")
            merged = merged.merge(
                base[["date", "code", "trust_shares_base", "dealer_shares_base"]],
                on=["date", "code"],
                how="left",
            )
        else:
            merged["trust_shares_base"] = pd.NA
            merged["dealer_shares_base"] = pd.NA
    else:
        merged["trust_shares_base"] = pd.NA
        merged["dealer_shares_base"] = pd.NA

    merged = restore_column_from_index(merged, "code")
    merged = ensure_columns(
        merged,
        [
            "code",
            "date",
            "foreign_net",
            "trust_net",
            "dealer_net",
            "total_shares",
            "foreign_ratio",
            "trust_shares_base",
            "dealer_shares_base",
        ],
    )
    merged["code"] = normalize_code_series(merged["code"])
    merged = merged.dropna(subset=["code", "date"])
    if merged.empty:
        return merged

    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)

    # 1. 剔除全市場三大法人淨買賣超絕對值總和為 0 的無交易休市殘留列（如元旦、春節、端午）
    merged["foreign_net"] = pd.to_numeric(merged["foreign_net"], errors="coerce").fillna(0.0)
    merged["trust_net"] = pd.to_numeric(merged["trust_net"], errors="coerce").fillna(0.0)
    merged["dealer_net"] = pd.to_numeric(merged["dealer_net"], errors="coerce").fillna(0.0)

    flow_abs = (
        merged["foreign_net"].abs()
        + merged["trust_net"].abs()
        + merged["dealer_net"].abs()
    )
    date_flow_sum = flow_abs.groupby(merged["date"]).transform("sum")
    holiday_mask = date_flow_sum == 0.0
    if holiday_mask.any():
        hol_dates = sorted(merged.loc[holiday_mask, "date"].unique().tolist())
        print(f"[INFO] 剔除 {len(hol_dates)} 天全市場無交易休市殘留列（最近：{hol_dates[-5:]}）")
        merged = merged.loc[~holiday_mask].copy().reset_index(drop=True)
        if merged.empty:
            return merged

    # 2. 保留原始 total_shares 供 assert_inst_holding_valid 檢核最新一日是否斷抓
    ts_raw = pd.to_numeric(merged["total_shares"], errors="coerce")
    fr_raw = pd.to_numeric(merged["foreign_ratio"], errors="coerce")
    merged["_raw_total_shares"] = ts_raw.fillna(0.0)

    # 3. 單日漏抓或 total_shares <= 0（如 2026-12-02、2026-12-15 上櫃）改依個股向前沿用前值，絕不歸零
    invalid_foreign = ts_raw.isna() | (ts_raw <= 0)
    merged["total_shares"] = ts_raw.where(~invalid_foreign)
    merged["foreign_ratio"] = fr_raw.where(~invalid_foreign)

    merged["total_shares"] = (
        merged.groupby("code")["total_shares"].ffill().fillna(0.0)
    )
    merged["foreign_ratio"] = (
        merged.groupby("code")["foreign_ratio"].ffill().fillna(0.0)
    )

    merged["trust_cum"] = merged.groupby("code")["trust_net"].cumsum()
    merged["dealer_cum"] = merged.groupby("code")["dealer_net"].cumsum()

    # baseline 轉數值，避免 NAType
    base_trust = pd.to_numeric(merged["trust_shares_base"], errors="coerce")
    base_dealer = pd.to_numeric(merged["dealer_shares_base"], errors="coerce")

    base_trust_ff = base_trust.groupby(merged["code"]).ffill().fillna(0.0)
    base_dealer_ff = base_dealer.groupby(merged["code"]).ffill().fillna(0.0)

    trust_cum_at_base = (
        merged["trust_cum"]
        .where(base_trust.notna())
        .groupby(merged["code"])
        .ffill()
        .fillna(0.0)
    )
    dealer_cum_at_base = (
        merged["dealer_cum"]
        .where(base_dealer.notna())
        .groupby(merged["code"])
        .ffill()
        .fillna(0.0)
    )

    merged["trust_shares_est"] = base_trust_ff + (merged["trust_cum"] - trust_cum_at_base)
    merged["dealer_shares_est"] = base_dealer_ff + (merged["dealer_cum"] - dealer_cum_at_base)

    # 若沒有任何 baseline，退化為純 cumsum 模型
    no_base_by_code = (
        (base_trust_ff == 0.0) & (base_dealer_ff == 0.0)
    ).groupby(merged["code"]).transform("all")
    merged.loc[no_base_by_code, "trust_shares_est"] = merged.loc[no_base_by_code, "trust_cum"]
    merged.loc[no_base_by_code, "dealer_shares_est"] = merged.loc[no_base_by_code, "dealer_cum"]

    # total_shares 已在前面轉成 float 並完成 ffill + fillna(0.0)
    denom = merged["total_shares"].astype("float64")
    valid = denom > 0.0

    # 先給預設 0，只有有總股數資訊時才算比重
    merged["trust_ratio_est"] = 0.0
    merged["dealer_ratio_est"] = 0.0

    merged.loc[valid, "trust_ratio_est"] = (
        merged.loc[valid, "trust_shares_est"].astype(float) / denom[valid] * 100.0
    )
    merged.loc[valid, "dealer_ratio_est"] = (
        merged.loc[valid, "dealer_shares_est"].astype(float) / denom[valid] * 100.0
    )

    merged["three_inst_ratio_est"] = (
        merged["foreign_ratio"] + merged["trust_ratio_est"] + merged["dealer_ratio_est"]
    )
    return merged
# ======================== 替換區塊 3 結束 ========================


def add_change_metrics(merged: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    merged = restore_column_from_index(merged.copy(), "code")
    merged = ensure_columns(merged, ["code", "date", "three_inst_ratio_est"])
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce").dt.date
    merged["code"] = normalize_code_series(merged["code"])
    merged = merged.dropna(subset=["date", "code"])
    if merged.empty:
        for w in windows:
            merged[f"three_inst_ratio_change_{w}"] = pd.NA
        return merged

    merged["three_inst_ratio_est"] = pd.to_numeric(
        merged["three_inst_ratio_est"], errors="coerce"
    ).fillna(0.0)
    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)
    by_code = merged.groupby("code")["three_inst_ratio_est"]

    for w in windows:
        col = f"three_inst_ratio_change_{w}"
        merged[col] = by_code.diff(periods=w)
    return merged


# ---------- export JSON ----------

def export_change_rankings(
    merged: pd.DataFrame, windows: list[int], out_dir: str = DOCS_DIR
):
    if merged.empty or "date" not in merged.columns:
        return
    latest_date = pd.to_datetime(merged["date"]).dt.date.max()
    if pd.isna(latest_date):
        return
    latest = merged[merged["date"] == latest_date].copy()

    os.makedirs(out_dir, exist_ok=True)

    for w in windows:
        col = f"three_inst_ratio_change_{w}"
        if col not in latest.columns:
            continue
        tmp = latest[latest[col].notna()].copy()
        if tmp.empty:
            continue

        up = tmp.sort_values(col, ascending=False).head(200)
        down = tmp.sort_values(col, ascending=True).head(200)

        def to_dict_list(df: pd.DataFrame):
            cols = ["code", "name", "market", "three_inst_ratio_est", col]
            records = []
            for _, row in df[cols].iterrows():
                records.append(
                    {
                        "code": row["code"],
                        "name": row["name"],
                        "market": row["market"],
                        "three_inst_ratio": float(row["three_inst_ratio_est"]),
                        "change": float(row[col]),
                    }
                )
            return records

        up_json = to_dict_list(up)
        down_json = to_dict_list(down)

        up_path = os.path.join(out_dir, f"top_three_inst_change_{w}_up.json")
        down_path = os.path.join(out_dir, f"top_three_inst_change_{w}_down.json")

        with open(up_path, "w", encoding="utf-8") as f:
            json.dump(up_json, f, ensure_ascii=False, indent=2)
        with open(down_path, "w", encoding="utf-8") as f:
            json.dump(down_json, f, ensure_ascii=False, indent=2)


def clean_float(val, default: float = 0.0) -> float:
    """把 NaN / inf / 非數字 清成 safe float，避免寫出非法 JSON。"""
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return f


def export_timeseries_by_code(
    merged: pd.DataFrame,
    out_root: str = TIMESERIES_DIR,
    primary_window: int = 20,
):
    os.makedirs(out_root, exist_ok=True)

    merged = restore_column_from_index(merged.copy(), "code")
    merged = ensure_columns(merged, ["code", "date"])
    merged = merged.dropna(subset=["code", "date"])
    if merged.empty:
        return

    merged = merged.sort_values(["code", "date"])
    col_change = f"three_inst_ratio_change_{primary_window}"

    for code, g in merged.groupby("code"):
        records = []
        for _, row in g.iterrows():
            date_str = (
                row["date"].strftime("%Y-%m-%d")
                if not isinstance(row["date"], str)
                else row["date"]
            )

            rec = {
                "date": date_str,
                "code": row.get("code", code),
                "name": row.get("name", ""),
                "market": row.get("market", ""),
                "foreign_ratio": clean_float(row.get("foreign_ratio", 0.0)),
                "trust_ratio": clean_float(row.get("trust_ratio_est", 0.0)),
                "dealer_ratio": clean_float(row.get("dealer_ratio_est", 0.0)),
                "three_inst_ratio": clean_float(row.get("three_inst_ratio_est", 0.0)),
            }

            if col_change in g.columns:
                rec[col_change] = clean_float(row.get(col_change, 0.0))

            records.append(rec)

        out_path = os.path.join(out_root, f"{code}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)


# ---------- main orchestration ----------

def main():
    ensure_dirs()

    twse_flows_path = os.path.join(DATA_DIR, "twse_flows.csv")
    tpex_flows_path = os.path.join(DATA_DIR, "tpex_flows.csv")
    twse_foreign_path = os.path.join(DATA_DIR, "twse_foreign.csv")
    tpex_foreign_path = os.path.join(DATA_DIR, "tpex_foreign.csv")

    target_date = get_target_trade_date()
    print(f"[INFO] target trade date (Taipei): {target_date}")

    flow_days_twse = calc_fetch_dates(twse_flows_path, target_date)
    flow_days_tpex = calc_fetch_dates(tpex_flows_path, target_date)
    flow_days_twse_set = set(flow_days_twse)
    flow_days_tpex_set = set(flow_days_tpex)
    flow_days = sorted(flow_days_twse_set | flow_days_tpex_set)
#
    foreign_days_twse = calc_fetch_dates(twse_foreign_path, target_date, require_valid_shares=True)
    foreign_days_tpex = calc_fetch_dates(tpex_foreign_path, target_date, require_valid_shares=True)
    foreign_days_twse_set = set(foreign_days_twse)
    foreign_days_tpex_set = set(foreign_days_tpex)
    foreign_days = sorted(foreign_days_twse_set | foreign_days_tpex_set)

    if flow_days:
        print(
            f"[INFO] flows fetch plan: {flow_days[0]} -> {flow_days[-1]} "
            f"(TWSE={len(flow_days_twse_set)}, TPEX={len(flow_days_tpex_set)}, union={len(flow_days)})"
        )
    else:
        print("[INFO] flows fetch plan: no missing/new trade date.")

    if foreign_days:
        print(
            f"[INFO] foreign fetch plan: {foreign_days[0]} -> {foreign_days[-1]} "
            f"(TWSE={len(foreign_days_twse_set)}, TPEX={len(foreign_days_tpex_set)}, union={len(foreign_days)})"
        )
    else:
        print("[INFO] foreign fetch plan: no missing/new trade date.")

    # --- update flows ---
    flows_new_list = []
    for d in flow_days:
        print(f"[INFO] fetching flows for {d} ...")
        if d in flow_days_twse_set:
            try:
                twse_df = fetch_twse_t86(d)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] TWSE T86 fetch failed at {d}: {e}")
                twse_df = empty_flows_df()
            if not twse_df.empty:
                flows_new_list.append(twse_df)

        if d in flow_days_tpex_set:
            try:
                tpex_df = fetch_tpex_flows(d)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] TPEX flows fetch failed at {d}: {e}")
                tpex_df = empty_flows_df()
            if not tpex_df.empty:
                flows_new_list.append(tpex_df)

    if flows_new_list:
        flows_new = pd.concat(flows_new_list, ignore_index=True)
        twse_new = flows_new[flows_new["market"] == "TWSE"].copy()
        tpex_new = flows_new[flows_new["market"] == "TPEX"].copy()

        if not twse_new.empty:
            twse_flows_all = append_history(
                twse_new, twse_flows_path, ["date", "code", "market"]
            )
        else:
            twse_flows_all = (
                pd.read_csv(twse_flows_path, dtype={"code": str})
                if os.path.exists(twse_flows_path)
                else empty_flows_df()
            )

        if not tpex_new.empty:
            tpex_flows_all = append_history(
                tpex_new, tpex_flows_path, ["date", "code", "market"]
            )
        else:
            tpex_flows_all = (
                pd.read_csv(tpex_flows_path, dtype={"code": str})
                if os.path.exists(tpex_flows_path)
                else empty_flows_df()
            )
    else:
        print("[INFO] no new flows fetched.")
        twse_flows_all = (
            pd.read_csv(twse_flows_path, dtype={"code": str})
            if os.path.exists(twse_flows_path)
            else empty_flows_df()
        )
        tpex_flows_all = (
            pd.read_csv(tpex_flows_path, dtype={"code": str})
            if os.path.exists(tpex_flows_path)
            else empty_flows_df()
        )

    # --- update foreign holdings ---
    foreign_new_list_twse = []
    foreign_new_list_tpex = []

    for d in foreign_days:
        print(f"[INFO] fetching foreign holdings for {d} ...")
        if d in foreign_days_twse_set:
            try:
                twse_f = fetch_twse_mi_qfiis(d)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] TWSE MI_QFIIS fetch failed at {d}: {e}")
                twse_f = empty_foreign_df()
            if not twse_f.empty:
                foreign_new_list_twse.append(twse_f)

        if d in foreign_days_tpex_set:
            try:
                tpex_f = fetch_tpex_qfii(d)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] TPEX QFII fetch failed at {d}: {e}")
                tpex_f = empty_foreign_df()
            if not tpex_f.empty:
                foreign_new_list_tpex.append(tpex_f)

    if foreign_new_list_twse:
        twse_foreign_new = pd.concat(foreign_new_list_twse, ignore_index=True)
        twse_foreign_all = append_history(
            twse_foreign_new, twse_foreign_path, ["date", "code", "market"]
        )
    else:
        twse_foreign_all = (
            pd.read_csv(twse_foreign_path, dtype={"code": str})
            if os.path.exists(twse_foreign_path)
            else empty_foreign_df()
        )

    if foreign_new_list_tpex:
        tpex_foreign_new = pd.concat(foreign_new_list_tpex, ignore_index=True)
        tpex_foreign_all = append_history(
            tpex_foreign_new, tpex_foreign_path, ["date", "code", "market"]
        )
    else:
        tpex_foreign_all = (
            pd.read_csv(tpex_foreign_path, dtype={"code": str})
            if os.path.exists(tpex_foreign_path)
            else empty_foreign_df()
        )

    twse_flows_all = ensure_columns(restore_column_from_index(twse_flows_all, "code"), FLOW_COLUMNS)
    tpex_flows_all = ensure_columns(restore_column_from_index(tpex_flows_all, "code"), FLOW_COLUMNS)
    twse_foreign_all = ensure_columns(restore_column_from_index(twse_foreign_all, "code"), FOREIGN_COLUMNS)
    tpex_foreign_all = ensure_columns(restore_column_from_index(tpex_foreign_all, "code"), FOREIGN_COLUMNS)

    if twse_flows_all.empty and tpex_flows_all.empty:
        print("[WARN] no flows history available, aborting model/export.")
        return

    flows_all = pd.concat(
        [df for df in (twse_flows_all, tpex_flows_all) if not df.empty],
        ignore_index=True,
    )
    if twse_foreign_all.empty and tpex_foreign_all.empty:
        print("[WARN] no foreign holdings history available, aborting model/export.")
        return

    foreign_master = build_foreign_master(twse_foreign_all, tpex_foreign_all)
    if foreign_master.empty:
        print("[WARN] foreign_master is empty, aborting model/export.")
        return

    # baseline 校正
    if os.path.exists(INST_BASELINE_PATH):
        baseline_df = pd.read_csv(INST_BASELINE_PATH, comment="#", dtype={"code": str})
        if baseline_df.empty:
            baseline_df = None
    else:
        baseline_df = None

    merged = build_estimated_holdings(flows_all, foreign_master, baseline=baseline_df)
    merged = add_change_metrics(merged, windows=WINDOWS)

    # 在寫入 docs/data 之前攔截異常，避免靜默歸零汙染排行榜
    assert_inst_holding_valid(merged)

    export_change_rankings(merged, windows=WINDOWS, out_dir=DOCS_DIR)
    export_timeseries_by_code(merged, out_root=TIMESERIES_DIR, primary_window=20)

    print("[INFO] update_all.py completed successfully.")


if __name__ == "__main__":
    main()
