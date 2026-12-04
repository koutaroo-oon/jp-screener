"""
日本株 押し目スクリーナー(GitHub Actions で毎朝自動実行する想定)

やること
1. JPX の上場銘柄一覧(data_j.xlsx)から、プライム・スタンダード・グロースの内国株を取得
   (取れない場合は、同じフォルダの universe.csv を使う)
2. yfinance で約1年半分の日足を取得
3. 25日線・200日線・RSI14・ATR14・20日平均売買代金などを計算
4. 「上昇トレンド中の押し目」の条件で絞り込み、output/ に Markdown と CSV を書き出す

注意
- yfinance は Yahoo! Finance の非公式ライブラリ。数値は参考値として扱う
- 業績(売上の伸び・自己資本比率・下方修正)はここでは見ない。朝のタスクが Web で確認する
"""

from __future__ import annotations

import io
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ===== 条件(総資金350万円ルールに合わせた値) =====
MAX_PRICE = 8750            # 100株で87.5万円以下
MIN_TURNOVER = 3e8          # 20日平均売買代金 3億円以上
DEV25_MAX = 0.03            # 25日線から±3%以内
RSI_MIN, RSI_MAX = 35, 60   # RSI(14)。押し目の目安は40〜55だが、少し広めに拾う
SURGE_PCT = 5.0             # 前日比+5%以上は「押し目待ち」に回す
TOP_N = 40                  # Markdown に載せる最大件数
FUND_TOP_N = 60             # 業績データ(時価総額・売上の伸び・自己資本比率・次回決算日)を取る上位件数

JPX_URL = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx"
TARGET_MARKETS = ("プライム", "スタンダード", "グロース")
BATCH = 150
JST = timezone(timedelta(hours=9))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")


# ---------- 銘柄一覧 ----------
def _find_col(df: pd.DataFrame, key: str) -> str:
    for c in df.columns:
        if key in str(c):
            return c
    raise KeyError(f"列が見つからない: {key} / {list(df.columns)}")


def load_universe() -> pd.DataFrame:
    """columns: code, name, market, sector"""
    try:
        r = requests.get(JPX_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        raw = pd.read_excel(io.BytesIO(r.content), dtype=str)
        src = "JPX data_j.xlsx"
    except Exception as e:  # noqa: BLE001
        path = os.path.join(HERE, "universe.csv")
        if not os.path.exists(path):
            raise SystemExit(f"銘柄一覧を取得できませんでした: {e}")
        raw = pd.read_csv(path, dtype=str)
        src = "universe.csv"
        print(f"[warn] JPX 一覧の取得に失敗したので universe.csv を使用: {e}")

    df = pd.DataFrame({
        "code": raw[_find_col(raw, "コード")].str.strip(),
        "name": raw[_find_col(raw, "銘柄名")].str.strip(),
        "market": raw[_find_col(raw, "市場")].str.strip(),
        "sector": raw[_find_col(raw, "33業種区分")].str.strip() if any("33業種区分" in str(c) for c in raw.columns) else "",
    })
    mask = df["market"].fillna("").apply(lambda m: any(t in m for t in TARGET_MARKETS) and "内国" in m)
    df = df[mask].copy()
    df["market"] = df["market"].str.replace("（内国株式）", "", regex=False).str.replace("(内国株式)", "", regex=False)
    df["ticker"] = df["code"] + ".T"
    print(f"[info] 銘柄一覧: {len(df)} 銘柄({src})")
    return df.reset_index(drop=True)


# ---------- 株価 ----------
def download_prices(tickers: list[str]) -> dict[str, pd.DataFrame]:
    start = (datetime.now(JST) - timedelta(days=420)).strftime("%Y-%m-%d")
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i:i + BATCH]
        for attempt in range(3):
            try:
                data = yf.download(chunk, start=start, interval="1d", group_by="ticker",
                                   auto_adjust=False, threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[warn] download 失敗 ({attempt + 1}/3): {e}")
                time.sleep(10)
        else:
            continue
        for t in chunk:
            try:
                d = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                d = d.dropna(subset=["Close"])
                if len(d) >= 30:
                    out[t] = d
            except Exception:  # noqa: BLE001
                pass
        print(f"[info] {min(i + BATCH, len(tickers))}/{len(tickers)} 取得済み")
        time.sleep(1)
    return out


# ---------- 指標 ----------
def rsi_wilder(close: pd.Series, n: int = 14) -> float:
    diff = close.diff().dropna()
    if len(diff) < n + 1:
        return float("nan")
    gain = diff.clip(lower=0)
    loss = -diff.clip(upper=0)
    ag, al = gain.iloc[:n].mean(), loss.iloc[:n].mean()
    for g, l in zip(gain.iloc[n:], loss.iloc[n:]):
        ag = (ag * (n - 1) + g) / n
        al = (al * (n - 1) + l) / n
    return 100.0 if al == 0 else 100 - 100 / (1 + ag / al)


def atr_wilder(d: pd.DataFrame, n: int = 14) -> float:
    h, l, c = d["High"], d["Low"], d["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).dropna()
    if len(tr) < n:
        return float("nan")
    a = tr.iloc[:n].mean()
    for v in tr.iloc[n:]:
        a = (a * (n - 1) + v) / n
    return a


def indicators(d: pd.DataFrame) -> dict | None:
    c = d["Close"]
    if len(c) < 30:
        return None
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    ma25 = float(c.iloc[-25:].mean())
    ma25_prev5 = float(c.iloc[-30:-5].mean())
    has200 = len(c) >= 200
    ma200 = float(c.iloc[-200:].mean()) if has200 else float("nan")
    ma200_prev20 = float(c.iloc[-220:-20].mean()) if len(c) >= 220 else float("nan")
    turnover20 = float((d["Close"] * d["Volume"]).iloc[-20:].mean())
    return {
        "date": c.index[-1].strftime("%Y-%m-%d"),
        "close": last,
        "chg_pct": (last / prev - 1) * 100,
        "ma25": ma25,
        "ma25_up": ma25 > ma25_prev5,
        "dev25_pct": (last / ma25 - 1) * 100,
        "ma200": ma200,
        "dev200_pct": (last / ma200 - 1) * 100 if has200 else float("nan"),
        "ma200_up": (ma200 > ma200_prev20) if not math.isnan(ma200_prev20) else None,
        "rsi14": rsi_wilder(c.iloc[-120:]),
        "atr14": atr_wilder(d.iloc[-120:]),
        "turnover20_oku": turnover20 / 1e8,
        "high20": float(d["High"].iloc[-20:].max()),
        "low20": float(d["Low"].iloc[-20:].min()),
        "high60": float(d["High"].iloc[-60:].max()),
        "last_high": float(d["High"].iloc[-1]),
        "last_low": float(d["Low"].iloc[-1]),
    }


# ---------- 業績(上位だけ) ----------
def _row(df: pd.DataFrame, names: tuple[str, ...]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            return df.loc[n].dropna()
    return None


def fetch_fundamentals(ticker: str) -> dict:
    """取れなかった項目は NaN / 空文字。yfinance(非公式)由来の参考値"""
    out = {"mcap_oku": float("nan"), "rev_yoy_pct": float("nan"), "rev_period": "",
           "equity_ratio_pct": float("nan"), "next_earnings": ""}
    try:
        t = yf.Ticker(ticker)
    except Exception:  # noqa: BLE001
        return out
    # 時価総額
    try:
        mc = t.fast_info.get("marketCap") if hasattr(t.fast_info, "get") else t.fast_info["marketCap"]
        if mc:
            out["mcap_oku"] = float(mc) / 1e8
    except Exception:  # noqa: BLE001
        pass
    # 直近四半期の売上 前年同期比(4四半期前と比べる)
    try:
        rev = _row(t.quarterly_income_stmt, ("Total Revenue", "Operating Revenue"))
        if rev is not None and len(rev) >= 5:
            rev = rev.sort_index(ascending=False)
            if rev.iloc[4] > 0:
                out["rev_yoy_pct"] = (rev.iloc[0] / rev.iloc[4] - 1) * 100
                out["rev_period"] = pd.Timestamp(rev.index[0]).strftime("%Y-%m")
    except Exception:  # noqa: BLE001
        pass
    if math.isnan(out["rev_yoy_pct"]):
        try:
            g = t.info.get("revenueGrowth")
            if g is not None:
                out["rev_yoy_pct"] = float(g) * 100
                out["rev_period"] = "info"
        except Exception:  # noqa: BLE001
            pass
    # 自己資本比率(直近四半期の自己資本 ÷ 総資産)
    try:
        bs = t.quarterly_balance_sheet
        eq = _row(bs, ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"))
        ta = _row(bs, ("Total Assets",))
        if eq is not None and ta is not None and len(eq) and len(ta):
            col = max(set(eq.index) & set(ta.index))
            out["equity_ratio_pct"] = float(eq[col]) / float(ta[col]) * 100
    except Exception:  # noqa: BLE001
        pass
    # 次回決算日
    try:
        cal = t.calendar
        ed = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if ed:
            ed = ed if isinstance(ed, (list, tuple)) else [ed]
            out["next_earnings"] = pd.Timestamp(ed[0]).strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------- 出力 ----------
def fmt(v, nd=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:,.{nd}f}"


def main() -> int:
    uni = load_universe()
    prices = download_prices(uni["ticker"].tolist())
    rows = []
    for _, u in uni.iterrows():
        d = prices.get(u["ticker"])
        if d is None:
            continue
        ind = indicators(d)
        if ind:
            rows.append({"code": u["code"], "name": u["name"], "market": u["market"], "sector": u["sector"], **ind})
    df = pd.DataFrame(rows)
    if df.empty:
        print("[error] 株価を1件も取得できませんでした")
        return 1

    data_date = df["date"].mode().iloc[0]   # 多くの銘柄の最新日 = 前営業日
    df = df[df["date"] == data_date]

    base = (df["close"] <= MAX_PRICE) & (df["turnover20_oku"] * 1e8 >= MIN_TURNOVER) & (df["close"] > df["ma200"])
    pull = base & (df["dev25_pct"].abs() <= DEV25_MAX * 100) & (df["chg_pct"] < SURGE_PCT) \
        & df["rsi14"].between(RSI_MIN, RSI_MAX)
    surge = base & (df["chg_pct"] >= SURGE_PCT)

    cand = df[pull].copy()
    cand["score"] = (cand["ma200_up"].fillna(False).astype(int) * 2 + cand["ma25_up"].astype(int)
                     + (cand["rsi14"].between(40, 55)).astype(int))
    cand = cand.sort_values(["score", "turnover20_oku"], ascending=[False, False]).reset_index(drop=True)
    watch = df[surge].sort_values("turnover20_oku", ascending=False)

    # 上位だけ業績データを付ける(1銘柄あたり数秒かかるため)
    fund_cols = ["mcap_oku", "rev_yoy_pct", "rev_period", "equity_ratio_pct", "next_earnings"]
    for c in fund_cols:
        cand[c] = "" if c in ("rev_period", "next_earnings") else float("nan")
    for i in range(min(FUND_TOP_N, len(cand))):
        f = fetch_fundamentals(cand.at[i, "code"] + ".T")
        for c in fund_cols:
            cand.at[i, c] = f[c]
        time.sleep(0.5)
    print(f"[info] 業績データ: 上位 {min(FUND_TOP_N, len(cand))} 件")

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.now(JST).strftime("%Y%m%d")
    cand.to_csv(os.path.join(OUT_DIR, f"screener_{stamp}.csv"), index=False, encoding="utf-8-sig")
    cand.to_csv(os.path.join(OUT_DIR, "latest.csv"), index=False, encoding="utf-8-sig")

    lines = [
        f"# 押し目スクリーナー {datetime.now(JST).strftime('%Y-%m-%d %H:%M')} JST 実行",
        "",
        f"- データ日付(終値):**{data_date}**(yfinance、非公式。参考値)",
        f"- 対象:{len(uni)} 銘柄 / 株価取得 {len(df)} 銘柄 / 押し目条件に該当 **{len(cand)}** 銘柄 / 急騰(+{SURGE_PCT:.0f}%以上)で押し目待ち {len(watch)} 銘柄",
        f"- 条件:終値≦{MAX_PRICE:,}円、20日平均売買代金≧{MIN_TURNOVER / 1e8:.0f}億円、200日線の上、25日線から±{DEV25_MAX * 100:.0f}%以内、RSI14 {RSI_MIN}〜{RSI_MAX}、前日比+{SURGE_PCT:.0f}%未満",
        "- 並び順:200日線が上向き(2点)+25日線が上向き(1点)+RSI 40〜55(1点)の合計点、同点は売買代金の大きい順",
        "- 業績(売上の伸び・自己資本比率・下方修正)は未確認。朝のタスクが Web で確認する",
        "",
        "## 押し目候補",
        "",
        "| コード | 銘柄 | 市場 | 業種 | 終値 | 前日比% | 25日線 | 乖離25% | 25日線↑ | 200日線 | 乖離200% | 200日線↑ | RSI14 | ATR14 | 売買代金20日(億) | 20日安値 | 20日高値 | 60日高値 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in cand.head(TOP_N).iterrows():
        lines.append(
            f"| {r.code} | {r['name']} | {r.market} | {r.sector} | {fmt(r.close)} | {fmt(r.chg_pct, 2)} | {fmt(r.ma25)} | "
            f"{fmt(r.dev25_pct, 2)} | {'○' if r.ma25_up else '×'} | {fmt(r.ma200)} | {fmt(r.dev200_pct, 2)} | "
            f"{'○' if r.ma200_up else ('×' if r.ma200_up is False else '-')} | {fmt(r.rsi14, 0)} | {fmt(r.atr14)} | "
            f"{fmt(r.turnover20_oku)} | {fmt(r.low20)} | {fmt(r.high20)} | {fmt(r.high60)} |"
        )
    lines += ["", f"## 業績(上位{min(FUND_TOP_N, len(cand))}件、yfinance。取れない項目は「-」)", "",
              "- 売上前年比:直近四半期の売上を4四半期前と比較(期の欄が info のときは yfinance の概算値)",
              "- 自己資本比率:直近四半期の自己資本÷総資産。下方修正の有無はここでは分からない",
              "",
              "| コード | 銘柄 | 業種 | 時価総額(億) | 売上前年比% | 期 | 自己資本比率% | 次回決算日 |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in cand.head(FUND_TOP_N).iterrows():
        lines.append(f"| {r.code} | {r['name']} | {r.sector} | {fmt(r.mcap_oku, 0)} | {fmt(r.rev_yoy_pct, 1)} | "
                     f"{r.rev_period or '-'} | {fmt(r.equity_ratio_pct, 1)} | {r.next_earnings or '-'} |")
    lines += ["", "## 押し目待ち(前日に急騰)", "",
              "| コード | 銘柄 | 業種 | 終値 | 前日比% | 25日線 | 乖離25% | RSI14 | 売買代金20日(億) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in watch.head(15).iterrows():
        lines.append(f"| {r.code} | {r['name']} | {r.sector} | {fmt(r.close)} | {fmt(r.chg_pct, 2)} | {fmt(r.ma25)} | "
                     f"{fmt(r.dev25_pct, 2)} | {fmt(r.rsi14, 0)} | {fmt(r.turnover20_oku)} |")

    md = "\n".join(lines) + "\n"
    for name in (f"screener_{stamp}.md", "latest.md"):
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            f.write(md)
    print(f"[info] 書き出し完了: 押し目候補 {len(cand)} 件 / データ日付 {data_date}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
