"""
日本株 押し目スクリーナー v3(GitHub Actions で前日の夕方〜深夜に自動実行する想定)

やること
1. JPX の上場銘柄一覧(data_j.xlsx)から、プライム・スタンダード・グロースの内国株を取得
   (取れない場合は、同じフォルダの universe.csv を使う)
2. yfinance で約1年半分の日足を取得
3. 25日線・200日線・RSI14・ATR14・売買代金・相対的な強さ(RS)・52週高値・出来高の細り などを計算
4. 「勢いのある上昇トレンド中の、健全な押し目」の条件で絞り込み、
   指値・逆指値・目標・リスクリワード比・株数の目安を計算する
5. 上位だけ業績(時価総額・売上の伸び・自己資本比率・次回決算日)を取る。下方修正の有無は見ない
6. 毎日の候補を output/history/picks.csv に記録し、過去の候補が
   「指値で約定したか → 目標と逆指値のどちらに先に届いたか」を集計して output/performance.md に書く

注意
- yfinance は Yahoo! Finance の非公式ライブラリ。数値は参考値として扱う
- 成績の集計は日足だけで判定する簡易版。同じ日に目標と逆指値の両方に届いた日は「損切り」とみなす(保守的)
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

# ===== 資金ルール(総資金350万円) =====
MAX_LOSS = 70_000           # 1トレードの許容損失(2%)
MAX_POSITION = 875_000      # 1銘柄の投入上限(25%)
MAX_PRICE = MAX_POSITION / 100   # 100株で上限以内 = 8,750円以下

# ===== 基本の条件 =====
MIN_TURNOVER = 3e8          # 20日平均売買代金 3億円以上
DEV25_MAX = 0.03            # 25日線から±3%以内
RSI_MIN, RSI_MAX = 35, 60   # RSI(14)
SURGE_PCT = 5.0             # 前日比+5%以上は「押し目待ち」に回す

# ===== A. 勢い =====
RS_MIN = 70                 # 3か月・6か月の上昇率の順位(全銘柄中のパーセンタイル)の平均が70以上 = 上位30%
NEAR_52W_HIGH = 0.85        # 52週高値の85%以上(高値から15%以内)

# ===== B. 押し目の質 =====
DEPTH_MIN, DEPTH_MAX = 3.0, 12.0   # 20日高値からの下落率(%)
VOL_DRY_MAX = 1.0           # 直近5日の平均出来高 ÷ 20日平均出来高。1.0未満なら「売りが細っている」(点数で評価)

# ===== C. リスクリワード =====
RR_MIN = 1.5

# ===== D. 決算 =====
EARNINGS_WARN_DAYS = 14

# ===== 実行時刻のガード =====
CLOSE_FINAL_HM = (16, 0)    # この時刻(JST)より前の実行では、当日の足を「場中の未確定値」とみなして使わない

TOP_N = 30                  # Markdown に載せる最大件数
FUND_TOP_N = 60             # 業績データを取る上位件数
HOLD_DAYS = 20              # 成績集計:約定から20営業日で打ち切り(その日の終値で評価)
FILL_DAYS = 5               # 成績集計:候補に出てから5営業日以内に指値に届かなければ「未約定」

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


# ---------- 実行時刻・データ日付のガード ----------
def drop_unfinished_bar(d: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """引け後の確定前(当日 16:00 JST より前)に実行されたら、当日の足を落とす。
    GitHub の定時実行は数時間遅れて場中に動くことがあり、そのままだと場中の値を終値として扱ってしまう。"""
    if (now.hour, now.minute) >= CLOSE_FINAL_HM or d.empty:
        return d
    today = now.date()
    idx_dates = pd.Index([pd.Timestamp(x).date() for x in d.index])
    return d[idx_dates < today]


def expected_data_date(now: datetime) -> str:
    """いま取れているはずの終値の日付。16:00 JST 以降なら今日、それより前なら前の平日(祝日は考えない)"""
    d = now.date()
    if (now.hour, now.minute) < CLOSE_FINAL_HM:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def read_published_date(path: str) -> str | None:
    """公開済みの latest.md から「データ日付(終値)」を読む。無ければ None"""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "データ日付" in line and "**" in line:
                return line.split("**")[1]
    return None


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


def fill_last_bar_from_intraday(prices: dict[str, pd.DataFrame], expected: str) -> int:
    """日足に expected の足がまだ無い銘柄について、yfinance の60分足から expected の日足を作って足す。
    yfinance の日足は、東証の終値が翌朝まで載らない日があるため。足した銘柄数を返す。
    60分足の出来高は引けの売買を含まないことがあるので、出来高はやや少なめになりうる(参考値)"""
    need = [t for t, d in prices.items() if pd.Timestamp(d.index[-1]).strftime("%Y-%m-%d") < expected]
    if not need:
        return 0
    filled = 0
    for i in range(0, len(need), BATCH):
        chunk = need[i:i + BATCH]
        try:
            data = yf.download(chunk, period="5d", interval="60m", group_by="ticker",
                               auto_adjust=False, threads=True, progress=False)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 60分足の取得に失敗: {e}")
            continue
        for t in chunk:
            try:
                h = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                h = h.dropna(subset=["Close"])
                if h.empty:
                    continue
                idx = h.index.tz_convert("Asia/Tokyo") if h.index.tz is not None else h.index
                day = h[idx.strftime("%Y-%m-%d") == expected]
                if day.empty:
                    continue
                d = prices[t]
                ts = pd.Timestamp(expected)
                if d.index.tz is not None:
                    ts = ts.tz_localize(d.index.tz)
                bar = {"Open": float(day["Open"].iloc[0]), "High": float(day["High"].max()),
                       "Low": float(day["Low"].min()), "Close": float(day["Close"].iloc[-1]),
                       "Volume": float(day["Volume"].sum())}
                if "Adj Close" in d.columns:
                    bar["Adj Close"] = bar["Close"]
                prices[t] = pd.concat([d, pd.DataFrame([bar], index=pd.DatetimeIndex([ts], name=d.index.name))])
                filled += 1
            except Exception:  # noqa: BLE001
                pass
        print(f"[info] 60分足で補完: {min(i + BATCH, len(need))}/{len(need)} 確認済み、{filled} 銘柄に {expected} の足を追加")
        time.sleep(1)
    return filled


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
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    if len(c) < 30:
        return None
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    ma25 = float(c.iloc[-25:].mean())
    ma25_prev5 = float(c.iloc[-30:-5].mean())
    has200 = len(c) >= 200
    ma200 = float(c.iloc[-200:].mean()) if has200 else float("nan")
    ma200_prev20 = float(c.iloc[-220:-20].mean()) if len(c) >= 220 else float("nan")
    vol20 = float(v.iloc[-20:].mean())
    atr = atr_wilder(d.iloc[-120:])
    high20, low20 = float(h.iloc[-20:].max()), float(l.iloc[-20:].min())
    high60 = float(h.iloc[-60:].max())
    high252 = float(h.iloc[-252:].max())
    return {
        "date": c.index[-1].strftime("%Y-%m-%d"),
        "close": last,
        "chg_pct": (last / prev - 1) * 100,
        "ma25": ma25,
        "ma25_up": ma25 > ma25_prev5,
        "dev25_pct": (last / ma25 - 1) * 100,
        "ma200": ma200,
        "dev200_pct": (last / ma200 - 1) * 100 if has200 else float("nan"),
        "ma200_up": bool(ma200 > ma200_prev20) if not math.isnan(ma200_prev20) else False,
        "rsi14": rsi_wilder(c.iloc[-120:]),
        "atr14": atr,
        "atr_pct": atr / last * 100 if last else float("nan"),
        "turnover20_oku": float((c * v).iloc[-20:].mean()) / 1e8,
        "ret63_pct": (last / float(c.iloc[-64]) - 1) * 100 if len(c) > 64 else float("nan"),
        "ret126_pct": (last / float(c.iloc[-127]) - 1) * 100 if len(c) > 127 else float("nan"),
        "high20": high20,
        "low20": low20,
        "high60": high60,
        "high52w": high252,
        "from52w_pct": (last / high252 - 1) * 100,
        "depth20_pct": (1 - last / high20) * 100,
        "vol_ratio5": float(v.iloc[-5:].mean()) / vol20 if vol20 else float("nan"),
        "last_high": float(h.iloc[-1]),
        "last_low": float(l.iloc[-1]),
    }


def plan(r: pd.Series) -> dict:
    """指値・逆指値・目標・RR・株数の目安(日足から機械的に計算。最終判断はチャートで)"""
    entry = r.ma25 if r.close >= r.ma25 else r.close          # 25日線付近で待つ。すでに下なら終値付近
    stop = min(r.low20, r.ma25 - r.atr14)                     # 20日安値と「25日線−ATR」の低いほう
    stop = stop - 0.1 * r.atr14 if stop == r.low20 else stop  # 安値ちょうどは刈られやすいので少し下
    stop = min(stop, entry - r.atr14)                         # 指値から最低でもATR1本分は離す(下ヒゲで刈られないように)
    target = r.high60
    risk = entry - stop
    rr = (target - entry) / risk if risk > 0 else float("nan")
    shares = 0
    if risk > 0 and entry > 0:
        shares = int(min(MAX_LOSS / risk, MAX_POSITION / entry) // 100 * 100)
    return {"entry": entry, "stop": stop, "target": target, "rr": rr, "shares": shares,
            "max_loss": shares * risk if shares else float("nan")}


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


# ---------- 成績の記録と集計 ----------
HIST_COLS = ["date", "tier", "code", "name", "sector", "close", "entry", "stop", "target", "rr"]


def record_picks(picks: pd.DataFrame, path: str) -> pd.DataFrame:
    """同じ (date, code) は最初の1回だけ記録する(1日3回実行されるため)"""
    new = picks[HIST_COLS].copy()
    if os.path.exists(path):
        old = pd.read_csv(path, dtype={"code": str})
        all_ = pd.concat([old, new], ignore_index=True)
    else:
        all_ = new
    all_ = all_.drop_duplicates(subset=["date", "code"], keep="first").sort_values(["date", "tier", "code"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    all_.to_csv(path, index=False, encoding="utf-8-sig")
    return all_


def evaluate_pick(p: pd.Series, d: pd.DataFrame | None) -> dict:
    """候補の翌営業日から、指値で約定 → 逆指値か目標か(先に届いたほう)を日足で判定"""
    res = {"status": "データなし", "fill_date": "", "exit_date": "", "fill": np.nan, "exit": np.nan, "r": np.nan}
    if d is None:
        return res
    bars = d[d.index > pd.Timestamp(p.date)]
    if bars.empty:
        res["status"] = "待機中"
        return res
    risk_unit = p.entry - p.stop
    filled_at = None
    for i, (ts, b) in enumerate(bars.iterrows()):
        if filled_at is None:
            if i >= FILL_DAYS:
                res["status"] = "未約定"
                return res
            if b.Low <= p.entry:
                filled_at = i
                fill = min(p.entry, b.Open)          # 窓を開けて下に始まったら始値で約定
                res.update(fill_date=ts.strftime("%Y-%m-%d"), fill=fill)
                if b.Low <= p.stop:                  # 約定した日に逆指値にも届いた
                    ex = min(p.stop, b.Open)
                    res.update(status="損切り", exit_date=ts.strftime("%Y-%m-%d"), exit=ex,
                               r=(ex - fill) / risk_unit)
                    return res
            continue
        if b.Low <= p.stop:                          # 同じ日に両方届いたら損切り扱い(保守的)
            ex = min(p.stop, b.Open)
            res.update(status="損切り", exit_date=ts.strftime("%Y-%m-%d"), exit=ex, r=(ex - res["fill"]) / risk_unit)
            return res
        if b.High >= p.target:
            ex = max(p.target, b.Open)
            res.update(status="利確", exit_date=ts.strftime("%Y-%m-%d"), exit=ex, r=(ex - res["fill"]) / risk_unit)
            return res
        if i - filled_at >= HOLD_DAYS:
            ex = float(b.Close)
            res.update(status="期限", exit_date=ts.strftime("%Y-%m-%d"), exit=ex, r=(ex - res["fill"]) / risk_unit)
            return res
    if filled_at is None:
        res["status"] = "待機中" if len(bars) < FILL_DAYS else "未約定"
    else:
        last = float(bars.Close.iloc[-1])
        res.update(status="保有中", r=(last - res["fill"]) / risk_unit)
    return res


def write_performance(hist: pd.DataFrame, prices: dict[str, pd.DataFrame], out_dir: str) -> None:
    rows = []
    for _, p in hist.iterrows():
        rows.append({**p.to_dict(), **evaluate_pick(p, prices.get(f"{p.code}.T"))})
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(out_dir, "performance.csv"), index=False, encoding="utf-8-sig")

    def summary(sub: pd.DataFrame, label: str) -> list[str]:
        closed = sub[sub.status.isin(["利確", "損切り", "期限"])]
        n_fill = sub.status.isin(["利確", "損切り", "期限", "保有中"]).sum()
        win = (closed.r > 0).sum()
        line = (f"| {label} | {len(sub)} | {n_fill} | {len(closed)} | {(closed.status == '利確').sum()} | "
                f"{(closed.status == '損切り').sum()} | {(closed.status == '期限').sum()} | "
                f"{(win / len(closed) * 100):.0f}% | {closed.r.mean():+.2f} |" if len(closed) else
                f"| {label} | {len(sub)} | {n_fill} | 0 | 0 | 0 | 0 | - | - |")
        return [line]

    lines = [
        f"# スクリーナー候補の成績(自動集計、{datetime.now(JST).strftime('%Y-%m-%d %H:%M')} JST)",
        "",
        "- 判定方法:候補に出た翌営業日から5営業日以内に指値(entry)に届けば約定。約定後、逆指値と目標のどちらに先に届いたかを日足で判定。",
        f"  同じ日に両方届いた日は損切り扱い。約定から{HOLD_DAYS}営業日たったらその日の終値で評価(期限)",
        "- R:損切り幅を1としたときの損益(例:+1.5R = 損切り幅の1.5倍の利益)。平均Rがプラスなら、条件どおり機械的に取引して利益が出ていた計算",
        "- 手数料・金利・スリッページは含まない。件数が少ないうちは偶然の影響が大きいので、30件以上たまるまで結論を出さない",
        "",
        "| 区分 | 候補数 | 約定 | 決着 | 利確 | 損切り | 期限 | 勝率 | 平均R |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += summary(ev, "全体")
    for t in ("本命", "準候補"):
        lines += summary(ev[ev.tier == t], t)
    lines += ["", "## 直近の候補(新しい順に40件)", "",
              "| 日付 | 区分 | コード | 銘柄 | 指値 | 逆指値 | 目標 | RR | 状態 | 約定日 | 決着日 | R |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ev.sort_values("date", ascending=False).head(40).iterrows():
        lines.append(f"| {r.date} | {r.tier} | {r.code} | {r['name']} | {r.entry:,.1f} | {r.stop:,.1f} | {r.target:,.1f} | "
                     f"{r.rr:.2f} | {r.status} | {r.fill_date or '-'} | {r.exit_date or '-'} | "
                     f"{'-' if pd.isna(r.r) else f'{r.r:+.2f}'} |")
    with open(os.path.join(out_dir, "performance.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------- 出力 ----------
def fmt(v, nd=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:,.{nd}f}"


def yn(b) -> str:
    return "○" if bool(b) else "×"


def main() -> int:
    # 毎時実行するので、期待する日付の終値がもう公開済みなら何もしない
    published = read_published_date(os.path.join(OUT_DIR, "latest.md"))
    expected = expected_data_date(datetime.now(JST))
    if published and published >= expected:
        print(f"[info] {published} の終値は公開済み(期待 {expected})。今回はスキップします")
        return 0

    uni = load_universe()
    prices = download_prices(uni["ticker"].tolist())
    now = datetime.now(JST)
    prices = {t: d for t, d in ((t, drop_unfinished_bar(d, now)) for t, d in prices.items()) if len(d) >= 30}
    n_filled = fill_last_bar_from_intraday(prices, expected)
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

    data_date = df["date"].mode().iloc[0]   # 多くの銘柄の最新日 = 直近の取引日
    df = df[df["date"] == data_date].copy()

    # yfinance は深夜〜早朝に直近の日足が一時的に消え、前々日のデータが返ることがある。
    # 公開済みのデータより古いときは上書きしない(朝のタスクが古いデータを読まないように)
    if published and data_date <= published:
        print(f"[warn] 取得データの日付 {data_date} が公開済み {published} より新しくないので、書き出しをやめます"
              f"(yfinance に {expected} の足がまだ無い可能性)")
        return 0

    # A. 相対的な強さ(全銘柄の中での順位。0〜100、大きいほど強い)
    df["rs"] = (df["ret63_pct"].rank(pct=True) * 50 + df["ret126_pct"].rank(pct=True) * 50).round(0)

    base = ((df.close <= MAX_PRICE) & (df.turnover20_oku * 1e8 >= MIN_TURNOVER)
            & (df.close > df.ma200) & df.ma200_up)
    pull = base & (df.dev25_pct.abs() <= DEV25_MAX * 100) & (df.chg_pct < SURGE_PCT) & df.rsi14.between(RSI_MIN, RSI_MAX)
    cand = df[pull].copy()

    # C. 指値・逆指値・目標・RR・株数
    if not cand.empty:
        cand = pd.concat([cand, cand.apply(plan, axis=1, result_type="expand")], axis=1)
        cand["shares"] = cand["shares"].astype(int)
    else:
        for c in ("entry", "stop", "target", "rr", "shares", "max_loss"):
            cand[c] = []
    rr_ok = (cand.rr >= RR_MIN) & (cand.shares >= 100)

    momentum = (cand.rs >= RS_MIN) & (cand.from52w_pct >= (NEAR_52W_HIGH - 1) * 100)      # A
    quality = cand.ma25_up & cand.depth20_pct.between(DEPTH_MIN, DEPTH_MAX)               # B
    cand["tier"] = np.where(rr_ok & momentum & quality, "本命", np.where(rr_ok, "準候補", ""))
    cand["vol_dry"] = cand.vol_ratio5 < VOL_DRY_MAX
    cand["score"] = (cand.vol_dry.astype(int) + cand.rsi14.between(40, 55).astype(int)
                     + cand.ma25_up.astype(int) + (cand.rs >= RS_MIN).astype(int))
    n_pull, n_rr_ng = len(cand), int((~rr_ok).sum())
    cand = cand[cand.tier != ""].copy()
    cand["tier_order"] = (cand.tier == "準候補").astype(int)
    cand = cand.sort_values(["tier_order", "score", "rs", "turnover20_oku"],
                            ascending=[True, False, False, False]).reset_index(drop=True)

    # D. 上位だけ業績と決算日
    fund_cols = ["mcap_oku", "rev_yoy_pct", "rev_period", "equity_ratio_pct", "next_earnings"]
    for c in fund_cols:
        cand[c] = "" if c in ("rev_period", "next_earnings") else float("nan")
    n_fund = min(FUND_TOP_N, len(cand))
    for i in range(n_fund):
        f = fetch_fundamentals(cand.at[i, "code"] + ".T")
        for c in fund_cols:
            cand.at[i, c] = f[c]
        time.sleep(0.5)
    today = datetime.now(JST).date()

    def soon(s: str) -> bool:
        try:
            return 0 <= (datetime.strptime(s, "%Y-%m-%d").date() - today).days <= EARNINGS_WARN_DAYS
        except Exception:  # noqa: BLE001
            return False
    cand["earnings_soon"] = cand.next_earnings.apply(soon)
    print(f"[info] 業績データ: 上位 {n_fund} 件")

    watch = df[base & (df.chg_pct >= SURGE_PCT)].sort_values("rs", ascending=False)

    # 保存
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = data_date.replace("-", "")   # ファイル名はデータ日付(終値の日)で付ける
    drop = ["tier_order"]
    cand.drop(columns=drop).to_csv(os.path.join(OUT_DIR, f"screener_{stamp}.csv"), index=False, encoding="utf-8-sig")
    cand.drop(columns=drop).to_csv(os.path.join(OUT_DIR, "latest.csv"), index=False, encoding="utf-8-sig")

    n_main = int((cand.tier == "本命").sum())
    lines = [
        f"# 押し目スクリーナー v3 {datetime.now(JST).strftime('%Y-%m-%d %H:%M')} JST 実行",
        "",
        f"- データ日付(終値):**{data_date}**(yfinance、非公式。参考値)"
        + (f"。日足に未反映の {n_filled} 銘柄は60分足から終値を補完" if n_filled else ""),
        f"- 対象 {len(uni)} 銘柄/株価取得 {len(df)} 銘柄/押し目の位置 {n_pull} 銘柄 → うちRR{RR_MIN}未満などで除外 {n_rr_ng} → "
        f"**本命 {n_main}**/準候補 {len(cand) - n_main}/急騰で押し目待ち {len(watch)}",
        f"- 共通条件:終値≦{MAX_PRICE:,.0f}円、20日平均売買代金≧{MIN_TURNOVER / 1e8:.0f}億円、200日線の上かつ上向き、"
        f"25日線から±{DEV25_MAX * 100:.0f}%以内、RSI14 {RSI_MIN}〜{RSI_MAX}、前日比+{SURGE_PCT:.0f}%未満、RR≧{RR_MIN}、100株以上買える",
        f"- 本命の追加条件:RS(3か月・6か月の上昇率の順位)≧{RS_MIN}、52週高値から{(1 - NEAR_52W_HIGH) * 100:.0f}%以内、"
        f"25日線が上向き、20日高値から{DEPTH_MIN:.0f}〜{DEPTH_MAX:.0f}%下げている",
        "- 点数(同じ区分の中の並び順):出来高が細っている(直近5日<20日平均)+RSI 40〜55+25日線が上向き+RS≧70。各1点",
        f"- 計画の目安:指値=25日線(終値が下なら終値)、逆指値=20日安値と「25日線−ATR」の低いほう、目標=60日高値、"
        f"株数=損失{MAX_LOSS / 1e4:.0f}万円以内かつ投入{MAX_POSITION / 1e4:.1f}万円以内。最終判断はチャートで",
        "- 業績は上位のみ yfinance で取得。下方修正の有無は見ていない",
        "",
        "## 候補(本命 → 準候補の順)",
        "",
        "| 区分 | 点 | コード | 銘柄 | 業種 | 終値 | 前日比% | 乖離25% | RSI | RS | 52週高値比% | 20日高値比% | 出来高比5/20 | 指値 | 逆指値 | 目標 | RR | 株数 | 最大損失 | 売買代金(億) | 決算 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in cand.head(TOP_N).iterrows():
        er = (f"⚠{r.next_earnings}" if r.earnings_soon else (r.next_earnings or "-"))
        lines.append(
            f"| {r.tier} | {r.score} | {r.code} | {r['name']} | {r.sector} | {fmt(r.close)} | {fmt(r.chg_pct, 2)} | "
            f"{fmt(r.dev25_pct, 2)} | {fmt(r.rsi14, 0)} | {fmt(r.rs, 0)} | {fmt(r.from52w_pct, 1)} | {fmt(-r.depth20_pct, 1)} | "
            f"{fmt(r.vol_ratio5, 2)} | {fmt(r.entry)} | {fmt(r.stop)} | {fmt(r.target)} | {fmt(r.rr, 2)} | {r.shares:,} | "
            f"{fmt(r.max_loss, 0)} | {fmt(r.turnover20_oku)} | {er} |")
    lines += ["", f"## 業績(上位{n_fund}件、yfinance。取れない項目は「-」)", "",
              "- 売上前年比:直近四半期の売上を4四半期前と比較(期が info のときは yfinance の概算値)。自己資本比率:直近四半期",
              "",
              "| コード | 銘柄 | 時価総額(億) | 売上前年比% | 期 | 自己資本比率% | 次回決算日 |",
              "|---|---|---|---|---|---|---|"]
    for _, r in cand.head(n_fund).iterrows():
        lines.append(f"| {r.code} | {r['name']} | {fmt(r.mcap_oku, 0)} | {fmt(r.rev_yoy_pct, 1)} | {r.rev_period or '-'} | "
                     f"{fmt(r.equity_ratio_pct, 1)} | {r.next_earnings or '-'} |")
    lines += ["", "## 押し目待ち(前日に急騰。RSの高い順)", "",
              "| コード | 銘柄 | 業種 | 終値 | 前日比% | 25日線 | 乖離25% | RSI | RS | 売買代金(億) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in watch.head(15).iterrows():
        lines.append(f"| {r.code} | {r['name']} | {r.sector} | {fmt(r.close)} | {fmt(r.chg_pct, 2)} | {fmt(r.ma25)} | "
                     f"{fmt(r.dev25_pct, 2)} | {fmt(r.rsi14, 0)} | {fmt(r.rs, 0)} | {fmt(r.turnover20_oku)} |")
    md = "\n".join(lines) + "\n"
    for name in (f"screener_{stamp}.md", "latest.md"):
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            f.write(md)

    # 成績の記録(本命すべて+準候補の上位20)と集計
    rec = pd.concat([cand[cand.tier == "本命"], cand[cand.tier == "準候補"].head(20)])
    rec = rec.assign(date=data_date)
    hist = record_picks(rec, os.path.join(OUT_DIR, "history", "picks.csv")) if not rec.empty else \
        (pd.read_csv(os.path.join(OUT_DIR, "history", "picks.csv"), dtype={"code": str})
         if os.path.exists(os.path.join(OUT_DIR, "history", "picks.csv")) else pd.DataFrame(columns=HIST_COLS))
    if not hist.empty:
        write_performance(hist, prices, OUT_DIR)
    print(f"[info] 書き出し完了: 本命 {n_main} 件/準候補 {len(cand) - n_main} 件/データ日付 {data_date}/記録 {len(hist)} 件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
