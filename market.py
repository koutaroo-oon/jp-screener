"""
地合いデータ(指数・為替・米国株)を yfinance で取得して output/market.md に書き出す。
米国市場の引け(冬は日本時間6:00、夏は5:00)の後に動かす想定。
数値は yfinance(非公式)由来の参考値。各行に「その値の日付」を付ける。
"""

from __future__ import annotations

import math
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

JST = timezone(timedelta(hours=9))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "market.md")

# (表示名, yfinanceのティッカー, 小数桁)
SYMBOLS = [
    ("日経平均", "^N225", 2),
    ("TOPIX", "^TOPX", 2),
    ("TOPIX連動ETF(1306、TOPIXが取れない日の代わり)", "1306.T", 1),
    ("東証グロース250連動ETF(2516)", "2516.T", 1),
    ("ドル円", "JPY=X", 3),
    ("NYダウ", "^DJI", 2),
    ("S&P500", "^GSPC", 2),
    ("ナスダック総合", "^IXIC", 2),
    ("フィラデルフィア半導体指数(SOX)", "^SOX", 2),
    ("米10年債利回り(%)", "^TNX", 3),
    ("VIX", "^VIX", 2),
    ("日経平均先物(CME、円建て)", "NIY=F", 0),
]


def last_two(ticker: str) -> tuple[str, float, float, float] | None:
    """(日付, 終値, 前日終値, 25日平均) を返す"""
    try:
        d = yf.download(ticker, period="3mo", interval="1d", auto_adjust=False, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        c = d["Close"].dropna()
        if len(c) < 2:
            return None
        ma25 = float(c.iloc[-25:].mean()) if len(c) >= 25 else math.nan
        return c.index[-1].strftime("%Y-%m-%d"), float(c.iloc[-1]), float(c.iloc[-2]), ma25
    except Exception as e:  # noqa: BLE001
        print(f"[warn] {ticker}: {e}")
        return None


def main() -> int:
    now = datetime.now(JST)
    lines = [
        f"# 地合いデータ {now.strftime('%Y-%m-%d %H:%M')} JST 取得",
        "",
        "- 出典:yfinance(Yahoo! Finance の非公式ライブラリ)。参考値",
        "- 「日付」はその値の取引日(現地)。前営業日・直近セッションの値かを必ず確認すること",
        "- 日経平均先物は CME の円建て(大阪の夜間取引ではない)",
        "",
        "| 項目 | ティッカー | 日付 | 終値 | 前日比 | 前日比% |",
        "|---|---|---|---|---|---|",
    ]
    ok = 0
    regime = []
    for name, tk, nd in SYMBOLS:
        r = last_two(tk)
        if r is None:
            lines.append(f"| {name} | {tk} | - | 未取得 | - | - |")
            continue
        date, last, prev, ma25 = r
        if tk in ("^N225", "^TOPX", "1306.T", "2516.T") and not math.isnan(ma25):
            regime.append(f"- {name}:25日線 {ma25:,.{nd}f} の{'上' if last >= ma25 else '**下**'}"
                          f"(乖離 {(last / ma25 - 1) * 100:+.1f}%、{date})")
        diff = last - prev
        pct = (last / prev - 1) * 100 if prev else math.nan
        lines.append(f"| {name} | {tk} | {date} | {last:,.{nd}f} | {diff:+,.{nd}f} | {pct:+.2f}% |")
        ok += 1
    weak = sum("**下**" in x for x in regime)
    lines += ["", "## 地合いの判定(25日線との位置)", ""] + (regime or ["- 未取得"])
    if regime:
        lines.append("")
        lines.append("- 判定:**地合いが弱い(25日線の下にある指数あり)**。新規の買いは慎重に、株数を控えめに"
                     if weak else "- 判定:主要指数はすべて25日線の上")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[info] market.md: {ok}/{len(SYMBOLS)} 件取得")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
