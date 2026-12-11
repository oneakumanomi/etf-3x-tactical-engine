import json
import os
from datetime import datetime, timezone
import requests
import yfinance as yf
from indicators import fetch_ohlcv, compute_indicators, get_intraday_vwap

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

TARGETS = {
    "SOXX": {"title": "Semiconductores (SOXX)", "bull": "SOXL", "bear": "SOXS"},
    "QQQ": {"title": "Nasdaq-100 (QQQ)", "bull": "TQQQ", "bear": "SQQQ"},
}

OPTIONS_STATE_FILE = "data/options_state.json"
BACKTEST_STATS_FILE = "data/backtest_stats.json"


def load_json(path: str) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                content = f.read().strip()
                if content:
                    return json.loads(content)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def analyze_options(ticker: str, prev_state: dict) -> tuple[dict, dict]:
    """Analiza vencimientos próximos (<= 14 días) buscando UOA en Calls y Puts."""
    tk = yf.Ticker(ticker)
    expirations = tk.options
    if not expirations:
        return {}, {}

    today = datetime.now(timezone.utc).date()
    near_exps = []
    for exp_str in expirations:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        dte = (exp_date - today).days
        if 0 <= dte <= 14:
            near_exps.append((exp_str, dte))

    if not near_exps:
        near_exps = [(expirations[0], 15)]

    call_vol, put_vol = 0, 0
    call_oi, put_oi = 0, 0
    iv_list = []
    max_call_vol_oi, max_put_vol_oi = 0.0, 0.0
    nearest_dte = near_exps[0][1]

    for exp_str, _ in near_exps[:2]:
        chain = tk.option_chain(exp_str)
        calls, puts = chain.calls, chain.puts

        call_vol += int(calls["volume"].fillna(0).sum())
        put_vol += int(puts["volume"].fillna(0).sum())
        call_oi += int(calls["openInterest"].fillna(0).sum())
        put_oi += int(puts["openInterest"].fillna(0).sum())

        valid_c = calls[calls["openInterest"] >= 100]
        if not valid_c.empty:
            max_call_vol_oi = max(max_call_vol_oi, float((valid_c["volume"] / valid_c["openInterest"]).max()))

        valid_p = puts[puts["openInterest"] >= 100]
        if not valid_p.empty:
            max_put_vol_oi = max(max_put_vol_oi, float((valid_p["volume"] / valid_p["openInterest"]).max()))

        iv_list.extend(calls["impliedVolatility"].dropna().tolist())
        iv_list.extend(puts["impliedVolatility"].dropna().tolist())

    avg_iv = float(sum(iv_list) / len(iv_list)) if iv_list else 0.0
    curr_snapshot = {
        "call_oi": call_oi,
        "put_oi": put_oi,
        "avg_iv": round(avg_iv, 4),
    }

    prev_c_oi = prev_state.get("call_oi", call_oi) or 1
    prev_p_oi = prev_state.get("put_oi", put_oi) or 1
    prev_iv = prev_state.get("avg_iv", avg_iv) or 1

    metrics = {
        "dte": nearest_dte,
        "call_vol": call_vol,
        "put_vol": put_vol,
        "max_call_vol_oi": round(max_call_vol_oi, 2),
        "max_put_vol_oi": round(max_put_vol_oi, 2),
        "delta_call_oi_pct": round(((call_oi - prev_c_oi) / prev_c_oi) * 100, 1),
        "delta_put_oi_pct": round(((put_oi - prev_p_oi) / prev_p_oi) * 100, 1),
        "delta_iv_pct": round(((avg_iv - prev_iv) / prev_iv) * 100, 1),
    }
    return metrics, curr_snapshot


def evaluate_pair(base: str, cfg: dict, opt_state: dict, bt_stats: dict) -> tuple[str | None, str | None, dict]:
    b_df = compute_indicators(fetch_ohlcv(base, period="1y"))
    bull_df = compute_indicators(fetch_ohlcv(cfg["bull"], period="6mo"))
    bear_df = compute_indicators(fetch_ohlcv(cfg["bear"], period="6mo"))

    row = b_df.iloc[-1]
    prev = b_df.iloc[-2]
    bull_row = bull_df.iloc[-1]
    bear_row = bear_df.iloc[-1]
    vwap = get_intraday_vwap(base)

    opt_metrics, new_opt_snapshot = analyze_options(base, opt_state.get(base, {}))

    close_p = round(float(row["Close"]), 2)
    ret_base = round(float(row["Ret1D"]) * 100, 2)
    rsi_val = round(float(row["RSI"]), 1)
    bull_rvol = round(float(bull_row["RVOL"]), 2)
    bear_rvol = round(float(bear_row["RVOL"]), 2)

    # Si no hubo volumen inusual (< 1.4x) y no es ejecución manual, devuelve resumen compacto
    is_manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    if not is_manual and bull_row["RVOL"] < 1.4 and bear_row["RVOL"] < 1.4:
        trend_tag = "sobre SMA50" if row["Close"] >= row["SMA50"] else "bajo SMA50"
        brief = (
            f"• **{cfg['title']}:** ${close_p} ({ret_base:+.2f}%) | RSI: **{rsi_val}** ({trend_tag}) | "
            f"RVOL: `{cfg['bull']}` **{bull_rvol}x** vs `{cfg['bear']}` **{bear_rvol}x**"
        )
        return None, brief, new_opt_snapshot

    score = 0
    bullets = []

    # 1. Duelo RVOL Alcista vs Bajista
    ret_bull = round(float(bull_row["Ret1D"]) * 100, 2)

    if bull_rvol >= 1.8 and bear_rvol >= 1.8:
        bullets.append(
            f"• **Choque de Volumen (RVOL):** `{cfg['bull']}` (**{bull_rvol}x**) y `{cfg['bear']}` (**{bear_rvol}x**) superan ampliamente su promedio simultáneamente."
        )
    elif bull_rvol >= 1.4 and bull_row["Ret1D"] > 0:
        score += 2
        bullets.append(
            f"• **Volumen Inusual (RVOL):** `{cfg['bull']}` registra **{bull_rvol}x** su promedio (+{ret_bull}%), frente a `{cfg['bear']}` (**{bear_rvol}x**)."
        )
    elif (bull_rvol >= 1.4 and bull_row["Ret1D"] < 0) or bear_rvol >= 1.5:
        score -= 2
        bullets.append(
            f"• **Volumen Inusual (RVOL):** `{cfg['bull']}` marca **{bull_rvol}x** en caída ({ret_bull}%), frente a `{cfg['bear']}` (**{bear_rvol}x**)."
        )

    # 2. Flujo de Capital (CMF) y OBV
    cmf_bull = round(float(bull_row["CMF"]), 2)
    cmf_bear = round(float(bear_row["CMF"]), 2)
    if cmf_bull >= 0.12 and row["OBV"] > row["OBV_MA10"]:
        score += 2
        bullets.append(f"• **Flujo y Acumulación:** Entradas netas en `{cfg['bull']}` (`CMF +{cmf_bull}`); OBV por encima de su media.")
