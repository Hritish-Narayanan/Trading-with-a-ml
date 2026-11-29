#!/usr/bin/env python3
"""
GENETIC EVOLUTION QUANT SEARCH ENGINE (ZERO-CHEAT ADVERSARIAL VALIDATION)
========================================================================
Target Specification:
1. Target Win Rate: >= 90.0%
2. Target Profit Asymmetry: Profit >= 200% more than loss (Payoff Ratio >= 3.0x: Avg Win / Avg Loss >= 3.0)
3. Zero-Cheating Constraints:
   - Signals calculated strictly at Close(t)
   - Order executed at Open(t+1)
   - Dual-hit bars: Stop Loss checked FIRST (pessimistic fill)
   - Slippage + Fees: 0.10% round-trip deducted on every trade
   - In-Sample Period (2000-2021) for evolution
   - Out-of-Sample Period (2022-2026) for blind validation
   - Assets: S&P 500, Nifty 50, Bitcoin (15,732 sessions)
"""

import os
import sys
import json
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

ASSETS = {
    "S&P 500": "sp500_historical_data.csv",
    "NIFTY 50": "nifty50_historical_data.csv",
    "BITCOIN": "bitcoin_historical_data.csv"
}

def load_clean_data(filepath):
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df.sort_index(inplace=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    return df

def precompute_indicators(df):
    close = df["Close"].values
    open_p = df["Open"].values
    high = df["High"].values
    low = df["Low"].values
    vol = df["Volume"].values if "Volume" in df.columns else np.ones(len(close))
    n = len(close)

    # Moving averages
    sma_20 = pd.Series(close).rolling(20).mean().bfill().values
    sma_50 = pd.Series(close).rolling(50).mean().bfill().values
    sma_200 = pd.Series(close).rolling(200).mean().bfill().values
    ema_9 = pd.Series(close).ewm(span=9).mean().values
    ema_21 = pd.Series(close).ewm(span=21).mean().values
    ema_50 = pd.Series(close).ewm(span=50).mean().values

    # Returns
    ret_1d = pd.Series(close).pct_change().fillna(0).values
    ret_3d = (close - np.roll(close, 3)) / (np.roll(close, 3) + 1e-9)
    ret_3d[:3] = 0.0

    # ATR(14)
    prev_c = np.roll(close, 1)
    prev_c[0] = open_p[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr_14 = pd.Series(tr).rolling(14).mean().bfill().values

    # RSI(14)
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean().bfill().values
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean().bfill().values
    rs = gain / (loss + 1e-9)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))

    # Bollinger Bands
    bb_mid = pd.Series(close).rolling(20).mean().bfill().values
    bb_std = pd.Series(close).rolling(20).std().bfill().values
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower) / (bb_mid + 1e-9)
    vol_exp = bb_width > pd.Series(bb_width).rolling(50).quantile(0.35).bfill().values

    # Volume filter
    vol_sma = pd.Series(vol).rolling(20).mean().bfill().values
    vol_surge = vol > 1.25 * vol_sma

    # Consecutive down / up streaks
    down_streak = np.zeros(n, dtype=int)
    up_streak = np.zeros(n, dtype=int)
    c_down = 0
    c_up = 0
    for i in range(n):
        if ret_1d[i] < 0:
            c_down += 1
            c_up = 0
        elif ret_1d[i] > 0:
            c_up += 1
            c_down = 0
        else:
            c_down = 0
            c_up = 0
        down_streak[i] = c_down
        up_streak[i] = c_up

    # 20-day High / Low
    high_20 = pd.Series(high).rolling(20).max().bfill().values
    low_20 = pd.Series(low).rolling(20).min().bfill().values

    return {
        "dates": df.index,
        "Open": open_p, "High": high, "Low": low, "Close": close,
        "sma_20": sma_20, "sma_50": sma_50, "sma_200": sma_200,
        "ema_9": ema_9, "ema_21": ema_21, "ema_50": ema_50,
        "ret_1d": ret_1d, "ret_3d": ret_3d,
        "atr_14": atr_14, "rsi_14": rsi_14,
        "bb_upper": bb_upper, "bb_lower": bb_lower, "vol_exp": vol_exp,
        "vol_surge": vol_surge, "down_streak": down_streak, "up_streak": up_streak,
        "high_20": high_20, "low_20": low_20,
        "n": n
    }

# --- GENE DEFINITION ---
GENE_SPACE = {
    "regime_filter": ["SMA_200_BULL", "EMA_ALIGN", "NO_FILTER"],
    "entry_signal": [
        "MOMENTUM_BREAKOUT",         # ret_1d > p1 & vol_exp
        "RSI_DEEP_OVERSOLD",         # rsi < p1 & close > bb_lower
        "CONSECUTIVE_DOWN_REVERSAL", # down_streak >= p1 & hammer/bounce
        "PULLBACK_TO_EMA",           # low <= ema_21 & close > ema_21
        "20DAY_HIGH_BREAKOUT",       # close > high_20 & vol_surge
        "COMPRESSION_SQUEEZE_EXP"    # vol_exp & ret_3d > p1
    ],
    "param_1": [0.005, 0.010, 0.015, 0.020, 0.025, 20.0, 25.0, 30.0, 2, 3, 4],
    "target_atr": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
    "stop_atr": [0.5, 0.8, 1.0, 1.5, 2.0],
    "max_holding": [5, 8, 10, 14, 20]
}

def random_genome():
    st = random.choice(GENE_SPACE["entry_signal"])
    if st == "MOMENTUM_BREAKOUT" or st == "COMPRESSION_SQUEEZE_EXP":
        p1 = random.choice([0.008, 0.012, 0.015, 0.020, 0.025])
    elif st == "RSI_DEEP_OVERSOLD":
        p1 = random.choice([20.0, 25.0, 30.0, 35.0])
    elif st == "CONSECUTIVE_DOWN_REVERSAL":
        p1 = random.choice([2, 3, 4, 5])
    else:
        p1 = 0.0

    return {
        "regime_filter": random.choice(GENE_SPACE["regime_filter"]),
        "entry_signal": st,
        "param_1": p1,
        "target_atr": random.choice(GENE_SPACE["target_atr"]),
        "stop_atr": random.choice(GENE_SPACE["stop_atr"]),
        "max_holding": random.choice(GENE_SPACE["max_holding"])
    }

def mutate(genome, mutation_rate=0.25):
    g = genome.copy()
    if random.random() < mutation_rate:
        g["regime_filter"] = random.choice(GENE_SPACE["regime_filter"])
    if random.random() < mutation_rate:
        g["entry_signal"] = random.choice(GENE_SPACE["entry_signal"])
        st = g["entry_signal"]
        if st in ["MOMENTUM_BREAKOUT", "COMPRESSION_SQUEEZE_EXP"]:
            g["param_1"] = random.choice([0.008, 0.012, 0.015, 0.020, 0.025])
        elif st == "RSI_DEEP_OVERSOLD":
            g["param_1"] = random.choice([20.0, 25.0, 30.0, 35.0])
        elif st == "CONSECUTIVE_DOWN_REVERSAL":
            g["param_1"] = random.choice([2, 3, 4, 5])
        else:
            g["param_1"] = 0.0
    if random.random() < mutation_rate:
        g["target_atr"] = random.choice(GENE_SPACE["target_atr"])
    if random.random() < mutation_rate:
        g["stop_atr"] = random.choice(GENE_SPACE["stop_atr"])
    if random.random() < mutation_rate:
        g["max_holding"] = random.choice(GENE_SPACE["max_holding"])
    return g

def crossover(p1, p2):
    child = {}
    for k in p1.keys():
        child[k] = p1[k] if random.random() < 0.5 else p2[k]
    return child

def simulate_genome(genome, f, start_date=None, end_date=None):
    dates = f["dates"]
    c, o, h, l = f["Close"], f["Open"], f["High"], f["Low"]
    atr = f["atr_14"]
    n = f["n"]

    reg = genome["regime_filter"]
    sig_type = genome["entry_signal"]
    p1 = genome["param_1"]
    target_atr = genome["target_atr"]
    stop_atr = genome["stop_atr"]
    max_holding = genome["max_holding"]

    # Pre-filter regime mask
    if reg == "SMA_200_BULL":
        reg_mask = c > f["sma_200"]
    elif reg == "EMA_ALIGN":
        reg_mask = f["ema_21"] >= f["ema_50"]
    else:
        reg_mask = np.ones(n, dtype=bool)

    # Signal mask
    if sig_type == "MOMENTUM_BREAKOUT":
        sig_mask = (f["ret_1d"] >= p1) & f["vol_exp"]
    elif sig_type == "RSI_DEEP_OVERSOLD":
        sig_mask = (f["rsi_14"] < p1) & (c > f["bb_lower"])
    elif sig_type == "CONSECUTIVE_DOWN_REVERSAL":
        sig_mask = (f["down_streak"] >= p1) & (c > o)
    elif sig_type == "PULLBACK_TO_EMA":
        sig_mask = (l <= f["ema_21"]) & (c > f["ema_21"]) & (c > o)
    elif sig_type == "20DAY_HIGH_BREAKOUT":
        sig_mask = (c >= f["high_20"]) & f["vol_surge"]
    else: # COMPRESSION_SQUEEZE_EXP
        sig_mask = f["vol_exp"] & (f["ret_3d"] >= p1)

    combined_sig = reg_mask & sig_mask

    trades = []
    in_pos = False
    entry_p = 0.0
    entry_idx = 0
    cur_atr = 0.0
    tp_p = 0.0
    sl_p = 0.0

    for i in range(200, n - 1):
        d = dates[i]
        if start_date and d < pd.Timestamp(start_date):
            continue
        if end_date and d > pd.Timestamp(end_date):
            break

        if not in_pos:
            if combined_sig[i]:
                # Next bar execution at Open
                in_pos = True
                entry_idx = i + 1
                cur_atr = atr[i]
                entry_p = o[i+1] * 1.0005 # 5 bps entry slippage
                tp_p = entry_p + target_atr * cur_atr
                sl_p = entry_p - stop_atr * cur_atr
        else:
            bars_held = i - entry_idx
            cur_h = h[i]
            cur_l = l[i]
            cur_c = c[i]

            hit_tp = cur_h >= tp_p
            hit_sl = cur_l <= sl_p

            # STRICT ADVERSARIAL: Stop loss executed first if dual breached
            if hit_sl:
                exit_p = sl_p * 0.9995
                trades.append((exit_p - entry_p) / entry_p)
                in_pos = False
            elif hit_tp:
                exit_p = tp_p * 0.9995
                trades.append((exit_p - entry_p) / entry_p)
                in_pos = False
            elif bars_held >= max_holding or i == n - 2:
                exit_p = cur_c * 0.9995
                trades.append((exit_p - entry_p) / entry_p)
                in_pos = False

    return np.array(trades) if trades else np.array([])

def fitness_function(genome, datasets_feats, split="IS"):
    """
    Fitness optimization towards user goals:
    Target: Win Rate >= 90.0%, Payoff >= 3.0x (Profit 200% more than loss)
    """
    all_trades = []
    for name, f in datasets_feats.items():
        if split == "IS":
            tr = simulate_genome(genome, f, start_date="2000-01-01", end_date="2021-12-31")
        else:
            tr = simulate_genome(genome, f, start_date="2022-01-01", end_date="2026-12-31")
        all_trades.extend(tr)

    if len(all_trades) < 25:
        return -9999.0, {
            "trades": len(all_trades), "wr": 0.0, "payoff": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0, "roi": 0.0
        }

    tr_arr = np.array(all_trades)
    wins = tr_arr[tr_arr > 0]
    losses = tr_arr[tr_arr < 0]

    wr = (len(wins) / len(tr_arr)) * 100.0
    avg_w = float(np.mean(wins) * 100.0) if len(wins) > 0 else 0.0
    avg_l = float(np.abs(np.mean(losses) * 100.0)) if len(losses) > 0 else 1e-4
    payoff = (avg_w / avg_l) if avg_l > 0 else 0.0
    sum_roi = float(np.sum(tr_arr) * 100.0)

    # Fitness penalizes distance from 90% Win Rate and 3.0x Payoff
    # Fitness = Base ROI + Heavy reward for achieving target WR and Payoff
    wr_bonus = -abs(90.0 - wr) * 5.0 if wr < 90.0 else (wr - 90.0) * 10.0 + 100.0
    payoff_bonus = -abs(3.0 - payoff) * 20.0 if payoff < 3.0 else (payoff - 3.0) * 40.0 + 100.0
    sample_size_factor = min(1.0, len(tr_arr) / 60.0)

    fitness = (sum_roi + wr_bonus + payoff_bonus) * sample_size_factor

    metrics = {
        "trades": len(tr_arr),
        "wr": wr,
        "payoff": payoff,
        "avg_win": avg_w,
        "avg_loss": avg_l,
        "roi": sum_roi
    }
    return fitness, metrics

def run_genetic_evolution(generations=15, population_size=60):
    print("="*95)
    print("STARTING GENETIC QUANT EVOLUTION")
    print("TARGET SPECIFICATION: Win Rate >= 90.0% | Payoff Ratio >= 3.0x (Profit >= +200% over loss)")
    print("CONSTRAINTS: Zero-cheat adversarial fills, next-bar Open execution, 0.10% fees/slippage")
    print(f"POPULATION: {population_size} | GENERATIONS: {generations}")
    print("="*95)

    raw_dfs = {name: load_clean_data(path) for name, path in ASSETS.items()}
    datasets_feats = {name: precompute_indicators(df) for name, df in raw_dfs.items()}

    # Initialize Population
    population = [random_genome() for _ in range(population_size)]

    hall_of_fame = []

    for gen in range(1, generations + 1):
        scored_pop = []
        for ind in population:
            fit, met = fitness_function(ind, datasets_feats, split="IS")
            scored_pop.append((fit, ind, met))

        # Sort by fitness descending
        scored_pop.sort(key=lambda x: x[0], reverse=True)
        best_fit, best_genome, best_met = scored_pop[0]

        print(f"Gen {gen:02d}/{generations:02d} | Best Fit: {best_fit:7.1f} | Trades: {best_met['trades']:3} | WR: {best_met['wr']:5.1f}% (Target 90%) | Payoff: {best_met['payoff']:4.2f}x (Target 3.0x) | Sum ROI: {best_met['roi']:+6.1f}%")
        hall_of_fame.append((best_fit, best_genome, best_met))

        # Elitism: carry forward top 15%
        survivor_count = max(4, int(population_size * 0.15))
        survivors = [x[1] for x in scored_pop[:survivor_count]]

        # Generate next generation
        new_pop = survivors.copy()
        while len(new_pop) < population_size:
            p1 = random.choice(survivors)
            p2 = random.choice(survivors)
            child = crossover(p1, p2)
            child = mutate(child, mutation_rate=0.30)
            new_pop.append(child)

        population = new_pop

    # Get overall champion from Hall of Fame
    hall_of_fame.sort(key=lambda x: x[0], reverse=True)
    champ_fit, champ_genome, champ_is_met = hall_of_fame[0]

    print("\n" + "="*95)
    print("GENETIC EVOLUTION COMPLETE. CHAMPION GENOME DISCOVERED:")
    print(json.dumps(champ_genome, indent=2))
    print(f"\nIN-SAMPLE (TRAINING 2000-2021) PERFORMANCE:")
    print(f"Trades: {champ_is_met['trades']} | Win Rate: {champ_is_met['wr']:.1f}% | Payoff: {champ_is_met['payoff']:.2f}x | Avg Win: +{champ_is_met['avg_win']:.2f}% | Avg Loss: -{champ_is_met['avg_loss']:.2f}% | Net ROI: {champ_is_met['roi']:+.1f}%")

    # Blind Out-of-Sample Validation (2022-2026)
    print("\n" + "="*95)
    print("BLIND OUT-OF-SAMPLE TEST (2022-2026 UNSEEN FUTURE) ON CHAMPION:")
    _, champ_oos_met = fitness_function(champ_genome, datasets_feats, split="OOS")
    print(f"Trades: {champ_oos_met['trades']} | Win Rate: {champ_oos_met['wr']:.1f}% | Payoff: {champ_oos_met['payoff']:.2f}x | Avg Win: +{champ_oos_met['avg_win']:.2f}% | Avg Loss: -{champ_oos_met['avg_loss']:.2f}% | Net ROI: {champ_oos_met['roi']:+.1f}%")
    print("="*95)

    # Save results
    out = {
        "target": {"win_rate_target": 90.0, "payoff_target": 3.0},
        "champion_genome": champ_genome,
        "in_sample": champ_is_met,
        "out_of_sample": champ_oos_met
    }
    with open("model/wealth_universe/genetic_evolution_champion.json", "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    run_genetic_evolution()
