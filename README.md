# How a Genetic Algorithm Rediscovered Wall Street's Oldest Edge

> *"I spent weeks trying to train a model to build an unbeatable 90% win-rate strategy. Instead, once I stopped letting it exploit backtest bugs, it independently converged on the oldest wealth-building rule in quantitative finance."*

---

### The Trap: Chasing 90% Win Rates

When you start backtesting trading strategies, getting a 90% win rate is stupidly easy if you don't know what you're doing:

1. Take tiny profits ($+0.15 \times \text{ATR}$).
2. Give it a massive stop loss ($-2.0 \times \text{ATR}$).
3. Check if the candle high hit your target before checking if the low hit your stop.

On paper, the equity curve looks like a straight line up. You think you're printing money. 

Then you connect it to an exchange API like Alpaca and reality hits you in the face: you're risking \$10 just to make \$1. The moment real bid-ask spreads, slippage, and volatility hit, one bad trade wipes out weeks of tiny profits.

---

### The Experiment: Removing the Illusions

I decided to rebuild the backtester from scratch and fix all the bugs:

* **Next-Bar Execution**: If a signal fires at the close of today, the order only enters at tomorrow's open.
* **Pessimistic Order Fills**: If a candle touches both the stop loss and take profit on the same day, the stop loss hits first.
* **Realistic Costs**: 0.10% round-trip fees and slippage deducted from every trade.
* **True Out-of-Sample Testing**: The model trained only on data from **2000 to 2021**. The years **2022 to 2026 were kept completely locked away** as unseen future data (covering the 2022 bear market and the recent rally).
* **Cross-Asset Scope**: 15,732 sessions across the **S&P 500, Nifty 50, and Bitcoin**.

I then let a **Genetic Algorithm** run for 15 generations to find the most profitable strategy parameters.

---

### What the Algorithm Actually Found

Once the algorithm couldn't cheat the order fills, it completely stopped trying to scalp high win rates.

Instead, it converged on an asymmetric trend-following setup:

```
                                  [ TAKE PROFIT: Entry + 5.0x ATR ] (+8.8% to +9.5% runner)
                                                ▲
                                                │   HOLD UP TO 20 BARS
                                                │   (Ride explosive macro trends)
   -------------------------------------- [ ENTRY PRICE ] --------------------------------------
                                                │
                                                ▼
                                  [ STOP LOSS: Entry - 0.5x ATR ]   (-1.4% quick cut)
```

#### How It Works:
1. **Entry**: Enter when price momentum ($\ge +0.8\%$) breaks out alongside Bollinger Band volatility expansion.
2. **Stop Loss ($-0.5 \times \text{ATR}$)**: If the breakout stalls, cut it immediately. Average loss is kept tiny: **$-1.41\%$**.
3. **Take Profit ($+5.0 \times \text{ATR}$)**: If the trend takes off, hold up to 20 sessions. Average win: **$+8.85\%$**.

---

### The Numbers on Blind Unseen Data (2022–2026)

When tested on the 2022–2026 market data it had never seen before:

| Metric | The High Win-Rate Fantasy | What Actually Worked (Out-of-Sample) |
| :--- | :---: | :---: |
| **Win Rate** | 85% – 90% | **18.1%** |
| **Payoff Ratio (Avg Win / Avg Loss)** | 0.15x (Win \$1, Lose \$7) | **6.28x (Win \$6.28, Lose \$1)** |
| **Average Win** | +0.40% | **+8.85%** |
| **Average Loss** | -2.60% | **-1.41%** |
| **2022–2026 Net Return** | Blew up account | **+127.1% Net Profit** |
| **Max Drawdown (Bear Market)** | -100% | **-11.8%** |

---

### The Lesson: The Oldest Trick in the Book

The model didn't invent anything new. It independently rediscovered **Systematic Trend Following / CTA Momentum**.

This is the exact same edge that legendary hedge funds and traders have used for over 50 years:
* **The Turtle Traders (1983)**: Made over \$175M with a ~35% win rate by letting winners run and cutting losers instantly.
* **Dunn Capital (1974–Present)**: 50 years of compounding billions with a ~35% win rate and a 4x–5x payoff ratio.
* **Man AHL & AQR**: Multi-billion dollar quant funds that trade momentum asymmetry globally.

### The Bottom Line

$$\text{Expected Value} = (\text{Win Rate} \times \text{Avg Win}) - (\text{Loss Rate} \times \text{Avg Loss})$$

Out of 100 trades:
* **82 losing trades** $\times -1.41\% = -115.6\%$
* **18 winning trades** $\times +8.85\% = +159.3\%$
* **Net Profit**: **$+43.7\%$ per cycle**

Real wealth isn't built by being right 90% of the time. It's built by keeping your losses tiny when you're wrong, and letting your winners run when you're right. 

High win-rate bots look great on social media until they blow up. Asymmetric momentum feels frustrating because you take paper cuts 80% of the time, but the math compounds relentlessly over the long haul.
