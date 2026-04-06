import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import linprog
import warnings
import os
import time

warnings.filterwarnings('ignore')
os.makedirs('images', exist_ok=True)

# ============================================================
# Parameters (Case B)
# ============================================================
CAPACITY_KWH = 2000.0          # usable capacity [kWh]
P_MAX_KW = 1000.0              # max charge/discharge power [kW]
ETA_CH = 0.938                 # charge efficiency
ETA_DIS = 0.938                # discharge efficiency
SOC_INIT = 0.50                # initial SOC fraction
SOC_MIN = 0.05                 # minimum SOC fraction (5%)
SOC_MAX = 1.00                 # maximum SOC fraction (100%)
DT = 1.0                       # time step [h]
PRICE_CONV = 1e-3              # GBP/MWh → GBP/kWh
ANCS_CONV = 1e-3               # GBP/MW/h → GBP/kW/h

print("=" * 70)
print("UNIT CONVERSION VERIFICATION")
print("=" * 70)
print(f"  1 GBP/MWh × {PRICE_CONV} = {1 * PRICE_CONV:.4f} GBP/kWh  ✓")
print(f"  Battery capacity: 2 MWh = {CAPACITY_KWH:.0f} kWh           ✓")
print(f"  Max power: 1 MW = {P_MAX_KW:.0f} kW                        ✓")
print(f"  Round-trip efficiency = {ETA_CH * ETA_DIS:.3f}  ✓")
print()

# ============================================================
# Load data
# ============================================================
df = pd.read_csv('caseB_grid_battery_market_hourly.csv', parse_dates=['timestamp'])
df = df.dropna(subset=['timestamp']).reset_index(drop=True)

T = len(df)
da_price = df['day_ahead_price_gbp_per_mwh'].values * PRICE_CONV   # GBP/kWh
anc_pay = df['ancillary_availability_gbp_per_mw_per_h'].values * ANCS_CONV
carbon = df['carbon_intensity_kg_per_kwh_optional'].values

print(f"Data loaded: {T} hourly intervals ({T/24:.0f} days)")
print(f"Day-ahead price range: {da_price.min()*1e3:.2f} – {da_price.max()*1e3:.2f} GBP/MWh")
print()

# ============================================================
# 1) Greedy rule‑based dispatch
# ============================================================
def greedy_dispatch(prices):
    p_ch = np.zeros(T)
    p_dis = np.zeros(T)
    soc = np.zeros(T + 1)
    soc[0] = SOC_INIT * CAPACITY_KWH
    daily_mean = np.repeat(prices.reshape(-1, 24).mean(axis=1), 24)[:T]

    for t in range(T):
        if prices[t] < daily_mean[t]:
            headroom = (SOC_MAX * CAPACITY_KWH - soc[t]) / (ETA_CH * DT)
            p_ch[t] = min(P_MAX_KW, max(0, headroom))
        else:
            available = (soc[t] - SOC_MIN * CAPACITY_KWH) * ETA_DIS / DT
            p_dis[t] = min(P_MAX_KW, max(0, available))

        soc[t+1] = soc[t] + ETA_CH * p_ch[t] * DT - (1/ETA_DIS) * p_dis[t] * DT
        soc[t+1] = np.clip(soc[t+1], SOC_MIN * CAPACITY_KWH, SOC_MAX * CAPACITY_KWH)

    revenue = np.sum((p_dis - p_ch) * prices * DT)
    return p_ch, p_dis, soc[1:], revenue

p_ch_g, p_dis_g, soc_g, rev_g = greedy_dispatch(da_price)

# ============================================================
# 2) LP optimal arbitrage (base)
# ============================================================
def lp_arbitrage(prices):
    n = 2 * T
    c = DT * np.concatenate([prices, -prices])
    soc0 = SOC_INIT * CAPACITY_KWH

    A_soc = np.zeros((T, n))
    for t in range(T):
        A_soc[t, :t] = ETA_CH * DT
        A_soc[t, T:T+t] = -(1/ETA_DIS) * DT

    A_ub = np.vstack([A_soc, -A_soc])
    b_ub = np.concatenate([
        np.full(T, SOC_MAX * CAPACITY_KWH - soc0),
        np.full(T, -SOC_MIN * CAPACITY_KWH + soc0)
    ])

    A_end = np.zeros(n)
    A_end[:T] = -ETA_CH * DT
    A_end[T:] = (1/ETA_DIS) * DT
    A_ub = np.vstack([A_ub, A_end])
    b_ub = np.append(b_ub, 0.0)

    bounds = [(0, P_MAX_KW)] * n

    print("  Solving LP arbitrage ... ", end='', flush=True)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    print(f"Status: {res.message}")
    if not res.success:
        raise RuntimeError("LP arbitrage failed")

    p_ch = res.x[:T]
    p_dis = res.x[T:]

    soc = np.zeros(T + 1)
    soc[0] = soc0
    for t in range(T):
        soc[t+1] = soc[t] + ETA_CH * p_ch[t] * DT - (1/ETA_DIS) * p_dis[t] * DT

    revenue = -res.fun
    return p_ch, p_dis, soc[1:], revenue

p_ch_lp, p_dis_lp, soc_lp, rev_lp = lp_arbitrage(da_price)

# ============================================================
# 3) Stacked LP (arbitrage + ancillary)
# ============================================================
def lp_stacked(prices, anc_prices):
    n = 3 * T
    c = DT * np.concatenate([prices, -prices, -anc_prices])
    soc0 = SOC_INIT * CAPACITY_KWH

    A_soc = np.zeros((T, n))
    for t in range(T):
        A_soc[t, :t] = ETA_CH * DT
        A_soc[t, T:T+t] = -(1/ETA_DIS) * DT

    A_ub = np.vstack([A_soc, -A_soc])
    b_ub = np.concatenate([
        np.full(T, SOC_MAX * CAPACITY_KWH - soc0),
        np.full(T, -SOC_MIN * CAPACITY_KWH + soc0)
    ])

    A_end = np.zeros(n)
    A_end[:T] = -ETA_CH * DT
    A_end[T:2*T] = (1/ETA_DIS) * DT
    A_ub = np.vstack([A_ub, A_end])
    b_ub = np.append(b_ub, 0.0)

    # Power + reserve constraints
    for t in range(T):
        row_ch = np.zeros(n)
        row_ch[t] = 1
        row_ch[2*T + t] = 1
        row_dis = np.zeros(n)
        row_dis[T + t] = 1
        row_dis[2*T + t] = 1
        A_ub = np.vstack([A_ub, row_ch, row_dis])
        b_ub = np.append(b_ub, [P_MAX_KW, P_MAX_KW])

    bounds = [(0, P_MAX_KW)] * n

    print("  Solving stacked LP (arbitrage + ancillary) ... ", end='', flush=True)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    print(f"Status: {res.message}")
    if not res.success:
        raise RuntimeError("Stacked LP failed")

    p_ch = res.x[:T]
    p_dis = res.x[T:2*T]
    r_res = res.x[2*T:]

    soc = np.zeros(T + 1)
    soc[0] = soc0
    for t in range(T):
        soc[t+1] = soc[t] + ETA_CH * p_ch[t] * DT - (1/ETA_DIS) * p_dis[t] * DT

    arb_rev = np.sum((p_dis - p_ch) * prices * DT)
    anc_rev = np.sum(r_res * anc_prices * DT)
    return p_ch, p_dis, r_res, soc[1:], arb_rev, anc_rev

p_ch_s, p_dis_s, r_res_s, soc_s, arb_s, anc_s = lp_stacked(da_price, anc_pay)

# ============================================================
# Verification: print SOC ranges (should be between 100 and 2000)
# ============================================================
print("\n" + "=" * 70)
print("VERIFICATION: SOC ranges (kWh)")
print("=" * 70)
print(f"Greedy    : min = {soc_g.min():.1f}  max = {soc_g.max():.1f}")
print(f"LP        : min = {soc_lp.min():.1f}  max = {soc_lp.max():.1f}")
print(f"Stacked LP: min = {soc_s.min():.1f}  max = {soc_s.max():.1f}")
print(f"Ancillary revenue = £{anc_s:.2f}")
print("=" * 70)

# ============================================================
# KPIs (summary table)
# ============================================================
def kpis(p_ch, p_dis, soc, prices):
    energy_in = np.sum(p_ch * DT)
    energy_out = np.sum(p_dis * DT)
    profit = np.sum((p_dis - p_ch) * prices * DT)
    cycles = energy_in / CAPACITY_KWH
    avg_soc = np.mean(soc) / CAPACITY_KWH * 100
    return energy_in, energy_out, profit, cycles, avg_soc

ei_g, eo_g, pr_g, cy_g, soc_avg_g = kpis(p_ch_g, p_dis_g, soc_g, da_price)
ei_lp, eo_lp, pr_lp, cy_lp, soc_avg_lp = kpis(p_ch_lp, p_dis_lp, soc_lp, da_price)
ei_s, eo_s, pr_s, cy_s, soc_avg_s = kpis(p_ch_s, p_dis_s, soc_s, da_price)

print("\n" + "=" * 70)
print("KPI SUMMARY")
print("=" * 70)
print(f"{'Metric':<35} {'Greedy':>12} {'LP Arb':>12} {'Stacked LP':>12}")
print(f"{'─'*70}")
print(f"{'Total Profit (GBP)':<35} {pr_g:>12.2f} {pr_lp:>12.2f} {pr_s + anc_s:>12.2f}")
print(f"{'  Arbitrage (GBP)':<35} {pr_g:>12.2f} {pr_lp:>12.2f} {pr_s:>12.2f}")
print(f"{'  Ancillary (GBP)':<35} {'N/A':>12} {'N/A':>12} {anc_s:>12.2f}")
print(f"{'Energy Charged (kWh)':<35} {ei_g:>12.1f} {ei_lp:>12.1f} {ei_s:>12.1f}")
print(f"{'Energy Discharged (kWh)':<35} {eo_g:>12.1f} {eo_lp:>12.1f} {eo_s:>12.1f}")
print(f"{'Cycles':<35} {cy_g:>12.1f} {cy_lp:>12.1f} {cy_s:>12.1f}")
print(f"{'Avg SOC (%)':<35} {soc_avg_g:>12.1f} {soc_avg_lp:>12.1f} {soc_avg_s:>12.1f}")

# ============================================================
# FIGURE 1: Market data overview
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
fig.suptitle('Case B: Market Data Overview (60 Days)', fontsize=14, fontweight='bold')
axes[0].plot(df['timestamp'], da_price * 1e3, color='steelblue', lw=0.8)
axes[0].set_ylabel('Price (GBP/MWh)')
axes[0].grid(alpha=0.3)
axes[0].set_title('Day-Ahead Electricity Price')
axes[1].plot(df['timestamp'], anc_pay * 1e3, color='darkorange', lw=0.8)
axes[1].set_ylabel('Payment (GBP/MW/h)')
axes[1].grid(alpha=0.3)
axes[1].set_title('Ancillary Availability Payment')
axes[2].plot(df['timestamp'], carbon, color='darkgreen', lw=0.8)
axes[2].set_ylabel('Carbon (kg CO2/kWh)')
axes[2].grid(alpha=0.3)
axes[2].set_title('Carbon Intensity')
axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
axes[2].xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=30)
plt.tight_layout()
plt.savefig('images/fig1_market_data.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig1_market_data.png")

# ============================================================
# FIGURE 2: SOC and dispatch – first 7 days
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
fig.suptitle('Case B: SOC and Dispatch — First 7 Days (168 h)', fontsize=14, fontweight='bold')
N7 = 7 * 24
axes[0].fill_between(range(N7), soc_g[:N7] / CAPACITY_KWH * 100, alpha=0.4, color='coral', label='Greedy SOC')
axes[0].fill_between(range(N7), soc_lp[:N7] / CAPACITY_KWH * 100, alpha=0.4, color='steelblue', label='LP Optimal SOC')
axes[0].axhline(SOC_MIN * 100, color='red', ls='--', lw=0.8, label='SOC_min (5%)')
axes[0].axhline(SOC_MAX * 100, color='green', ls='--', lw=0.8, label='SOC_max (100%)')
axes[0].set_ylabel('SOC (%)')
axes[0].set_ylim(0, 105)
axes[0].legend(loc='upper right', ncol=2)
axes[0].grid(alpha=0.3)
axes[0].set_title('State of Charge: Greedy vs LP Optimal')
axes[1].bar(range(N7), p_ch_g[:N7], color='coral', alpha=0.7, label='Greedy Charge', width=1)
axes[1].bar(range(N7), -p_dis_g[:N7], color='orange', alpha=0.7, label='Greedy Discharge', width=1)
axes[1].bar(range(N7), p_ch_lp[:N7], color='steelblue', alpha=0.5, label='LP Charge', width=1)
axes[1].bar(range(N7), -p_dis_lp[:N7], color='navy', alpha=0.5, label='LP Discharge', width=1)
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_ylabel('Power (kW)\n+charge / −discharge')
axes[1].legend(loc='upper right', ncol=2)
axes[1].grid(alpha=0.3)
axes[1].set_title('Dispatch: Greedy vs LP Optimal')
axes[2].plot(range(N7), da_price[:N7] * 1e3, color='steelblue', lw=1.2)
axes[2].set_ylabel('Price (GBP/MWh)')
axes[2].set_xlabel('Hour')
axes[2].grid(alpha=0.3)
axes[2].set_title('Day-Ahead Price Signal')
plt.tight_layout()
plt.savefig('images/fig2_soc_dispatch_7d.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig2_soc_dispatch_7d.png")

# ============================================================
# FIGURE 3: Full 60‑day SOC (line plot)
# ============================================================
plt.figure(figsize=(14, 6))
plt.plot(soc_g / CAPACITY_KWH * 100, label='Greedy', lw=1, color='coral')
plt.plot(soc_lp / CAPACITY_KWH * 100, label='LP Arbitrage', lw=1, color='steelblue')
plt.plot(soc_s / CAPACITY_KWH * 100, label='Stacked LP', lw=1, color='mediumseagreen')
plt.axhline(SOC_MIN * 100, color='red', ls='--', lw=0.8, label='SOC_min (5%)')
plt.axhline(SOC_MAX * 100, color='green', ls='--', lw=0.8, label='SOC_max (100%)')
plt.ylim(0, 105)
plt.ylabel('SOC (%)')
plt.xlabel('Hour (0 = 2025-06-01 00:00)')
plt.title('Full 60-Day SOC — All Policies', fontsize=14, fontweight='bold')
plt.legend(loc='upper right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('images/fig3_soc_full60d.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig3_soc_full60d.png")

# ============================================================
# FIGURE 4: Cumulative profit and revenue breakdown (with ancillary bar)
# ============================================================
cum_g = np.cumsum((p_dis_g - p_ch_g) * da_price * DT)
cum_lp = np.cumsum((p_dis_lp - p_ch_lp) * da_price * DT)
cum_s = np.cumsum((p_dis_s - p_ch_s) * da_price * DT + r_res_s * anc_pay * DT)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle('Case B: Cumulative Profit and Revenue Breakdown', fontsize=14, fontweight='bold')
ax1.plot(cum_g, color='coral', lw=1.5, label=f'Greedy (£{cum_g[-1]:.0f})')
ax1.plot(cum_lp, color='steelblue', lw=1.5, label=f'LP Optimal (£{cum_lp[-1]:.0f})')
ax1.plot(cum_s, color='mediumseagreen', lw=1.5, label=f'Stacked LP (£{cum_s[-1]:.0f})')
ax1.axhline(0, color='k', lw=0.5)
ax1.set_xlabel('Hour')
ax1.set_ylabel('Cumulative Profit (GBP)')
ax1.legend()
ax1.grid(alpha=0.3)
ax1.set_title('Cumulative Profit Over 60 Days')

policies = ['Greedy', 'LP Arb', 'Stacked LP']
arb_revs = [cum_g[-1], cum_lp[-1], arb_s]
anc_revs = [0, 0, anc_s]
x = np.arange(3)
ax2.bar(x, arb_revs, color=['coral', 'steelblue', 'steelblue'], alpha=0.8, label='Arbitrage Revenue')
ax2.bar(x, anc_revs, bottom=arb_revs, color='darkorange', alpha=0.8, label='Ancillary Revenue')
ax2.set_xticks(x)
ax2.set_xticklabels(policies)
ax2.set_ylabel('Revenue (GBP)')
ax2.legend()
ax2.grid(alpha=0.3, axis='y')
ax2.set_title('Revenue Breakdown by Policy')
for i, (a, b) in enumerate(zip(arb_revs, anc_revs)):
    ax2.text(i, a + b + 10, f'£{a+b:.0f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('images/fig4_profit.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig4_profit.png")

# ============================================================
# FIGURE 5: Stacked LP dispatch detail (72 h)
# ============================================================
fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
fig.suptitle('Case B: Stacked LP Dispatch Detail (72 h)', fontsize=14, fontweight='bold')
N3 = 72
axes[0].fill_between(range(N3), soc_s[:N3] / CAPACITY_KWH * 100, alpha=0.5, color='mediumseagreen')
axes[0].axhline(SOC_MIN * 100, color='red', ls='--', lw=0.8, label='SOC_min')
axes[0].axhline(SOC_MAX * 100, color='green', ls='--', lw=0.8, label='SOC_max')
axes[0].set_ylabel('SOC (%)')
axes[0].set_ylim(0, 105)
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].set_title('SOC (Stacked LP)')
axes[1].bar(range(N3), p_ch_s[:N3], color='steelblue', alpha=0.7, label='Charge', width=1)
axes[1].bar(range(N3), -p_dis_s[:N3], color='coral', alpha=0.7, label='Discharge', width=1)
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_ylabel('Power (kW)\n+ch / -dis')
axes[1].legend()
axes[1].grid(alpha=0.3)
axes[1].set_title('Arbitrage Dispatch Power')
axes[2].fill_between(range(N3), r_res_s[:N3], alpha=0.6, color='darkorange')
axes[2].set_ylabel('Reserved Capacity (kW)')
axes[2].grid(alpha=0.3)
axes[2].set_title('Ancillary Reserved Capacity')
axes[3].plot(range(N3), da_price[:N3] * 1e3, color='steelblue', lw=1.2, label='DA Price')
ax2_ = axes[3].twinx()
ax2_.plot(range(N3), anc_pay[:N3] * 1e3, color='darkorange', lw=1.2, ls='--', label='Ancillary Pay')
axes[3].set_xlabel('Hour')
axes[3].set_ylabel('DA Price (GBP/MWh)', color='steelblue')
ax2_.set_ylabel('Ancillary (GBP/MW/h)', color='darkorange')
lines1, labels1 = axes[3].get_legend_handles_labels()
lines2, labels2 = ax2_.get_legend_handles_labels()
axes[3].legend(lines1 + lines2, labels1 + labels2)
axes[3].grid(alpha=0.3)
axes[3].set_title('Price Signals')
plt.tight_layout()
plt.savefig('images/fig5_stacked_dispatch.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig5_stacked_dispatch.png")

# ============================================================
# FIGURE 6: Statistical analysis
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Case B: Statistical Analysis', fontsize=14, fontweight='bold')
sorted_price = np.sort(da_price * 1e3)[::-1]
axes[0].plot(np.linspace(0, 100, T), sorted_price, color='steelblue', lw=1.5)
axes[0].axhline(np.percentile(da_price * 1e3, 75), color='red', ls='--',
                label=f'75th pct: {np.percentile(da_price * 1e3, 75):.1f}')
axes[0].axhline(np.percentile(da_price * 1e3, 25), color='green', ls='--',
                label=f'25th pct: {np.percentile(da_price * 1e3, 25):.1f}')
axes[0].set_xlabel('Duration (%)')
axes[0].set_ylabel('Price (GBP/MWh)')
axes[0].set_title('Price Duration Curve')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].hist(da_price * 1e3, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[1].set_xlabel('Day-Ahead Price (GBP/MWh)')
axes[1].set_ylabel('Frequency (hours)')
axes[1].set_title('Price Distribution')
axes[1].grid(alpha=0.3)
hour_of_day = np.tile(np.arange(24), T // 24 + 1)[:T]
avg_ch = [p_ch_lp[hour_of_day == h].mean() for h in range(24)]
avg_dis = [p_dis_lp[hour_of_day == h].mean() for h in range(24)]
axes[2].bar(range(24), avg_ch, color='steelblue', alpha=0.7, label='Avg Charge')
axes[2].bar(range(24), [-v for v in avg_dis], color='coral', alpha=0.7, label='Avg Discharge')
axes[2].set_xlabel('Hour of Day')
axes[2].set_ylabel('Average Power (kW)')
axes[2].set_title('Average Hourly Dispatch (LP)')
axes[2].legend()
axes[2].grid(alpha=0.3)
axes[2].axhline(0, color='k', lw=0.5)
plt.tight_layout()
plt.savefig('images/fig6_stats.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig6_stats.png")

# ============================================================
# FIGURE 7: Trade‑off sensitivity (ancillary price multiplier)
# ============================================================
print("\nGenerating Figure 7 (trade-off) – this may take 1-2 minutes...")
anc_multipliers = np.linspace(0, 3, 10)   # reduced to 10 points for speed
arb_revs_sens = []
anc_revs_sens = []

for i, mult in enumerate(anc_multipliers):
    print(f"  Running multiplier {mult:.2f} ({i+1}/{len(anc_multipliers)})...", end=' ', flush=True)
    try:
        _, _, r_res, _, arb_rev, anc_rev = lp_stacked(da_price, anc_pay * mult)
        arb_revs_sens.append(arb_rev)
        anc_revs_sens.append(np.sum(r_res * anc_pay * mult * DT))
        print("done")
    except Exception as e:
        print(f"failed: {e}")
        arb_revs_sens.append(np.nan)
        anc_revs_sens.append(np.nan)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(anc_multipliers, arb_revs_sens, 'o-', color='steelblue', lw=1.5, label='Arbitrage Revenue')
ax.plot(anc_multipliers, anc_revs_sens, 's-', color='darkorange', lw=1.5, label='Ancillary Revenue')
total_sens = [a + b if not (np.isnan(a) or np.isnan(b)) else np.nan for a, b in zip(arb_revs_sens, anc_revs_sens)]
ax.plot(anc_multipliers, total_sens, 'D-', color='mediumseagreen', lw=2.0, label='Total Revenue')
ax.axvline(1.0, color='gray', ls='--', lw=1, label='Baseline ancillary price')
ax.set_xlabel('Ancillary Price Multiplier (×baseline)')
ax.set_ylabel('Revenue (GBP)')
ax.set_title('Trade-off: Arbitrage vs Ancillary Revenue vs. Ancillary Price')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('images/fig7_tradeoff.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig7_tradeoff.png")

print("\n✅ All 7 figures saved to 'images/' folder.")
print("=" * 70)
print("DONE — Python solution complete.")
print("=" * 70)