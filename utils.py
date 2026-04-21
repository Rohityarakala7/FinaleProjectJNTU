"""
utils.py — Shared utilities for RL Dynamic Pricing project
Import this in any notebook: from utils import *
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math, random
from collections import deque

# ── constants ─────────────────────────────────────────────────────────────────
PRICE_MIN    = 300.0
PRICE_MAX    = 2000.0
PRICE_RANGE  = PRICE_MAX - PRICE_MIN
UNIT_COST    = 280.0
MAX_INV      = 500
REWARD_SCALE = 5000.0
GAP_MAX      = 1900.0
PRICE_LEVELS = np.linspace(PRICE_MIN, PRICE_MAX, 10)
N_ACTIONS    = len(PRICE_LEVELS)
SEED         = 42

STATE_COLS = [
    'hour_sin','hour_cos','dow_sin','dow_cos',
    'month_sin','month_cos','days_to_episode_end',
    'is_holiday','is_weekend',
    'demand_last_1step','demand_last_24steps','demand_trend',
    'inventory_norm','days_of_stock_est','restock_incoming','is_promo_active',
    'comp1_price_norm','comp2_price_norm',
    'price_rank_in_mkt','market_share_est','price_gap_to_min_comp',
    'price_t1_norm','price_t2_norm','price_t3_norm','reward_t1_norm',
    'customer_income_norm',
    'device_mobile','device_desktop','device_app',
    'loc_urban','loc_suburban','loc_rural',
    'session_depth_norm','is_returning_customer','avg_customer_rating',
]
NEXT_STATE_COLS = [
    'hour_sin','hour_cos','dow_sin','dow_cos',
    'month_sin','month_cos','days_to_episode_end',
    'is_holiday','is_weekend',
    'next_demand_1step','demand_last_24steps','demand_trend',
    'next_inventory_norm','days_of_stock_est','restock_incoming','is_promo_active',
    'next_comp1_price','next_comp2_price',
    'price_rank_in_mkt','market_share_est','price_gap_to_min_comp',
    'action_price_norm','price_t1_norm','price_t2_norm','reward_t1_norm',
    'customer_income_norm',
    'device_mobile','device_desktop','device_app',
    'loc_urban','loc_suburban','loc_rural',
    'session_depth_norm','is_returning_customer','avg_customer_rating',
]
STATE_DIM = len(STATE_COLS)


def load_and_preprocess(path="RL_Dynamic_Pricing_Unified_Dataset.xlsx"):
    """Load dataset and apply all normalisations."""
    df = pd.read_excel(path, sheet_name="📦 Full Training Data")
    df['next_comp1_price']      = df['next_comp1_price'] / PRICE_MAX
    df['next_comp2_price']      = df['next_comp2_price'] / PRICE_MAX
    df['price_gap_to_min_comp'] = df['price_gap_to_min_comp'] / GAP_MAX
    df['days_of_stock_est']     = df['days_of_stock_est'].clip(0,30) / 30.0
    df['demand_last_1step']     = df['demand_last_1step'].clip(0,100) / 100.0
    df['demand_last_24steps']   = df['demand_last_24steps'].clip(0,500) / 500.0
    df['demand_trend']          = df['demand_trend'].clip(-8,8) / 8.0
    df['next_demand_1step']     = df['next_demand_1step'].clip(0,100) / 100.0
    return df


def smooth(arr, window=20):
    return pd.Series(arr).rolling(window, min_periods=1).mean().values


def compute_regret(reward_history, optimal_per_step=None):
    if optimal_per_step is None:
        optimal_per_step = np.percentile(reward_history, 90)
    regret     = [max(0, optimal_per_step - r) for r in reward_history]
    cum_regret = np.cumsum(regret)
    return regret, cum_regret


def compute_reactivity(reward_history, target_pct=0.95, window=10):
    best      = max(reward_history) if reward_history else 1e-9
    threshold = target_pct * best
    sm        = pd.Series(reward_history).rolling(window, min_periods=1).mean()
    hits      = np.where(sm >= threshold)[0]
    return int(hits[0]) if len(hits) > 0 else len(reward_history)


def plot_training_curves(reward_dict, color_dict=None, title="Training Curves", window=20):
    """Plot smoothed episode rewards for multiple agents/algorithms."""
    plt.figure(figsize=(12, 5))
    for name, rewards in reward_dict.items():
        c = color_dict.get(name, None) if color_dict else None
        plt.plot(smooth(rewards, window), label=name, lw=2, color=c)
    plt.title(title)
    plt.xlabel("Episode"); plt.ylabel("Reward (₹)")
    plt.legend(); plt.tight_layout(); plt.show()


def plot_regret_curves(reward_dict, color_dict=None):
    plt.figure(figsize=(12, 5))
    for name, rewards in reward_dict.items():
        _, cr = compute_regret(rewards)
        c = color_dict.get(name, None) if color_dict else None
        plt.plot(cr, label=name, lw=2, color=c)
    plt.title("Cumulative Regret Comparison")
    plt.xlabel("Episode"); plt.ylabel("Cumulative Regret (₹)")
    plt.legend(); plt.tight_layout(); plt.show()


def metrics_table(reward_dict):
    rows = []
    for name, rewards in reward_dict.items():
        _, cr = compute_regret(rewards)
        rows.append({
            'Algorithm':           name,
            'Avg Final Reward':    f"₹{np.mean(rewards[-50:]):,.0f}",
            'Cum Regret':          f"₹{cr[-1]:,.0f}",
            'Reactivity (eps)':    compute_reactivity(rewards),
            'Reward Std':          f"₹{np.std(rewards):,.0f}",
        })
    return pd.DataFrame(rows)
