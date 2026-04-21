# RL Dynamic Pricing — Project File Guide

## Files Required
```
project/
├── RL_Dynamic_Pricing_Unified_Dataset.xlsx   ← unified dataset (provided)
├── utils.py                                   ← shared helpers (provided)
├── requirements.txt                           ← pip install -r requirements.txt
├── 01_DQN_Environment.ipynb                  ← Phase 1: DQN training
├── 02_ActorCritic_DDPG.ipynb                 ← Phase 2: Continuous pricing
└── 03_MARL_Metrics_Visualization.ipynb       ← Phase 3: MARL + full dashboard
```

## Run Order
1. `pip install -r requirements.txt`
2. Run **01** completely (trains DQN + DDQN, saves PNG plots)
3. Run **02** completely (trains DDPG actor-critic)
4. Run **03** completely (MARL + all metrics + final dashboard)

## No External ML Libraries Needed
All neural networks implemented in pure NumPy.
No PyTorch / TensorFlow / Gymnasium required.

## Generated Output Files (PNG)
- `dqn_training_metrics.png`
- `ddqn_policy_analysis.png`
- `ddpg_training_metrics.png`
- `ddpg_policy_analysis.png`
- `marl_training_results.png`
- `complete_metrics_dashboard.png`
- `dataset_eda.png`
