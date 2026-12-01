# Dynamic Graph Theory Analysis: Germany's Passing Network & Tactical Decay (2014–2026)

A graph-theoretic investigation into why Germany—despite consistently fielding elite talent—declined from **2014 World Cup Champions** to consecutive early exits across **2018 (Group Stage)**, **2022 (Group Stage)**, and **2026 (Round of 32 vs. Paraguay)**.

## Mathematical Formulation
Each team's match passing structure is modeled as a weighted directed graph $G = (V, E, W)$:
1. **Eigenvector Centrality & Gini Inequality ($G_{\text{cent}}$):** Quantifies whether playmaking is distributed across multiple hubs (2014 hybrid balance) or bottlenecked through a single orchestrator (2018–2026).
2. **Line-Breaking Penetration Ratio ($\rho_{\text{pen}}$):** Measures the proportion of completed passes advancing the ball $> 10\text{m}$ vertically versus sterile perimeter circulation against low blocks.

## How to Run
```bash
pip install -r requirements.txt
python germany_network_decay.py
```
![Germany Network Evolution 2014-2026](germany_network_evolution.png)
