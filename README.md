# Grid Pathfinder Agent

A tabular agent learns values for four moves on each of sixteen FrozenLake tiles. During training, epsilon decays from 1 toward 0.05. The update moves the chosen action value toward reward plus gamma times the best next-state value. Terminal transitions use the final reward alone.

## Files and data flow

src/rl_pipeline.py creates FrozenLake-v1, learns the table and compares greedy and uniformly random policies over 100 fresh episodes each. train.py saves models/q_table.npy and models/rl_metrics.json. app.py loads that run or retrains in the browser session with new settings. The reward curve averages the last 100 training episodes. A hole scores zero and the goal scores one. In slippery mode, the intended move may differ from the actual move.

The training entry point is `train.py`. The Streamlit entry point is `app.py`. Dependencies are listed in `requirements.txt`, and `.streamlit/config.toml` defines the black-and-purple theme.

## Run on Windows

Open PowerShell in this repository. Use a 64-bit Python installation. The explicit interpreter path works without activating the environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit. Subsequent sessions can skip installation and training after artifacts exist.

## Measured evaluation

After 3,000 non-slippery training episodes, the trained agent reached the goal 100 times in 100 evaluation episodes. The random agent reached it 0 times in 100 episodes (seed 42).
