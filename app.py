"""Train FrozenLake agents interactively and inspect their rewards and learned moves."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from src.rl_pipeline import ARROWS, MAP, MODELS, compare

st.set_page_config(page_title="Grid Pathfinder Agent")
st.title("Grid Pathfinder Agent")
with st.form("settings"):
    alpha = st.slider("Learning rate",.01,1.,.2)
    gamma = st.slider("Discount factor",0.,1.,.97)
    episodes = st.slider("Episodes",100,10000,3000,100)
    slip = st.toggle("Slippery lake")
    run = st.form_submit_button("Train & Compare")
if run:
    with st.spinner("Training and evaluating both policies"):
        st.session_state.result = compare(alpha,gamma,episodes,slip)
if "result" in st.session_state:
    q,m = st.session_state.result
elif (MODELS/"rl_metrics.json").exists():
    q = np.load(MODELS/"q_table.npy")
    m = json.loads((MODELS/"rl_metrics.json").read_text())
else:
    st.info("Select Train & Compare to start.")
    st.stop()
# Display settings from the evaluated run so pending slider edits cannot mislabel results.
st.caption(f"{m['episodes']} training episodes · Slippery: {m['slippery']} · α = {m['alpha']} · γ = {m['gamma']}")
a,b = st.columns(2)
a.metric("Random agent · 100 episodes",f"{m['random_success']:.0%}")
b.metric("Trained agent · 100 episodes",f"{m['trained_success']:.0%}")
st.subheader("Training reward · 100-episode rolling mean")
st.line_chart(pd.Series(m["rewards"],index=range(1,len(m["rewards"])+1),name="Reward").rolling(100,min_periods=1).mean())
st.subheader("Learned policy")
grid = [[tile+" "+ARROWS[q[4*i+j].argmax()] if tile in "SF" else tile for j,tile in enumerate(row)] for i,row in enumerate(MAP)]
st.table(pd.DataFrame(grid,columns=["1","2","3","4"],index=["1","2","3","4"]))
st.caption("S = start · F = frozen · H = hole · G = goal. Arrows show the highest-valued move.")
