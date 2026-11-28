"""Learn action values from FrozenLake episodes and compare two policies on fresh runs."""
from pathlib import Path
import gymnasium as gym
import numpy as np

MODELS = Path(__file__).resolve().parents[1]/"models"
MAP = ("SFFF","FHFH","FFFH","HFFG")
ARROWS = ("←","↓","→","↑")
def compare(alpha=.2,gamma=.97,episodes=3000,slippery=False,seed=42):
    env = gym.make("FrozenLake-v1",map_name="4x4",is_slippery=slippery)
    rng = np.random.default_rng(seed)
    q = np.zeros((env.observation_space.n,env.action_space.n))
    rewards = []
    try:
        for i in range(episodes):
            state,_ = env.reset(seed=seed if i==0 else None)
            epsilon = max(.05,np.exp(-4*i/episodes))
            while True:
                # Break training ties randomly so an unvisited tile has no preferred direction.
                best = np.flatnonzero(q[state]==q[state].max())
                action = int(rng.integers(4) if rng.random()<epsilon else rng.choice(best))
                nxt,reward,terminal,limit,_ = env.step(action)
                target = reward if terminal else reward+gamma*q[nxt].max()
                q[state,action] += alpha*(target-q[state,action])
                state = nxt
                if terminal or limit:
                    rewards.append(float(reward))
                    break
        def evaluate(random_policy):
            wins = 0
            baseline = np.random.default_rng(seed+1)
            for j in range(100):
                state,_ = env.reset(seed=seed+10000+j)
                while True:
                    action = int(baseline.integers(4) if random_policy else q[state].argmax())
                    state,reward,terminal,limit,_ = env.step(action)
                    if terminal or limit:
                        wins += reward
                        break
            return wins/100
        return q,dict(random_success=evaluate(True),trained_success=evaluate(False),
                      rewards=rewards,episodes=episodes,slippery=slippery,alpha=alpha,gamma=gamma)
    finally:
        env.close()
