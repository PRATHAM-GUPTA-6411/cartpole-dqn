import gymnasium as gym
import numpy as np
import random
import collections
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os
from datetime import datetime
import pygame
import imageio
import glob

# Auto-clean old plots before each run
def clean_old_assets():
    asset_dir = "assets"
    if not os.path.exists(asset_dir):
        os.makedirs(asset_dir)
        return
    for file in glob.glob(os.path.join(asset_dir, "*.png")):
        os.remove(file)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Cleaned old PNG files in /assets")

pygame.mixer.init()

os.environ["SDL_VIDEO_WINDOW_POS"] = "100,100"

# -----------------------
# Config
# -----------------------
ENV_NAME = "CartPole-v1"
EPISODES = 50           # ~2-5 mins on most machines
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
REPLAY_SIZE = 50_000
START_LEARNING = 1000
TARGET_SYNC = 500
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_STEPS = 15_000

OUT_DIR = "assets"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# Replay Buffer
# -----------------------
Transition = collections.namedtuple(
    "Transition", field_names=["state", "action", "reward", "done", "next_state"]
)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)
    def __len__(self):
        return len(self.buffer)
    def push(self, *args):
        self.buffer.append(Transition(*args))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states = np.vstack([t.state for t in batch]).astype(np.float32)
        actions = np.array([t.action for t in batch])
        rewards = np.array([t.reward for t in batch], dtype=np.float32)
        dones = np.array([t.done for t in batch], dtype=np.float32)
        next_states = np.vstack([t.next_state for t in batch]).astype(np.float32)
        return states, actions, rewards, dones, next_states

# -----------------------
# Q-Network
# -----------------------
class DQN(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, act_dim)
        )
    def forward(self, x):
        return self.net(x)

# -----------------------
# Epsilon Scheduler
# -----------------------
class EpsilonGreedy:
    def __init__(self, start, end, decay_steps):
        self.start = start
        self.end = end
        self.decay_steps = decay_steps
        self.steps_done = 0
    def epsilon(self):
        ratio = min(1.0, self.steps_done / self.decay_steps)
        return self.start + (self.end - self.start) * ratio
    def step(self):
        self.steps_done += 1

def select_action(net, state, eps, act_dim):
    if random.random() < eps:
        return random.randrange(act_dim)
    with torch.no_grad():
        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        q_values = net(s)
        return int(torch.argmax(q_values, dim=1).item())

# -----------------------
# Training Loop
# -----------------------
def train():
    clean_old_assets()  # 🧹 Cleans out old reward plots
    env = gym.make(ENV_NAME)
    obs, _ = env.reset(seed=42)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    online = DQN(obs_dim, act_dim)
    target = DQN(obs_dim, act_dim)
    target.load_state_dict(online.state_dict())

    optimizer = optim.Adam(online.parameters(), lr=LR)
    buffer = ReplayBuffer(REPLAY_SIZE)
    eps_sched = EpsilonGreedy(EPS_START, EPS_END, EPS_DECAY_STEPS)

    rewards_history = []
    lengths_history = []
    total_steps = 0
    best_100_avg = -1e9

    for ep in range(1, EPISODES + 1):
        obs, _ = env.reset()
        ep_reward = 0
        ep_len = 0
        done = False

        while not done:
            eps = eps_sched.epsilon()
            action = select_action(online, obs, eps, act_dim)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buffer.push(obs, action, reward, done, next_obs)

            obs = next_obs
            ep_reward += reward
            ep_len += 1
            total_steps += 1
            eps_sched.step()

            # Learn
            if len(buffer) >= START_LEARNING:
                states, actions, rewards, dones, next_states = buffer.sample(BATCH_SIZE)
                states_v = torch.tensor(states)
                actions_v = torch.tensor(actions).long().unsqueeze(-1)
                rewards_v = torch.tensor(rewards)
                dones_v = torch.tensor(dones)
                next_states_v = torch.tensor(next_states)

                q_values = online(states_v).gather(1, actions_v).squeeze(1)

                with torch.no_grad():
                    next_actions = torch.argmax(online(next_states_v), dim=1, keepdim=True)
                    next_q = target(next_states_v).gather(1, next_actions).squeeze(1)
                    target_q = rewards_v + (1 - dones_v) * GAMMA * next_q

                loss = nn.MSELoss()(q_values, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if total_steps % TARGET_SYNC == 0:
                    target.load_state_dict(online.state_dict())

        rewards_history.append(ep_reward)
        lengths_history.append(ep_len)

        last_100 = rewards_history[-100:]
        avg_100 = sum(last_100) / len(last_100)
        if avg_100 > best_100_avg:
            best_100_avg = avg_100

        print(f"Episode {ep:4d} | Reward: {ep_reward:4.0f} | Len: {ep_len:3d} | "
              f"Eps: {eps_sched.epsilon():.3f} | 100-avg: {avg_100:.1f}")

        # Early stopping when solved (CartPole solved at avg >= 195 over 100 eps)
        if len(rewards_history) >= 100 and avg_100 >= 195:
            print("Environment solved (avg reward over last 100 ≥ 195). Stopping early.")
            break

    # Save learning curve
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.figure()
    plt.plot(rewards_history)
    plt.title("CartPole DQN — Episode Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plot_path = os.path.join(OUT_DIR, f"rewards_{ts}.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Saved reward curve to {plot_path}")

    # Save rolling average (optional)
    window = 20
    if len(rewards_history) >= window:
        roll = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        plt.figure()
        plt.plot(roll)
        plt.title(f"Rolling Average Reward (window={window})")
        plt.xlabel("Episode")
        plt.ylabel("Avg Reward")
        roll_path = os.path.join(OUT_DIR, f"rewards_rolling_{ts}.png")
        plt.savefig(roll_path, dpi=150)
        print(f"Saved rolling reward curve to {roll_path}")

    env.close()
    return plot_path

def render_trained(episodes=5, max_steps=500):
    env = gym.make(ENV_NAME, render_mode="rgb_array")
    obs, _ = env.reset(seed=123)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    online = DQN(obs_dim, act_dim)
    # For a quick demo, we reuse random weights; ideally load a saved model checkpoint.
    # You can extend training() to save state_dict and load here.

    frames_saved = 0
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        while not done and step < max_steps:
            # Greedy action for demo visuals
            with torch.no_grad():
                s = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                action = int(torch.argmax(online(s), dim=1).item())
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            obs = next_obs
            step += 1

            # Save a few frames (not every frame to limit files)
            if step % 10 == 0:
                frame = env.render()
                frame_path = os.path.join(OUT_DIR, f"frame_ep{ep}_step{step}.png")
                plt.imsave(frame_path, frame)
                frames_saved += 1

    env.close()
    print(f"Saved {frames_saved} demo frames into {OUT_DIR}/")

if __name__ == "__main__":
    train()
    # Optional: render_trained()

"""def visualize_cartpole(episodes=5):
    import gymnasium as gym
    import time

    env = gym.make("CartPole-v1", render_mode="human")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        step = 0  # ✅ initialize step counter
        print(f"Starting demo episode {ep + 1}")

        while not done:
            env.render()
            action = env.action_space.sample()  # random action just for visuals
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step += 1  # ✅ increment step count
            print(f"Episode: {ep+1}  |  Step: {step}  |  Reward: {total_reward}", end="\r")

            time.sleep(0.02)  # slows down visuals slightly for smoother motion
            

        print(f"\nEpisode {ep + 1} finished with total reward: {total_reward}")
        pygame.mixer.Sound("assets/ding.mp3").play()
        time.sleep(1)  # short pause between episodes

    env.close()
    print("Visualization complete.")"""

def visualize_cartpole(episodes=5):
    import gymnasium as gym
    import time
    import pygame

    env = gym.make("CartPole-v1", render_mode="human")

    # Wait a bit for window to appear
    time.sleep(0.5)
    # Get window info and scale it up
    window = pygame.display.get_surface()
    if window:
        scaled_window = pygame.display.set_mode((800, 600))  # upscale window
        pygame.display.set_caption("CartPole RL Demo")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        step = 0
        print(f"Starting demo episode {ep + 1}")

        while not done:
            env.render()
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step += 1
            print(f"Episode: {ep+1} | Step: {step} | Reward: {total_reward}", end="\r")
            time.sleep(0.015)  # slightly slower for smoother motion

        print(f"\nEpisode {ep + 1} finished with total reward: {total_reward}")
        pygame.mixer.Sound("assets/ding.mp3").play()
        time.sleep(1)

    env.close()
    print("Visualization complete.")


"""def record_demo_gif(filename="assets/cartpole_demo.gif"):
    import gymnasium as gym

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    obs, _ = env.reset()
    frames = []
    done = False

    while not done:
        frame = env.render()  # Capture each frame
        frames.append(frame)
        action = env.action_space.sample()  # Random moves (fun visuals)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    env.close()
    imageio.mimsave(filename, frames, fps=30)
    print(f"🎞️ Demo saved as {filename}")"""

import imageio

def record_demo_gif(filename="assets/cartpole_demo.gif"):
    import gymnasium as gym
    import time

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    frames = []
    total_episodes = 8  # capture more episodes for longer GIF
    print("🎥 Recording gameplay, please wait...")

    for ep in range(total_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0

        while not done:
            frame = env.render()
            frames.append(frame)
            # Random action (for demo); trained model could be used instead
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
            # Optional small delay if you want even slower recording
            time.sleep(0.005)

        # After each episode ends, pause visually for 0.5s (more natural)
        for _ in range(8):
            frames.append(frames[-1])

        print(f"Episode {ep+1}/{total_episodes} recorded with {steps} steps")

    env.close()

    # Slower, smoother GIF (8 fps feels nice for demos)
    imageio.mimsave(filename, frames, fps=8)
    print(f"✅ Long demo saved as {filename} ({len(frames)} frames total)")





if __name__ == "__main__":
    #train()
    visualize_cartpole(episodes=5)
    record_demo_gif()
