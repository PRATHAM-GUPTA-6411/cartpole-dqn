# 🎮 Deep Q-Learning for CartPole-v1

**Mini Project for 21CSC307T – Deep Learning in Gaming and Applications**  
**SRM Institute of Science and Technology**  
Author: **Pratham Gupta**  
B.Tech CSE (Specialization in Gaming Technology)

---

## 🧠 Overview

This project implements a **Deep Q-Learning (DQN)** agent to solve the **CartPole-v1** environment using **Python** and **PyTorch**.  
The agent learns to balance a pole on a moving cart by interacting with the environment, receiving rewards, and improving through experience.

---

## 🚀 Features

- Reinforcement Learning (Deep Q-Learning) implementation  
- Visualization of training performance (reward curves)  
- GIF demo of gameplay generated automatically  
- Optional sound feedback using Pygame  
- Modular and easy-to-run structure  

---

## 🧩 Technologies Used

- Python  
- PyTorch  
- Gymnasium (CartPole-v1 Environment)  
- NumPy  
- Matplotlib  
- ImageIO  
- Pygame  

---

## 📂 Project Structure

cartpole-dqn/
├── src/
│ └── dqn_cartpole.py
├── assets/
│ ├── rewards_final.png
│ ├── rewards_rolling_final.png
│ ├── cartpole_demo.gif
│ └── ding.wav
├── requirements.txt
└── DLG_Report_CartPole_PratamGupta.pdf


*(If your graph files have auto-generated names like `rewards_20251110_010744.png`, that’s fine — they were created automatically. You can rename them for neatness.)*

---

## 🧪 How to Run the Project

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt

## Run the main program:

`python src/dqn_cartpole.py`


This will train the DQN agent, display results, and save graphs and GIFs inside the assets/ folder.

📊 Results

The DQN agent successfully learned to balance the pole and solved the CartPole-v1 environment.
Below are the reward graphs and gameplay demonstration.

| Reward Curve | Rolling Average | Gameplay Demo |
|---------------|----------------|----------------|
| ![Reward](assets/rewards_final.png) | ![Rolling](assets/rewards_rolling_final.png) | ![Demo](assets/cartpole_demo.gif) |

📄 Report

The full project documentation is available in
DLG_Report_CartPole_PratamGupta.pdf

👤 Author

Pratham Gupta
B.Tech CSE – Specialization in Gaming Technology
SRM Institute of Science and Technology

🏷️ Keywords

## Deep Learning 
## Reinforcement Learning 
## CartPole 
## PyTorch 
## Gaming AI 
## DQN 
## Gymnasium