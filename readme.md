# 🐍 Snake Game — Q‑Learning Agent

This repository contains a Python implementation of the classic **Snake** game,
enhanced with a simple reinforcement‑learning agent that learns to play via
**Q‑learning**. Unlike implementations that use high-level libraries, this agent was built from scratch as a practical exploration of the fundamental concepts found in "Reinforcement Learning: An Introduction" by Richard S. Sutton and Andrew G. Barto.

## 🔍 What’s Inside

- `game.py` – game logic and environment for snake.
- `agent_training.py` – trains the Q‑learning agent and saves a Q‑table.
- `agent_testing.py` – runs a game using the learned policy.
- `snake_q_table_model.npy` – example of a trained Q‑table stored as a NumPy file.

## 🧠 Key Learnings

1. **Reinforcement Learning Fundamentals**
   - States, actions, rewards, and the exploration–exploitation trade‑off.
   - How Q‑learning updates the Q‑table using the Bellman equation.
    - Reward Architecture

2. **Q‑Table Representation**
   - Discretizing the game’s state (e.g. snake position, food location).
   - Choosing a suitable action space and mapping it to movements.

3. **Training Loop**
   - Running episodes, applying ε‑greedy policy.
   - Saving and loading the learned Q‑table for later use.

4. **Evaluation**
   - Testing the agent without learning updates.
   - Observing improvements in score over time.

5. **Python & NumPy**
   - Using `numpy` for array manipulation and persistence.
   - Structuring a small reinforcement‑learning project.

## 🚀 Getting Started

1. Clone the repo and navigate to `python_code` folder.
2. Install dependencies (e.g. `numpy`, any others you used).
3. Run `agent_training.py` to train the agent.
4. Play back learned behavior with `agent_testing.py`.

## ✨ Future Improvements

- Add visualization or GUI.
- Experiment with function approximation (neural nets).
- Try alternative RL algorithms (SARSA, DQN, etc.).

## 📈 Training Graph



![Training Progress](training_graph.png)

---

Feel free to fork this project, experiment with the agent, and check out
the code to see how Q‑learning works in a simple, fun environment.  
Happy learning! 🐍🎮✨

## 👨‍💻 Authors

**[subham-pantha]** Computer Engineering

**Linkedin:** [https://www.linkedin.com/in/subham-pantha-85b539373/] 
**Github:** [https://github.com/subham-pantha]