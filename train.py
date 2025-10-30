from env import TicTacToe
from agent import QLearningAgent
import random
import pickle

def train_agent(episodes=2000000, save_path="q_table.pkl"):
    env = TicTacToe()
    agent = QLearningAgent(use_heuristic=False)

    for ep in range(episodes):
        state = env.reset()
        done = False
        player = 1

        while not done:
            available = env.available_moves()
            action = agent.choose_action(state, available, player)
            next_state, reward, done = env.step(action, player)

            # Opponent (random)
            if not done:
                opp_action = random.choice(env.available_moves())
                next_state, opp_reward, done = env.step(opp_action, -1)
                if done and env.winner == -1:
                    reward = -2.0  # loss penalty

            agent.learn(state, action, reward, next_state, done, env.available_moves())
            state = next_state

        if (ep + 1) % 2000 == 0:
            print(f"Episode {ep+1}/{episodes} | Epsilon={agent.epsilon:.3f}")

    print("\n✅ Training complete. Saving Q-table...")
    with open(save_path, "wb") as f:
        pickle.dump(agent.q_table, f)
    print(f"Saved to {save_path}")
