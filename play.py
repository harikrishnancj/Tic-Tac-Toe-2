from env import TicTacToe
from agent import QLearningAgent
import pickle
import os

def play_against_human(q_table_path="q_table.pkl"):
    if not os.path.exists(q_table_path):
        print("❌ No trained model found. Please run training first.")
        return

    with open(q_table_path, "rb") as f:
        q_table = pickle.load(f)

    env = TicTacToe()
    agent = QLearningAgent(use_heuristic=True)
    agent.q_table = q_table
    agent.epsilon = 0.0  # Greedy — always best move

    print("\n=== Play Tic Tac Toe vs AI ===")
    print("You are 'O' (player -1). AI is 'X' (player +1).")

    while True:
        state = env.reset()
        done = False
        turn = 1  # 💻 AI ALWAYS starts first

        print("\n💻 AI starts first!")
        print("\nBoard positions (for reference):")
        print("0 | 1 | 2")
        print("---------")
        print("3 | 4 | 5")
        print("---------")
        print("6 | 7 | 8\n")

        while not done:
            env.render()

            if turn == 1:
                print("\n💻 AI's move...")
                move = agent.choose_action(state, env.available_moves(), player=1)
                print(f"AI chose position {move}")
            else:
                valid_moves = env.available_moves()
                while True:
                    try:
                        user_input = input(f"Your move (choose from {valid_moves}): ")
                        move = int(user_input)
                        if move not in valid_moves:
                            print("⚠️ Invalid move — that spot is not available! Try again.")
                            continue
                        break
                    except ValueError:
                        print("⚠️ Invalid input — please enter a number between 0 and 8.")
                print(f"You played at position {move}.")

            state, reward, done = env.step(move, turn)

            if not done:
                turn *= -1  # only switch turns if game continues

        env.render()
        if env.winner == 1:
            print("\n💻 AI wins!")
        elif env.winner == -1:
            print("\n🎉 You win!")
        else:
            print("\n🤝 It's a draw!")

        again = input("\nPlay again? (y/n): ").lower()
        if again != 'y':
            break
