from train import train_agent
from play import play_against_human

def main():
    print("=== Tic Tac Toe Q-Learning ===")
    print("1. Train agent")
    print("2. Play vs AI")
    choice = input("Enter choice: ")

    if choice == "1":
        train_agent()
    elif choice == "2":
        play_against_human()
    else:
        print("Invalid option.")

if __name__ == "__main__":
    main()
