import numpy as np
import random

class QLearningAgent:
    def __init__(self, alpha=0.3, gamma=0.9, epsilon=1.0, epsilon_decay=0.99995, epsilon_min=0.05, use_heuristic=False):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.use_heuristic = use_heuristic

    def get_qs(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(9)
        return self.q_table[state]

    def check_win(self, board, player):
        for i in range(3):
            if abs(sum(board[i, :])) == 3 or abs(sum(board[:, i])) == 3:
                return True
        if abs(sum(np.diag(board))) == 3 or abs(sum(np.diag(np.fliplr(board)))) == 3:
            return True
        return False

    def heuristic_move(self, board, player):
        """Heuristic: Prefer smart openings (corner first), then win/block logic."""
        b = np.array(board).reshape(3, 3)
        avail = [i for i, v in enumerate(board) if v == 0]

        # 🧠 1) Smart opening: first move → always take the first available corner
        if np.count_nonzero(b) == 0:
            corners = [i for i in [0, 2, 6, 8] if i in avail]
            if corners:
                return random.choice(corners)
            return None # shouldn't happen

        # 🏆 2) Try to win immediately
        for i in avail:
            r, c = divmod(i, 3)
            b[r, c] = player
            if self.check_win(b, player):
                b[r, c] = 0
                return i
            b[r, c] = 0

        # 🛡️ 3) Block opponent's winning move
        opp = -player
        for i in avail:
            r, c = divmod(i, 3)
            b[r, c] = opp
            if self.check_win(b, opp):
                b[r, c] = 0
                return i
            b[r, c] = 0

        '''# 🎯 4) Otherwise: prefer corners → center → sides
        for i in [0, 2, 6, 8]:
            if i in avail:
                return i
        if 4 in avail:
            return 4
        for i in [1, 3, 5, 7]:
            if i in avail:
                return i

        return None'''


    def choose_action(self, state, available_moves, player=1):
        # Optional heuristic (off for training)
        if self.use_heuristic:
            move = self.heuristic_move(state, player)
            if move is not None:
                return move

        # Epsilon-greedy selection
        if random.random() < self.epsilon:
            return random.choice(available_moves)
        qs = self.get_qs(state)
        valid_qs = [(i, qs[i]) for i in available_moves]
        return max(valid_qs, key=lambda x: x[1])[0]

    def learn(self, state, action, reward, next_state, done, available_moves):
        qs = self.get_qs(state)
        next_qs = self.get_qs(next_state)
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max([next_qs[i] for i in available_moves])
        qs[action] += self.alpha * (target - qs[action])

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
