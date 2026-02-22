# -*- coding: utf-8 -*-
import random
import torch
import numpy as np
from game_env import GobangEnv

class RuleBasedAI:
    def __init__(self, board_size=15):
        self.size = board_size

    def get_action(self, board, player_color):
        valid = self.get_active_empty_cells(board)
        if not valid: return -1
        # 1. 检查自己连五
        for m in valid:
            r, c = divmod(m, self.size)
            board[r, c] = player_color
            if self.check_win(board, r, c, player_color):
                board[r, c] = 0; return m
            board[r, c] = 0
        # 2. 拦截对手连五
        opponent = -player_color
        for m in valid:
            r, c = divmod(m, self.size)
            board[r, c] = opponent
            if self.check_win(board, r, c, opponent):
                board[r, c] = 0; return m
            board[r, c] = 0
        return random.choice(valid)

    def get_active_empty_cells(self, board):
        active = set()
        rows, cols = np.where(board != 0)
        if len(rows) == 0: return [self.size**2 // 2]
        for r, c in zip(rows, cols):
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.size and 0 <= nc < self.size and board[nr, nc] == 0:
                        active.add(nr * self.size + nc)
        return list(active) if active else np.flatnonzero(board == 0).tolist()

    def check_win(self, board, r, c, color):
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for i in range(1, 5):
                nr, nc = r + dr * i, c + dc * i
                if 0 <= nr < self.size and 0 <= nc < self.size and board[nr, nc] == color: count += 1
                else: break
            for i in range(1, 5):
                nr, nc = r - dr * i, c - dc * i
                if 0 <= nr < self.size and 0 <= nc < self.size and board[nr, nc] == color: count += 1
                else: break
            if count >= 5: return True
        return False

class Arena:
    def __init__(self, net, device='cpu'):
        self.net = net
        self.device = device
        self.env = GobangEnv()
        self.rule_ai = RuleBasedAI(15)

    def run_evaluation(self, num_games, log_func=print, should_stop_func=None, on_progress=None):
        wins = 0
        for i in range(num_games):
            if should_stop_func and should_stop_func(): break
            ai_color = 1 if (i % 2 == 0) else -1
            state = self.env.reset()
            done = False
            while not done:
                is_ai_turn = (self.env.current_player == ai_color)
                valid_moves = self.env.get_valid_moves()
                if is_ai_turn:
                    input_state = state * ai_color
                    t = torch.FloatTensor(input_state).unsqueeze(0).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        # [关键修复] 适配双头模型输出
                        p_logits, _ = self.net(t)
                        action = valid_moves[p_logits[0, valid_moves].argmax().item()]
                else:
                    action = self.rule_ai.get_action(state, self.env.current_player)
                state, reward, done = self.env.step(action)
                if done and reward > 0 and is_ai_turn: wins += 1
            win_rate = wins / (i + 1)
            if on_progress: on_progress(win_rate)
        return wins / num_games if num_games > 0 else 0