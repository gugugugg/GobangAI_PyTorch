# -*- coding: utf-8 -*-
import numpy as np

class GobangEnv:
    def __init__(self, board_size=15):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=int)
        self.current_player = 1  # 1: Black, -1: White
        self.steps = 0
        self.last_move = None

    def reset(self, randomize_opening=True):
        """
        [AAAI 核心策略] 随机开局协议 (Simulated Swap2 Protocol)
        
        为了解决无禁手五子棋(Freestyle)的先手必胜问题，我们在训练阶段
        引入随机开局。这迫使 Value Network 学习处理各种非平衡开局，
        而不是背诵单一的必胜定式。
        
        Args:
            randomize_opening (bool): 是否启用随机开局 (训练时True, 评估时False)
        """
        self.board.fill(0)
        self.current_player = 1
        self.steps = 0
        self.last_move = None
        
        if randomize_opening:
            # 随机决定预置 0 到 3 颗子 (模拟 Swap2 的不同分支)
            num_initial = np.random.randint(0, 4) 
            
            if num_initial > 0:
                center = self.board_size // 2
                # 限制在棋盘中心 5x5 区域内随机落子，模拟人类合理开局
                range_min = center - 2
                range_max = center + 3
                
                placed_count = 0
                attempts = 0
                # 防止死循环的安全阈值
                while placed_count < num_initial and attempts < 100:
                    r = np.random.randint(range_min, range_max)
                    c = np.random.randint(range_min, range_max)
                    
                    if self.board[r, c] == 0:
                        self.board[r, c] = self.current_player
                        self.current_player = -self.current_player
                        self.steps += 1
                        placed_count += 1
                    attempts += 1
                    
        return self.board.copy()

    def get_valid_moves(self):
        """获取所有合法落子位置 (扁平化索引)"""
        return np.flatnonzero(self.board == 0)

    def step(self, action):
        """
        执行一步落子
        
        Returns:
            board (np.array): 新盘面
            reward (float): 1.0 (当前玩家赢), 0.0 (继续/平局)
            done (bool): 游戏是否结束
        """
        r, c = divmod(action, self.board_size)
        
        if self.board[r, c] != 0:
            raise ValueError(f"Invalid move: {r}, {c}")
        
        # 落子
        self.board[r, c] = self.current_player
        self.steps += 1
        self.last_move = (r, c)
        
        done = False
        reward = 0.0
        
        # 检查胜负 (Freestyle 规则: 只要连成 5 个或以上就算赢)
        if self.check_win(r, c):
            done = True
            reward = 1.0 # 注意：返回的是“当前刚刚落子的玩家”赢了
        elif self.steps == self.board_size ** 2:
            done = True # 平局
            reward = 0.0
            
        # 切换玩家
        self.current_player = -self.current_player
        
        return self.board.copy(), reward, done

    def check_win(self, r, c):
        """
        检查坐标 (r,c) 是否形成连五
        """
        color = self.board[r, c]
        bs = self.board_size
        
        # 四个方向: 横, 竖, 正斜, 反斜
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))
        
        for dr, dc in directions:
            count = 1
            # 正向搜索
            for i in range(1, 5):
                nr, nc = r + dr * i, c + dc * i
                if 0 <= nr < bs and 0 <= nc < bs and self.board[nr, nc] == color:
                    count += 1
                else:
                    break
            # 反向搜索
            for i in range(1, 5):
                nr, nc = r - dr * i, c - dc * i
                if 0 <= nr < bs and 0 <= nc < bs and self.board[nr, nc] == color:
                    count += 1
                else:
                    break
            
            # Freestyle 规则: >= 5 即为胜
            if count >= 5:
                return True
                
        return False