# -*- coding: utf-8 -*-
import threading
import os
import sys
import time
import gc
import torch
import numpy as np
import task_gen
import task_convert
import task_train
from model import GobangDualHead 
from mcts_engine import MCTS     
from game_env import GobangEnv

class WorkerThread(threading.Thread):
    def __init__(self, task_type, stats, config_data):
        super().__init__()
        self.task_type = task_type
        self.stats = stats
        self.config_data = config_data
        self.running = True
        self.daemon = True
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(self):
        try:
            if self.task_type == 'DISTILL': self.distill()
            elif self.task_type == 'TRAIN': self.train_rl()
        except Exception as e:
            self.stats.add_log(f"❌ 运行异常: {str(e)}")
        finally:
            self.stats.set_device_status("Idle")

    def distill(self):
        """ 专家蒸馏流水线：支持实时 ETA 与科研快照 """
        cycles = int(self.config_data.get('distill_cycles', 100))
        games_per_cycle = int(self.config_data.get('distill_games', 500))
        total_target = cycles * games_per_cycle
        save_prefix = self.config_data.get('save_name', 'AAAI_Model')
        start_t = time.time()
        
        # 确保工作目录在执行文件同级
        work_dir = os.getcwd()
        
        for c in range(1, cycles + 1):
            if not self.running: break
            
            # 1. 生成数据
            task_gen.run_generation_task(str(games_per_cycle))
            
            # 2. 实时速度与 ETA 计算
            current_count = len([f for f in os.listdir(task_gen.SAVE_DIR) if f.endswith('.sgf')]) if os.path.exists(task_gen.SAVE_DIR) else 0
            elapsed = time.time() - start_t
            if elapsed > 10:
                rate = (current_count / elapsed) * 3600
                eta = (total_target - current_count) / rate if rate > 0 else 0
                info = f"Speed: {int(rate)} g/h | ETA: {eta:.1f}h"
            else: info = "Analyzing..."
            self.stats.set_progress(current_count / total_target, info)
            
            # 3. 训练逻辑
            if task_convert.run_convert_task() > 0:
                data = self._load_expert_data("human_games.txt")
                if data:
                    filters = {'S':16, 'M':64, 'L':128}.get(self.config_data.get('scale', 'M'), 64)
                    # 覆盖保存最新模型
                    task_train.run_train_task(f"{save_prefix}_latest.pth", str(filters), c, work_dir, data)
                    
                    # 每 50 轮保存一次快照用于 Scaling Laws 绘图
                    if c % 50 == 0:
                        snap = f"{save_prefix}_snapshot_cycle_{c}.pth"
                        task_train.run_train_task(snap, str(filters), c, work_dir, data)
                        self.stats.add_log(f"💾 科研快照已保存: {snap}")
                    del data
            
            gc.collect(); torch.cuda.empty_cache() # 内存保护

    def train_rl(self):
        """ 强化学习：自对弈驱动的 Scaling Law 演化 """
        loops = int(self.config_data.get('loops', 500))
        filters = int(self.config_data.get('filters', 64))
        save_prefix = self.config_data.get('save_name', 'RL_Model')
        work_dir = os.getcwd()

        for i in range(1, loops + 1):
            if not self.running: break
            
            # 继承蒸馏模型或加载最新 RL 模型
            model = GobangDualHead(num_filters=filters).to(self.device)
            self._load_latest_weights(model, f"{save_prefix}_latest.pth", filters)
            model.eval()
            
            # 启动 MCTS 自对弈 (400 次模拟)
            mcts = MCTS(model, self.device, n_playout=400)
            samples = self._generate_self_play_data(mcts, games=20)
            
            # 更新模型
            task_train.run_train_task(f"{save_prefix}_latest.pth", str(filters), i, work_dir, samples)
            
            # 强化学习快照
            if i % 50 == 0:
                torch.save(model.state_dict(), os.path.join(work_dir, f"{save_prefix}_RL_snap_{i}.pth"))

            del model, mcts, samples
            gc.collect(); torch.cuda.empty_cache()

    def _generate_self_play_data(self, mcts, games):
        """ 自对弈逻辑：集成狄利克雷噪声 """
        samples = []
        for _ in range(games):
            env = GobangEnv()
            env.reset(randomize_opening=True) # 随机开局
            history = []
            while True:
                # 前 30 步高探索
                temp = 1.0 if env.steps < 30 else 1e-3
                acts, pi = mcts.get_move_probs(env, temp=temp, is_self_play=True)
                history.append((self._state_to_feat(env.board, env.current_player), pi, env.current_player))
                
                action = np.random.choice(acts, p=pi[acts])
                _, reward, done = env.step(action)
                if done:
                    for f, p, player in history:
                        z = reward if player == env.current_player else -reward
                        samples.append((f, p, z))
                    break
        return samples

    def _state_to_feat(self, board, curr):
        f = np.zeros((3, 15, 15), dtype=np.float32)
        f[0][board == curr] = 1.0
        f[1][board == -curr] = 1.0
        if curr == 1: f[2][:,:] = 1.0
        return f

    def _load_latest_weights(self, model, filename, f_size):
        path = os.path.join(os.getcwd(), f"models_scale_{f_size}", filename)
        if os.path.exists(path):
            try:
                ckpt = torch.load(path, map_location=self.device)
                model.load_state_dict(ckpt['model_state'], strict=False)
            except: pass

    def _load_expert_data(self, file_path):
        """ 解析 moves|result 专家棋谱 """
        data = []
        if not os.path.exists(file_path): return data
        with open(file_path, 'r') as f:
            for line in f.readlines()[-30000:]:
                if '|' not in line: continue
                m_str, r_str = line.strip().split('|')
                moves, res = [int(x) for x in m_str.split()], float(r_str)
                b = np.zeros((15, 15)); curr = 1
                for i, m in enumerate(moves):
                    if i + 1 < len(moves):
                        pi = np.zeros(225); pi[moves[i+1]] = 1.0
                        data.append((self._state_to_feat(b, curr), pi, res * curr))
                    r, c = divmod(m, 15); b[r, c] = curr; curr = -curr
        return data