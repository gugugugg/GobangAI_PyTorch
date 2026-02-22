# -*- coding: utf-8 -*-
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from model import GobangDualHead 

# [AAAI 配置]
BATCH_SIZE = 256
START_LR = 2e-4
WEIGHT_DECAY = 1e-4
BOARD_SIZE = 15
LOG_FILE = "system_log.txt"

def log_to_file(msg):
    t_str = time.strftime('%H:%M:%S'); print(f"[Train] {msg}")
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{t_str}] [Train] {msg}\n")
    except: pass

def get_safe_device():
    if torch.cuda.is_available():
        try:
            # 简单的 CUDA 冒烟测试
            torch.zeros(1).cuda()
            return torch.device("cuda")
        except: pass
    return torch.device("cpu")

class GobangMCTSDataset(Dataset):
    """
    [AAAI 核心] 支持 8 倍数据增强的数据集
    利用五子棋的旋转和翻转对称性，将训练效率提升 8 倍。
    """
    def __init__(self, data_list, use_augmentation=True):
        self.data = data_list
        self.use_augmentation = use_augmentation

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # state: [3, 15, 15], pi: [225], z: float
        state, pi, z = self.data[idx]
        
        # 将 numpy 数组转为 float32
        state = state.astype(np.float32)
        pi = pi.astype(np.float32)
        z = float(z)
        
        if self.use_augmentation:
            # 随机选择一种增强模式 (0-7)
            mode = np.random.randint(0, 8)
            state, pi = self.augment(state, pi, mode)
            
        return torch.from_numpy(state), torch.from_numpy(pi), torch.tensor(z, dtype=torch.float32)

    def augment(self, state, pi, mode):
        # state: (3, 15, 15)
        # pi: (225,) -> 需要先 reshape 成 (15, 15) 进行变换，再展平
        pi_board = pi.reshape(15, 15)
        
        state_aug = state.copy()
        pi_aug = pi_board.copy()
        
        # 旋转 (0, 90, 180, 270 度)
        k = mode % 4
        if k > 0:
            # rot90 作用于最后两个维度 (H, W)
            state_aug = np.rot90(state_aug, k, axes=(1, 2))
            pi_aug = np.rot90(pi_aug, k)
            
        # 翻转 (水平翻转)
        if mode >= 4:
            state_aug = np.flip(state_aug, axis=2)
            pi_aug = np.flip(pi_aug, axis=1)
            
        return state_aug.copy(), pi_aug.flatten().copy()

def run_train_task(model_name, filters_str, current_loop, dir_name, training_data):
    """
    执行单次训练任务
    """
    if not training_data: return None
    
    device = get_safe_device()
    save_path = os.path.join(dir_name, f"models_scale_{filters_str}", model_name)
    
    # 确保模型目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 初始化模型
    num_filters = int(filters_str)
    model = GobangDualHead(num_filters=num_filters, board_size=BOARD_SIZE).to(device)
    
    # 尝试加载旧权重 (增量训练)
    if os.path.exists(save_path):
        try:
            checkpoint = torch.load(save_path, map_location=device)
            model.load_state_dict(checkpoint['model_state'], strict=False)
            log_to_file(f"Loaded existing model: {model_name}")
        except:
            log_to_file(f"Created new model: {model_name}")
    
    model.train()
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=START_LR, weight_decay=WEIGHT_DECAY)
    
    # [AAAI 核心] 学习率调度器 (Cosine Annealing)
    # T_max 设置为 100 轮 (假设一个大致的周期)，让 LR 缓慢下降
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
    
    # 数据加载器
    dataset = GobangMCTSDataset(training_data, use_augmentation=True)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    
    log_to_file(f"Training on {len(dataset)} samples (Augmented to 8x virtual)...")
    
    total_loss = 0
    total_steps = 0
    start_time = time.time()
    
    # 训练 Epoch (通常 RL 里的每一轮 loop 数据只训练 1-2 epoch 即可，防止过拟合)
    epochs = 1 
    
    for epoch in range(epochs):
        for state, pi, z in dataloader:
            state, pi, z = state.to(device), pi.to(device), z.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            p_logits, v = model(state)
            
            # Loss 计算
            # 1. Value Loss: MSE(v, z)
            # z 是真实胜负 (-1 or 1), v 是预测 (-1~1)
            loss_v = F.mse_loss(v.view(-1), z)
            
            # 2. Policy Loss: Cross Entropy
            # pi 是 MCTS 的概率分布 (Target), p_logits 是网络的输出
            # Loss = - sum(pi * log(p))
            loss_p = -torch.mean(torch.sum(pi * F.log_softmax(p_logits, dim=1), dim=1))
            
            loss = loss_v + loss_p
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_steps += 1
            
        # 更新学习率
        scheduler.step()
    
    avg_loss = total_loss / total_steps if total_steps > 0 else 0
    duration = time.time() - start_time
    
    # 保存模型
    save_dict = {
        'model_state': model.state_dict(),
        'model_config': {
            'num_filters': num_filters,
            'board_size': BOARD_SIZE,
            'loop_index': current_loop,
            'loss_avg': avg_loss
        }
    }
    torch.save(save_dict, save_path)
    
    # 清理显存
    del model, optimizer, scheduler, dataloader, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return f"Loss: {avg_loss:.4f} ({duration:.1f}s)"