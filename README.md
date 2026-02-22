# 望 (Genshin AI Gobang Studio) - AAAI Research Edition

## 📖 项目概述
“望”是一个基于 **AlphaZero 架构** 实现的高性能五子棋强化学习工作室。本项目专为 **AAAI 研究** 设计，集成了 SE-Attention 机制、Numba 加速 MCTS 以及动态平衡的知识蒸馏流水线，旨在探索 Scaling Laws 在完全信息博弈中的表现。



## 🚀 核心特性 (Key Features)

### 1. SOTA 模型架构
* **SE-ResNet**: 引入 **Squeeze-and-Excitation** 注意力机制，增强模型对棋盘局部特征的敏感度。
* **Swish Activation**: 使用 Swish (SiLU) 激活函数替代传统的 ReLU，提升深层网络的梯度传播效率。

### 2. 高性能检索引擎
* **Numba Accelerated MCTS**: 核心 UCB 公式与树搜索逻辑经由 **Numba JIT** 编译，Python 环境下模拟速度提升 10x+。
* **Hybrid Search**: 训练阶段使用 MCTS，推理/测评阶段支持集成 Zobrist Hashing 的 Alpha-Beta 剪枝。

### 3. 学术级训练策略
* **Simulated Swap2 Protocol**: 为了解决无禁手五子棋（Freestyle Gomoku）的先手必胜导致模型退化的问题，实现了**随机开局协议**。
    * 在自我对战中随机预置 0-3 颗棋子，强制模型学习非平衡局面的应对策略，从根本上解决 Value Head 坍塌问题。
* **Teacher-Student Distillation**: 支持从专家引擎（Yixin）蒸馏知识，并自动清洗脏数据与胜负标签。

## 🛠️ 安装与部署

### 环境依赖
* Python 3.10+
* PyTorch 2.0+ (CUDA 建议)
* Pygame (UI 渲染)
* **Numba** (MCTS 加速核心)

### 快速启动
1.  **准备引擎**: 将 `pbrain-Yixin2018.exe` 放入项目根目录。
2.  **启动工作室**:
    ```bash
    python main.py
    ```
3.  **一键蒸馏**: 在 UI 中选择 "Distill" 模式，点击 "Start Task"。系统将自动生成 SGF、清洗数据并开始训练 S/M/L 三种规模的模型。

## 📂 文件结构
* `main.py`: 程序入口与多进程管理。
* `worker.py`: 核心工作流（蒸馏/训练/评估）守护进程。
* `model.py`: SE-ResNet 双头神经网络定义。
* `mcts_engine.py`: Numba 加速的蒙特卡洛树搜索。
* `game_env.py`: 包含随机开局逻辑的五子棋环境。
* `task_gen.py`: 多进程专家数据生成器。