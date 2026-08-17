# Wang — AlphaZero Gomoku Studio

一个使用 PyTorch 实现的五子棋强化学习与搜索实验项目，包含棋盘环境、策略价值网络、MCTS、自我对弈、训练、评测和桌面 UI。

## Highlights

- SE-ResNet 双头网络同时预测落子策略与局面价值；
- MCTS 用于自我对弈和策略改进，Alpha-Beta 搜索用于补充评测；
- Numba JIT 加速搜索中的数值热点；
- 支持随机开局与棋盘对称增强，减轻固定开局分布带来的偏差；
- 训练、评测和 UI 分离，便于替换模型规模或搜索参数。

## Architecture

```mermaid
flowchart LR
    E["Gomoku environment"] --> S["Self-play / data generation"]
    N["Policy-value network"] --> S
    M["MCTS"] --> S
    S --> T["Training"]
    T --> N
    N --> V["Evaluation"]
    M --> V
    V --> U["Desktop UI"]
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

CUDA 可用时 PyTorch 会使用 GPU；CPU 环境也可运行，但自我对弈和训练速度会明显降低。

## Main modules

| File | Responsibility |
| --- | --- |
| `game_env.py` | 棋盘状态、合法动作和胜负判断 |
| `model.py` | SE-ResNet 策略价值网络 |
| `mcts_engine.py` | 蒙特卡洛树搜索 |
| `task_gen.py` | 自我对弈与训练样本生成 |
| `task_train.py` | 模型训练 |
| `evaluator.py` | 候选模型评测 |
| `worker.py` | 后台任务编排 |
| `ui.py` / `main.py` | 桌面工作台 |

## Reproducibility notes

仓库包含用于界面演示的历史模型文件，但新的训练产物默认不应提交。严谨对比时请固定：

- 随机种子、棋盘规则和开局策略；
- 网络规模、MCTS 模拟次数和温度；
- 自我对弈局数、训练步数和评测对手；
- 硬件、PyTorch/CUDA 版本和墙钟时间。

README 不再使用“最先进”或固定倍数加速等未附基准的结论。性能结果应与测试脚本、硬件和原始日志一起发布。

## Tests

```bash
python test_all.py
```

测试覆盖环境、模型前向、搜索和主要工作流的基础连通性；它不替代对棋力和泛化能力的独立评测。
