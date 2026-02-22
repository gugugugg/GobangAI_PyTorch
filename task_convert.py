# -*- coding: utf-8 -*-
import os
import glob
import re

SOURCE_DIR = 'raw_sgf_data'
OUTPUT_FILE = 'human_games.txt'
BOARD_SIZE = 15

def run_convert_task():
    """
    将生成的 SGF 原始棋谱转换为模型可读取的文本格式。
    
    [AAAI 标准] 
    1. 解析 RE (Result) 标签，提取胜负 Ground Truth。
    2. 丢弃无结果或步数过短的无效数据。
    3. 格式化为: "招法序列|胜负" (1=黑胜, -1=白胜)
    """
    
    # 确保源目录存在
    if not os.path.exists(SOURCE_DIR):
        return 0

    files = glob.glob(os.path.join(SOURCE_DIR, "*.sgf"))
    if not files:
        return 0
        
    new_games = []
    
    for file_path in files:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # 1. [关键] 提取胜负结果
            # RE[B+R] -> Black Win -> 1
            # RE[W+R] -> White Win -> -1
            result = 0
            re_match = re.search(r'RE\[([BW])\+', content)
            
            if re_match:
                winner = re_match.group(1)
                result = 1 if winner == 'B' else -1
            else:
                # 如果没有胜负结果，视为无效数据，直接丢弃
                # 避免 Value Head 学习到错误的信号
                try: os.remove(file_path)
                except: pass
                continue

            # 2. 提取招法
            # 兼容两种 SGF 坐标格式: ;B[aa] (字母) 或 ;B[10,10] (数字)
            tokens = re.findall(r';[BW]\[([a-zA-Z0-9,]{2,5})\]', content)
            moves = []
            
            for t in tokens:
                try:
                    if ',' in t:
                        # 数字格式: 10,10
                        x, y = map(int, t.split(','))
                        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
                            # 统一转为扁平化索引 (0~224)
                            moves.append(str(y * BOARD_SIZE + x)) 
                    else:
                        # 字母格式: hh
                        col = ord(t[0].lower()) - 97
                        row = ord(t[1].lower()) - 97
                        if 0 <= col < BOARD_SIZE and 0 <= row < BOARD_SIZE:
                            moves.append(str(row * BOARD_SIZE + col))
                except: continue
            
            # 3. 数据校验与格式化
            # 至少要有 5 步棋才算有效对局
            if len(moves) > 5:
                # 格式: "move1 move2 ...|result"
                # e.g., "112 128 113 ...|1"
                line = " ".join(moves) + f"|{result}\n"
                new_games.append(line)
            
            # 处理完立即删除原文件，防止重复处理
            try:
                os.remove(file_path)
            except: pass
                
        except Exception:
            continue

    if not new_games:
        return 0

    # 4. 写入总数据集
    try:
        with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
            f.writelines(new_games)
    except:
        return 0
    
    return len(new_games)