"""
模型训练脚本
训练不同的CDM模型（IRT, MIRT, NCD）

- 使用 data_preprocessing.py 生成的 data/processed/ 下数据：
  train_triples.csv, concept_map.json, metadata.json
- concept_map 支持一题多知识点：
  {question_id(int): [kc_id1, kc_id2, ...]}
  可直接用于 NCD 等模型的多KC建模。
"""
import sys
import json
import torch
import logging
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import os

# 添加EduCAT根目录到路径
# 当前文件在 EduCAT-master/exp/ 下，需要添加上一级目录
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import CAT


def setup_logger():
    """设置日志（只输出到控制台）"""
    root = logging.getLogger()
    if root.handlers:
        for h in root.handlers[:]:
            root.removeHandler(h)
    root.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(levelname)s %(asctime)s] %(message)s")
    handler.setFormatter(formatter)
    root.addHandler(handler)


def load_data(data_dir):
    """
    加载训练数据
    
    Args:
        data_dir: 数据目录路径
    
    Returns:
        train_data: 训练数据集
        metadata: 元数据信息
        concept_map: 知识点映射（支持多知识点）
    """
    # 读取训练集三元组
    train_triplets = pd.read_csv(
        f'{data_dir}/train_triples.csv', 
        encoding='utf-8'
    ).to_records(index=False)
    
    # 读取concept_map（question_id -> [kc1, kc2, ...]）
    with open(f'{data_dir}/concept_map.json', 'r', encoding='utf-8') as f:
        concept_map = json.load(f)
    concept_map = {int(k): v for k, v in concept_map.items()}
    
    # 读取metadata
    with open(f'{data_dir}/metadata.json', 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # 创建训练数据集（EduCAT 内部会使用 concept_map 作为 Q-matrix，多KC天然支持）
    train_data = CAT.dataset.TrainDataset(
        train_triplets, 
        concept_map,
        metadata['num_train_students'], 
        metadata['num_questions'], 
        metadata['num_concepts']
    )
    
    return train_data, metadata, concept_map


def train_irt_model(train_data, metadata, config, save_path):
    """
    训练IRT模型
    
    Args:
        train_data: 训练数据
        metadata: 元数据
        config: 配置参数
        save_path: 模型保存路径
    """
    logging.info("=" * 60)
    logging.info("训练 IRT (Item Response Theory) 模型")
    logging.info("=" * 60)
    
    # 创建IRT模型
    model = CAT.model.IRTModel(**config)
    model.init_model(train_data)
    
    # 训练模型
    model.train(train_data, log_step=10)
    
    # 保存模型
    model.adaptest_save(save_path)
    logging.info(f"模型已保存到: {save_path}")
    
    return model


def train_mirt_model(train_data, metadata, config, save_path):
    """
    训练MIRT模型（Multidimensional IRT）
    
    Args:
        train_data: 训练数据
        metadata: 元数据
        config: 配置参数
        save_path: 模型保存路径
    """
    logging.info("=" * 60)
    logging.info("训练 MIRT (Multidimensional IRT) 模型")
    logging.info("=" * 60)
    
    # 创建MIRT模型（num_dim > 1）
    mirt_config = config.copy()
    mirt_config['num_dim'] = 4  # MIRT使用多维度
    
    model = CAT.model.IRTModel(**mirt_config)
    model.init_model(train_data)
    
    # 训练模型
    model.train(train_data, log_step=10)
    
    # 保存模型
    model.adaptest_save(save_path)
    logging.info(f"模型已保存到: {save_path}")
    
    return model


def train_ncd_model(train_data, metadata, config, save_path):
    """
    训练NCD模型（Neural Cognitive Diagnosis）
    
    Args:
        train_data: 训练数据
        metadata: 元数据
        config: 配置参数
        save_path: 模型保存路径
    """
    logging.info("=" * 60)
    logging.info("训练 NCD (Neural Cognitive Diagnosis) 模型")
    logging.info("=" * 60)
    
    # 创建NCD模型（会使用 concept_map，多知识点自然建模）
    model = CAT.model.NCDModel(**config)
    model.init_model(train_data)
    
    # 训练模型
    model.train(train_data)
    
    # 保存模型
    model.adaptest_save(save_path)
    logging.info(f"模型已保存到: {save_path}")
    
    return model


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练CDM模型')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                        help='数据目录路径')
    parser.add_argument('--model_dir', type=str, default='models',
                        help='模型保存目录')
    parser.add_argument('--models', type=str, nargs='+', 
                        default=['irt', 'mirt', 'ncd'],
                        choices=['irt', 'mirt', 'ncd', 'all'],
                        help='要训练的模型列表')
    parser.add_argument('--learning_rate', type=float, default=0.002,
                        help='学习率')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='批次大小')
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='训练轮数')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='训练设备')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'cuda' and torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 设置日志
    setup_logger()
    
    # 创建模型保存目录
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    logging.info("加载训练数据...")
    train_data, metadata, concept_map = load_data(args.data_dir)
    
    logging.info(f"数据集信息:")
    logging.info(f"  训练学生数: {metadata['num_train_students']}")
    logging.info(f"  问题数: {metadata['num_questions']}")
    logging.info(f"  知识点数: {metadata['num_concepts']}")
    logging.info(f"  训练记录数: {metadata['num_train_records']}")
    
    # 配置参数
    config = {
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'device': args.device,
        'num_dim': 1,          # IRT使用1维；MIRT会在函数内部改为>1
        'prednet_len1': 128,   # NCD参数
        'prednet_len2': 64,    # NCD参数
        'betas': (0.9, 0.999), # 优化器参数
        'policy': 'notbobcat', # BOBCAT相关
        'policy_path': f'{args.model_dir}/policy.pt',
    }
    
    # 处理models参数
    if 'all' in args.models:
        models_to_train = ['irt', 'mirt', 'ncd']
    else:
        models_to_train = args.models
    
    # 训练模型
    for model_type in models_to_train:
        try:
            if model_type == 'irt':
                train_irt_model(
                    train_data, metadata, config,
                    f'{args.model_dir}/irt.pt'
                )
            elif model_type == 'mirt':
                train_mirt_model(
                    train_data, metadata, config,
                    f'{args.model_dir}/mirt.pt'
                )
            elif model_type == 'ncd':
                train_ncd_model(
                    train_data, metadata, config,
                    f'{args.model_dir}/ncd.pt'
                )
            
            logging.info("")  # 空行分隔
            
        except Exception as e:
            logging.error(f"训练 {model_type.upper()} 模型时出错: {e}")
            import traceback
            traceback.print_exc()
    
    logging.info("=" * 60)
    logging.info("所有模型训练完成！")
    logging.info(f"模型已保存到: {args.model_dir}/")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()
