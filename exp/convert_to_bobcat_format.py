#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将 data_preprocessing.py 输出的数据转换为 BOBCAT 训练所需的格式

BOBCAT 需要的数据格式 (train_task_{dataset}.json):
[
    {
        "q_ids": [0, 3, 5, 12, ...],    # 该学生做过的题目ID列表
        "labels": [1, 0, 1, 1, ...]      # 对应的答题结果（0或1）
    },
    ...
]

使用方法:
    python convert_to_bobcat_format.py --data_dir data/processed --output_dir data/bobcat

依赖:
    - data/processed/train_triples.csv
    - data/processed/metadata.json
"""

import os
import json
import argparse
import pandas as pd
from collections import defaultdict


def convert_triples_to_bobcat_format(triples_path, metadata_path, output_path, min_records=5):
    """
    将三元组格式的数据转换为 BOBCAT 训练格式
    
    Args:
        triples_path: train_triples.csv 路径
        metadata_path: metadata.json 路径
        output_path: 输出 JSON 文件路径
        min_records: 最少记录数（过滤掉记录太少的学生）
    
    Returns:
        list: BOBCAT 格式的数据列表
    """
    # 读取三元组
    df = pd.read_csv(triples_path, encoding='utf-8')
    
    # 读取 metadata
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    print(f"读取到 {len(df)} 条记录")
    print(f"学生数: {metadata.get('num_train_students', df['student_id'].nunique())}")
    print(f"题目数: {metadata['num_questions']}")
    
    # 按学生分组
    student_data = defaultdict(lambda: {'q_ids': [], 'labels': []})
    
    for _, row in df.iterrows():
        sid = int(row['student_id'])
        qid = int(row['question_id'])
        label = int(row['correct'])
        
        student_data[sid]['q_ids'].append(qid)
        student_data[sid]['labels'].append(label)
    
    # 转为列表格式，并过滤记录数太少的学生
    bobcat_data = []
    filtered_count = 0
    
    for sid, data in student_data.items():
        if len(data['q_ids']) >= min_records:
            bobcat_data.append({
                'q_ids': data['q_ids'],
                'labels': data['labels']
            })
        else:
            filtered_count += 1
    
    print(f"有效学生数: {len(bobcat_data)}")
    print(f"过滤掉 {filtered_count} 个记录数少于 {min_records} 的学生")
    
    # 统计信息
    avg_records = sum(len(d['q_ids']) for d in bobcat_data) / len(bobcat_data) if bobcat_data else 0
    print(f"平均每个学生记录数: {avg_records:.2f}")
    
    # 保存
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(bobcat_data, f, ensure_ascii=False)
    
    print(f"BOBCAT 格式数据已保存到: {output_path}")
    
    return bobcat_data


def main():
    parser = argparse.ArgumentParser(description='将数据转换为BOBCAT训练格式')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                        help='输入数据目录（包含 train_triples.csv 和 metadata.json）')
    parser.add_argument('--output_dir', type=str, default='data/bobcat',
                        help='输出目录')
    parser.add_argument('--dataset_name', type=str, default='MOOCRadar',
                        help='数据集名称（用于输出文件名）')
    parser.add_argument('--min_records', type=int, default=5,
                        help='最少记录数（过滤记录太少的学生）')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 路径设置
    triples_path = os.path.join(args.data_dir, 'train_triples.csv')
    metadata_path = os.path.join(args.data_dir, 'metadata.json')
    output_path = os.path.join(args.output_dir, f'train_task_{args.dataset_name}.json')
    
    # 同时也需要复制 concept_map（用于 NCD 类型的 BOBCAT）
    concept_map_src = os.path.join(args.data_dir, 'concept_map.json')
    concept_map_dst = os.path.join(args.output_dir, f'{args.dataset_name}_concept_map.json')
    
    print("=" * 60)
    print("BOBCAT 数据格式转换")
    print("=" * 60)
    
    # 检查输入文件
    if not os.path.exists(triples_path):
        print(f"错误: 找不到 {triples_path}")
        print("请先运行 data_preprocessing.py 生成数据")
        return
    
    if not os.path.exists(metadata_path):
        print(f"错误: 找不到 {metadata_path}")
        return
    
    # 转换数据
    convert_triples_to_bobcat_format(
        triples_path, 
        metadata_path, 
        output_path,
        min_records=args.min_records
    )
    
    # 复制 concept_map
    if os.path.exists(concept_map_src):
        import shutil
        shutil.copy(concept_map_src, concept_map_dst)
        print(f"concept_map 已复制到: {concept_map_dst}")
    
    print("\n" + "=" * 60)
    print("转换完成！")
    print(f"输出文件: {output_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()
