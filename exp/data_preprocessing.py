import sys
import os
import json
import pandas as pd
import numpy as np
import random
from collections import defaultdict

# 添加EduCAT根目录到路径（如果需要导入CAT模块）
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)


def load_log_data(log_path):
    """加载log_data.json文件"""
    with open(log_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def extract_triples(log_data):
    """
    从log数据中提取(student_id, question_id, correct)三元组，并构建原始concept_map

    Args:
        log_data: 原始log数据列表

    Returns:
        triples: 三元组列表 [(sid, qid, correct), ...]
        concept_map: 问题到知识点的映射 {qid: [kid1, kid2, ...]}，一题多知识点
    """
    triples = []
    concept_map = {}

    for student in log_data:
        student_id = student['user_id']
        for log in student['logs']:
            question_id = log['exer_id']          # 原始题目ID（log_data中的exer_id）
            correct = int(log['score'])           # 1.0 -> 1, 0.0 -> 0
            knowledge_codes = log['knowledge_code']  # 可能是多个知识点ID的列表

            # 添加三元组
            triples.append((student_id, question_id, correct))

            # 更新concept_map（保持一题多知识点，不压缩）
            if question_id not in concept_map:
                concept_map[question_id] = knowledge_codes

    return triples, concept_map


def renumber_ids(triples):
    """
    重新编号学生ID和问题ID，使其从0开始连续编号（全局重编）

    Args:
        triples: 原始三元组列表 (sid, qid, correct)

    Returns:
        new_triples: 重新编号后的三元组
        student_map: 原始学生ID -> 全局新学生ID
        question_map: 原始问题ID -> 新问题ID
    """
    # 收集所有唯一的学生ID和问题ID
    unique_students = sorted(set(t[0] for t in triples))
    unique_questions = sorted(set(t[1] for t in triples))

    # 创建映射：原始 -> 全局新ID
    student_map = {old_id: new_id for new_id, old_id in enumerate(unique_students)}
    question_map = {old_id: new_id for new_id, old_id in enumerate(unique_questions)}

    # 应用映射
    new_triples = [
        (student_map[sid], question_map[qid], correct)
        for sid, qid, correct in triples
    ]

    return new_triples, student_map, question_map


def update_concept_map(old_concept_map, question_map, concept_map_renumber):
    """
    根据问题ID映射和知识点映射更新concept_map

    Args:
        old_concept_map: 原始concept_map {旧qid: [旧kc1, 旧kc2, ...]}
        question_map: 问题ID映射 {旧qid: 新qid}
        concept_map_renumber: 知识点ID映射 {旧kc: 新kc}

    Returns:
        new_concept_map: 更新后的concept_map，key为字符串的新qid，
                         value为新kc列表（支持多知识点）
    """
    new_concept_map = {}
    for old_qid, concepts in old_concept_map.items():
        if old_qid in question_map:
            new_qid = question_map[old_qid]
            # 重新编号知识点ID（保持多KC）
            new_concepts = [
                concept_map_renumber[c] for c in concepts if c in concept_map_renumber
            ]
            if new_concepts:  # 只有当有有效的知识点时才添加
                new_concept_map[str(new_qid)] = new_concepts
    return new_concept_map


def renumber_student_ids(triples, global2orig_student):
    """
    在给定子集上重新编号学生ID（从0开始连续），同时返回“新ID -> 原始user_id”的映射。

    Args:
        triples: 子集三元组列表 (global_sid, qid, correct)
        global2orig_student: 全局学生ID -> 原始user_id 的映射

    Returns:
        new_triples: (new_sid, qid, correct)
        new2orig: 新学生ID -> 原始user_id
    """
    student_ids = sorted(set(t[0] for t in triples))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(student_ids)}

    new_triples = []
    new2orig = {}

    for old_sid, qid, correct in triples:
        new_sid = old_to_new[old_sid]
        new_triples.append((new_sid, qid, correct))

    for old_sid, new_sid in old_to_new.items():
        orig_sid = global2orig_student.get(old_sid, old_sid)
        new2orig[new_sid] = orig_sid

    return new_triples, new2orig


def split_train_test(triples, global2orig_student,
                     test_ratio=0.2, min_test_length=20, seed=42):
    """
    将数据分为训练集和测试集（按学生划分），并分别重编学生ID，
    同时返回 train/test 中“新学生ID -> 原始user_id”的映射。

    Args:
        triples: 三元组列表 (global_sid, qid, correct)，此时sid和qid已是“全局新ID”
        global2orig_student: 全局学生ID -> 原始user_id 映射
        test_ratio: 测试集比例
        min_test_length: 测试集中学生的最小交互记录数
        seed: 随机种子

    Returns:
        train_triples: 训练集三元组（学生ID在训练集中从0重新编号）
        test_triples: 测试集三元组（学生ID在测试集中从0重新编号）
        num_train_students: 训练集学生数
        num_test_students: 测试集学生数
        train_new2orig: 训练集 新学生ID -> 原始user_id
        test_new2orig: 测试集 新学生ID -> 原始user_id
    """
    random.seed(seed)
    np.random.seed(seed)

    # 统计每个学生的记录数（使用全局学生ID）
    student_records = defaultdict(int)
    for sid, _, _ in triples:
        student_records[sid] += 1

    # 获取所有学生ID
    all_students = list(student_records.keys())
    n_students = len(all_students)

    # 筛选出记录数>=min_test_length的学生作为候选测试学生
    candidate_test_students = [
        sid for sid in all_students
        if student_records[sid] >= min_test_length
    ]

    # 计算测试集学生数
    n_test = min(int(n_students * test_ratio), len(candidate_test_students))

    # 随机选择测试集学生（使用全局学生ID）
    random.shuffle(candidate_test_students)
    test_students = set(candidate_test_students[:n_test])

    # 分割数据（此时仍然使用全局学生ID）
    train_triples_raw = [t for t in triples if t[0] not in test_students]
    test_triples_raw = [t for t in triples if t[0] in test_students]

    # 分别在训练集 & 测试集内部重编学生ID，并获得“新ID -> 原始user_id”的映射
    train_triples, train_new2orig = renumber_student_ids(
        train_triples_raw, global2orig_student
    )
    test_triples, test_new2orig = renumber_student_ids(
        test_triples_raw, global2orig_student
    )

    num_train_students = len(train_new2orig)
    num_test_students = len(test_new2orig)

    return (train_triples,
            test_triples,
            num_train_students,
            num_test_students,
            train_new2orig,
            test_new2orig)


def save_triples_to_csv(triples, output_path):
    """保存三元组到CSV文件"""
    df = pd.DataFrame(triples, columns=['student_id', 'question_id', 'correct'])
    df.to_csv(output_path, index=False)
    print(f"Saved {len(triples)} records to {output_path}")


def save_json(data, output_path):
    """保存JSON文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved to {output_path}")


def main(log_path='log_data.json', output_dir='data/processed',
         test_ratio=0.2, min_test_length=20, seed=42):
    """
    主函数：完整的数据预处理流程

    Args:
        log_path: log_data.json路径
        output_dir: 输出目录
        test_ratio: 测试集比例
        min_test_length: 测试集最小长度
        seed: 随机种子
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 50)
    print("开始数据预处理")
    print("=" * 50)

    # 1. 加载数据
    print("\n[1/6] 加载原始数据...")
    log_data = load_log_data(log_path)
    print(f"加载了 {len(log_data)} 个学生的数据")

    # 2. 提取三元组和concept_map（保持多知识点）
    print("\n[2/6] 提取三元组和知识点映射...")
    triples, concept_map = extract_triples(log_data)
    print(f"提取了 {len(triples)} 条交互记录")
    print(f"问题数: {len(concept_map)}")
    print(f"知识点数: {len(set(k for ks in concept_map.values() for k in ks))}")

    # 3. 重新编号ID（学生 & 问题）——全局重编
    print("\n[3/6] 重新编号学生ID和问题ID...")
    triples, student_map, question_map = renumber_ids(triples)

    # 构造 全局新学生ID -> 原始user_id 映射
    global2orig_student = {new_id: old_id for old_id, new_id in student_map.items()}

    # 重新编号知识点ID
    # 收集所有唯一的知识点
    all_concepts = set()
    for concepts in concept_map.values():
        all_concepts.update(concepts)

    # 创建知识点映射（从0开始连续编号）
    concept_map_renumber = {
        old_id: new_id for new_id, old_id in enumerate(sorted(all_concepts))
    }

    # 更新concept_map（应用问题ID映射和知识点ID映射）
    concept_map = update_concept_map(concept_map, question_map, concept_map_renumber)

    num_students = len(student_map)
    num_questions = len(question_map)
    num_concepts = len(concept_map_renumber)

    print(f"学生数: {num_students}")
    print(f"问题数: {num_questions}")
    print(f"知识点数: {num_concepts}")

    # === 构建新ID -> 原始ID 映射（供后续实验脚本使用） ===
    question_new2old = {new_id: old_id for old_id, new_id in question_map.items()}
    concept_new2old = {new_id: old_id for old_id, new_id in concept_map_renumber.items()}

    # 4. 分割训练集和测试集（按学生划分）
    print(f"\n[4/6] 分割数据集 (测试集比例: {test_ratio}, 最小测试长度: {min_test_length})...")
    (train_triples,
     test_triples,
     num_train_students,
     num_test_students,
     train_new2orig,
     test_new2orig) = split_train_test(
        triples, global2orig_student, test_ratio, min_test_length, seed
    )

    print(f"训练集: {len(train_triples)} 条记录, {num_train_students} 个学生")
    print(f"测试集: {len(test_triples)} 条记录, {num_test_students} 个学生")

    # 5. 保存数据
    print("\n[5/6] 保存处理后的数据...")

    # 验证数据的有效性
    print("\n验证数据...")

    # 验证知识点ID
    all_concept_ids = set()
    for qid_str, concepts in concept_map.items():
        all_concept_ids.update(concepts)

    max_concept_id = max(all_concept_ids) if all_concept_ids else -1
    print(f"  知识点ID范围: 0 到 {max_concept_id}")
    print(f"  预期知识点数: {num_concepts}")

    if max_concept_id >= num_concepts:
        print(f"  ⚠ 警告: 最大知识点ID ({max_concept_id}) >= 知识点总数 ({num_concepts})")
        print(f"  这可能导致训练时出错。正在修正...")

        # 重新收集并验证所有知识点
        actual_concepts = sorted(all_concept_ids)
        print(f"  实际使用的知识点数: {len(actual_concepts)}")

        # 如果需要，重新映射
        if len(actual_concepts) != num_concepts or max_concept_id >= num_concepts:
            print(f"  重新映射知识点ID...")
            new_concept_map_renumber = {
                old_id: new_id for new_id, old_id in enumerate(actual_concepts)
            }

            # 更新concept_map
            for qid_str in concept_map:
                concept_map[qid_str] = [
                    new_concept_map_renumber[c] for c in concept_map[qid_str]
                ]

            num_concepts = len(actual_concepts)
            # 同步更新 concept_new2old
            concept_new2old = {
                new_id: old_id for old_id, new_id in new_concept_map_renumber.items()
            }
            print(f"  ✓ 修正完成，新的知识点数: {num_concepts}")
    else:
        print(f"  ✓ 知识点ID验证通过")

    # 验证问题ID
    all_question_ids = set(int(qid) for qid in concept_map.keys())
    max_question_id = max(all_question_ids) if all_question_ids else -1
    print(f"  问题ID范围: 0 到 {max_question_id}")
    print(f"  预期问题数: {num_questions}")

    if max_question_id >= num_questions:
        print(f"  ⚠ 警告: 最大问题ID ({max_question_id}) >= 问题总数 ({num_questions})")
    else:
        print(f"  ✓ 问题ID验证通过")

    # 保存三元组
    save_triples_to_csv(triples, f'{output_dir}/triples.csv')
    save_triples_to_csv(train_triples, f'{output_dir}/train_triples.csv')
    save_triples_to_csv(test_triples, f'{output_dir}/test_triples.csv')

    # 保存concept_map（qid为字符串，新KC为列表）
    save_json(concept_map, f'{output_dir}/concept_map.json')

    # 保存metadata（增加question_id_map, concept_id_map，以及 train/test 学生映射）
    metadata = {
        'num_students': num_students,
        'num_questions': num_questions,
        'num_concepts': num_concepts,
        'num_records': len(triples),
        'num_train_students': num_train_students,
        'num_test_students': num_test_students,
        'num_train_records': len(train_triples),
        'num_test_records': len(test_triples),
        'test_ratio': test_ratio,
        'min_test_length': min_test_length,
        'seed': seed,
        # 新ID -> 原始题目ID 映射（字符串键）
        'question_id_map': {
            str(new_id): question_new2old[new_id] for new_id in sorted(question_new2old)
        },
        # 新ID -> 原始知识点ID 映射（字符串键）
        'concept_id_map': {
            str(new_id): concept_new2old[new_id] for new_id in sorted(concept_new2old)
        },
        # 新训练学生ID -> 原始 user_id
        'train_student_id_map': {
            str(new_id): train_new2orig[new_id] for new_id in sorted(train_new2orig)
        },
        # 新测试学生ID -> 原始 user_id
        'test_student_id_map': {
            str(new_id): test_new2orig[new_id] for new_id in sorted(test_new2orig)
        },
    }
    save_json(metadata, f'{output_dir}/metadata.json')

    # 6. 数据统计
    print("\n[6/6] 数据统计")
    print("=" * 50)
    print(f"总学生数: {num_students}")
    print(f"总问题数: {num_questions}")
    print(f"总知识点数: {num_concepts}")
    print(f"总交互记录数: {len(triples)}")
    print(f"训练集学生数: {num_train_students}")
    print(f"测试集学生数: {num_test_students}")
    print(f"训练集记录数: {len(train_triples)}")
    print(f"测试集记录数: {len(test_triples)}")
    print(f"平均每个学生的记录数: {len(triples) / num_students:.2f}")
    print(f"平均每个问题的记录数: {len(triples) / num_questions:.2f}")

    # 计算每个知识点对应的问题数
    concept_question_count = defaultdict(int)
    for qid, concepts in concept_map.items():
        for c in concepts:
            concept_question_count[c] += 1
    avg_questions_per_concept = sum(concept_question_count.values()) / len(concept_question_count)
    print(f"平均每个知识点的问题数: {avg_questions_per_concept:.2f}")

    print("=" * 50)
    print("数据预处理完成！")
    print(f"所有文件已保存到: {output_dir}/")
    print("=" * 50)


if __name__ == '__main__':
    # 运行数据预处理
    # 请确保log_data.json在当前目录或指定正确的路径
    main(
        log_path='log_data.json',
        output_dir='data/processed',
        test_ratio=0.2,
        min_test_length=0,
        seed=42
    )
