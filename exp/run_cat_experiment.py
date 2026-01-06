#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CAT 实验脚本（基于 EduCAT）
---------------------------------
本版本特点：
1. 所有实验组合由 main() 中的 MODEL_CONFIG 控制，无需命令行输入；
2. 运行时会询问“本次使用的数据集？”，用于命名本次实验子目录；
3. 每次实验只输出一个日志文件 experiment.log（位于 results/子目录），
   不再输出 CSV / JSON / 图片；
4. 对每个“CDM模型 + 选题策略”的组合，记录测试集中每个学生在整个 CAT
   过程中被选到的题目（使用 EduCAT 内部题目ID），并通过 metadata.json 中的
   question_id_map 和 test_student_id_map 映射回原始 log_data.json 中的
   user_id 和 exer_id，保存为 selected_items_{MODEL}_{STRATEGY}.txt；
5. concept_map 支持一题多知识点，多知识点信息会被 NCD 等模型利用。
"""

import sys
import json
import torch
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import warnings
import os
import datetime

# 添加 EduCAT 根目录到路径
# 当前文件在 EduCAT-master/exp/ 下，需要添加上一级目录
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import CAT

warnings.filterwarnings("ignore")


# ==================== BOBCAT 运行时补丁 ====================
# 修复 EduCAT 中 bobcat_policy 方法与策略网络返回格式不匹配的问题
# 原始方法期望单个tensor，但策略网络返回 (train_mask_sample, actions) 元组

def _patched_bobcat_policy_irt(self, S_set, untested_questions):
    """
    修复后的 bobcat_policy 方法 (用于 IRTModel)
    
    Args:
        S_set: list, 已选题目及答案列表 [{qid: answer}, ...]
        untested_questions: dict, 未测试题目
    
    Returns:
        int, 选中的题目ID
    """
    device = self.config['device']
    
    # 获取题目总数（使用 EduCAT 原始代码中的 self.n_q）
    n_question = self.n_q
    
    action_mask = [0.0] * n_question
    train_mask = [0.0] * n_question
    
    for index in untested_questions:
        action_mask[index] = 1.0
    
    for state in S_set:
        keys = list(state.keys())
        key = keys[0]
        values = list(state.values())
        val = values[0]
        train_mask[key] = (float(val) - 0.5) * 2
    
    action_mask = torch.tensor(action_mask).to(device)
    train_mask = torch.tensor(train_mask).to(device)
    
    # 策略网络返回 (train_mask_sample, actions) 元组
    result = self.policy.policy(train_mask, action_mask)
    
    # 处理返回值：可能是元组或单个tensor
    if isinstance(result, tuple):
        _, action = result
    else:
        action = result
    
    return action.item()


def apply_bobcat_patches():
    """应用 BOBCAT 相关的运行时补丁"""
    # 补丁 IRTModel 的 bobcat_policy 方法
    if hasattr(CAT.model, 'IRTModel'):
        CAT.model.IRTModel.bobcat_policy = _patched_bobcat_policy_irt
    
    # 如果 NCDModel 也有 bobcat_policy，同样补丁
    if hasattr(CAT.model, 'NCDModel') and hasattr(CAT.model.NCDModel, 'bobcat_policy'):
        CAT.model.NCDModel.bobcat_policy = _patched_bobcat_policy_irt


# 应用补丁
apply_bobcat_patches()


def setup_logger(log_file=None):
    """设置日志（同时输出到控制台和指定文件；文件名不再追加时间戳）"""
    root = logging.getLogger()
    # 避免重复添加 handler
    if root.handlers:
        for h in root.handlers[:]:
            root.removeHandler(h)

    root.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(levelname)s %(asctime)s] %(message)s")
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


def load_test_data(data_dir):
    """
    加载测试数据

    Args:
        data_dir: 数据目录路径

    Returns:
        test_data: 测试数据集
        metadata: 元数据信息（包含 question_id_map 等）
        concept_map: 知识点映射（qid -> [kc1, kc2, ...]）
    """
    test_triplets = pd.read_csv(
        f'{data_dir}/test_triples.csv',
        encoding='utf-8'
    ).to_records(index=False)

    # concept_map
    with open(f'{data_dir}/concept_map.json', 'r', encoding='utf-8') as f:
        concept_map = json.load(f)
    concept_map = {int(k): v for k, v in concept_map.items()}

    # metadata（由 data_preprocessing.py 生成，包含 question_id_map 等）
    with open(f'{data_dir}/metadata.json', 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    # 构建数据集
    test_data = CAT.dataset.AdapTestDataset(
        test_triplets,
        concept_map,
        metadata['num_test_students'],
        metadata['num_questions'],
        metadata['num_concepts']
    )

    return test_data, metadata, concept_map


def get_model_and_strategies(
    model_type,
    enable_becat=True,
    enable_bobcat=False,
    selected_strategies=None
):
    """
    根据模型类型获取支持的策略列表，并按需要筛选。

    Args:
        model_type: 模型类型 ('irt', 'mirt', 'ncd')
        enable_becat: 是否启用 BECAT
        enable_bobcat: 是否启用 BOBCAT
        selected_strategies: 若为 None/空，则使用该模型所有支持的策略；
                             否则只保留名称在该列表中的策略。

    Returns:
        strategies: 策略对象列表
        strategy_names: 策略名称列表（与 strategies 对应）
    """
    if model_type == 'irt':
        strategies = [
            CAT.strategy.RandomStrategy(),
            CAT.strategy.MFIStrategy(),
            CAT.strategy.KLIStrategy(),
            CAT.strategy.MAATStrategy(),
        ]
        strategy_names = ['Random', 'MFI', 'KLI', 'MAAT']

        if enable_becat:
            strategies.append(CAT.strategy.BECATstrategy())
            strategy_names.append('BECAT')

        if enable_bobcat:
            strategies.append(CAT.strategy.BOBCAT())
            strategy_names.append('BOBCAT')

    elif model_type == 'mirt':
        strategies = [
            CAT.strategy.RandomStrategy(),
            CAT.strategy.DoptStrategy(),
            CAT.strategy.MKLIStrategy(),
            CAT.strategy.MAATStrategy(),
        ]
        strategy_names = ['Random', 'D-opt', 'MKLI', 'MAAT']

        if enable_bobcat:
            strategies.append(CAT.strategy.BOBCAT())
            strategy_names.append('BOBCAT')

    elif model_type == 'ncd':
        strategies = [
            CAT.strategy.RandomStrategy(),
            CAT.strategy.MAATStrategy(),
        ]
        strategy_names = ['Random', 'MAAT']

        if enable_becat:
            strategies.append(CAT.strategy.BECATstrategy())
            strategy_names.append('BECAT')
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 若指定了 selected_strategies，则只保留这些名称
    if selected_strategies:
        for s in selected_strategies:
            if s not in strategy_names:
                raise ValueError(
                    f"策略 {s} 不支持 {model_type} 模型，支持的策略为: {strategy_names}"
                )
        idxs = [i for i, name in enumerate(strategy_names) if name in selected_strategies]
        strategies = [strategies[i] for i in idxs]
        strategy_names = [strategy_names[i] for i in idxs]

    return strategies, strategy_names


def load_model(model_type, model_path, config, test_data):
    """
    加载训练好的模型

    Args:
        model_type: 模型类型
        model_path: 模型文件路径
        config: 配置参数
        test_data: 测试数据集

    Returns:
        model: 加载的模型
    """
    if model_type == 'irt':
        model = CAT.model.IRTModel(**config)
    elif model_type == 'mirt':
        mirt_config = config.copy()
        mirt_config['num_dim'] = 4  # MIRT 使用多维度
        model = CAT.model.IRTModel(**mirt_config)
    elif model_type == 'ncd':
        model = CAT.model.NCDModel(**config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.init_model(test_data)
    model.adaptest_load(model_path)
    return model


def run_cat_experiment(model, strategy, test_data, test_length, strategy_name):
    """
    运行单个 CAT 实验（固定模型 + 固定策略）

    Args:
        model: CDM 模型
        strategy: 选题策略对象
        test_data: 测试数据
        test_length: 测试长度（题目数）
        strategy_name: 策略名称

    Returns:
        results_history: 每轮迭代的结果历史（列表）
        selected_questions_per_student: {内部学生ID: [内部题目ID序列]}
    """
    test_data.reset()
    results_history = []
    # 按学生保存整个 CAT 过程中选到的题目（内部题目ID）
    selected_questions_per_student = {
        sid: [] for sid in range(test_data.num_students)
    }

    logging.info(f"\n开始使用 {strategy_name} 策略进行自适应测试")
    logging.info(f"测试长度: {test_length} 题")
    logging.info("-" * 60)

    # 初始评估（迭代 0）
    logging.info("Iteration 0 (初始状态)")
    results = model.evaluate(test_data)
    results['iteration'] = 0
    results_history.append(results.copy())

    for name, value in results.items():
        if name != 'iteration':
            logging.info(f"  {name}: {value:.4f}")

    needs_s_set = strategy_name in ['BECAT', 'BOBCAT']

    if needs_s_set:
        S_set = {sid: [] for sid in range(test_data.num_students)}

        if strategy_name == 'BOBCAT':
            real_data = {}
            for sid in test_data.data:
                real_data[sid] = {}
                for qid in test_data.data[sid]:
                    real_data[sid][qid] = test_data.data[sid][qid]

    for it in range(1, test_length + 1):
        logging.info(f"\nIteration {it}")

        if strategy_name == 'BECAT':
            if it == 1:
                import random
                selected_questions = {}
                for sid in range(test_data.num_students):
                    untested_questions = list(test_data.untested[sid])
                    if untested_questions:
                        q = random.choice(untested_questions)
                        selected_questions[sid] = q
                        S_set[sid].append(q)
            else:
                selected_questions = strategy.adaptest_select(model, test_data, S_set)
                for sid, qid in selected_questions.items():
                    S_set[sid].append(qid)

        elif strategy_name == 'BOBCAT':
            selected_questions = strategy.adaptest_select(model, test_data, S_set)
            for sid, qid in selected_questions.items():
                answer_dict = {qid: real_data[sid][qid]}
                S_set[sid].append(answer_dict)
        else:
            selected_questions = strategy.adaptest_select(model, test_data)

        # 记录本轮所有被选中的题目ID，并应用到 test_data
        for student, question in selected_questions.items():
            q_int = int(question)
            selected_questions_per_student[student].append(q_int)
            test_data.apply_selection(student, question)

        model.adaptest_update(test_data)

        results = model.evaluate(test_data)
        results['iteration'] = it
        results_history.append(results.copy())

        for name, value in results.items():
            if name != 'iteration':
                logging.info(f"  {name}: {value:.4f}")

    return results_history, selected_questions_per_student


def print_summary(df):
    """打印最终一轮的结果摘要（按模型+策略）"""
    logging.info("\n" + "=" * 80)
    logging.info("实验结果摘要")
    logging.info("=" * 80)

    final_iter = df["iteration"].max()
    final_results = df[df["iteration"] == final_iter]

    for model in final_results["model"].unique():
        model_results = final_results[final_results["model"] == model]

        logging.info(f"\n模型: {model.upper()}")
        logging.info("-" * 80)
        logging.info(f"{'Strategy':<15} {'AUC':<10} {'Accuracy':<12} {'Coverage':<10}")
        logging.info("-" * 80)

        for _, row in model_results.iterrows():
            logging.info(
                f"{row['strategy']:<15} "
                f"{row['auc']:<10.4f} "
                f"{row['acc']:<12.4f} "
                f"{row['cov']:<10.4f}"
            )

    logging.info("\n" + "=" * 80)


def main():
    """主函数：通过修改这里的配置控制所有实验组合"""
    # ===== 全局通用配置（数据路径、设备、随机种子等） =====
    DATA_DIR   = 'data/processed'   # 测试数据目录
    MODEL_DIR  = 'models'           # 已训练模型目录 (irt.pt/mirt.pt/ncd.pt/policy.pt 等)
    OUTPUT_DIR = 'results'          # 输出结果根目录
    DEVICE     = 'cuda:1'             # 'cpu' 或 'cuda' 或 'cuda:0'/'cuda:1' 等
    SEED       = 42                 # 随机种子

    # ===== 模型与策略组合配置 =====
    MODEL_CONFIG = {
        "irt": {
            "use": False,
            "strategies": ["Random", "MFI", "KLI", "MAAT", "BECAT","BOBCAT"],
            #"strategies": ["BOBCAT"],
            "enable_becat": True,
            "enable_bobcat": True,
            "test_length": 20,
        },
        "mirt": {
            "use": True,
            #"strategies": ["Random", "D-opt", "MKLI", "MAAT","BOBCAT"],
            "strategies": ["D-opt"],
            "enable_becat": False,  # MIRT用不了
            "enable_bobcat": True,
            "test_length": 20,
        },
        "ncd": {
            "use": False,
            "strategies": ["Random", "MAAT", "BECAT"],
            "enable_becat": True,
            "enable_bobcat": False,
            "test_length": 20,
        },
    }

    # ===== 随机种子 =====
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if str(DEVICE).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)

    # ===== 决定本次要运行的诊断模型列表 =====
    models_to_run = [m for m, cfg in MODEL_CONFIG.items() if cfg.get("use", False)]
    if not models_to_run:
        print("MODEL_CONFIG 中所有模型 use=False，没有任何实验会被运行。")
        return

    model_tag = "+".join(m.upper() for m in models_to_run)

    # ===== 询问本次使用的数据集名称（用于命名实验子目录） =====
    dataset_name = input("本次使用的数据集？ ").strip()
    if not dataset_name:
        dataset_name = "UnknownDataset"

    # ===== 创建本次实验子目录：Dataset+时间+模型组合 =====
    now = datetime.datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M")  # 精确到分钟
    experiment_dir_name = f"{dataset_name}+{timestamp}+{model_tag}"
    experiment_dir = os.path.join(OUTPUT_DIR, experiment_dir_name)
    Path(experiment_dir).mkdir(parents=True, exist_ok=True)

    # ===== 设置日志，只保留一个 experiment.log =====
    log_file = os.path.join(experiment_dir, "experiment.log")
    setup_logger(log_file)

    logging.info("=" * 80)
    logging.info("CAT 实验开始（配置式版本，无需命令行输入）")
    logging.info(f"数据集: {dataset_name}")
    logging.info(f"诊断模型组合: {model_tag}")
    logging.info(f"实验目录: {experiment_dir}")
    logging.info("=" * 80)

    # 在 results 根目录下维护一个总索引文件，记录每次实验
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    index_path = os.path.join(OUTPUT_DIR, "experiments_index.txt")
    with open(index_path, "a", encoding="utf-8") as f_idx:
        f_idx.write(f"{timestamp}\t{dataset_name}\t{model_tag}\t{experiment_dir}\n")

    # ===== 加载测试数据 =====
    logging.info("\n加载测试数据...")
    test_data, metadata, concept_map = load_test_data(DATA_DIR)

    logging.info("数据集信息:")
    logging.info(f"  测试学生数: {metadata['num_test_students']}")
    logging.info(f"  问题数: {metadata['num_questions']}")
    logging.info(f"  知识点数: {metadata['num_concepts']}")
    logging.info(f"  测试记录数: {metadata['num_test_records']}")

    # 从 metadata 中读出“新题目ID -> 原始exer_id”的映射
    question_id_map_raw = metadata.get("question_id_map", None)
    if question_id_map_raw is None:
        logging.warning("metadata.json 中未找到 question_id_map 字段，"
                        "selected_items_* 将直接使用内部题目ID。")
        question_id_map = None
    else:
        question_id_map = {str(k): v for k, v in question_id_map_raw.items()}

    # 从 metadata 中读出“新测试学生ID -> 原始user_id”的映射
    test_student_id_map_raw = metadata.get("test_student_id_map", None)
    if test_student_id_map_raw is None:
        logging.warning("metadata.json 中未找到 test_student_id_map 字段，"
                        "输出学生选题时将使用内部学生ID。")
        test_student_id_map = None
    else:
        # 键是字符串的新ID，转为 int；值是原始 user_id
        test_student_id_map = {int(k): v for k, v in test_student_id_map_raw.items()}

    # ===== 模型基础训练配置（与原始脚本一致） =====
    base_config = {
        'learning_rate': 0.002,
        'batch_size': 256,
        'num_epochs': 3,
        'device': DEVICE,
        'num_dim': 1,
        'prednet_len1': 128,
        'prednet_len2': 64,
        'betas': (0.9, 0.999),
        'policy': 'notbobcat',
        'policy_path': f'{MODEL_DIR}/policy.pt',
    }

    # ===== 收集所有结果 & 学生选题情况 =====
    all_results = {}
    # {(model_type, strategy_name): {sid_internal: [qid_internal, ...]}}
    all_selected = {}

    logging.info(f"\n本次实验将运行以下模型: {', '.join([m.upper() for m in models_to_run])}")

    for model_type in models_to_run:
        cfg = MODEL_CONFIG[model_type]
        enable_becat = cfg.get("enable_becat", False)
        enable_bobcat = cfg.get("enable_bobcat", False)
        selected_strategies = cfg.get("strategies") or None
        test_length = cfg.get("test_length", 20)

        logging.info("\n" + "=" * 80)
        logging.info(f"测试模型: {model_type.upper()}")
        logging.info("=" * 80)

        model_path = f'{MODEL_DIR}/{model_type}.pt'
        if not Path(model_path).exists():
            logging.warning(f"模型文件不存在: {model_path}")
            logging.warning(f"跳过 {model_type.upper()} 模型测试")
            continue

        # 针对本模型复制一份 config
        config = base_config.copy()

        # 检查 BOBCAT 策略网络
        if enable_bobcat:
            policy_path = f'{MODEL_DIR}/policy.pt'
            if not Path(policy_path).exists():
                logging.warning("=" * 80)
                logging.warning("BOBCAT 被启用，但策略网络文件不存在！")
                logging.warning(f"期望路径: {policy_path}")
                logging.warning("BOBCAT 需要预训练的策略网络。")
                logging.warning("如果你没有训练策略网络，请将该模型的 enable_bobcat=False。")
                logging.warning("=" * 80)
            else:
                logging.info(f"BOBCAT 策略网络已找到: {policy_path}")
                config['policy'] = 'bobcat'

        # 若用户在 strategies 中包含 'BECAT' 但 enable_becat=False，则自动打开
        if selected_strategies and ('BECAT' in selected_strategies) and not enable_becat:
            logging.info("检测到 strategies 中包含 'BECAT'，自动将 enable_becat=True")
            enable_becat = True

        # 若包含 'BOBCAT' 但 enable_bobcat=False，则自动打开
        if selected_strategies and ('BOBCAT' in selected_strategies) and not enable_bobcat:
            logging.info("检测到 strategies 中包含 'BOBCAT'，自动将 enable_bobcat=True")
            enable_bobcat = True

        extras = []
        if enable_becat:
            extras.append("BECAT")
        if enable_bobcat:
            extras.append("BOBCAT")
        if extras:
            logging.info(f"本模型额外启用策略类型: {', '.join(extras)}")
        else:
            logging.info("本模型仅使用基础策略（Random 等）")

        try:
            # 加载模型
            logging.info(f"\n加载模型: {model_path}")
            model = load_model(model_type, model_path, config, test_data)

            # 获取策略列表（根据 selected_strategies 筛）
            strategies, strategy_names = get_model_and_strategies(
                model_type,
                enable_becat=enable_becat,
                enable_bobcat=enable_bobcat,
                selected_strategies=selected_strategies,
            )

            logging.info(f"本模型最终要测试的策略: {', '.join(strategy_names)}")

            all_results[model_type] = {}

            # 对每个策略跑一次 CAT
            for strategy, strategy_name in zip(strategies, strategy_names):
                try:
                    results_history, selected_per_student = run_cat_experiment(
                        model,
                        strategy,
                        test_data,
                        test_length,
                        strategy_name,
                    )
                    all_results[model_type][strategy_name] = results_history
                    all_selected[(model_type, strategy_name)] = selected_per_student
                except Exception as e:
                    logging.error(f"测试 {model_type.upper()} + {strategy_name} 时出错: {e}")
                    import traceback
                    traceback.print_exc()

        except Exception as e:
            logging.error(f"加载或测试 {model_type.upper()} 模型时出错: {e}")
            import traceback
            traceback.print_exc()

    # ===== 汇总结果（只写入日志，不再保存CSV/JSON/图片） =====
    if all_results:
        records = []
        for model_type, strategies_results in all_results.items():
            for strategy_name, results_history in strategies_results.items():
                for result in results_history:
                    records.append({
                        "model": model_type,
                        "strategy": strategy_name,
                        "iteration": result["iteration"],
                        "auc": result["auc"],
                        "acc": result["acc"],
                        "cov": result["cov"],
                    })
        if records:
            df = pd.DataFrame(records)
            print_summary(df)
        else:
            logging.warning("没有有效的结果记录，跳过摘要。")

        # ===== 输出每个组合“按学生划分”的原始题目ID列表 =====
        if all_selected:
            logging.info("\n" + "=" * 80)
            logging.info("输出各模型+策略组合的学生选题详情（原始ID）")
            logging.info("=" * 80)

            for (model_type, strategy_name), sel_dict in all_selected.items():
                combo_tag = f"{model_type.upper()}_{strategy_name}"
                fname = f"selected_items_{combo_tag}.txt"
                fpath = os.path.join(experiment_dir, fname)

                with open(fpath, "w", encoding="utf-8") as f_out:
                    # 一个学生一行：user_id=原始ID: exer1,exer2,...,exerT
                    for sid_internal in sorted(sel_dict.keys()):
                        # 映射到原始 user_id
                        if test_student_id_map is not None:
                            orig_user_id = test_student_id_map.get(sid_internal, sid_internal)
                        else:
                            orig_user_id = sid_internal

                        internal_qids = sel_dict[sid_internal]

                        # 映射到原始 exer_id
                        if question_id_map is not None:
                            orig_item_ids = [
                                str(question_id_map.get(str(qid), qid))
                                for qid in internal_qids
                            ]
                        else:
                            orig_item_ids = [str(qid) for qid in internal_qids]

                        line = f"user_id={orig_user_id}: " + ",".join(orig_item_ids)
                        f_out.write(line + "\n")

                logging.info(
                    f"{combo_tag} 组合的学生选题（原始 user_id + exer_id 序列）已保存到: {fpath}"
                )

    logging.info("\n" + "=" * 80)
    logging.info("CAT 实验完成！")
    logging.info(f"本次实验所有输出保存在: {experiment_dir}")
    logging.info("=" * 80)


if __name__ == '__main__':
    main()