#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BOBCAT 策略网络训练脚本
严格按照原始 BOBCAT 代码逻辑实现

原始代码核心逻辑：
1. pick_biased_samples: 选题并在每步更新策略网络
2. run_biased: 选题完成后更新模型参数
3. inner_algo: 内循环优化学生能力参数
"""

import argparse
import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==================== 工具函数 ====================

def initialize_seeds(seed):
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def open_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def data_split(datapath, fold, seed):
    """原始BOBCAT的数据分割方式"""
    data = open_json(datapath)
    random.Random(seed).shuffle(data)
    
    fields = ['q_ids', 'labels']
    del_fields = []
    for f in data[0]:
        if f not in fields:
            del_fields.append(f)
    for d in data:
        for f in fields:
            d[f] = np.array(d[f])
        for f in del_fields:
            if f in d:
                del d[f]
    
    N = len(data) // 5
    test_fold = fold - 1
    valid_fold = fold % 5
    
    test_data = data[test_fold * N: (test_fold + 1) * N]
    valid_data = data[valid_fold * N: (valid_fold + 1) * N]
    
    train_indices = [i for i in range(len(data)) 
                     if i // N != test_fold and i // N != valid_fold]
    train_data = [data[i] for i in train_indices]
    
    return train_data, valid_data, test_data


# ==================== 数据集类 ====================

class Dataset(data.Dataset):
    def __init__(self, data, seed=None):
        self.data = data
        self.seed = seed
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        d = self.data[index]
        observed_index = np.array([i for i in range(len(d['q_ids']))])
        
        if self.seed is None:
            np.random.shuffle(observed_index)
        else:
            random.Random(index + self.seed).shuffle(observed_index)
        
        N = len(observed_index)
        target_index = observed_index[-N // 5:]
        trainable_index = observed_index[:-N // 5]
        
        return {
            'input_label': torch.FloatTensor(d['labels'][trainable_index]),
            'input_question': torch.FloatTensor(d['q_ids'][trainable_index]),
            'output_label': torch.FloatTensor(d['labels'][target_index]),
            'output_question': torch.FloatTensor(d['q_ids'][target_index])
        }


class collate_fn:
    def __init__(self, n_question):
        self.n_question = n_question
    
    def __call__(self, batch):
        B = len(batch)
        input_labels = torch.zeros(B, self.n_question).long()
        output_labels = torch.zeros(B, self.n_question).long()
        input_mask = torch.zeros(B, self.n_question).long()
        output_mask = torch.zeros(B, self.n_question).long()
        
        for b_idx in range(B):
            input_q = batch[b_idx]['input_question'].long()
            output_q = batch[b_idx]['output_question'].long()
            
            input_labels[b_idx, input_q] = batch[b_idx]['input_label'].long()
            input_mask[b_idx, input_q] = 1
            output_labels[b_idx, output_q] = batch[b_idx]['output_label'].long()
            output_mask[b_idx, output_q] = 1
        
        return {
            'input_labels': input_labels,
            'input_mask': input_mask,
            'output_labels': output_labels,
            'output_mask': output_mask
        }


# ==================== 辅助函数 ====================

def get_inputs(batch):
    input_labels = batch['input_labels'].to(device).float()
    input_mask = batch['input_mask'].to(device)
    return input_labels, None, input_mask


def get_outputs(batch):
    output_labels = batch['output_labels'].to(device).float()
    output_mask = batch['output_mask'].to(device)
    return output_labels, output_mask


def compute_loss(output, labels, mask, reduction=True):
    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    loss = loss_fn(output, labels) * mask
    if reduction:
        return loss.sum() / (mask.sum() + 1e-8)
    else:
        return loss.sum()


# ==================== 策略网络 ====================

def hard_sample(logits, dim=-1):
    """Straight-through Gumbel Softmax"""
    y_soft = F.softmax(logits, dim=-1)
    index = y_soft.max(dim, keepdim=True)[1]
    y_hard = torch.zeros_like(y_soft).scatter_(dim, index, 1.0)
    ret = y_hard - y_soft.detach() + y_soft
    return ret, index.squeeze(1)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, n_latent_var=256):
        super().__init__()
        self.obs_layer = nn.Linear(state_dim, n_latent_var)
        self.actor_layer = nn.Sequential(
            nn.Linear(n_latent_var, n_latent_var),
            nn.Tanh(),
            nn.Linear(n_latent_var, action_dim)
        )
    
    def forward(self, state, action_mask):
        hidden_state = self.obs_layer(state)
        logits = self.actor_layer(hidden_state)
        inf_mask = torch.clamp(
            torch.log(action_mask.float()),
            min=torch.finfo(torch.float32).min
        )
        logits = logits + inf_mask
        train_mask, actions = hard_sample(logits)
        return train_mask, actions


class StraightThrough:
    def __init__(self, state_dim, action_dim, lr, betas):
        self.lr = lr
        self.betas = betas
        self.policy = Actor(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=lr, betas=betas
        )
    
    def update(self, loss):
        """原始BOBCAT的策略更新方式"""
        self.optimizer.zero_grad()
        loss.mean().backward()
        self.optimizer.step()


# ==================== MAML 模型 ====================

class MAMLModel(nn.Module):
    def __init__(self, n_question, question_dim=1, dropout=0.2, 
                 sampling='biased', n_query=10, emb=None, tp='irt'):
        super().__init__()
        self.n_query = n_query
        self.sampling = sampling
        self.sigmoid = nn.Sigmoid()
        self.n_question = n_question
        self.question_dim = question_dim
        self.tp = tp
        
        if tp == 'irt':
            self.question_difficulty = nn.Parameter(
                torch.zeros(question_dim, n_question)
            )
        else:
            self.prednet_input_len = emb.shape[1]
            self.prednet_len1, self.prednet_len2 = 128, 64
            self.kn_emb = emb
            self.k_difficulty = nn.Parameter(
                torch.zeros(n_question, self.prednet_input_len)
            )
            self.e_discrimination = nn.Parameter(
                torch.full((n_question, 1), 0.5)
            )
            self.prednet_full1 = nn.Linear(self.prednet_input_len, self.prednet_len1)
            self.drop_1 = nn.Dropout(p=0.5)
            self.prednet_full2 = nn.Linear(self.prednet_len1, self.prednet_len2)
            self.drop_2 = nn.Dropout(p=0.5)
            self.prednet_full3 = nn.Linear(self.prednet_len2, 1)
    
    def reset(self, batch):
        """重置环境状态"""
        input_labels, _, input_mask = get_inputs(batch)
        obs_state = ((input_labels - 0.5) * 2.)
        train_mask = torch.zeros(
            input_mask.shape[0], self.n_question
        ).long().to(device)
        return {
            'obs_state': obs_state,
            'train_mask': train_mask,
            'action_mask': input_mask.clone()
        }
    
    def step(self, env_states):
        """获取当前状态"""
        obs_state = env_states['obs_state']
        train_mask = env_states['train_mask']
        state = obs_state * train_mask
        return state
    
    def compute_output(self, student_embed):
        if self.tp == 'irt':
            output = student_embed - self.question_difficulty
            return output.squeeze(1)
        else:
            student_embed = student_embed.unsqueeze(1)
            input_x = self.e_discrimination * (student_embed - self.k_difficulty) * self.kn_emb.to(device)
            input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
            input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
            output = self.prednet_full3(input_x).squeeze()
            return output
    
    def forward(self, batch, config):
        input_labels = batch['input_labels'].to(device).float()
        student_embed = config['meta_param']
        output = self.compute_output(student_embed)
        train_mask = config['train_mask']
        
        if config['mode'] == 'train':
            output_labels, output_mask = get_outputs(batch)
            output_loss = compute_loss(output, output_labels, output_mask, reduction=False) / len(train_mask)
            if self.n_query != -1:
                input_loss = compute_loss(output, input_labels, train_mask, reduction=False)
            else:
                input_loss = compute_loss(output, input_labels, train_mask, reduction=True) * 10.0
            return {
                'loss': output_loss,
                'train_loss': input_loss,
                'output': self.sigmoid(output).detach().cpu().numpy()
            }
        else:
            input_loss = compute_loss(output, input_labels, train_mask, reduction=False)
            return {
                'output': self.sigmoid(output).detach().cpu().numpy(),
                'train_loss': input_loss
            }


# ==================== 全局变量 ====================

model = None
meta_params = None
st_policy = None
optimizer = None
meta_params_optimizer = None
params = None
config = {}


# ==================== 核心训练函数（完全按照原始BOBCAT） ====================

def clone_meta_params(batch):
    """克隆元参数"""
    return [meta_params[0].expand(len(batch['input_labels']), -1).clone()]


def inner_algo(batch, config, new_params, create_graph=False):
    """内循环优化 - 完全按照原始代码"""
    for _ in range(params.inner_loop):
        config['meta_param'] = new_params[0]
        res = model(batch, config)
        loss = res['train_loss']
        grads = torch.autograd.grad(loss, new_params, create_graph=create_graph)
        new_params = [(new_params[i] - params.inner_lr * grads[i])
                      for i in range(len(new_params))]
        del grads
    config['meta_param'] = new_params[0]
    return


def pick_biased_samples(batch, config):
    """选题并更新策略 - 完全按照原始代码"""
    new_params = clone_meta_params(batch)
    env_states = model.reset(batch)
    action_mask, train_mask = env_states['action_mask'], env_states['train_mask']
    
    for i in range(params.n_query):
        # 获取状态（不需要梯度）
        with torch.no_grad():
            state = model.step(env_states)
            train_mask = env_states['train_mask']
        
        # 策略网络选题
        if config['mode'] == 'train':
            train_mask_sample, actions = st_policy.policy(state, action_mask)
        else:
            with torch.no_grad():
                train_mask_sample, actions = st_policy.policy(state, action_mask)
        
        # 更新action_mask
        action_mask[range(len(action_mask)), actions] = 0
        
        # env state train mask should be detached (使用 .data)
        env_states['train_mask'] = train_mask + train_mask_sample.data
        env_states['action_mask'] = action_mask
        
        # 训练模式下更新策略
        if config['mode'] == 'train':
            # loss computation train mask should flow gradient
            config['train_mask'] = train_mask_sample + train_mask
            inner_algo(batch, config, new_params, create_graph=True)
            res = model(batch, config)
            loss = res['loss']
            st_policy.update(loss)
    
    config['train_mask'] = env_states['train_mask']


def run_biased(batch, config):
    """运行一个batch的训练 - 完全按照原始代码"""
    new_params = clone_meta_params(batch)
    
    if config['mode'] == 'train':
        model.eval()  # 原始代码在训练时将model设为eval
    
    pick_biased_samples(batch, config)
    
    optimizer.zero_grad()
    meta_params_optimizer.zero_grad()
    inner_algo(batch, config, new_params)
    
    if config['mode'] == 'train':
        model.train()
        optimizer.zero_grad()
        res = model(batch, config)
        loss = res['loss']
        loss.backward()
        optimizer.step()
        meta_params_optimizer.step()
    else:
        with torch.no_grad():
            res = model(batch, config)
    
    return res['output']


def compute_auc(y_true, y_pred):
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(y_true, y_pred)
    except:
        return 0.5


def compute_accuracy(y_true, y_pred):
    return np.mean((y_pred >= 0.5) == y_true)


# ==================== 主函数 ====================

def main():
    global model, meta_params, st_policy, optimizer, meta_params_optimizer, params, config
    
    parser = argparse.ArgumentParser(description='BOBCAT策略网络训练')
    parser.add_argument('--dataset', type=str, default='MOOCRadar')
    parser.add_argument('--data_dir', type=str, default='data/bobcat')
    parser.add_argument('--model_dir', type=str, default='models')
    parser.add_argument('--model_type', type=str, default='biirt',
                        choices=['biirt', 'binn'])
    parser.add_argument('--n_question', type=int, required=True)
    parser.add_argument('--n_query', type=int, default=20)
    parser.add_argument('--n_epoch', type=int, default=50)
    parser.add_argument('--fold', type=int, default=1)
    parser.add_argument('--seed', type=int, default=221)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--meta_lr', type=float, default=1e-4)
    parser.add_argument('--inner_lr', type=float, default=1e-1)
    parser.add_argument('--inner_loop', type=int, default=5)
    parser.add_argument('--policy_lr', type=float, default=2e-3)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--test_batch_size', type=int, default=64)
    parser.add_argument('--concept_num', type=int, default=None)
    parser.add_argument('--question_dim', type=int, default=4)
    
    params = parser.parse_args()
    
    print("=" * 60)
    print("BOBCAT 策略网络训练 (严格按照原始代码)")
    print("=" * 60)
    print(f"数据集: {params.dataset}")
    print(f"题目数: {params.n_question}")
    print(f"每次选题数: {params.n_query}")
    print(f"训练轮数: {params.n_epoch}")
    print(f"模型类型: {params.model_type}")
    print(f"设备: {device}")
    print("=" * 60)
    
    initialize_seeds(params.seed)
    os.makedirs(params.model_dir, exist_ok=True)
    
    # 加载数据
    data_path = os.path.join(params.data_dir, f'train_task_{params.dataset}.json')
    if not os.path.exists(data_path):
        print(f"错误: 找不到数据文件 {data_path}")
        return
    
    train_data, valid_data, test_data = data_split(data_path, params.fold, params.seed)
    print(f"训练集: {len(train_data)}, 验证集: {len(valid_data)}, 测试集: {len(test_data)}")
    
    train_dataset = Dataset(train_data)
    valid_dataset = Dataset(valid_data, seed=params.seed)
    test_dataset = Dataset(test_data, seed=params.seed)
    
    collate = collate_fn(params.n_question)
    train_loader = data.DataLoader(
        train_dataset, collate_fn=collate, batch_size=params.batch_size,
        shuffle=True, drop_last=True, num_workers=0
    )
    
    # 创建模型
    if params.model_type == 'biirt':
        model = MAMLModel(
            n_question=params.n_question,
            question_dim=1,
            n_query=params.n_query,
            tp='irt'
        ).to(device)
        meta_params = [torch.zeros(1, 1, device=device, requires_grad=True)]
    else:
        concept_path = os.path.join(params.data_dir, f'{params.dataset}_concept_map.json')
        if os.path.exists(concept_path):
            with open(concept_path, 'r') as f:
                concepts = json.load(f)
            num_concepts = params.concept_num or (max(max(v) for v in concepts.values()) + 1)
        else:
            num_concepts = params.concept_num or 64
        
        concepts_emb = [[0.] * num_concepts for _ in range(params.n_question)]
        if os.path.exists(concept_path):
            for i in range(params.n_question):
                if str(i) in concepts:
                    for c in concepts[str(i)]:
                        if c < num_concepts:
                            concepts_emb[i][c] = 1.0
        concepts_emb = torch.tensor(concepts_emb, dtype=torch.float32).to(device)
        
        model = MAMLModel(
            n_question=params.n_question,
            question_dim=params.question_dim,
            n_query=params.n_query,
            emb=concepts_emb,
            tp='ncd'
        ).to(device)
        meta_params = [torch.zeros((1, num_concepts), device=device, requires_grad=True)]
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=1e-8)
    meta_params_optimizer = torch.optim.SGD(
        meta_params, lr=params.meta_lr, weight_decay=2e-6, momentum=0.9
    )
    
    # 策略网络
    betas = (0.9, 0.999)
    st_policy = StraightThrough(params.n_question, params.n_question, params.policy_lr, betas)
    
    config = {'policy_path': os.path.join(params.model_dir, 'policy.pt')}
    
    print("\n开始训练...")
    
    best_val_auc = 0
    best_epoch = 0
    
    for epoch in range(params.n_epoch):
        # ========== 训练 ==========
        config['mode'] = 'train'
        config['epoch'] = epoch
        model.train()
        
        for batch in train_loader:
            run_biased(batch, config)
        
        # ========== 验证 ==========
        model.eval()
        config['mode'] = 'test'
        
        valid_loader = data.DataLoader(
            valid_dataset, collate_fn=collate, batch_size=params.test_batch_size,
            shuffle=False, num_workers=0
        )
        
        all_preds, all_targets = [], []
        for batch in valid_loader:
            output = run_biased(batch, config)
            target = batch['output_labels'].float().numpy()
            mask = batch['output_mask'].numpy() == 1
            all_preds.append(output[mask])
            all_targets.append(target[mask])
        
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        val_auc = compute_auc(all_targets, all_preds)
        val_acc = compute_accuracy(all_targets, all_preds)
        
        print(f"Epoch {epoch+1}/{params.n_epoch}: val_auc={val_auc:.4f}, val_acc={val_acc:.4f}")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch + 1
            policy_path = os.path.join(params.model_dir, 'policy.pt')
            torch.save(st_policy.policy.state_dict(), policy_path)
            print(f"  -> 保存最佳策略网络到 {policy_path}")
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳验证 AUC: {best_val_auc:.4f} (Epoch {best_epoch})")
    print(f"策略网络已保存到: {os.path.join(params.model_dir, 'policy.pt')}")
    print("=" * 60)


if __name__ == '__main__':
    main()