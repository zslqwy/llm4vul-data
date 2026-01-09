import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from preprocess.dataset_create import create_dataset


class TextClassificationDataset(Dataset):
    def __init__(self, inputs, labels):
        if not isinstance(inputs, torch.Tensor) or not isinstance(labels, torch.Tensor):
            raise ValueError("Inputs and labels must be torch.Tensor objects.")
        # 检查输入和标签的样本数量是否一致
        if inputs.size(0) != labels.size(0):
            raise ValueError("Number of inputs and labels must be the same.")
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        # 返回样本数量
        return len(self.labels)

    def __getitem__(self, idx):
        # 返回单个样本和对应的标签
        return self.inputs[idx], self.labels[idx]

# -------------------- 模型定义 --------------------
class StochasticDepth(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.training and torch.rand(1).item() < self.p:
            return x
        else:
            return x * 0.5

class TextClassifierBase(nn.Module):
    def __init__(self, input_dim=768, dropout=0.3, num_labels=1):
        super().__init__()
        self.norm = nn.BatchNorm1d(input_dim)

        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout)
        )

        self.block2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            StochasticDepth(p=0.1),
            nn.Linear(256, 512),
            nn.LayerNorm(512)
        )

        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Linear(128, num_labels)
        )
        '''self.head2 = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )'''
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                #nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='gelu')
                gelu_gain = math.sqrt(2.0 / (1 + 1 / math.pi))
                # 计算标准差 (std)
                fan_in = m.weight.size(1)  # 输入维度（fan_in对应mode='fan_in'）
                std = gelu_gain / math.sqrt(fan_in)  # 核心公式
                # 应用正态分布初始化权重
                nn.init.normal_(m.weight, mean=0, std=std)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        #print("Input shape:", x.shape)  # 追踪输入形状
        x = self.norm(x)
        identity = x

        x = self.block1(x)
        x = self.block2(x) + F.interpolate(identity.unsqueeze(1), size=512, mode='linear').squeeze()
        return self.head(x)

# -------------------- 训练工具 --------------------
class EarlyStopper:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        loss = F.binary_cross_entropy_with_logits(
            inputs, targets,
            pos_weight=self.pos_weight
        )
        return loss

def calculate_metrics(y_true, y_pred):
    # 计算基本的评估指标
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred,labels=[0, 1]).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    f1 = (2 * precision * recall) / (precision + recall)
    # 计算 FPR 和 FNR，防止除以零的错误
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # 打印计算结果
    print(f"Accuracy: {accuracy:.4f} | "
          f"Precision: {precision:.4f} | "
          f"Recall: {recall:.4f} | "
          f"F1 Score: {f1:.4f} | "
          f"FNR: {fnr:.4f} | "
          f"FPR: {fpr:.4f}")

    # 返回所有指标的字典
    metrics = {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'fnr': fnr
    }

    return metrics

# -------------------- 训练函数 --------------------
def train_model(
        model,
        train_loader,
        #val_loader,
        pos_weight,
        epochs=20,
        lr=2e-5,
        weight_decay=1e-4,
        device='cuda'
):
    # 初始化
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr * 10,
        steps_per_epoch=len(train_loader),
        epochs=epochs
    )
    criterion = WeightedBCELoss(pos_weight.to(device))
    #scaler = torch.cuda.amp.GradScaler()
    scaler = torch.amp.GradScaler(device)
    #stopper = EarlyStopper(patience=3)

    # 训练循环
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.float().to(device)

            optimizer.zero_grad()

            # 混合精度训练
            with torch.amp.autocast(device):
                outputs = model(inputs)
                # outputs = model(**inputs).squeeze()
                if outputs.dim() > 1:
                    outputs = outputs.squeeze()  # 确保输出形状正确
                loss = criterion(outputs, labels.float())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            #scheduler.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        scheduler.step()
        '''# 验证阶段
        print("Validation Results:\n")
        val_loss, _ = evaluate(model, val_loader, device)
        print(f"\nValidation Results: ")

        if stopper(val_loss):
            print("Early stopping triggered")
            break'''

    return model

# -------------------- 评估函数 --------------------
def evaluate(model, loader, device='cuda', threshold=0.5):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.float().to(device)

            #outputs = model(**inputs).squeeze()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels.float())

            total_loss += loss.item()
            preds = (torch.sigmoid(outputs) > threshold).long().cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy().astype(int))

    '''acc = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)

    # 计算FPR和FNR
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    fpr = fp / (fp + tn)  # False Positive Rate
    fnr = fn / (fn + tp)  # False Negative Rate'''
    metrics = calculate_metrics(all_labels, all_preds)
    #print(f"Model Metrics:", metrics)

    return total_loss / len(loader), metrics


# -------------------- 示例用法 --------------------
if __name__ == "__main__":
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    '''# 1. 数据准备
    train_texts, train_labels = create_dataset()  # 假设已是特征向量和标签

    # 构建数据集和加载器
    train_set = TextClassificationDataset(train_texts, train_labels)
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

    # 计算类别权重
    pos_weight = torch.tensor((len(train_labels) - train_labels.sum()) / train_labels.sum())

    # 初始化模型
    model = TextClassifierBase().to(device)

    # 训练
    trained_model = train_model(
        model,
        train_loader,
        pos_weight,
        epochs=100,
        device=device
    )

    # 保存模型参数
    torch.save(trained_model.state_dict(), "../net/final_model_last.pth")
    print("模型参数已保存至: final_model_last.pth")'''

    # ================== 推理新数据集 ==================
    # 假设 new_texts, new_labels 是新数据集（特征化后的）
    new_texts, new_labels = create_dataset()
    # new_texts = torch.tensor(new_texts, dtype=torch.float32)
    # new_labels = torch.tensor(new_labels, dtype=torch.float32)
    new_set = TextClassificationDataset(new_texts, new_labels)
    new_loader = DataLoader(new_set, batch_size=32)

    # 加载模型参数
    model = TextClassifierBase().to(device)
    model.load_state_dict(torch.load("../net/final_model_last.pth", weights_only=True))

    model.eval()
    loss, metrics = evaluate(model, new_loader, device)
    print("数据集推理结果：")
    print("Loss:", loss)
    print("Metrics:", metrics)