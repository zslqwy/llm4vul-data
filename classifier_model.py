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


# from temp.temp import labels


# -------------------- 数据集定义 --------------------
class TextFeatureDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        # 确保输入和标签是torch.Tensor对象
        if not isinstance(texts, list) or not all(isinstance(i, str) for i in texts):
            raise ValueError("Inputs must be a list of strings.")
        if not isinstance(labels, list)or not all(isinstance(i, int) for i in labels):
            raise ValueError("Labels must be a list object.")
        # 检查输入和标签的样本数量是否一致
        if len(texts) != len(labels):
            raise ValueError("Number of inputs and labels must be the same.")

        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation="longest_first",
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }, torch.tensor(label, dtype=torch.float)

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


class TextClassifier(nn.Module):
    def __init__(self, input_dim=768, dropout=0.3, num_labels=1, freeze_layers=8):
        super().__init__()
        self.premodel = AutoModel.from_pretrained("microsoft/deberta-v3-large")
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
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, num_labels)
        )
        self._init_weights()

        for name, param in model.pretrained_model.named_parameters():
            # 冻结前8层Transformer
            if "encoder.layer" in name:
                layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
                if layer_num < freeze_layers:
                    param.requires_grad = False
        """# 冻结预训练层
        for param in self.deberta.parameters():
            param.requires_grad = False"""

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='gelu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, input_ids, attention_mask):
        outputs = self.premodel(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        features = outputs.last_hidden_state[:, 0, :]  # CLS token
        x = self.norm(features)
        identity = x

        x = self.block1(x)
        x = self.block2(x) + F.interpolate(identity.unsqueeze(1), size=512, mode='linear').squeeze()
        return self.head(x)

class BaseClassifier(nn.Module):
    def __init__(self, input_dim=768, dropout=0.3, num_labels=1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(input_dim, num_labels)  # 输出1个logit

    def forward(self, cls_embedding):
        x = self.dropout(cls_embedding)
        x = self.classifier(x)
        return x

class ConvBase(nn.Module):
    def __init__(self):
        super(ConvBase, self).__init__()
        # 假设输入的特征是一个形状为 (batch_size, num_channels, sequence_length) 的张量
        # 输入通道数为256，输出通道数为4，卷积核大小为3，步长为1
        self.conv1 = nn.Conv1d(in_channels=768, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=1, stride=1)

        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.dropout3 = nn.Dropout(p=0.2)

        # 后续的全连接层
        self.fc1 = nn.Linear(256, 200)
        self.fc2 = nn.Linear(200, 100)

        self.output = nn.Linear(100, 1)

    def forward(self, x):
        # 假设输入 x 的形状为 (batch_size, in_channels)，需要先调整为(batch_size, in_channels, 1)
        x = x.unsqueeze(2)

        # 卷积层 + ReLU 激活 + Dropout
        x = torch.relu(self.conv1(x))
        print("After conv1: ", x.shape)  # 打印形状用于调试
        x = self.dropout1(x)

        # 池化层
        x = self.pool1(x)
        print("After pool1: ", x.shape)  # 打印形状用于调试

        # 扁平化 (flatten) 输出以连接到全连接层
        x = x.flatten(start_dim=1)

        # 全连接层 + ReLU 激活 + Dropout
        x = torch.relu(self.fc1(x))
        print("After fc1: ", x.shape)  # 打印形状用于调试
        x = self.dropout2(x)

        x = torch.relu(self.fc2(x))
        print("After fc2: ", x.shape)  # 打印形状用于调试
        x = self.dropout3(x)

        # 输出层
        x = self.output(x)
        print("After output: ", x.shape)  # 打印形状用于调试
        # x = torch.sigmoid(self.output(x))
        #print("After output: ", x.shape)  # 打印形状用于调试

        return x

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

'''def calculate_metrics(y_true, y_pred):
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred)
    }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics.update({
        'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0
    })
    print(f"Accuracy: {metrics['accuracy']:.2f} | "
          f"Precision: {metrics['precision']:.2f} | "
          f"Recall: {metrics['recall']:.2f} | "
          f"F1 Score: {metrics['f1']:.2f} | "
          f"FNR: {metrics['fnr']:.2f} | "
          f"FPR: {metrics['fpr']:.2f}")
    return metrics'''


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

# -------------------- 交叉验证 --------------------
def cross_validation(
    texts, labels,
    model,
    n_splits=5,
    batch_size=16,
    epochs=30,
    lr=5e-5
):
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    skf = StratifiedKFold(n_splits=n_splits)

    all_metrics = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        print(f"\n===Inter Fold {fold+1}/{n_splits} ===")

        # 数据集划分
        train_texts = texts[train_idx]
        train_labels = labels[train_idx]
        val_texts = texts[val_idx]
        val_labels = labels[val_idx]

        # 计算类别权重
        pos_weight = (len(train_labels)-sum(train_labels))/sum(train_labels)

        # 数据加载
        train_set = TextClassificationDataset(train_texts, train_labels)
        val_set = TextClassificationDataset(val_texts, val_labels)

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_set, batch_size=batch_size)

        # 模型初始化
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        criterion = WeightedBCELoss(pos_weight.to(device))

        # 训练循环
        for epoch in range(epochs):
            model.train()
            for inputs, targets in train_loader:
                #inputs = {k:v.to(device) for k,v in inputs.items()}
                inputs = inputs.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()
                #outputs = model(**inputs)
                outputs = model(inputs)
                if outputs.dim() > 1:
                    outputs = outputs.squeeze()  # 确保输出形状正确
                loss = criterion(outputs, targets.float())
                loss.backward()
                optimizer.step()

        # 验证评估
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                if outputs.dim() > 1:
                    outputs = outputs.squeeze()  # 确保输出形状正确
                preds = (torch.sigmoid(outputs) > 0.5).long().cpu()

                all_preds.extend(preds)
                all_labels.extend(targets.long().cpu())

        fold_metrics = calculate_metrics(all_labels, all_preds)
        all_metrics.append(fold_metrics)
        print(f"Fold {fold+1} Metrics:", fold_metrics)

    # 计算平均指标
    avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    print("\n=== Cross Validation Results ===")
    print("Average Metrics:", avg_metrics)

    return avg_metrics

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
    #texts, labels = create_text_dataset()
    texts, labels = create_dataset()
    '''train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,  # 关键参数：保持类别分布一致
        random_state=42
        # 分层交叉验证
        model = TextClassifier()
        cv_results = cross_validation(train_texts, train_labels, model, n_splits=5)
    )'''
    outer_skf = StratifiedKFold(n_splits=5)
    all_metrics = []
    all_loss = []
    #model = TextClassifierBase()
    model = TextClassifierBase()
    #writer = SummaryWriter("logs/d2re")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    for fold, (train_idx, test_idx) in enumerate(outer_skf.split(texts, labels)):
        print(f"\n=== Outer Fold {fold + 1}/{5} ===")

        # 数据集划分
        train_texts = texts[train_idx]
        train_labels = labels[train_idx]
        test_texts = texts[test_idx]
        test_labels = labels[test_idx]
        '''train_texts = torch.tensor(np.array([texts[i] for i in train_idx]), dtype=torch.float32)
        train_labels = torch.tensor([labels[i] for i in train_idx], dtype=torch.float)
        test_texts = torch.tensor([texts[i] for i in test_idx], dtype=torch.float32)
        test_labels = torch.tensor([labels[i] for i in test_idx], dtype=torch.float)'''

        #cv_results = cross_validation(train_texts, train_labels, model, n_splits=3)


        # 全量训练并保存最终模型
        train_set = TextClassificationDataset(train_texts, train_labels)
        train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
        test_set = TextClassificationDataset(test_texts, test_labels)
        #test_set = TextClassificationDataset(test_texts, test_labels, tokenizer)
        test_loader = DataLoader(test_set, batch_size=16)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        final_model = TextClassifierBase().to(device)
        #optimizer = torch.optim.AdamW(final_model.parameters(), lr=2e-5)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        pos_weight = (len(train_labels) - sum(train_labels)) / sum(train_labels)
        trained_model = train_model(
            model,
            train_loader,
            pos_weight,
            epochs=42,
            device=device
        )
        # 训练完整模型...
        # torch.save(final_model.state_dict(), "final_model.pth")
        print(f"Fold {fold + 1} Metrics:")
        test_loss, fold_metrics = evaluate(trained_model, test_loader, device)
        # 测试评估
        print(f"Loss: {test_loss:.4f} | ")
        all_metrics.append(fold_metrics)
        all_loss.append(test_loss)
    avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    avg_loss = sum(all_loss) / len(all_loss)
    print("\n=== test Results ===")
    print("Average loss:", avg_loss)
    print("Average Metrics:", avg_metrics)