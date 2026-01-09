import torch
import torch.nn as nn
import torch.optim as optim
from torch.onnx.symbolic_opset9 import tensor
from torch.utils.data import DataLoader, Dataset, random_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix

from preprocess.dataset_create import create_dataset


class TextClassificationDataset(Dataset):
    def __init__(self, inputs, labels):
        # 确保输入和标签是torch.Tensor对象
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


class CGEConv(nn.Module):
    def __init__(self):
        super(CGEConv, self).__init__()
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

class normal(nn.Module):
    def __init__(self):
        super(normal, self).__init__()
        # 假设输入的特征是一个形状为 (batch_size, num_channels, sequence_length) 的张量
        # 输入通道数为256，输出通道数为4，卷积核大小为3，步长为1
        self.fc1 = nn.Linear(768, 256)

        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.dropout3 = nn.Dropout(p=0.2)

        # 后续的全连接层
        self.fc2 = nn.Linear(256, 200)
        self.fc3 = nn.Linear(200, 100)

        self.output = nn.Linear(100, 1)

    def forward(self, x):
        # 假设输入 x 的形状为 (batch_size, in_channels)，需要先调整为(batch_size, in_channels, 1)
        #x = x.unsqueeze(2)

        # 卷积层 + ReLU 激活 + Dropout
        x = torch.relu(self.fc1(x))
        print("After fc1: ", x.shape)  # 打印形状用于调试
        x = self.dropout1(x)

        # 全连接层 + ReLU 激活 + Dropout
        x = torch.relu(self.fc2(x))
        print("After fc2: ", x.shape)  # 打印形状用于调试
        x = self.dropout2(x)

        x = torch.relu(self.fc3(x))
        print("After fc3: ", x.shape)  # 打印形状用于调试
        x = self.dropout3(x)

        # 输出层
        x = self.output(x)
        #print("After output: ", x.shape)  # 打印形状用于调试
        #x = torch.sigmoid(self.output(x))
        print("After output: ", x.shape)  # 打印形状用于调试

        return x


def train_model(model, train_loader, criterion, optimizer, class_weights, device):
    model.train()  # 设置模型为训练模式
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        print(f"Training batch {batch_idx + 1}")  # 记录当前批次编号
        inputs, labels = inputs.to(device), labels.to(device)  # 将数据移动到设备
        optimizer.zero_grad()  # 重置梯度
        outputs = model(inputs)  # 前向传播
        if outputs.dim() > 1:
            outputs = outputs.squeeze()  # 确保输出形状正确
        loss = criterion(outputs, labels.float())  # 计算损失
        #loss = criterion(outputs, labels)  # 计算交叉熵损失
        print(f"Loss: {loss.item():.4f}")  # 记录损失值
        loss.backward()  # 反向传播
        optimizer.step()  # 更新权重


def evaluate_model(model, test_loader, device):
    model.eval()  # 设置模型为评估模式
    all_labels = []
    all_predictions = []
    with torch.no_grad():  # 禁用梯度计算
        for batch_idx, (inputs, labels) in enumerate(test_loader):
            print(f"Evaluating batch {batch_idx + 1}")  # 记录当前批次编号
            inputs, labels = inputs.to(device), labels.to(device)  # 将数据移动到设备
            outputs = model(inputs)  # 前向传播
            if outputs.dim() > 1:
                outputs = outputs.squeeze()  # 确保输出形状正确
            predictions = torch.round(torch.sigmoid(outputs))  # 应用sigmoid并取整
            #_, predictions = torch.max(outputs, 1)
            print(f"Batch predictions: {predictions.tolist()}")  # 记录预测结果
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    # 计算混淆矩阵和其他指标
    tn, fp, fn, tp = confusion_matrix(all_labels, all_predictions).ravel()
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    f1_score = (2 * precision * recall) / (precision + recall)

    # 记录指标
    print(f"Accuracy: {accuracy:.4f}")
    print(f"FPR: {fpr:.4f}")
    print(f"FNR: {fnr:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F1 Score: {f1_score:.4f}")


if __name__ == "__main__":

    data_inputs, data_labels = create_dataset()
    f_dataset = TextClassificationDataset(data_inputs, data_labels)
    train_size = int(0.8 * len(f_dataset))
    test_size = len(f_dataset) - train_size
    train_dataset, test_dataset = random_split(f_dataset, [train_size, test_size])

    # 根据训练标签计算类别权重
    train_labels = [label for _, label in train_dataset]
    pos_weight = (len(train_labels) - sum(train_labels)) / sum(train_labels)
    #pos_weight = torch.tensor(pos_weight, dtype=torch.float)
    '''unique_classes = train_labels.unique().numpy()
    class_weights = compute_class_weight('balanced', classes=unique_classes, y=train_labels.numpy())
    class_weights = torch.tensor(class_weights, dtype=torch.float)'''

    # 准备训练和测试数据加载器

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16)

    # 初始化模型、损失函数和优化器
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CGEConv().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(device)  # 使用类别权重
    #criterion = nn.CrossEntropyLoss(weight=class_weights).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=4.33e-04, weight_decay=1e-4)

    # 在多个epoch上训练和评估模型
    for epoch in range(50):  # 训练轮数
        print(f"Epoch {epoch + 1} starts")
        train_model(model, train_loader, criterion, optimizer, pos_weight, device)
        print(f"Epoch {epoch + 1} completed.")

    '''
    optimizer = optim.AdamW(model.parameters(), lr=1e-7, weight_decay=1e-4)
    lr_finder = LRFinder(model, optimizer, criterion)
    lr_finder.range_test(train_loader, end_lr=0.1, num_iter=100)
    lr_finder.plot()  # 选择曲线下降最陡处的lr'''
    #torch.save(model.state_dict(), "./network/final_m.pth")

    evaluate_model(model, test_loader, device)


# Improvements:
# 1. Consider adding dropout layers to reduce overfitting.
# 2. Experiment with different activation functions or architectures.
# 3. Add learning rate scheduling for better convergence.
# 4. Use a validation set during training to monitor performance and avoid overfitting.
# 5. Optimize data loading by prefetching and using multiple workers.