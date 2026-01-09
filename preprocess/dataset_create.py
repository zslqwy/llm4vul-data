import os
import torch
import numpy as np


# 读取文件名文件
def load_filenames(filename_file):
    with open(filename_file, 'r', encoding='utf-8') as f:
        filenames = [line.strip() for line in f]  # 去除每行的换行符
    return filenames


# 读取标签文件
def load_labels(label_file):
    labels = []
    with open(label_file, 'r', encoding='utf-8') as f:
        for line in f:
            labels.append(int(line.strip()))  # 读取标签，并转换为整数
    return labels


# 读取特性向量文件
def load_feature_vectors(feature_dir, filenames):
    features = []
    for filename in filenames:
        feature_file = os.path.join(feature_dir, filename.replace('.sol', '.txt'))
        if os.path.exists(feature_file):
            # 读取特性向量文件，假设特性向量是以空格或逗号分隔的数字
            feature_vector = np.loadtxt(feature_file)  # 或者使用 numpy.loadtxt 读取向量
            features.append(feature_vector)
        else:
            print(f"Warning: Feature file for {filename} not found.")
    return np.array(features)


# 主函数
def create_dataset():
    # 1. 读取文件名文件和标签文件

    '''filenames_file = "" # 存有文件名的txt文件
    labels_file = "" # 存有标签的txt文件
    feature_dir = ""

    filenames = load_filenames(filenames_file)
    labels = load_labels(labels_file)

    # 2. 读取特性向量
    feature_vectors = load_feature_vectors(feature_dir, filenames)

    # 3. 构造train_inputs和train_labels
    train_inputs = torch.tensor(feature_vectors, dtype=torch.float32)  # 转换为 PyTorch 张量
    train_labels = torch.tensor(labels, dtype=torch.long)  # 标签是整数，通常为long类型

    return train_inputs, train_labels

def create_n_dataset():
    # 1. 读取文件名文件和标签文件
    filenames_file = ""  # 存有文件名的txt文件
    labels_file = ""  # 存有标签的txt文件
    feature_dir = ""  # 特性向量文件夹路径
    filenames = load_filenames(filenames_file)
    labels = load_labels(labels_file)

    # 2. 读取特性向量
    feature_vectors = load_feature_vectors(feature_dir, filenames)

    # 3. 构造train_inputs和train_labels
    #train_inputs = torch.tensor(feature_vectors, dtype=torch.float32)  # 转换为 PyTorch 张量
    #train_labels = torch.tensor(labels, dtype=torch.long)  # 标签是整数，通常为long类型

    return feature_vectors, labels

# 示例使用
if __name__ == '__main__':
    '''filenames_file = "D:\\SEU\\third\\progress\\test dataset\\convert\\final_reentrancy_name_fixed.txt"  # 存有文件名的txt文件
    labels_file = "D:\\SEU\\third\\progress\\test dataset\\convert\\final_reentrancy_label_fixed.txt"  # 存有标签的txt文件
    feature_dir = "D:\\SEU\\third\\progress\\test dataset\\convert\\d1re_codebert"  # 特性向量文件夹路径'''

    train_inputs, train_labels = create_dataset()

    # 打印输出确认
    print(f"train_inputs shape: {train_inputs.shape}")
    print(f"train_labels shape: {train_labels.shape}")
    print()