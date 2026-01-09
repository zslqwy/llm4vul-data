import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Training a neural network")

    # 添加训练超参数
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Number of weight_decay')
    parser.add_argument('--dropout', type=float, default=0.3, help='Number of dropout')

    # 数据路径参数
    parser.add_argument('--log_dir', type=str, default='logs/multi_text_codebert_25', help='Path to the logs')
    parser.add_argument('--network_dir', type=str, default='network/multi_text_codebert_25.pth', help='Path to the network')

    # 模型相关参数
    parser.add_argument('--model', type=str, choices=['CGEJoint', 'CGEJointConv'], default='CGEJointConv', help='Model type')
    parser.add_argument('--pretrained_model_name', type=str, default='microsoft/codebert-base', help='The name of the pre-trained model used')


    # 解析命令行参数
    args = parser.parse_args()

    return args