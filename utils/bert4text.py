# 提供文本嵌入服务
from transformers import RobertaTokenizer, RobertaModel, DebertaTokenizer, DebertaForSequenceClassification, \
    AutoTokenizer, AutoModel
import torch

# 加载预训练的tokenizer和模型
tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
model = RobertaModel.from_pretrained("microsoft/codebert-base")
# model_name = 'microsoft/premodel-base'  # 或者 'microsoft/premodel-large'
# tokenizer = DebertaTokenizer.from_pretrained(model_name)
# model = DebertaForSequenceClassification.from_pretrained(model_name)
#model_name = 'microsoft/premodel-v3-base'
'''model_name = 'microsoft/deberta-v3-large'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)'''

def getEmbeddings(input_text):
    """
    将结构化文本转换为特征向量。

    参数:
    input_text (str): 输入的结构化文本（例如，代码函数）。

    返回:
    torch.Tensor: 特征向量（通常是 [CLS] 位置的嵌入表示）。
    """
    # 处理输入文本
    #inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)
    inputs = tokenizer(
        input_text,
        max_length=512,  # 设置最大长度
        truncation=True,  # 动态截断
        padding="max_length",  # 填充到最大长度
        return_tensors="pt"  # 返回 PyTorch 张量
    )

    # 将输入传递给模型
    with torch.no_grad():
        outputs = model(**inputs)

    # 提取最后一层的特征（嵌入向量）
    last_hidden_states = outputs.last_hidden_state

    # 获取 [CLS] 标记的嵌入表示（通常用于表示整个文本）
    cls_embedding = last_hidden_states[:, 0, :]

    return cls_embedding


# 使用示例
if __name__ == "__main__":
    input_text = ["function withdraw(uint _amount) public { require(balances[msg.sender] >= _amount); }",'test']
    embedding = getEmbeddings(input_text)
    print(embedding.shape)
