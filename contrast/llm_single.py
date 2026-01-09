import os
import time

from openai import OpenAI
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 设置 OpenAI API 密钥
'''api_key = 'sk-ZLBRs252nhlQfzu7olf6fO7yyuFWzMWrdFDXGtrbxhoCK1Je'
base_url = 'https://api1.uiuiapi.com/v1/' '''

'''api_key = 'sk-zR4JCxch68dYZcapuQyzRop7e8Hlkl3ta1t7IsVlTjexe4at'
base_url = 'https://api.lkeap.cloud.tencent.com/v1/' '''
api_key="sk-f7f455e038cb495c9ab5aac212ae3986"
base_url="https://api.deepseek.com"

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
def load_text(text_dir, filenames):
    texts = []  # 用于存储每个文件的文本内容
    for filename in filenames:
        text_file = os.path.join(text_dir, filename)
        if os.path.exists(text_file):
            # 读取文本文件内容
            with open(text_file, 'r', encoding='utf-8') as file:
                text_content = file.read()  # 读取整个文件内容作为一个字符串
            texts.append(text_content)
        else:
            print(f"Warning: Text file for {text_file} not found.")

    return texts

# 定义检测漏洞的函数
def detect_vulnerabilities_with_chatgpt(vul_name, contract_code):
    """
    使用 ChatGPT 检测智能合约中的漏洞。

    :param contract_code: 智能合约代码（字符串）
    :return: 检测的漏洞类别
    """
    prompt = (
        f"""You are a smart contract auditor. Your task is to analyze the given smart contract code and answer whether there is a vulnerability named {vul_name} in it.
        Don't include any additional explanation or characters, only return yes or no."""
    )

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a smart contract security auditor."},
                {"role": "user", "content": f"{prompt}\n\nContract code:\n{contract_code}"}
            ],
            temperature=0  # 设置温度
        )
        output = response.choices[0].message.content.strip().lower()
        return output
    except Exception as e:
        print(f"Error during ChatGPT API call: {e}")
        return "Error"

def detect_with_delay(vul_name, delay=1):
    filenames_file = "D:\\SEU\\experiment\\dataset\\d2ese\\d2se_name_fixed.txt"  # 存有文件名的txt文件
    text_dir = "D:\\SEU\\experiment\\dataset\\d2ese\\root"  # 合约文件夹路径
    filenames = load_filenames(filenames_file)
    code_vectors = load_text(text_dir, filenames)

    predictions = []
    for i in range(len(filenames)):  # 假设需要连续请求
    #for i in range(2):  # 假设需要连续请求
        response = detect_vulnerabilities_with_chatgpt(vul_name, code_vectors[i])
        print(f"""The {i+1}-th call has been completed, currently detecting {filenames[i]}, the result is {response}""")
        if response == "yes":
            predictions.append(1)
        elif response == "no":
            predictions.append(0)
        else:
            predictions.append(0)
            print(f"Unexpected response: {response}")
        time.sleep(delay)  # 每次请求之间等待 1 秒
    return predictions

def calculate_data(vul_name):
    labels_file = "D:\\SEU\\experiment\\dataset\\d2ese\\d2se_label.txt"  # 存有标签的txt文件
    labels = load_labels(labels_file)
    predictions = detect_with_delay(vul_name)

    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    # 计算评估指标
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions)
    recall = recall_score(labels, predictions)
    f1 = f1_score(labels, predictions)

    # 计算 FPR 和 FNR
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) != 0 else 0

    # 打印结果
    print(f'Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'FPR (False Positive Rate): {fpr:.4f}')
    print(f'FNR (False Negative Rate): {fnr:.4f}')

if __name__ == '__main__':
# 评估 ChatGPT 的准确率
    result = calculate_data("ether strict equality")