# 处理源数据集，将原始sol文件拆分为包含单个函数的单个合约形式，并将源代码转为最终的特征向量
import os
import time

import numpy as np

from utils.bert4text import getEmbeddings
from utils.get_sol_files import getSolFiles
from utils.llm_api import getLLMResponse, gpt_usage


def convert_sol_to_features(root_dir, foutput_folder, toutput_folder):
    # 获取所有 .sol 文件
    sol_files = getSolFiles(root_dir)
    print(sol_files)
    print(len(sol_files))

    # 对每个 sol 文件进行处理
    for sol_file in sol_files:
        time.sleep(1)  # 每次请求之间等待 1 秒
        with open(sol_file, 'r', encoding='utf-8') as file:
            contract_code = file.read()
        structured_text = getLLMResponse(contract_code)

        # 使用 G 函数将结构化文本转换为 768 维特征向量
        feature_vector = getEmbeddings(structured_text)

        # 创建输出文件路径，确保文件名与 sol 文件一致，替换扩展名为 .txt
        txt_file_name = os.path.basename(sol_file).replace('.sol', '.txt')
        foutput_file_path = os.path.join(foutput_folder, txt_file_name)
        toutput_file_path = os.path.join(toutput_folder, txt_file_name)

        # 将特征向量保存到对应的 .txt 文件
        np.savetxt(foutput_file_path, feature_vector)
        print(f"Feature vector for {sol_file} saved to {foutput_file_path}")

        with open(toutput_file_path, 'w', encoding='utf-8') as f:
            f.write(structured_text)
        print(f"Structured text for {sol_file} saved to {toutput_file_path}")


# 使用示例
if __name__ == '__main__':
    root_dir1 = "D:\\SEU\\experiment\\dataset\\d2ef\\root"  # 替换为sol文件夹的路径
    output_folder1 = 'D:\\SEU\\experiment\\dataset\\d2ef\\d2ef1_v3'  # 替换为保存特征向量文件的文件夹路径
    output_folder2 = 'D:\\SEU\\experiment\\dataset\\d2ef\\d2ef2_v3'
    convert_sol_to_features(root_dir1, output_folder1, output_folder2)
    #print(gpt_usage())

