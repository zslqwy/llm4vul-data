# 将已有的文本嵌入为向量
import os

import numpy as np
from transformers import AutoTokenizer, AutoModel

from utils.bert4text import getEmbeddings

#model_name = 'microsoft/premodel-v3-base'
'''model_name = 'microsoft/codebert-base'
tokenizer = AutoTokenizer.from_pretrained(model_name)
#model = AutoModel.from_pretrained(model_name, use_fast=False)
model = AutoModel.from_pretrained(model_name)'''


def process_txt_files(input_dir, output_dir):
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 遍历输入目录中的所有文件
    for filename in os.listdir(input_dir):
        # 只处理 .txt 文件
        if filename.endswith('.sol'):
            input_file_path = os.path.join(input_dir, filename)
            #output_file_path = os.path.join(output_dir, filename)
            output_file_path = os.path.join(output_dir, filename.replace('.sol', '.txt'))

            # 打开并读取文件内容
            with open(input_file_path, 'r', encoding='utf-8') as infile:
                content = infile.read()

            # 使用函数 f 处理文件内容
            processed_content = getEmbeddings(content)

            # 将处理后的内容写入到输出文件
            np.savetxt(output_file_path, processed_content)

            print(f"Processed {filename} and saved to {output_file_path}")


# 使用示例：
if __name__ == '__main__':
    input_directory = 'D:\\SEU\\experiment\\dataset\\d2re\\root'  # 输入目录
    output_directory = 'D:\\SEU\\experiment\\dataset\\d2re\\d2re_code'  # 输出目录

    process_txt_files(input_directory, output_directory)