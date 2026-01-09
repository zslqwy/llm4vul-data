# 对数据集进行预处理，代码进行合适的拆分，并去除多余的字符
import os
import re

def remove_annotations(file_path):
    # read the file
    with open(file_path, 'r', encoding="utf8") as f:
        data = f.read()

    data = re.sub(r"//.*?$", "", data, flags=re.MULTILINE)  # remove single-line comments
    data = re.sub(r"/\*.*?\*/", "", data, flags=re.DOTALL)  # remove multi-line comments
    data = re.sub(r"\n\s*\n", "\n", data)  # remove empty lines
    data = data.strip()  # remove leading/trailing whitespace

    return data


def mainfnc(data_dir):

    for filename in os.listdir("data/CVE"):
        if not filename.endswith(".sol"):
            continue
        filepath = f"data/CVE/{filename}"
        content = remove_annotations(filepath)
        new_filepath = f"{data_dir}/{filename}"

        with open(new_filepath, 'w', encoding='utf-8') as f:
            f.write(content)

if __name__ == '__main__':

    for filename in os.listdir("data/CVE"):
        if not filename.endswith(".sol"):
            continue
        filepath = f"data/CVE/{filename}"
        content = remove_annotations(filepath)
        new_filepath = f"data/CVE_clean/{filename}"

        with open(new_filepath, 'w', encoding='utf-8') as f:
            f.write(content)




