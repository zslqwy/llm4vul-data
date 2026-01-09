import os

def getSolFiles(root_dir):
    sol_files = []

    # os.walk 遍历 root_dir 及其所有子目录
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('.sol'):  # 过滤出 .sol 文件
                sol_files.append(os.path.join(dirpath, filename))  # 获取完整路径

    return sol_files

# Example usage
if __name__ == "__main__":
    directory_to_scan = "D:\\SEU\\third\\progress\\test dataset\\convert\\d1re"  # Replace with the target directory
    result1 = getSolFiles(directory_to_scan)
    with open(os.path.join(directory_to_scan, "name.txt"), 'w', encoding='utf-8') as f:
        for item in result1:
            f.write(item + '\n')  # 每个元素后加一个换行符
    print(result1)
