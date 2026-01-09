import re
import os


def find_closing_brace(content, start_brace_pos):
    level = 1
    i = start_brace_pos + 1
    n = len(content)
    in_single_line_comment = False
    in_multi_line_comment = False
    while i < n and level > 0:
        char = content[i]
        if in_single_line_comment:
            if char == '\n':
                in_single_line_comment = False
        elif in_multi_line_comment:
            if char == '*' and i + 1 < n and content[i + 1] == '/':
                in_multi_line_comment = False
                i += 1  # 跳过 '/'
        else:
            if char == '/':
                if i + 1 < n:
                    next_char = content[i + 1]
                    if next_char == '/':
                        in_single_line_comment = True
                        i += 1  # 跳过 '/'
                    elif next_char == '*':
                        in_multi_line_comment = True
                        i += 1  # 跳过 '*'
            elif char == '{':
                level += 1
            elif char == '}':
                level -= 1
        i += 1
    return i - 1 if level == 0 else -1


def split_sol_files(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 匹配 contract 名称及左大括号的位置
    pattern = re.compile(r'\bcontract\s+(\w+)\b[^{]*\{')
    matches = list(pattern.finditer(content))

    if not matches:
        print(f"No contracts found in {file_path}")
        return

    base_name = os.path.splitext(file_path)[0]

    for match in matches:
        contract_name = match.group(1)
        start_pos = match.start()
        start_brace_pos = match.end() - 1  # 左大括号的位置

        end_brace_pos = find_closing_brace(content, start_brace_pos)
        if end_brace_pos == -1:
            print(f"Error: Could not find closing brace for contract {contract_name} in {file_path}")
            continue

        contract_code = content[start_pos:end_brace_pos + 1]

        new_file_name = f"{base_name}_{contract_name}.sol"
        with open(new_file_name, 'w', encoding='utf-8') as f_out:
            f_out.write(contract_code)
            print(f"Created {new_file_name}")


# 使用示例：处理当前目录下所有 .sol 文件
import glob

sol_files = glob.glob('D:\\SEU\\experiment\\test\\*.sol')
print(sol_files)
for sol_file in sol_files:
    split_sol_files(sol_file)