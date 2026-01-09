# 调用CHATGPT的API进行代码分析

from openai import OpenAI

from utils.prompt import generatePrompt

# 设置 OpenAI API 密钥
api_key = ''
base_url = ''


completion_tokens = 0
prompt_tokens = 0

# 定义检测漏洞的函数
def getLLMResponse(contract_code):
    """
    使用 ChatGPT 给出对智能合约的描述。

    :param contract_code: 智能合约代码（字符串）
    :return: 结构化文本
    """
    global completion_tokens, prompt_tokens
    prompt = generatePrompt(contract_code)

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a smart contract security auditor."},
                {"role": "user", "content": f"{prompt}\n"}
            ],
            temperature=0  # 设置温度
        )
        completion_tokens += response.usage.completion_tokens
        prompt_tokens += response.usage.prompt_tokens
        output = response.choices[0].message.content.strip()
        return output
    except Exception as e:
        print(f"Error during ChatGPT API call: {e}")
        return "Error"


def gpt_usage(backend="gpt-4o-mini"):
    global completion_tokens, prompt_tokens
    if backend == "gpt-4":
        cost = completion_tokens / 1000 * 0.06 + prompt_tokens / 1000 * 0.03
    elif backend == "gpt-4-turbo-preview":
        cost = completion_tokens / 1000 * 0.03 + prompt_tokens / 1000 * 0.01
    elif backend == "gpt-3.5-turbo":
        cost = completion_tokens / 1000 * 0.002 + prompt_tokens / 1000 * 0.0015
    elif backend == "gpt-4o-mini":
      cost = completion_tokens / 1000 * 0.0006 + prompt_tokens / 1000 * 0.00015
      return {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "cost": cost}


if __name__ == "__main__":
  test = getLLMResponse("function withdraw(uint _amount) public { require(balances[msg.sender] >= _amount);")
  print(test)
  print(gpt_usage())