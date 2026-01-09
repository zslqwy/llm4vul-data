# 实现标准输入输出的prompt
#"Generate detailed comments for each function in the following Solidity smart contract, including function name, "
 #                               "description, and potential security vulnerabilities"
'''prompt = """You are a smart contract auditor.
Please read the following contract code, analyze the semantics of the code, and briefly explain the code from three aspects: 
1. The application scenario of the code; 
2. The functional properties of the code; 
3. The key statements of the code. 
{Contract code} 
Please remember that your output should follow the following format: 
{json format}."""
print(prompt)
operations
3. The key statements of the code.
,
    "key_statements": "Explanation of the key statements
3. The key operations of the code.
    ,
    "key_operations": "Explanation of the key operations""'''

def generatePrompt(contract_code: str) -> str:
    prompt = f"""You are a smart contract auditor. 
Please read the following smart contract code, analyze the semantics of the code, and use concise and professional language to explain the code from three aspects: 
1. The application scenario of the code; 
2. The functional properties of the code; 
3. The key operations of the code.
{contract_code} 
Please remember that your output should follow the following format, use concise and professional language: 
{{
    "application_scenario": "Explanation of the application scenario",
    "functional_properties": "Explanation of the functional properties",
    "key_operations": "Explanation of the key operations"
}}"""
    return prompt

# 示例用法
if __name__ == "__main__":
    contract_code = """
    pragma solidity ^0.8.0;
    
    contract SimpleStorage {
        uint256 public storedData;
    
        function set(uint256 x) public {
            storedData = x;
        }
    
        function get() public view returns (uint256) {
            return storedData;
        }
    }
    """
    generated_prompt = generatePrompt(contract_code)
    print(generated_prompt)
