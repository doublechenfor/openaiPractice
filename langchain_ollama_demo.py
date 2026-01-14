from langchain_ollama import ChatOllama
import asyncio
import json

# 初始化模型（保留JSON格式，确保输出结构化）
model = ChatOllama(
    model="qwen3:4b",
    validate_model_on_init=True,
    temperature=0.5,
    num_predict=1000,
    format='json',  # 模型输出JSON格式，便于提取纯内容
    base_url="http://localhost:11434"
)

# 异步流式处理函数（核心：逐字输出）
async def stream_response(user_question):
    # 构造符合格式的messages（system+human）
    messages = [
        ("system", "You are a helpful translator. Translate the user sentence to French. Output only the translated result in JSON format like {\"translation\": \"xxx\"}."),
        ("human", user_question),
    ]
    
    # 异步流式迭代模型输出（核心：stream方法返回异步生成器）
    full_response = ""
    async for chunk in model.astream(messages):
        # chunk是ChatMessage对象，text属性是当前输出片段
        chunk_text = chunk.content
        
        # 逐字输出（遍历每个字符，模拟打字机效果）
        for char in chunk_text:
            print(char, end="", flush=True)  # flush=True 强制刷新输出缓冲区
            full_response += char
            # 可选：添加微小延迟，更贴近“逐字”效果
            # await asyncio.sleep(0.05)
    
    # 解析JSON，提取纯翻译结果（可选，若不需要JSON解析可删除）
    try:
        response_json = json.loads(full_response)
        print(f"\n\n✅ 最终翻译结果：{response_json['translation']}")
    except json.JSONDecodeError:
        print(f"\n\n✅ 原始输出：{full_response}")
    
    return full_response

# 主循环（异步）
async def main():
    print("llama model start running (输入 'exit' 退出)")
    while True:
        print("\n" + "-"*50 + "\n")
        user_input = input("请输入要翻译的句子（多个句子用;分隔）：\n")
        
        # 退出逻辑
        if user_input.strip().lower() == "exit":
            print("退出程序...")
            break
        
        # 分割多个问题
        questions = [q.strip() for q in user_input.split(';') if q.strip()]
        if not questions:
            print("输入不能为空！")
            continue
        
        # 逐个处理每个问题（流式输出）
        for idx, question in enumerate(questions, 1):
            print(f"\n📌 正在翻译第{idx}个句子：{question}")
            print("🔍 翻译结果（逐字输出）：", end="")
            await stream_response(question)

if __name__ == "__main__":
    # 运行异步主循环
    asyncio.run(main())