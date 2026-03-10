#!/usr/bin/env python3
"""测试流式输出 - 验证工具调用时的流式行为"""
import asyncio
import sys
import os

# 设置环境变量
os.chdir('/Users/zephyrmuse/Projects/ROS2/ros2_ws/src/ros2_ws/src/llm_chatbot')
sys.path.insert(0, '/Users/zephyrmuse/Projects/ROS2/ros2_ws/src/ros2_ws/src/llm_chatbot')

from dotenv import load_dotenv
load_dotenv('/Users/zephyrmuse/Projects/ROS2/ros2_ws/src/ros2_ws/src/llm_chatbot/llm_chatbot/.env')

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

# 创建模型
main_model = ChatOpenAI(
    base_url=os.getenv("DASHSCOPE_SPEED_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_SPEED_API_KEY"),
    model="qwen-plus",
    temperature=0.7,
    max_tokens=100,
    streaming=True,
)

# 创建简单的测试工具
from langchain_core.tools import tool

@tool
def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"结果: {result}"
    except Exception as e:
        return f"错误: {e}"

# 测试1：无工具，直接使用模型流式
async def test_model_streaming():
    print("\n" + "="*60)
    print("测试1: 直接使用模型流式 (无工具)")
    print("="*60)

    messages = [
        SystemMessage(content="你是一个助手，直接回答问题。"),
        HumanMessage(content="讲个笑话")
    ]

    count = 0
    async for chunk in main_model.astream(messages):
        count += 1
        print(f"[{count}] {repr(chunk.content)}", end="", flush=True)
    print(f"\n共 {count} 个 chunk")

# 测试2：使用 create_agent + 工具
async def test_agent_with_tools():
    print("\n" + "="*60)
    print("测试2: create_agent + 工具流式")
    print("="*60)

    # 创建带工具的 agent
    agent = create_agent(
        model=main_model,
        tools=[calculate],
        system_prompt="你是一个助手，可以用工具帮助用户。",
    )

    messages = [HumanMessage(content="计算 1+1")]

    count = 0
    async for stream_mode, data in agent.astream(
        {"messages": messages},
        stream_mode=["messages", "updates"]
    ):
        count += 1
        print(f"[{count}] stream_mode={stream_mode}, data_type={type(data)}", end="")
        if stream_mode == "messages":
            token, _ = data
            print(f", token_type={type(token).__name__}, content={repr(token.content[:30] if token.content else 'N/A')}", end="")
        print()

    print(f"共 {count} 次迭代")

# 测试3：使用 create_agent 无工具
async def test_agent_no_tools():
    print("\n" + "="*60)
    print("测试3: create_agent + 无工具流式")
    print("="*60)

    # 创建无工具的 agent
    agent = create_agent(
        model=main_model,
        tools=[],
        system_prompt="你是一个助手，直接回答问题。",
    )

    messages = [HumanMessage(content="讲个笑话")]

    count = 0
    async for stream_mode, data in agent.astream(
        {"messages": messages},
        stream_mode=["messages", "updates"]
    ):
        count += 1
        print(f"[{count}] stream_mode={stream_mode}, data_type={type(data)}", end="")
        if stream_mode == "messages":
            token, _ = data
            print(f", token_type={type(token).__name__}, content={repr(token.content[:30] if token.content else 'N/A')}", end="")
        print()

    print(f"共 {count} 次迭代")

async def main():
    # 测试直接模型流式
    await test_model_streaming()

    # 测试 agent + 工具
    await test_agent_with_tools()

    # 测试 agent 无工具
    await test_agent_no_tools()

if __name__ == "__main__":
    asyncio.run(main())
