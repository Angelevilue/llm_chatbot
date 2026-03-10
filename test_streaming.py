#!/usr/bin/env python3
"""测试流式输出功能"""
import asyncio
import sys
sys.path.insert(0, '/Users/zephyrmuse/Projects/ROS2/ros2_ws/src/ros2_ws/src/llm_chatbot')

from llm_chatbot.llm_core import create_streaming_agent

async def test_streaming():
    """测试流式输出"""
    print("=" * 60)
    print("测试流式输出")
    print("=" * 60)

    # 创建Agent（无工具模式）
    agent = await create_streaming_agent(mode="keyword_only", max_history_rounds=10)

    session_id = "user_001"
    query = "讲个故事，100字"

    print(f"\n查询: {query}")
    print("输出: ", end="", flush=True)

    token_count = 0
    async for token in agent.astream(query, session_id=session_id):
        token_count += 1
        print(token, end="", flush=True)

    print(f"\n\n共 {token_count} 个 token")

    # 检查统计信息
    if hasattr(agent, 'last_stats'):
        stats = agent.last_stats
        print(f"\n统计:")
        print(f"  - 总Token数: {stats.total_tokens}")
        print(f"  - 主模型TTFT: {stats.main_model_ttft:.3f}s")
        print(f"  - 工具调用次数: {len(stats.tool_calls)}")

if __name__ == "__main__":
    asyncio.run(test_streaming())
