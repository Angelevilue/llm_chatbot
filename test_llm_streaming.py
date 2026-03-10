#!/usr/bin/env python3
"""测试 llm_core.py 的流式输出"""
import asyncio
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_chatbot.llm_core import create_streaming_agent


async def test_streaming():
    print("=" * 60)
    print("测试流式输出")
    print("=" * 60)

    try:
        # 创建 Agent (使用 keyword_only 模式)
        agent = await create_streaming_agent(
            mode="keyword_only",
            max_history_rounds=10
        )

        query = "你好，请介绍一下自己"
        session_id = "test_session"

        print(f"\n👤 用户: {query}")
        print("🤖 AI: ", end="", flush=True)

        token_count = 0
        # 流式输出测试
        async for token in agent.astream(query, session_id):
            if token:
                print(token, end="", flush=True)
                token_count += 1

        print(f"\n\n✅ 流式输出完成，共 {token_count} 个 token")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(test_streaming())
