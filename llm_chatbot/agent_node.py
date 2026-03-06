#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import asyncio
import threading
import json
import queue
from llm_chatbot.llm_core import create_streaming_agent, StreamingAgent


class LLMAgentNode(Node):
    def __init__(self):
        super().__init__('llm_agent')

        self.declare_parameter('mode', 'hybrid')
        self.declare_parameter('max_history_rounds', 10)

        self.sub = self.create_subscription(String, '/user_query', self.on_query, 10)
        self.pub = self.create_publisher(String, '/llm_response', 10)

        self.agent = None

        # 创建 asyncio 事件循环线程
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._loop_thread.start()

        # 在线程中初始化 agent
        future = asyncio.run_coroutine_threadsafe(self._init_agent(), self._loop)
        try:
            future.result(timeout=30)  # 等待初始化完成
        except Exception as e:
            self.get_logger().error(f"Agent 初始化失败: {e}")
            raise

    def _run_loop(self):
        """在独立线程中运行 asyncio 事件循环"""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    async def _init_agent(self):
        """初始化 agent"""
        self.agent = await create_streaming_agent(
            mode=self.get_parameter('mode').value,
            max_history_rounds=self.get_parameter('max_history_rounds').value
        )
        self.get_logger().info("LLM Agent 启动")

    def on_query(self, msg: String):
        if not self.agent:
            self.get_logger().warn("Agent 未就绪")
            return

        try:
            data = json.loads(msg.data)
            query = data.get('query', '')
            session_id = data.get('session_id', 'default')
        except:
            query = msg.data
            session_id = 'default'

        if not query:
            return

        self.get_logger().info(f"收到 [{session_id}]: {query[:30]}...")

        # 使用 run_coroutine_threadsafe 在主事件循环中执行
        asyncio.run_coroutine_threadsafe(
            self._do_stream(query, session_id),
            self._loop
        )

    async def _do_stream(self, query: str, session_id: str):
        """异步流式处理"""
        token_count = 0

        try:
            # 逐个获取 token
            async for token in self.agent.astream(query, session_id):
                token_count += 1
                if token:
                    msg = String()
                    msg.data = json.dumps({
                        "session_id": session_id,
                        "token": token,
                        "is_final": False
                    }, ensure_ascii=False)
                    self.pub.publish(msg)

            self.get_logger().info(f"流式完成，共 {token_count} 个 token")
        except Exception as e:
            self.get_logger().error(f"流式异常: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())

        # 结束标记
        msg = String()
        msg.data = json.dumps({
            "session_id": session_id,
            "token": "",
            "is_final": True
        })
        self.pub.publish(msg)
        self.get_logger().info(f"[{session_id}] 完成")

    def destroy_node(self):
        """清理资源"""
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread:
            self._loop_thread.join(timeout=5)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LLMAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
