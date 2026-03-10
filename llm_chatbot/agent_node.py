#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import asyncio
import threading
import json
import queue
from llm_chatbot.llm_core import create_streaming_agent, StreamingAgent

# 导入 ROS2 QoS 配置
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy


class LLMAgentNode(Node):
    def __init__(self):
        super().__init__('llm_agent')

        self.declare_parameter('mode', 'hybrid')
        self.declare_parameter('max_history_rounds', 10)

        # 配置低延迟 QoS（用于流式输出）
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,  # 尽可能低延迟
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1  # 队列深度为1，确保实时性
        )

        self.sub = self.create_subscription(String, '/user_query', self.on_query, 10)
        self.pub = self.create_publisher(String, '/llm_response', qos_profile)

        self.agent = None
        self._processing_sessions = set()  # 追踪正在处理的会话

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
            mode="keyword_only",
            max_history_rounds=self.get_parameter('max_history_rounds').value
        )
        self.get_logger().info("LLM Agent 启动 (keyword_only 模式)")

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

        # 防止重复处理：如果该 session 正在处理中，跳过新请求
        if session_id in self._processing_sessions:
            self.get_logger().warn(f"⚠️ 会话 {session_id} 正在处理中，跳过重复请求")
            return

        self.get_logger().info(f"收到 [{session_id}]: {query[:30]}...")

        # 标记该 session 正在处理
        self._processing_sessions.add(session_id)

        # 追踪请求
        self.get_logger().info(f"📤 开始处理请求: session_id={session_id}, query={query[:20]}...")

        # 使用 run_coroutine_threadsafe 在主事件循环中执行
        asyncio.run_coroutine_threadsafe(
            self._do_stream(query, session_id),
            self._loop
        )

    # 需要过滤的消息前缀（工具调用日志）
    FILTER_PREFIXES = [
        "[正在调用工具:",
        "[工具结果:",
        "[继续处理...]"
    ]

    def _should_filter_token(self, token: str) -> bool:
        """检查是否需要过滤此 token（工具调用日志）"""
        for prefix in self.FILTER_PREFIXES:
            if token.strip().startswith(prefix) or token.startswith(prefix):
                return True
        return False

    async def _do_stream(self, query: str, session_id: str):
        """异步流式处理"""
        self.get_logger().info(f"🔄 _do_stream 开始: session={session_id}")
        token_count = 0

        try:
            self.get_logger().info(f"📥 开始调用 astream...")
            # 逐个获取 token
            async for token in self.agent.astream(query, session_id):
                self.get_logger().info(f"📦 收到 token: '{token[:50]}...' (len={len(token)})")
                token_count += 1
                if token:
                    # 过滤掉工具调用日志，只发送实际内容
                    if self._should_filter_token(token):
                        self.get_logger().debug(f"过滤工具日志: {token[:50]}...")
                        continue

                    msg = String()
                    msg.data = json.dumps({
                        "session_id": session_id,
                        "token": token,
                        "is_final": False
                    }, ensure_ascii=False)
                    self.pub.publish(msg)
                    # 强制等待消息发送完成，实现真正的流式输出
                    # 使用微小的延迟让 DDS 有时间发送每个 token
                    await asyncio.sleep(0.001)  # 1ms 延迟

            self.get_logger().info(f"流式完成，共 {token_count} 个 token")
        except Exception as e:
            self.get_logger().error(f"流式异常: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
        finally:
            # 确保异常时也清理状态
            self._processing_sessions.discard(session_id)

        # 结束标记
        self.get_logger().info(f"📤 发送 is_final=true (token_count={token_count})")
        msg = String()
        msg.data = json.dumps({
            "session_id": session_id,
            "token": "",
            "is_final": True
        })
        self.pub.publish(msg)
        # 标记处理完成
        self._processing_sessions.discard(session_id)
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
