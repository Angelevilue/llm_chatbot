#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy


class TextOutputNode(Node):
    def __init__(self):
        super().__init__('text_output')

        # 配置低延迟 QoS（用于流式输出）
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub = self.create_subscription(String, '/llm_response', self.on_response, qos_profile)
        self.current_session = None
        self.get_logger().info("输出节点启动")

    def on_response(self, msg: String):
        try:
            data = json.loads(msg.data)
            session_id = data['session_id']
            token = data['token']
            is_final = data['is_final']
        except:
            return

        # 新会话开始
        if self.current_session != session_id:
            if self.current_session is not None:
                print()  # 换行
            print(f"\n🤖 [{session_id}]: ", end="", flush=True)
            self.current_session = session_id

        # 流式输出 token
        if token:
            print(token, end="", flush=True)

        # 结束
        if is_final:
            print()  # 换行
            self.current_session = None


def main(args=None):
    rclpy.init(args=args)
    node = TextOutputNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
