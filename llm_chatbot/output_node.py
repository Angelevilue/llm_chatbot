#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json


class TextOutputNode(Node):
    def __init__(self):
        super().__init__('text_output')
        self.sub = self.create_subscription(String, '/llm_response', self.on_response, 10)
        self.buffers = {}
        self.get_logger().info("输出节点启动")
    
    def on_response(self, msg: String):
        try:
            data = json.loads(msg.data)
            session_id = data['session_id']
            token = data['token']
            is_final = data['is_final']
        except:
            return
        
        if session_id not in self.buffers:
            self.buffers[session_id] = ""
            print(f"\n🤖 [{session_id}]: ", end="", flush=True)
        
        if token:
            print(token, end="", flush=True)
            self.buffers[session_id] += token
        
        if is_final:
            print()  # 换行
            del self.buffers[session_id]


def main(args=None):
    rclpy.init(args=args)
    node = TextOutputNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
