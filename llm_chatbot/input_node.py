#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import sys
import select


class TextInputNode(Node):
    def __init__(self):
        super().__init__('text_input')
        self.pub = self.create_publisher(String, '/user_query', 10)
        self.session_id = self.declare_parameter('session_id', 'user_001').value
        
        self.get_logger().info("输入节点启动，直接输入文字按回车：")
        
        # 定时检查输入
        self.create_timer(0.1, self.check_input)
    
    def check_input(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline().strip()
            if line:
                msg = String()
                msg.data = json.dumps({
                    "query": line,
                    "session_id": self.session_id
                }, ensure_ascii=False)
                self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TextInputNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
