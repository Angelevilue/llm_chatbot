from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='llm_chatbot',
            executable='agent_node',
            name='llm_agent',
            output='screen'
        ),
        Node(
            package='llm_chatbot',
            executable='input_node',
            name='text_input',
            output='screen'
        ),
        Node(
            package='llm_chatbot',
            executable='output_node',
            name='text_output',
            output='screen'
        ),
    ])
