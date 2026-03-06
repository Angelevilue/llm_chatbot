from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'llm_chatbot'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 添加这一行：安装 launch 文件
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='LLM Chatbot',
    license='MIT',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'agent_node = llm_chatbot.agent_node:main',
            'input_node = llm_chatbot.input_node:main',
            'output_node = llm_chatbot.output_node:main',
        ],
    },
)
