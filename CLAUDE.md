# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a ROS2 package (`llm_chatbot`) that provides an LLM-powered chatbot using ROS2 nodes. It integrates LangChain with OpenAI/DeepSeek models and supports streaming responses and tool execution.

## Architecture

The system consists of 3 ROS2 nodes that communicate via topics:

- **`input_node`**: Subscribes to stdin, publishes user queries to `/user_query` topic
- **`agent_node`**: Core LLM agent that processes queries and streams responses to `/llm_response` topic
- **`output_node`**: Subscribes to `/llm_response` topic and displays streamed output

### Topic Communication
- `/user_query` (String): Input messages in JSON format `{"query": "...", "session_id": "..."}`
- `/llm_response` (String): Streaming responses in JSON format `{"session_id": "...", "token": "...", "is_final": bool}`

### LLM Core (`llm_core.py`)
- Supports multiple LLM providers (OpenAI, DeepSeek)
- Implements streaming via LangChain
- Includes tool execution (e.g., weather queries via Caiyun)
- Maintains conversation history per session

## Commands

### Build
```bash
cd /Users/zephyrmuse/Projects/ROS2/ros2_ws
colcon build --packages-select llm_chatbot
```

### Run
```bash
# Using launch file (runs all 3 nodes)
ros2 launch llm_chatbot llm_system.launch.py

# Or run nodes individually
ros2 run llm_chatbot agent_node
ros2 run llm_chatbot input_node
ros2 run llm_chatbot output_node
```

### Test
```bash
# Run all tests
colcon test --packages-select llm_chatbot

# Run specific linters
ament_copyright llm_chatbot
ament_flake8 llm_chatbot
ament_pep257 llm_chatbot
```

## Dependencies

- ROS2 (rclpy, std_msgs)
- LangChain (langchain-openai, langchain-deepseek)
- Environment variables in `.env` file for API keys

## Entry Points

- `agent_node` → `llm_chatbot.agent_node:main`
- `input_node` → `llm_chatbot.input_node:main`
- `output_node` → `llm_chatbot.output_node:main`
