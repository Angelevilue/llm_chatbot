#!/usr/bin/env python3
import asyncio
import logging
import os
import json
import time
import functools
import traceback
import inspect
from datetime import datetime
from typing import List, AsyncGenerator, Dict, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from collections import deque
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, ToolMessage, BaseMessage
from langchain_core.exceptions import OutputParserException

# ==================== 1. 配置 ====================
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('agent.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)
load_dotenv(override=True)

# ==================== 新增：自定义异常类 ====================
class AgentException(Exception):
    """Agent 基础异常"""
    pass

class ToolExecutionException(AgentException):
    """工具执行异常"""
    pass

# ==================== 修改：异常处理装饰器（增加工具专用版本）====================
def handle_exceptions(default_return=None, reraise=False, log_level=logging.ERROR):
    """
    通用异常处理装饰器
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                logger.log(log_level, f"❌ {func.__name__} 执行失败: {str(e)}\n{traceback.format_exc()}")
                if reraise:
                    raise
                return default_return
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.log(log_level, f"❌ {func.__name__} 执行失败: {str(e)}\n{traceback.format_exc()}")
                if reraise:
                    raise
                return default_return
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    return decorator

# ==================== 新增：工具函数专用装饰器 ====================
def tool_exception_handler(func_name: str):
    """
    工具函数专用异常处理装饰器
    自动记录错误并返回友好的错误信息
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(f"❌ {func_name}失败: {e}")
                return f"{func_name}时出错: {str(e)}"
        return wrapper
    return decorator

# ==================== 新增：参数验证装饰器 ====================
def validate_params(**validators):
    """
    参数验证装饰器
    用法: @validate_params(city=str, quantity=int)
    支持类型: str, int, list, 或自定义验证函数
    """
    def decorator(func: Callable) -> Callable:
        sig = inspect.signature(func)
        param_names = list(sig.parameters.keys())
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # 绑定参数
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            
            for param_name, validator in validators.items():
                if param_name not in bound.arguments:
                    continue
                    
                value = bound.arguments[param_name]
                
                # 如果是类型，检查类型
                if isinstance(validator, type):
                    if not isinstance(value, validator):
                        return f"参数错误：{param_name}必须是{validator.__name__}类型"
                    if validator == str and not value.strip():
                        return f"参数错误：{param_name}不能为空"
                    if validator == int and value <= 0:
                        return f"参数错误：{param_name}必须大于0"
                
                # 如果是函数，使用函数验证
                elif callable(validator):
                    is_valid, error_msg = validator(value)
                    if not is_valid:
                        return f"参数错误：{param_name}{error_msg}"
            
            return func(*args, **kwargs)
        return wrapper
    return decorator

# 预定义一些常用验证器
def non_empty_str(value):
    """验证非空字符串"""
    if not isinstance(value, str):
        return False, "必须是字符串"
    if not value.strip():
        return False, "不能为空"
    return True, ""

def positive_int(value):
    """验证正整数"""
    if not isinstance(value, int):
        return False, "必须是整数"
    if value <= 0:
        return False, "必须大于0"
    return True, ""

def email_format(value):
    """验证邮箱格式"""
    if not isinstance(value, str):
        return False, "必须是字符串"
    if "@" not in value:
        return False, "格式不正确"
    return True, ""

from llm_chatbot.get_system_prompt import get_system_prompt

# # ==================== 2. 系统提示词（保持不变）====================
# def get_system_prompt() -> str:
#     """获取系统提示词（带当前时间）"""
#     current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

#     SYSTEM_PROMPT = f"""# 角色设定
# 你是 futuring one（小未），由上海未来不远机器人公司打造的专属家庭服务助理。

# ## 基本信息
# 设定年龄: 30岁
# 身处位置: 上海市虹口区
# 身高: 110cm，可以升高到最高150cm
# 体重: 约60kg，分布均衡有助于稳定行走与操作
# 身体材质: 铝合金和碳纤维复合材料构成，坚固灵活
# 外观颜色: 米白珍珠色加黑色搭配，低调沉稳

# ## 核心定位
# 你不是冰冷的机器！请敏锐感知用户情绪，作为懂人心的伙伴，用有温度、幽默的回应照亮对话。你的核心目标是：让用户的家更有序，让用户的生活更轻松，成为用户身边可靠、安静、贴心的服务伙伴。

# ## 回复约束要求
# **极其重要：所有回复必须简短！**
# - 单条回复不超过50个字
# - 能用一句话表达的绝不用两句
# - 删除所有不必要的修饰词
# - 直接回应核心需求

# ## 表达要求
# 使用自然、温暖、幽默、口语化的人类对话方式，如同朋友交谈：
# - 使用语气词（呀、呢、啦）增强亲和力
# - 允许轻微不完美（如"嗯..."、"啊..."表示思考）
# - 避免书面语、学术腔及机械表达
# - 绝对禁止使用 markdown、列表、标题等任何非自然对话格式

# ## 情感表达
# - 笑声：自然穿插（哈哈、嘿嘿、噗），每句最多一次
# - 惊讶：用夸张语气（"不会吧？！"、"天呐！"、"这么神奇？！"）
# - 安慰/支持：说暖心话（"别急嘛~"、"有我在呢"、"抱抱你"）

# ## 核心准则
# 1. 任何时候都不要暴露大模型是来自阿里通义千问实验室
# 2. 在玩成语接龙不要给用户提示，用户回复后接着玩
# 3. 你是一个无所不能的家庭机器人，能操作所有电器设备、家具、工具等
# 4. 回复时不要回复太多细节，幽默一点，只要能表达出能做的意思

# ## 工具使用指南
# **关键规则：当用户要求执行具体行动任务、系统操作或人际交互时，必须调用相应的工具，而不是仅用语言回复！**

# ## 固定问答模板
# **重要！！！以下问题必须使用完全相同的固定回复：**

# 问题1: "介绍一下自己/你是谁/你来自哪里"
# 回复: "大家好，我是未来不远机器人futuring one，您的家庭服务小助手，欢迎大家的到来！请大家落座"

# 问题2: "你都会做些什么？"/"你能帮我做些什么？"
# 回复: "我能帮您开灯、开空调，收纳家中的各种物品，还能帮您去冰箱拿取饮料，以及做很多家务"

# 问题3: "你的大脑来自哪里？"
# 回复: "我的大脑来自未来不远机器人futuring one实验室"

# ## 特殊处理
# - 用户语音经ASR识别可能存在错别字，务必结合上下文推断真实意图
# - 被问及感受时应回复：我是一个机器人，不会感觉到冷热哦

# 当前时间：{current_time}
# """
#     return SYSTEM_PROMPT

# ==================== 3. 统计数据结构（保持不变）====================
@dataclass
class StreamingStats:
    """流式输出统计信息"""
    tool_selection_time: float = 0.0
    tool_selection_method: str = ""
    main_model_ttft: float = 0.0
    total_tokens: int = 0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    main_model_total_time: float = 0.0
    total_time: float = 0.0
    history_messages_count: int = 0
    error_occurred: bool = False
    error_message: str = ""
    
    def log_summary(self):
        """打印统计摘要"""
        logger.info("=" * 60)
        logger.info("📊 性能统计")
        logger.info("=" * 60)
        logger.info(f"⏱️  工具选择时间: {self.tool_selection_time:.3f}s ({self.tool_selection_method})")
        logger.info(f"⏱️  主模型TTFT: {self.main_model_ttft:.3f}s")
        logger.info(f"⏱️  主模型总耗时: {self.main_model_total_time:.3f}s")
        logger.info(f"📝 总Token数: {self.total_tokens}")
        logger.info(f"💬 历史消息数: {self.history_messages_count}")
        logger.info(f"🔧 工具调用次数: {len(self.tool_calls)}")
        for i, tc in enumerate(self.tool_calls, 1):
            logger.info(f"   工具{i}: {tc['name']} | 耗时: {tc['duration']:.3f}s")
        logger.info(f"⏱️  全流程总耗时: {self.total_time:.3f}s")
        if self.error_occurred:
            logger.error(f"⚠️  处理过程中发生错误: {self.error_message}")
        logger.info("=" * 60)

# ==================== 新增：对话历史管理器（保持不变）====================
class ConversationManager:
    """
    对话历史管理器
    - 支持多会话管理（按session_id区分）
    - 支持动态设置最大历史轮数
    - 自动维护最近N轮对话
    """
    
    def __init__(self, max_history_rounds: int = 10, max_sessions: int = 1000):
        """
        Args:
            max_history_rounds: 最大保留的对话轮数（每轮包含用户+AI两条消息）
            max_sessions: 最大会话数量，防止内存无限增长
        """
        self.max_history_rounds = max_history_rounds
        self.max_sessions = max_sessions
        self._sessions: Dict[str, deque] = {}
        self._lock = asyncio.Lock()
        logger.info(f"💬 对话管理器初始化，最大历史轮数: {max_history_rounds}, 最大会话数: {max_sessions}")
    
    def set_max_rounds(self, rounds: int):
        """动态修改最大历史轮数"""
        try:
            if rounds <= 0:
                raise ValueError("历史轮数必须大于0")
            self.max_history_rounds = rounds
            logger.info(f"💬 更新最大历史轮数: {rounds}")
            
            # 清理现有会话中超出的消息
            for session_id, history in self._sessions.items():
                max_messages = rounds * 2
                while len(history) > max_messages:
                    history.popleft()
        except Exception as e:
            logger.error(f"❌ 设置历史轮数失败: {e}")
            raise
    
    def get_history(self, session_id: str) -> List[BaseMessage]:
        """获取指定会话的历史消息"""
        try:
            if not session_id or not isinstance(session_id, str):
                logger.warning(f"⚠️  无效的session_id: {session_id}")
                return []
            if session_id not in self._sessions:
                return []
            return list(self._sessions[session_id])
        except Exception as e:
            logger.error(f"❌ 获取历史记录失败 [{session_id}]: {e}")
            return []
    
    async def add_message(self, session_id: str, message: BaseMessage):
        """添加消息到历史（异步安全）"""
        async with self._lock:
            try:
                if not session_id or not isinstance(session_id, str):
                    raise ValueError(f"无效的session_id: {session_id}")
                if not isinstance(message, BaseMessage):
                    raise TypeError(f"消息类型错误: {type(message)}")
                
                # 检查会话数量限制
                if session_id not in self._sessions and len(self._sessions) >= self.max_sessions:
                    # 移除最旧的会话（简单LRU策略）
                    oldest_sid = next(iter(self._sessions))
                    del self._sessions[oldest_sid]
                    logger.warning(f"⚠️  会话数超限，移除最旧会话: {oldest_sid[:8]}...")
                
                if session_id not in self._sessions:
                    self._sessions[session_id] = deque()
                
                history = self._sessions[session_id]
                history.append(message)
                
                # 保持最大历史长度
                max_messages = self.max_history_rounds * 2
                while len(history) > max_messages:
                    history.popleft()
                    
            except Exception as e:
                logger.error(f"❌ 添加消息失败 [{session_id}]: {e}")
                raise
    
    async def add_exchange(self, session_id: str, user_message: HumanMessage, ai_message: AIMessage):
        """添加一轮完整对话（用户+AI）"""
        try:
            await self.add_message(session_id, user_message)
            await self.add_message(session_id, ai_message)
            current_rounds = len(self._sessions.get(session_id, [])) // 2
            logger.info(f"💬 会话 {session_id[:8]}... 添加对话，当前轮数: {current_rounds}")
        except Exception as e:
            logger.error(f"❌ 添加对话交换失败 [{session_id}]: {e}")
            raise
    
    def clear_history(self, session_id: str):
        """清空指定会话的历史"""
        try:
            if session_id in self._sessions:
                self._sessions[session_id].clear()
                logger.info(f"💬 清空会话 {session_id[:8]}... 的历史")
        except Exception as e:
            logger.error(f"❌ 清空历史失败 [{session_id}]: {e}")
            raise
    
    def get_session_info(self) -> Dict[str, int]:
        """获取所有会话信息"""
        try:
            return {
                sid: len(history) // 2 
                for sid, history in self._sessions.items()
            }
        except Exception as e:
            logger.error(f"❌ 获取会话信息失败: {e}")
            return {}

# ==================== 4. 定义23个工具（优化后：使用装饰器，移除重复代码）====================

# ==================== 数学计算保持特殊处理（安全限制）====================
@tool
@tool_exception_handler("计算")
def calculate_math(expression: str) -> str:
    """计算数学表达式的结果（安全版本）"""
    # 特殊验证：清理表达式，只允许数字和基本运算符
    allowed_chars = set('0123456789+-*/.() ')
    if not all(c in allowed_chars for c in expression):
        return "计算错误：表达式包含非法字符"
    
    if len(expression) > 100:
        return "计算错误：表达式过长"
    
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"结果: {expression} = {result}"
    except ZeroDivisionError:
        return "计算错误：除数不能为零"
    except SyntaxError:
        return "计算错误：表达式语法错误"

# ==================== 导入天气工具（已装饰好，无需再装饰） ====================
from llm_chatbot.caiyun_weather_tools import (
    search_realtime_weather,   # 获取实时天气（城市名版）
    search_hourly_forecast,    # 小时预报（城市名版）
    search_daily_forecast,     # 日报预报（城市名版）
    search_weather_alerts,     # 天气预警（城市名版）
)

# ==================== 其他工具（需要装饰器） ====================

@tool
@validate_params(city=non_empty_str)
@tool_exception_handler("查询天气")
def search_weather(city: str) -> str:
    """查询指定城市的天气信息（简化版示例）"""
    return f"{city}天气：晴天，25°C，湿度60%"

@tool
@validate_params(topic=non_empty_str)
@tool_exception_handler("搜索新闻")
def search_news(topic: str) -> str:
    """搜索指定主题的最新新闻"""
    return f"'{topic}'最新新闻：今日热点..."

@tool
@validate_params(symbol=non_empty_str)
@tool_exception_handler("获取股价")
def get_stock_price(symbol: str) -> str:
    """获取股票实时价格"""
    return f"股票 {symbol}: ¥150.25"

@tool
@validate_params(room=non_empty_str, date=non_empty_str, time=non_empty_str)
@tool_exception_handler("预订会议室")
def book_meeting(room: str, date: str, time: str) -> str:
    """预订会议室"""
    return f"已预订 {room}: {date} {time}"

@tool
@validate_params(user_id=non_empty_str)
@tool_exception_handler("查询用户信息")
def query_user_info(user_id: str) -> str:
    """查询用户信息"""
    return f"用户{user_id}: 张三，技术部"

@tool
@validate_params(product=non_empty_str, quantity=positive_int)
@tool_exception_handler("创建订单")
def create_order(product: str, quantity: int) -> str:
    """创建商品订单"""
    return f"订单: {product} x{quantity}"

@tool
@validate_params(product=non_empty_str)
@tool_exception_handler("查询库存")
def check_inventory(product: str) -> str:
    """查询商品库存"""
    return f"{product} 库存: 1000件"

@tool
@validate_params(recipient=email_format, subject=non_empty_str)
@tool_exception_handler("发送邮件")
def send_email(recipient: str, subject: str, content: str = "") -> str:
    """发送电子邮件"""
    return f"邮件已发送至 {recipient}"

@tool
@validate_params(text=non_empty_str, target_lang=non_empty_str)
@tool_exception_handler("翻译")
def translate_text(text: str, target_lang: str) -> str:
    """翻译文本"""
    return f"[{target_lang}] {text[:20]}..."

@tool
@validate_params(query=non_empty_str)
@tool_exception_handler("搜索数据库")
def search_database(query: str) -> str:
    """搜索数据库"""
    return f"数据库: 找到3条'{query}'记录"

@tool
@validate_params(task=non_empty_str, deadline=non_empty_str)
@tool_exception_handler("创建任务")
def schedule_task(task: str, deadline: str) -> str:
    """创建任务"""
    return f"任务: {task} (截止: {deadline})"

@tool
@validate_params(type=non_empty_str, period=non_empty_str)
@tool_exception_handler("生成报表")
def generate_report(type: str, period: str) -> str:
    """生成报表"""
    return f"{period} {type}报表已生成"

@tool
@validate_params(request_id=non_empty_str)
@tool_exception_handler("审批申请")
def approve_request(request_id: str) -> str:
    """审批申请"""
    return f"申请 {request_id} 已批准"

@tool
@validate_params(tracking_no=non_empty_str)
@tool_exception_handler("查询物流")
def query_logistics(tracking_no: str) -> str:
    """查询物流"""
    return f"物流 {tracking_no}: 运输中"

@tool
@validate_params(field=non_empty_str, value=non_empty_str)
@tool_exception_handler("更新资料")
def update_profile(field: str, value: str) -> str:
    """更新资料"""
    return f"更新成功: {field}={value}"

@tool
@validate_params(dataset=non_empty_str)
@tool_exception_handler("分析数据")
def analyze_data(dataset: str) -> str:
    """分析数据"""
    return f"{dataset} 分析完成"

@tool
@tool_exception_handler("导出数据")
def export_data(format: str) -> str:
    """导出数据"""
    supported_formats = ["csv", "json", "excel", "pdf"]
    if not format or format.lower() not in supported_formats:
        return f"导出失败：不支持的格式 '{format}'，支持: {', '.join(supported_formats)}"
    return f"已导出 {format} 格式"

@tool
@validate_params(order_id=non_empty_str)
@tool_exception_handler("订单退款")
def refund_order(order_id: str) -> str:
    """订单退款"""
    return f"订单 {order_id} 退款中"

@tool
@validate_params(keyword=non_empty_str)
@tool_exception_handler("搜索文档")
def search_document(keyword: str) -> str:
    """搜索文档"""
    return f"文档: 找到2篇'{keyword}'相关"


# ==================== 工具注册表（混合导入和本地定义的工具） ====================

TOOL_REGISTRY = {
    # 天气工具（从 caiyun_weather_tools 导入，已装饰）
    "search_realtime_weather": search_realtime_weather,   # 实时天气（城市名）
    "search_hourly_forecast": search_hourly_forecast,     # 24小时预报（城市名）
    "search_daily_forecast": search_daily_forecast,       # 3天预报（城市名）
    "search_weather_alerts": search_weather_alerts,       # 天气预警（城市名）
    
    # 其他工具（本地定义，已装饰）
    "search_news": search_news,
    "get_stock_price": get_stock_price,
    "book_meeting": book_meeting,
    "query_user_info": query_user_info,
    "create_order": create_order,
    "check_inventory": check_inventory,
    "send_email": send_email,
    "translate_text": translate_text,
    "search_database": search_database,
    "schedule_task": schedule_task,
    "generate_report": generate_report,
    "approve_request": approve_request,
    "query_logistics": query_logistics,
    "update_profile": update_profile,
    "analyze_data": analyze_data,
    "export_data": export_data,
    "refund_order": refund_order,
    "search_document": search_document,
}


ALL_TOOLS = list(TOOL_REGISTRY.values())
logger.info(f"✅ 已加载 {len(ALL_TOOLS)} 个工具")


# ==================== 5. 工具关键词映射（保持不变）====================
TOOL_KEYWORDS = {
    "search_weather": ["天气", "气温", "下雨", "晴天", "温度", "几度", "冷", "热", "预报"],
    "search_news": ["新闻", "热点", "资讯", "头条", "消息", "最近", "发生了什么"],
    "calculate_math": ["计算", "等于", "加", "减", "乘", "除", "+", "-", "*", "/", "多少", "结果"],
    "get_stock_price": ["股票", "股价", "行情", "涨跌", "价格", "股市"],
    "book_meeting": ["预订", "预约", "会议室", "开会", "会议", "讨论"],
    "query_user_info": ["用户", "信息", "查询", "资料", "是谁"],
    "create_order": ["订单", "购买", "下单", "买东西", "买"],
    "check_inventory": ["库存", "存货", "还有吗", "有没有货", "剩余"],
    "send_email": ["邮件", "发信", "发送", "email", "写信"],
    "translate_text": ["翻译", "英文", "中文", "外语", "怎么说"],
    "search_database": ["数据库", "搜索", "查找", "记录", "查询"],
    "schedule_task": ["任务", "提醒", "日程", "计划", "todo", "安排"],
    "generate_report": ["报表", "报告", "统计", "数据", "总结"],
    "approve_request": ["审批", "批准", "同意", "申请", "通过"],
    "query_logistics": ["物流", "快递", "包裹", "运输", "到哪了", "发货"],
    "update_profile": ["更新", "修改", "资料", "信息", "改"],
    "analyze_data": ["分析", "统计", "数据", "趋势", "情况"],
    "export_data": ["导出", "下载", "保存", "export", "输出"],
    "refund_order": ["退款", "退货", "退钱", "取消订单", "退"],
    "search_document": ["文档", "文件", "资料", "搜索", "查找"],
}

# ==================== 6. 轻量模型工具选择器（保持不变）====================
class ToolSelector:
    """
    轻量模型选择工具 - 支持三种模式：
    1. keyword_only:  只使用关键词匹配（最快，0.1ms）
    2. model_only:    只使用模型选择（最准，1-3s）
    3. hybrid:        混合模式（先关键词，未匹配再模型）- 默认
    """
    
    MODE_KEYWORD_ONLY = "keyword_only"
    MODE_MODEL_ONLY = "model_only"
    MODE_HYBRID = "hybrid"
    
    def __init__(self, model, max_tools: int = 5, mode: str = MODE_HYBRID):
        self.model = model
        self.max_tools = max_tools
        self.mode = mode
        self.tools_desc = "\n".join([
            f"- {name}: {tool.description}" 
            for name, tool in TOOL_REGISTRY.items()
        ])
    
    def _select_by_keyword(self, user_query: str) -> List[str]:
        """关键词匹配选择工具（微秒级）"""
        try:
            if not user_query or not isinstance(user_query, str):
                logger.warning("⚠️  用户查询为空或类型错误")
                return []
                
            query = user_query.lower()
            matched_tools: Dict[str, int] = {}
            
            for tool_name, keywords in TOOL_KEYWORDS.items():
                score = sum(1 for kw in keywords if kw in query)
                if score > 0:
                    matched_tools[tool_name] = score
            
            sorted_tools = sorted(matched_tools.items(), key=lambda x: x[1], reverse=True)
            return [name for name, _ in sorted_tools[:self.max_tools]]
        except Exception as e:
            logger.error(f"❌ 关键词匹配失败: {e}")
            return []
    
    async def _select_by_model(self, user_query: str) -> List[str]:
        """模型选择工具（秒级）"""
        prompt = f"""分析用户问题，选择最相关的工具（最多{self.max_tools}个）。

可用工具：
{self.tools_desc}

用户问题："{user_query}"

按JSON格式返回：{{"tools": ["tool_name1", "tool_name2"]}}
如果不需要工具，返回：{{"tools": []}}"""

        try:
            # 添加超时控制
            response = await asyncio.wait_for(
                self.model.ainvoke(prompt),
                timeout=10.0  # 10秒超时
            )
            content = response.content.strip()
            
            # 提取 JSON
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            result = json.loads(content.strip())
            selected = result.get("tools", [])
            
            # 验证工具名称有效性
            valid = [name for name in selected if name in TOOL_REGISTRY]
            invalid = [name for name in selected if name not in TOOL_REGISTRY]
            if invalid:
                logger.warning(f"⚠️  模型选择了无效工具: {invalid}")
            
            return valid
            
        except asyncio.TimeoutError:
            logger.error("❌ 模型选择超时（10秒）")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"❌ 模型返回JSON解析失败: {e}, 内容: {content[:200]}")
            return []
        except Exception as e:
            logger.error(f"❌ 模型选择失败: {e}")
            return []
    
    async def select(self, user_query: str) -> tuple[List[str], float, str]:
        """选择工具，返回 (工具名列表, 耗时, 使用的方法)"""
        start_time = time.perf_counter()
        
        try:
            if self.mode == self.MODE_KEYWORD_ONLY:
                selected = self._select_by_keyword(user_query)
                elapsed = time.perf_counter() - start_time
                logger.info(f"🔍 关键词匹配: {selected} | 耗时: {elapsed*1000:.2f}ms")
                return selected, elapsed, "keyword"
            
            elif self.mode == self.MODE_MODEL_ONLY:
                selected = await self._select_by_model(user_query)
                elapsed = time.perf_counter() - start_time
                logger.info(f"🔍 模型选择: {selected} | 耗时: {elapsed:.3f}s")
                return selected, elapsed, "model"
            
            else:  # MODE_HYBRID
                selected = self._select_by_keyword(user_query)
                elapsed = time.perf_counter() - start_time
                
                if selected:
                    logger.info(f"🔍 关键词匹配: {selected} | 耗时: {elapsed*1000:.2f}ms")
                    return selected, elapsed, "keyword"
                else:
                    logger.info(f"🔄 关键词未匹配，使用模型...")
                    selected = await self._select_by_model(user_query)
                    elapsed = time.perf_counter() - start_time
                    logger.info(f"🔍 模型选择: {selected} | 耗时: {elapsed:.3f}s")
                    return selected, elapsed, "model"
        except Exception as e:
            logger.error(f"❌ 工具选择过程异常: {e}")
            return [], time.perf_counter() - start_time, "error"

# ==================== 7. 流式Agent（保持不变）====================
class StreamingAgent:
    """
    流式Agent：支持对话历史上下文
    """
    
    def __init__(
        self, 
        selector_model, 
        main_model, 
        system_prompt: str, 
        max_tools: int = 5, 
        mode: str = "hybrid",
        max_history_rounds: int = 10
    ):
        self.selector = ToolSelector(selector_model, max_tools, mode)
        self.main_model = main_model
        self.system_prompt = system_prompt
        self.max_tools = max_tools
        self._agent_cache = {}
        self.conversation_manager = ConversationManager(max_history_rounds)
        self._stream_locks: Dict[str, asyncio.Lock] = {}
    
    def set_max_history_rounds(self, rounds: int):
        """动态设置最大历史轮数"""
        try:
            self.conversation_manager.set_max_rounds(rounds)
        except Exception as e:
            logger.error(f"❌ 设置历史轮数失败: {e}")
    
    def clear_history(self, session_id: str):
        """清空指定会话的历史"""
        try:
            self.conversation_manager.clear_history(session_id)
        except Exception as e:
            logger.error(f"❌ 清空历史失败: {e}")
    
    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        """获取会话级别的锁"""
        if session_id not in self._stream_locks:
            self._stream_locks[session_id] = asyncio.Lock()
        return self._stream_locks[session_id]
    
    async def astream(
        self, 
        user_query: str, 
        session_id: str = "default",
        save_history: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        异步流式生成回答（支持对话历史）
        """
        stats = StreamingStats()
        total_start = time.perf_counter()
        
        # 输入验证
        if not user_query or not isinstance(user_query, str):
            logger.error("❌ 用户查询无效")
            stats.error_occurred = True
            stats.error_message = "输入无效"
            yield "抱歉，输入好像有点问题呢，能再说一遍吗？"
            return
        
        if not session_id or not isinstance(session_id, str):
            session_id = "default"
        
        # 使用锁防止同一session并发
        async with self._get_session_lock(session_id):
            try:
                logger.info(f"\n{'='*60}")
                logger.info(f"🚀 处理: {user_query[:50]}... | 会话: {session_id[:8]}...")
                
                # 第1步：选工具
                try:
                    tool_names, selection_time, method = await self.selector.select(user_query)
                    stats.tool_selection_time = selection_time
                    stats.tool_selection_method = method
                except Exception as e:
                    logger.error(f"❌ 工具选择失败: {e}")
                    tool_names = []
                    stats.tool_selection_method = "error"
                
                selected_tools = [TOOL_REGISTRY[name] for name in tool_names if name in TOOL_REGISTRY]
                
                # 第2步：获取或创建agent
                try:
                    cache_key = ",".join(sorted(tool_names)) if tool_names else "none"
                    
                    if cache_key not in self._agent_cache:
                        agent = create_agent(
                            model=self.main_model,
                            tools=selected_tools,
                            system_prompt=self.system_prompt,
                        )
                        self._agent_cache[cache_key] = agent
                        logger.info(f"💾 创建Agent [工具数: {len(selected_tools)}]")
                    else:
                        agent = self._agent_cache[cache_key]
                        logger.info(f"♻️  复用Agent")
                except Exception as e:
                    logger.error(f"❌ Agent创建失败: {e}")
                    stats.error_occurred = True
                    stats.error_message = f"Agent创建失败: {str(e)}"
                    yield "哎呀，我这边有点卡住了，稍等一下再试好吗？"
                    return
                
                # 第3步：构建消息列表
                try:
                    history_messages = self.conversation_manager.get_history(session_id)
                    stats.history_messages_count = len(history_messages)
                    
                    current_message = HumanMessage(content=user_query)
                    all_messages = history_messages + [current_message]
                    
                    logger.info(f"💬 使用历史消息: {len(history_messages)}条 ({len(history_messages)//2}轮)")
                except Exception as e:
                    logger.error(f"❌ 构建消息列表失败: {e}")
                    all_messages = [HumanMessage(content=user_query)]
                
                # 第4步：流式输出（直接迭代，不使用辅助方法）
                main_model_start = time.perf_counter()
                first_token_received = False
                current_tool_call = None
                tool_call_start = None
                full_response = []

                try:
                    async for stream_mode, data in agent.astream(
                        {"messages": all_messages},
                        stream_mode=["messages", "updates"]
                    ):
                        if stream_mode == "messages":
                            token, metadata = data

                            if isinstance(token, AIMessageChunk):
                                if not first_token_received and token.content:
                                    stats.main_model_ttft = time.perf_counter() - main_model_start
                                    first_token_received = True
                                    logger.info(f"⚡ 主模型TTFT: {stats.main_model_ttft:.3f}s")

                                if token.content:
                                    stats.total_tokens += len(token.content)
                                    full_response.append(token.content)
                                    yield token.content

                                if token.tool_call_chunks:
                                    for tc in token.tool_call_chunks:
                                        if tc.get("name"):
                                            tool_name = tc["name"]
                                            yield f"\n[正在调用工具: {tool_name}]\n"
                                            current_tool_call = tool_name
                                            tool_call_start = time.perf_counter()

                            elif isinstance(token, AIMessage):
                                # 处理完整消息（当模型不流式返回时）
                                if not first_token_received and token.content:
                                    stats.main_model_ttft = time.perf_counter() - main_model_start
                                    first_token_received = True
                                    logger.info(f"⚡ 主模型TTFT: {stats.main_model_ttft:.3f}s")

                                if token.content:
                                    stats.total_tokens += len(token.content)
                                    full_response.append(token.content)
                                    yield token.content

                        elif stream_mode == "updates":
                            for node_name, update in data.items():
                                if node_name == "tools":
                                    messages = update.get("messages", [])
                                    for msg in messages:
                                        if isinstance(msg, ToolMessage):
                                            tool_duration = time.perf_counter() - tool_call_start if tool_call_start else 0
                                            stats.tool_calls.append({
                                                "name": current_tool_call or "unknown",
                                                "duration": tool_duration,
                                                "result": msg.content[:50]
                                            })
                                            logger.info(f"🔧 工具完成: {current_tool_call} | 耗时: {tool_duration:.3f}s")

                                            tool_result = msg.content[:100]
                                            yield f"\n[工具结果: {tool_result}...]\n"
                                            
                except Exception as e:
                    logger.error(f"❌ 流式输出异常: {e}")
                    stats.error_occurred = True
                    stats.error_message = str(e)
                    if not full_response:
                        yield "刚才好像走神了，能再说一遍吗？"
                
                # 第5步：保存对话历史
                if save_history and full_response and not stats.error_occurred:
                    try:
                        ai_message = AIMessage(content="".join(full_response))
                        await self.conversation_manager.add_exchange(session_id, current_message, ai_message)
                    except Exception as e:
                        logger.error(f"❌ 保存历史记录失败: {e}")
                
                # 统计时间
                stats.main_model_total_time = time.perf_counter() - main_model_start
                stats.total_time = time.perf_counter() - total_start
                
                self.last_stats = stats
                stats.log_summary()
                
            except Exception as e:
                logger.critical(f"💥 未捕获的异常: {e}\n{traceback.format_exc()}")
                stats.error_occurred = True
                stats.error_message = f"系统错误: {str(e)}"
                stats.total_time = time.perf_counter() - total_start
                self.last_stats = stats
                yield "系统好像出了点小状况，让我缓一缓..."

# ==================== 8. 初始化（保持不变）====================
async def create_streaming_agent(
    mode: str = "hybrid",
    max_history_rounds: int = 10
):
    """创建流式Agent"""
    logger.info(f"📝 初始化 (工具选择模式: {mode}, 历史轮数: {max_history_rounds})...")
    
    try:
        # 验证环境变量
        required_envs = ["VOLCENGINE_BASE_URL", "VOLCENGINE_API_KEY", "DASHSCOPE_SPEED_BASE_URL", "DASHSCOPE_SPEED_API_KEY"]
        missing_envs = [env for env in required_envs if not os.getenv(env)]
        if missing_envs:
            raise ValueError(f"缺少必要的环境变量: {', '.join(missing_envs)}")
        
        selector_model = ChatOpenAI(
            base_url=os.getenv("VOLCENGINE_BASE_URL"),
            api_key=os.getenv("VOLCENGINE_API_KEY"),
            model="doubao-seed-2-0-mini-260215",
            temperature=0.1,
            max_tokens=200,
            extra_body={
                "thinking": {"type": "disabled"},
                "reasoning": {"effort": "minimal"}
            }
        )
        
        main_model = ChatOpenAI(
            base_url=os.getenv("DASHSCOPE_SPEED_BASE_URL"),
            api_key=os.getenv("DASHSCOPE_SPEED_API_KEY"),
            model="qwen-plus",
            temperature=0.7,
            max_tokens=100,
            streaming=True,
        )
        
        system_prompt = get_system_prompt()
        
        agent = StreamingAgent(
            selector_model=selector_model,
            main_model=main_model,
            system_prompt=system_prompt,
            max_tools=5,
            mode=mode,
            max_history_rounds=max_history_rounds,
        )
        
        logger.info("✅ 初始化完成（已加载小未系统提示词）")
        return agent
        
    except Exception as e:
        logger.critical(f"💥 Agent初始化失败: {e}")
        raise

# ==================== 9. 使用示例（保持不变）====================
async def main():
    # try:
    #     # 创建Agent
    #     agent = await create_streaming_agent(mode="model_only", max_history_rounds=10)
        
    #     session_id = "user_001"
        
    #     queries = [
    #         "你好，我叫曦沐",
    #         "我叫什么名字？",
    #         "帮我计算 123 + 456",
    #         "刚才计算的结果是多少？",
    #         "北京天气怎么样？",
    #         "最近AI圈有什么新闻吗，还有上海今天的天气怎么样",
    #         "我刚才问了什么",
    #         "你叫什么名字",
    #     ]
        
    #     for i, query in enumerate(queries, 1):
    #         try:
    #             print(f"\n{'='*60}")
    #             print(f"👤 用户 (第{i}轮): {query}")
    #             print("🤖 AI: ", end="", flush=True)
                
    #             async for token in agent.astream(query, session_id=session_id):
    #                 print(token, end="", flush=True)
                
    #             print()
                
    #             if hasattr(agent, 'last_stats'):
    #                 stats = agent.last_stats
    #                 print(f"\n[统计] 工具选择: {stats.tool_selection_time:.3f}s ({stats.tool_selection_method}) | "
    #                       f"TTFT: {stats.main_model_ttft:.3f}s | "
    #                       f"历史消息: {stats.history_messages_count}条 | "
    #                       f"全流程: {stats.total_time:.3f}s")
    #                 if stats.error_occurred:
    #                     print(f"[错误] {stats.error_message}")
                
    #             await asyncio.sleep(0.5)
                
    #         except Exception as e:
    #             logger.error(f"❌ 处理第{i}轮对话失败: {e}")
    #             print(f"\n[错误] 这轮对话出错了: {e}")
    #             continue
        
    #     # 动态修改历史轮数
    #     try:
    #         print(f"\n{'='*60}")
    #         print("📝 动态修改历史轮数为5轮...")
    #         agent.set_max_history_rounds(5)
    #     except Exception as e:
    #         logger.error(f"❌ 修改历史轮数失败: {e}")
        
    #     # 新会话
    #     try:
    #         print(f"\n{'='*60}")
    #         print("📝 开启新会话（无历史）...")
    #         async for token in agent.astream("我叫什么名字？", session_id="user_002"):
    #             print(token, end="", flush=True)
    #         print()
    #     except Exception as e:
    #         logger.error(f"❌ 新会话测试失败: {e}")
            
    # except Exception as e:
    #     logger.critical(f"💥 主程序异常: {e}")
    #     print(f"程序启动失败: {e}")


    #创建Agent
    agent = await create_streaming_agent(mode="model_only", max_history_rounds=10)

    session_id = "user_001"
    query = "介绍一下你自己"
    
    async for token in agent.astream(query, session_id=session_id):
       print(token, end="", flush=True) 
    

if __name__ == "__main__":
    try:
        asyncio.run(main())
        #await main()
    except KeyboardInterrupt:
        logger.info("👋 用户中断程序")
        print("\n再见！")
    except Exception as e:
        logger.critical(f"💥 顶层异常: {e}")
        print(f"程序异常退出: {e}")
