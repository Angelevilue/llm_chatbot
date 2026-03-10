# 修复模块导入问题
# 将当前包目录添加到 sys.path，使 caiyun_weather_tools 可被直接导入
import sys
import os

_package_dir = os.path.dirname(os.path.abspath(__file__))
if _package_dir not in sys.path:
    sys.path.insert(0, _package_dir)
