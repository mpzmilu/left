"""
工具调度器
=========
Schema/Registry/Handler 三层抽象中的 Handler 层。

核心职责：
1. 接收 LLM 返回的 tool_calls，完成调度执行
2. 工具名模糊匹配修复（_repair_tool_name）
3. 参数 JSON 修复（repair_tool_arguments）
4. 嵌套包装参数归一化（_normalize_mcp_arguments）
5. 权限检查（check_fn → 日志记录）
6. 进度预览回调（_build_tool_preview）

Usage:
    dispatcher = ToolDispatcher(registry=my_registry)
    result = await dispatcher.execute_single_tool_call(tool_call)
"""

import difflib
import json
import logging
import re
from typing import Any, Callable, Protocol

from tools.registry import ToolRegistry, ToolEntry

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 类型定义
# ----------------------------------------------------------------

ProgressCallback = Callable[[dict[str, Any]], None]
"""
进度回调函数类型
参数 dict 格式: {
    "tool_name": str,       # 工具名
    "args": dict,           # 实际执行参数
    "preview": str,         # 人类可读预览
    "status": str,          # running | done | error
    "result": str | None,   # 执行结果（done/error 时）
}
"""


# ----------------------------------------------------------------
# 工具名修复策略
# ----------------------------------------------------------------

# 常见后缀噪音
SUFFIX_NOISE = [
    "_tool", "_function", "_fn", "_action",
    "_handler", "_service", "_api",
    "Tool", "Function", "Action",
]

# 下划线 / 驼峰 转换
CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|[0-9]+(?=[A-Z])")


def _snake_to_camel(name: str) -> str:
    """snake_case → camelCase"""
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _camel_to_snake(name: str) -> str:
    """camelCase → snake_case"""
    result = CAMEL_RE.sub("_", name).lower()
    return result


# ----------------------------------------------------------------
# 工具调度器
# ----------------------------------------------------------------

class ToolDispatcher:
    """
    工具调度器

    将 LLM 返回的 tool_calls 解析、修复、执行。
    需注入 ToolRegistry 实例。
    """

    # 无需预览的工具（系统内部工具）
    SILENT_TOOLS = frozenset({"delegate_task", "memory"})

    def __init__(
        self,
        registry: ToolRegistry,
        progress_callback: ProgressCallback | None = None,
    ):
        """
        初始化工具调度器

        Args:
            registry: ToolRegistry 实例
            progress_callback: 进度推送回调（可选）
        """
        self.registry = registry
        self.progress_callback = progress_callback

        # 工具名索引缓存（加速查找）
        self._name_index: dict[str, ToolEntry] | None = None
        self._index_gen: int = -1

    # ----------------------------------------------------------------
    # 索引刷新
    # ----------------------------------------------------------------

    def _refresh_index(self) -> dict[str, ToolEntry]:
        """
        刷新工具名索引缓存

        当 registry.generation 变化时重建。

        Returns:
            dict[str, ToolEntry]: 名称→条目的映射
        """
        if self._index_gen != self.registry.generation:
            self._name_index = {
                entry.name: entry
                for entry in self.registry.list_tools()
            }
            self._index_gen = self.registry.generation
        return self._name_index  # type: ignore

    # ----------------------------------------------------------------
    # 工具名修复
    # ----------------------------------------------------------------

    def _repair_tool_name(self, raw_name: str) -> str | None:
        """
        多策略工具名模糊匹配修复

        策略链（按优先级）：
        1. 精确匹配
        2. 小写匹配
        3. 去掉后缀噪音后匹配
        4. 驼峰 ↔ 下划线互转
        5. difflib 模糊匹配（cutoff=0.6）

        Args:
            raw_name: LLM 返回的原始工具名

        Returns:
            str | None: 修复后的正确名称，无法修复返回 None
        """
        if not raw_name:
            return None

        index = self._refresh_index()

        # ----- 策略 1: 精确匹配 -----
        if raw_name in index:
            return raw_name

        # ----- 策略 2: 小写匹配 -----
        lower = raw_name.lower()
        lower_map = {n.lower(): n for n in index}
        if lower in lower_map:
            logger.debug("工具名修复 [小写]: %s → %s", raw_name, lower_map[lower])
            return lower_map[lower]

        # ----- 策略 3: 去掉后缀噪音 -----
        for suffix in SUFFIX_NOISE:
            if raw_name.endswith(suffix):
                stripped = raw_name[:-len(suffix)]
                if stripped in index:
                    logger.debug("工具名修复 [去后缀]: %s → %s", raw_name, stripped)
                    return stripped
                # 小写后再试
                if stripped.lower() in lower_map:
                    logger.debug("工具名修复 [去后缀+小写]: %s → %s", raw_name, lower_map[stripped.lower()])
                    return lower_map[stripped.lower()]

        # ----- 策略 4: 驼峰 ↔ 下划线互转 -----
        camel = _snake_to_camel(raw_name)
        if camel in index:
            logger.debug("工具名修复 [驼峰]: %s → %s", raw_name, camel)
            return camel

        snake = _camel_to_snake(raw_name)
        if snake in index:
            logger.debug("工具名修复 [下划线]: %s → %s", raw_name, snake)
            return snake

        # 也试试去掉后缀后的互转
        for suffix in SUFFIX_NOISE:
            if raw_name.endswith(suffix):
                stripped = raw_name[:-len(suffix)]
                camel2 = _snake_to_camel(stripped)
                if camel2 in index:
                    logger.debug("工具名修复 [去后缀→驼峰]: %s → %s", raw_name, camel2)
                    return camel2
                snake2 = _camel_to_snake(stripped)
                if snake2 in index:
                    logger.debug("工具名修复 [去后缀→下划线]: %s → %s", raw_name, snake2)
                    return snake2

        # ----- 策略 5: difflib 模糊匹配 -----
        matches = difflib.get_close_matches(raw_name, index.keys(), n=1, cutoff=0.6)
        if matches:
            logger.debug("工具名修复 [fuzzy]: %s → %s", raw_name, matches[0])
            return matches[0]

        # ----- 全部策略失败 -----
        logger.warning("工具名修复失败: 无法匹配 '%s' (候选: %s)",
                       raw_name, list(index.keys())[:5])
        return None

    # ----------------------------------------------------------------
    # 参数修复
    # ----------------------------------------------------------------

    @staticmethod
    def repair_tool_arguments(raw: Any) -> dict[str, Any]:
        """
        修复 LLM 返回的工具参数

        处理常见的 JSON 格式错误：
        1. 正常 JSON 解析
        2. 修复尾随逗号
        3. 修复单引号
        4. 修复未引号键名
        5. 裸字符串包装
        6. unicode 转义

        Args:
            raw: LLM 返回的原始参数（可能是 dict 或 str）

        Returns:
            dict: 修复后的参数字典

        Raises:
            ValueError: 所有修复策略均失败时抛出
        """
        # 如果已经是 dict，直接返回
        if isinstance(raw, dict):
            return raw

        if not isinstance(raw, str):
            return {"value": str(raw)}

        raw = raw.strip()
        if not raw:
            return {}

        # ----- 策略 1: 直接解析 -----
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # ----- 策略 2: 修复尾随逗号 -----
        try:
            fixed = re.sub(r",\s*([}\]])", r"\1", raw)
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

        # ----- 策略 3: 单引号 → 双引号（同时修复尾随逗号） -----
        try:
            fixed = raw.replace("'", '"')
            # 修复连带的尾随逗号
            fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
            # 处理可能残留的未转义单引号
            fixed = re.sub(r"(?<!\\)'", '"', fixed)
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

        # ----- 策略 4: 修复未引号的键名 -----
        try:
            # 将 {key: value} 中的 key 转为 "key"
            fixed = re.sub(
                r"\{\s*([a-zA-Z_]\w*)\s*:",
                lambda m: '{"' + m.group(1) + '":',
                raw,
            )
            fixed = re.sub(
                r",\s*([a-zA-Z_]\w*)\s*:",
                lambda m: ',"' + m.group(1) + '":',
                fixed,
            )
            return json.loads(fixed)
        except (json.JSONDecodeError, re.error):
            pass

        # ----- 策略 5: 裸字符串包装 -----
        # 如果以上都失败，且字符串不是 JSON 结构，作为 value 包装
        if not raw.startswith("{") and not raw.startswith("["):
            return {"value": raw}

        logger.warning("参数修复失败: %s...", raw[:100])
        raise ValueError(f"无法修复工具参数: {raw[:200]}")

    # ----------------------------------------------------------------
    # 嵌套包装归一化
    # ----------------------------------------------------------------

    @staticmethod
    def _normalize_mcp_arguments(
        arguments: dict[str, Any],
        input_schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        检测并修复嵌套包装的工具参数

        场景：schema 需要 {"code": str, "timeout": int}，
        但 LLM 返回 {"code": {"code": "python"}, "timeout": {"timeout": 30}}。

        Args:
            arguments: 待修复的参数字典
            input_schema: 参数 JSON Schema

        Returns:
            dict: 归一化后的参数字典
        """
        if not input_schema or not arguments:
            return arguments

        properties = input_schema.get("properties", {})
        if not properties:
            return arguments

        result = dict(arguments)
        for key, prop in properties.items():
            if key not in result:
                continue

            val = result[key]
            if not isinstance(val, dict):
                continue

            # 检查是否嵌套包装：{key: {key: actual_value}}
            if key in val and len(val) == 1:
                result[key] = val[key]
                logger.debug("嵌套参数修复: %s 已解包", key)

            # 检查是否嵌套包装：{key: {param_schema_key: actual_value}}
            # 取 schema properties 中第一个匹配的键
            prop_props = prop.get("properties", {}) if isinstance(prop, dict) else {}
            for prop_key in prop_props:
                if prop_key in val and len(val) == 1:
                    result[key] = val[prop_key]
                    logger.debug("嵌套参数修复: %s.%s 已解包", key, prop_key)
                    break

        return result

    # ----------------------------------------------------------------
    # 权限检查
    # ----------------------------------------------------------------

    @staticmethod
    def _check_permission(
        entry: ToolEntry,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> bool:
        """
        执行权限检查

        当前为简单版本：仅记录检查结果，暂不拦截。
        由 check_fn 决定是否允许执行。

        Args:
            entry: 工具条目
            tool_name: 工具名
            arguments: 执行参数

        Returns:
            bool: True 表示允许执行
        """
        if entry.check_fn is None:
            return True

        allowed = entry.check_fn(tool_name, arguments)
        if not allowed:
            logger.warning("权限检查拦截: %s (args=%s)", tool_name, arguments)
        else:
            logger.debug("权限检查通过: %s", tool_name)
        return allowed

    # ----------------------------------------------------------------
    # 进度预览
    # ----------------------------------------------------------------

    def _build_tool_preview(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        status: str = "running",
        result: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        """
        构建工具进度预览信息

        对 delegate_task / memory / todo / 搜索类工具，
        生成人类可读的预览描述。

        Args:
            tool_name: 工具名
            arguments: 执行参数
            status: 状态 (running/done/error)
            result: 执行结果
            error: 错误信息

        Returns:
            dict: 预览信息
        """
        preview = self._generate_preview_text(tool_name, arguments, result)

        return {
            "tool_name": tool_name,
            "args": arguments,
            "preview": preview,
            "status": status,
            "result": result,
        }

    @staticmethod
    def _generate_preview_text(
        tool_name: str,
        arguments: dict[str, Any],
        result: str | None = None,
    ) -> str:
        """
        生成人类可读的预览文本

        Args:
            tool_name: 工具名
            arguments: 参数
            result: 执行结果（可选）

        Returns:
            str: 预览文本
        """
        # 基于工具名的预览模板
        if "search" in tool_name.lower():
            query = arguments.get("query", arguments.get("q", ""))
            return f"🔍 搜索: {query}" if query else f"🔍 执行搜索 ({tool_name})"

        if "memory" in tool_name.lower():
            action = arguments.get("action", "unknown")
            target = arguments.get("target", "")
            return f"🧠 记忆管理: {action} [{target}]"

        if "delegate" in tool_name.lower():
            task = str(arguments.get("task", arguments.get("prompt", "")))[:80]
            return f"🤖 委派任务: {task}..."

        if "todo" in tool_name.lower():
            action = arguments.get("action", "")
            content = str(arguments.get("content", ""))[:60]
            return f"📋 待办: {action} {content}"

        if "weather" in tool_name.lower():
            location = arguments.get("location", arguments.get("city", "未知"))
            return f"🌤️  查询天气: {location}"

        if "code" in tool_name.lower() or "execute" in tool_name.lower():
            lang = arguments.get("language", arguments.get("lang", ""))
            return f"💻 执行代码 ({lang})"

        # 通用预览
        args_summary = ", ".join(
            f"{k}={str(v)[:30]}" for k, v in arguments.items()
        )[:120]
        return f"🛠️  {tool_name}({args_summary})"

    # ----------------------------------------------------------------
    # 单工具调用执行
    # ----------------------------------------------------------------

    async def execute_single_tool_call(
        self,
        tool_call: dict[str, Any],
    ) -> dict[str, Any]:
        """
        执行单个工具调用（含修复链）

        完整管道：
        1. 工具名模糊修复
        2. 参数 JSON 修复
        3. 嵌套包装归一化
        4. 权限检查（日志）
        5. 执行
        6. 预览回调

        Args:
            tool_call: LLM 返回的 tool_call，含 name/arguments/id

        Returns:
            dict: {
                "tool_call_id": str,
                "tool_name": str,        # 修复后的名称
                "original_name": str,    # 原始名称
                "result": str,
                "error": str | None,
                "repaired": bool,        # 名称是否被修复
            }
        """
        raw_name = tool_call.get("name", "")
        raw_args = tool_call.get("arguments", "{}")
        tool_call_id = tool_call.get("id", "")

        # ---------- 工具名修复 ----------
        repaired_name = self._repair_tool_name(raw_name)
        is_repaired = repaired_name is not None and repaired_name != raw_name

        if repaired_name is None:
            error_msg = f"未找到工具 '{raw_name}'"
            logger.warning(error_msg)
            result_data = {
                "tool_call_id": tool_call_id,
                "tool_name": raw_name,
                "original_name": raw_name,
                "result": f"错误: {error_msg}",
                "error": error_msg,
                "repaired": False,
            }
            # 预览回调
            self._push_progress(raw_name, {}, "error", error=error_msg)
            return result_data

        # ---------- 参数修复 ----------
        entry = self.registry.get_tool(repaired_name)
        if entry is None:
            return {
                "tool_call_id": tool_call_id,
                "tool_name": repaired_name,
                "original_name": raw_name,
                "result": f"错误: 注册中心异常: {repaired_name}",
                "error": "registry_inconsistency",
                "repaired": is_repaired,
            }

        try:
            arguments = self.repair_tool_arguments(raw_args)
            arguments = self._normalize_mcp_arguments(arguments, entry.schema)
        except ValueError as e:
            error_msg = f"参数解析失败: {e}"
            logger.warning(error_msg)
            self._push_progress(repaired_name, {}, "error", error=error_msg)
            return {
                "tool_call_id": tool_call_id,
                "tool_name": repaired_name,
                "original_name": raw_name,
                "result": f"错误: {error_msg}",
                "error": error_msg,
                "repaired": is_repaired,
            }

        # ---------- 权限检查 ----------
        allowed = self._check_permission(entry, repaired_name, arguments)
        if not allowed:
            error_msg = f"权限不足: {repaired_name}"
            self._push_progress(repaired_name, arguments, "error", error=error_msg)
            return {
                "tool_call_id": tool_call_id,
                "tool_name": repaired_name,
                "original_name": raw_name,
                "result": f"错误: {error_msg}",
                "error": error_msg,
                "repaired": is_repaired,
            }

        # ---------- 预览（执行前） ----------
        self._push_progress(repaired_name, arguments, "running")

        # ---------- 执行 ----------
        try:
            if entry.is_async:
                result = await entry.handler(**arguments)
            else:
                result = entry.handler(**arguments)

            result_str = str(result) if result is not None else ""

            self._push_progress(repaired_name, arguments, "done", result=result_str)

            return {
                "tool_call_id": tool_call_id,
                "tool_name": repaired_name,
                "original_name": raw_name,
                "result": result_str,
                "error": None,
                "repaired": is_repaired,
            }

        except Exception as e:
            error_msg = f"执行异常 ({repaired_name}): {e!s}"
            logger.exception("工具执行异常: %s", repaired_name)
            self._push_progress(repaired_name, arguments, "error", error=error_msg)
            return {
                "tool_call_id": tool_call_id,
                "tool_name": repaired_name,
                "original_name": raw_name,
                "result": f"错误: {error_msg}",
                "error": error_msg,
                "repaired": is_repaired,
            }

    # ----------------------------------------------------------------
    # 批量执行
    # ----------------------------------------------------------------

    async def execute_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        批量执行工具调用，结果追加到 messages

        Args:
            tool_calls: LLM 返回的 tool_calls 列表
            messages: 消息列表（会被修改，追加 tool 结果）

        Returns:
            list[dict]: 每个 tool_call 的执行结果列表
        """
        results = []
        for tc in tool_calls:
            result = await self.execute_single_tool_call(tc)
            results.append(result)

            # 结果追加到 messages
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id", ""),
                "content": result["result"],
            })

        return results

    # ----------------------------------------------------------------
    # 内部
    # ----------------------------------------------------------------

    def _push_progress(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        status: str = "running",
        result: str | None = None,
        error: str | None = None,
    ) -> None:
        """
        推送进度回调

        对 SILENT_TOOLS 中的工具不推送。

        Args:
            tool_name: 工具名
            arguments: 参数
            status: 状态
            result: 结果
            error: 错误
        """
        if not self.progress_callback:
            return
        if tool_name in self.SILENT_TOOLS:
            return

        preview_data = self._build_tool_preview(
            tool_name=tool_name,
            arguments=arguments,
            status=status,
            result=result,
            error=error,
        )
        self.progress_callback(preview_data)
