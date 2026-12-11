"""r11l 参考求解器的结构性修复回归。

对应 solve_r11l_v7.py 空转 25 小时的两个可单测缺陷：
  ① 硬编码「两个拾取物」→ 第 6 关（需 3 个）恒规划失败
  ④ 无全局 deadline → 规划失败即死循环

②（单跳→A* 多步）与 ③（重试固定种子）依赖真实环境，由脚本自身的
端到端运行覆盖（实测 106 步 WIN），不在单测范围。
"""

from __future__ import annotations

import importlib.util
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "arc_r11l_solve.py"


def _load_module():
    """脚本不在包内，按路径加载。

    ``scripts/`` 在 .gitignore 里，新克隆的仓库没有这个文件；缺文件或缺
    ARC 依赖都跳过，不能让本测试在干净环境里报错。
    """
    if not _SCRIPT.exists():
        pytest.skip(f"脚本不存在（scripts/ 未纳入版本控制）：{_SCRIPT}")
    spec = importlib.util.spec_from_file_location("arc_r11l_solve", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:  # 未装 ARC-AGI-3
        pytest.skip(f"缺少 ARC 依赖：{exc}")
    return module


class _Sprite:
    """最小替身：只需要 pixels，供 colors() 读取。"""

    def __init__(self, *color_values: int) -> None:
        self.pixels = np.array([list(color_values)], dtype=int)


class TestMinimalPickupSubset:
    def test_finds_three_element_subset(self):
        """v7 的死因：第 6 关目标需要 3 个拾取物，只枚举两两组合恒返回 None。"""
        mod = _load_module()
        pickups = [_Sprite(8), _Sprite(14), _Sprite(9), _Sprite(6),
                   _Sprite(10), _Sprite(13), _Sprite(12), _Sprite(15), _Sprite(11)]
        got = mod.minimal_pickup_subset(pickups, {6, 10, 11})
        assert got is not None, "全枚举必须能找到 3 元子集"
        union = set()
        for s in got:
            union |= mod.colors(s)
        assert union == {6, 10, 11}
        assert len(got) == 3

    def test_v7_pair_only_would_fail_here(self):
        """把 v7 的两两枚举原样跑一遍，证明它在同一输入上必然失败。"""
        mod = _load_module()
        pickups = [_Sprite(8), _Sprite(14), _Sprite(9), _Sprite(6),
                   _Sprite(10), _Sprite(13), _Sprite(12), _Sprite(15), _Sprite(11)]
        wanted = {6, 10, 11}
        pair_hit = any(
            mod.colors(pickups[i]) | mod.colors(pickups[j]) == wanted
            for i, j in combinations(range(len(pickups)), 2)
        )
        assert not pair_hit, "两两组合本就凑不出三色目标——这正是 v7 的死因"

    def test_prefers_minimal_subset(self):
        mod = _load_module()
        pickups = [_Sprite(8, 9), _Sprite(8), _Sprite(9)]
        assert len(mod.minimal_pickup_subset(pickups, {8, 9})) == 1

    def test_returns_none_when_unreachable(self):
        """凑不出就明确返回 None，让调用方立即报错而不是继续空转。"""
        mod = _load_module()
        assert mod.minimal_pickup_subset([_Sprite(1), _Sprite(2)], {7}) is None


class TestDeadline:
    def test_raises_after_budget(self):
        mod = _load_module()
        d = mod.Deadline(0.01)
        time.sleep(0.02)
        with pytest.raises(TimeoutError, match="超出全局预算"):
            d.check("测试")

    def test_silent_within_budget(self):
        mod = _load_module()
        d = mod.Deadline(60)
        d.check("测试")
        assert d.left() > 0
