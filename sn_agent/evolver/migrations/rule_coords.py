#!/usr/bin/env python
"""把存量规则的坏 coord 重定位到归一化后的 task_type。

背景：deployer 的 coord 兜底曾把 target_hint 直接当 task_type，而 target_hint 对
错误型弱点就是错误签名本身，造出 'tool:write_stdin:process exited with code -9'、
'error:CancelledError: ' 这类永远匹配不上的 coord——规则等于投递到不存在的地址。
兜底已在 deployer._recipe_coords 修好，但只对**新部署**生效，存量仍需迁移。

幂等：已归一化的 coord 不会再动，重复执行结果不变。

用法：
    python -m sn_agent.evolver.migrations.rule_coords            # 干跑，只报告
    python -m sn_agent.evolver.migrations.rule_coords --apply    # 写入（先备份）
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from sn_agent.eval.taxonomy import normalize


def needs_migration(task_type: str) -> bool:
    """通配与 phase coord 不是 taxonomy，跳过；其余以归一化结果为准。"""
    if task_type == "*" or task_type.startswith("phase:"):
        return False
    return normalize(task_type) != task_type


def migrate_file(path: Path, *, apply: bool) -> list[tuple[str, str, str]]:
    """返回 [(旧 coord, 新 coord, chunk_id)]。apply=False 时不落盘。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    recipes = data.get("recipes", [])
    changes: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    kept: list[dict] = []
    dropped = 0  # 因目标已存在同 chunk 而丢弃的重复项

    # 先登记未迁移条目的键，迁移项撞上它们时让位（保留原有状态与计数）
    for r in recipes:
        if not needs_migration(str(r.get("coord", ["", ""])[0])):
            seen.add((r["coord"][0], r["coord"][1], r.get("chunk_id", "")))

    for r in recipes:
        coord = r.get("coord", ["", ""])
        old = str(coord[0])
        if not needs_migration(old):
            kept.append(r)
            continue
        new = normalize(old)
        key = (new, coord[1], r.get("chunk_id", ""))
        if key in seen:
            print(f"    丢弃重复（目标已有同 chunk）：{r.get('chunk_id')}")
            dropped += 1
            continue
        seen.add(key)
        r["coord"] = [new, coord[1]]
        kept.append(r)
        changes.append((old, new, r.get("chunk_id", "")))

    # dropped 也要触发写盘：只丢重复项时 changes 为空，若按 changes 判断就永远
    # 写不回去，那条坏 coord 会留在文件里、每次执行都重复报告（破坏幂等）。
    if (changes or dropped) and apply:
        shutil.copy2(path, path.with_suffix(path.suffix + ".pre-coord-migration"))
        data["recipes"] = kept
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return changes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--apply", action="store_true", help="实际写入（默认只干跑报告）")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    from sn_agent.evolver.deployer import channel_version

    # 只动当前 stable。历史发布包是不可变的部署记录，回滚时应拿到当时的原样，
    # 不该被回填改写；它们也不参与注入。
    version = channel_version(data_dir, "stable")
    if not version:
        print("读不到 stable 版本，无法确定迁移目标")
        return 1
    targets = [
        p for p in (
            data_dir / "evolver" / "release_bundles" / version / "recipes.json",
            data_dir / "evolver" / "rule_metrics" / f"{version}.json",
        ) if p.exists()
    ]
    if not targets:
        print(f"stable={version}，但既无 recipes.json 也无 rule_metrics 存档")
        return 1
    print(f"stable 版本：{version}")

    total = 0
    for path in targets:
        try:
            changes = migrate_file(path, apply=args.apply)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  跳过 {path}（读取失败：{exc}）")
            continue
        if not changes:
            continue
        total += len(changes)
        print(f"\n{path}  ({len(changes)} 条)")
        for old, new, cid in changes:
            print(f"    {old[:48]:<48} → {new:<8} {cid[:36]}")

    if total == 0:
        print("没有需要迁移的 coord。")
    elif args.apply:
        print(f"\n已迁移 {total} 条，原文件备份为 *.pre-coord-migration")
    else:
        print(f"\n干跑：共 {total} 条待迁移。加 --apply 实际写入。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
