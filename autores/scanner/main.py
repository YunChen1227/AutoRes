"""
Scanner 主循环（进程 A，design.md §5.5）。

每轮：发现待处理目录 → 逐个解析入库 → 成功写 ingest_log；失败跳过、下轮重试。
单节点 SQLite、无跨表事务依赖，靠 run_id 主键幂等去重。
"""
from __future__ import annotations

import os
import time

from autores.config import get_config
from autores.common.logging import setup_logging, get_logger
from autores.db import client as dbc
from autores.db import schema
from autores.db.client import DuplicateRunError
from autores.scanner import discovery
from autores.scanner.parser import parse_run_dir, ParseError

log = get_logger("scanner")


def ingest_dir(db, root: str, dir_name: str) -> bool:
    """
    解析并入库单个目录。返回 True 表示已入库（或已存在），False 表示失败。
    """
    dir_path = os.path.join(root, dir_name)
    try:
        doc = parse_run_dir(dir_path)
    except ParseError as e:
        log.warning("解析失败，跳过（下轮重试）", extra={"fields": {"dir": dir_name, "error": str(e)}})
        return False

    is_profile = doc.get("benchmark_kind") == schema.PROFILE_KIND
    try:
        if is_profile:
            db.insert_profile_run(doc)
        else:
            db.insert_run(doc, kind=doc.get("benchmark_kind"))
    except DuplicateRunError:
        # 崩溃边界（§6.2）：表已写、ingest_log 没写。视为已入库，补写台账。
        log.info("记录已存在，补写台账", extra={"fields": {"dir": dir_name}})
        db.mark_ingested(dir_name, doc["_id"])
        return True
    except Exception as e:  # noqa: BLE001 —— 其余异常（磁盘等）也跳过、下轮重试
        log.error("入库失败，跳过（下轮重试）", extra={"fields": {"dir": dir_name, "error": str(e)}})
        return False

    db.mark_ingested(dir_name, doc["_id"])
    detail = ({"profiler": doc["profiler"], "problems": doc["problem_count"]} if is_profile
              else {"metrics": len(doc["metrics"])})
    log.info("入库成功", extra={"fields": {
        "dir": dir_name, "kind": doc.get("benchmark_kind"), **detail,
    }})
    return True


def scan_once(db, root: str, pattern: str) -> tuple[int, int, int]:
    """扫描一轮。返回 (待处理数, 成功数, 失败数)。"""
    pending = discovery.find_pending(db, root, pattern)
    ok = fail = 0
    for dir_name in pending:
        if ingest_dir(db, root, dir_name):
            ok += 1
        else:
            fail += 1
    if pending:
        log.info("本轮扫描完成", extra={"fields": {"pending": len(pending), "ok": ok, "fail": fail}})
    return len(pending), ok, fail


def run() -> None:
    setup_logging()
    cfg = get_config()
    db = dbc.connect(cfg.database)
    root = cfg.scanner.benchmark_root
    pattern = cfg.scanner.dir_pattern
    interval = cfg.scanner.interval_seconds

    log.info("Scanner 启动", extra={"fields": {"root": root, "interval": interval}})
    while True:
        try:
            scan_once(db, root, pattern)
        except Exception as e:  # noqa: BLE001 —— 单轮异常不退出进程
            log.error("扫描轮异常", extra={"fields": {"error": str(e)}})
        time.sleep(interval)


if __name__ == "__main__":
    run()
