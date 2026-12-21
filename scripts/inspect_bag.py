"""ROS1 bag 점검: 토픽/타입/메시지 정의 내장 여부와 첫 메시지 역직렬화 가능 여부.

ROS 설치 없이 rosbags만 사용. bag connection 헤더에 내장된 msgdef를 typestore에 등록해
커스텀 메시지(can_msgs, decision_msgs, vdcl_v2x, acu_new_ioniqw_msgs ...)까지 읽는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore


def build_typestore(reader: Reader):
    """bag 내장 msgdef를 모두 등록한 typestore 반환."""
    store = get_typestore(Stores.ROS1_NOETIC)
    add: dict = {}
    for conn in reader.connections:
        msgdef = conn.msgdef
        # rosbags >= 0.10: MessageDefinition(format, data) 객체 / 구버전: str
        text = getattr(msgdef, "data", msgdef)
        if not text:
            continue
        try:
            add.update(get_types_from_msg(text, conn.msgtype))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] msgdef parse fail {conn.msgtype}: {exc}", file=sys.stderr)
    store.register(add)
    return store, sorted(add)


def flatten(obj, prefix: str = "", out: dict | None = None, max_list: int = 8) -> dict:
    """메시지를 평탄 dict로. 배열은 길이와 앞부분만 기록(점검용)."""
    import numpy as np

    if out is None:
        out = {}
    if hasattr(obj, "__dataclass_fields__"):
        for name in obj.__dataclass_fields__:
            if name == "__msgtype__":
                continue
            flatten(getattr(obj, name), f"{prefix}{name}.", out, max_list)
    elif isinstance(obj, np.ndarray):
        out[prefix[:-1]] = f"ndarray{obj.shape} {obj.dtype} head={obj.ravel()[:max_list].tolist()}"
    elif isinstance(obj, (list, tuple)):
        out[prefix[:-1]] = f"list[{len(obj)}]" + (
            f" first={json.dumps(flatten(obj[0]), ensure_ascii=False, default=str)[:200]}" if obj and hasattr(obj[0], "__dataclass_fields__") else f" head={list(obj[:max_list])}"
        )
    elif isinstance(obj, bytes):
        out[prefix[:-1]] = f"bytes[{len(obj)}]"
    else:
        out[prefix[:-1]] = obj
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="점검 결과 JSON 경로")
    args = ap.parse_args()

    with Reader(args.bag) as reader:
        store, registered = build_typestore(reader)
        print(f"bag: {args.bag.name}  duration={reader.duration/1e9:.1f}s  msgs={reader.message_count}")
        print(f"registered custom types from bag: {len(registered)}")

        report = {}
        first_seen: dict[str, bool] = defaultdict(bool)
        conns = sorted(reader.connections, key=lambda c: c.topic)
        for conn in conns:
            report[conn.topic] = {
                "msgtype": conn.msgtype,
                "msgcount": conn.msgcount,
                "has_msgdef": bool(conn.msgdef),
                "deserialize": None,
                "fields": None,
            }
        for conn, ts, raw in reader.messages():
            if first_seen[conn.topic]:
                if all(first_seen[c.topic] for c in conns):
                    break
                continue
            first_seen[conn.topic] = True
            try:
                msg = store.deserialize_ros1(raw, conn.msgtype)
                report[conn.topic]["deserialize"] = "ok"
                report[conn.topic]["fields"] = flatten(msg)
            except Exception as exc:  # noqa: BLE001
                report[conn.topic]["deserialize"] = f"FAIL: {type(exc).__name__}: {exc}"

    for topic, info in report.items():
        status = info["deserialize"] or "no message"
        print(f"{topic:40s} {info['msgcount']:>8d}  {info['msgtype']:45s} msgdef={info['has_msgdef']}  {status}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
