"""ROS1 bag → 토픽별 parquet / 이미지 / 포인트클라우드 npz 재추출.

- ROS 설치 불필요 (rosbags). bag 내장 msgdef로 커스텀 타입 등록.
- 일반 메시지: 평탄화해 parquet (배열은 list 컬럼, 길이 가변 가능)
- list[dataclass] (target_array, tf.transforms): 원소마다 한 행으로 전개 (`_idx` 컬럼)
- CompressedImage: <topic>/<bagtime_ns>.jpg
- PointCloud2: 큰 토픽(velodyne, ibeo)은 <topic>/<bagtime_ns>.npz (xyz[+intensity] float32),
  작은 토픽(route_manager_*)은 parquet list 컬럼
- 역직렬화 실패(예: pim_rx 비UTF-8 문자열): raw bytes 컬럼으로 보존 → 별도 디코딩

사용: python scripts/extract_bag.py data/raw/xxx.bag data/extracted [--topics /a /b] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

BIG_CLOUD_TOPICS = {"/velodyne_pointcloud", "/ibeo_pointcloud"}
FLUSH_ROWS = 50_000


def build_typestore(reader: Reader):
    store = get_typestore(Stores.ROS1_NOETIC)
    add: dict = {}
    for conn in reader.connections:
        text = getattr(conn.msgdef, "data", conn.msgdef)
        if text:
            try:
                add.update(get_types_from_msg(text, conn.msgtype))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] msgdef parse fail {conn.msgtype}: {exc}", file=sys.stderr)
    store.register(add)
    return store


def is_dc(obj) -> bool:
    return hasattr(obj, "__dataclass_fields__")


def flatten(obj, prefix: str, out: dict) -> None:
    """dataclass → 평탄 dict. list[dataclass]는 여기서 처리하지 않음(explode 대상)."""
    for name in obj.__dataclass_fields__:
        if name == "__msgtype__":
            continue
        val = getattr(obj, name)
        key = f"{prefix}{name}"
        if is_dc(val):
            flatten(val, key + ".", out)
        elif isinstance(val, np.ndarray):
            out[key] = val.tolist()
        elif isinstance(val, (list, tuple)):
            if val and is_dc(val[0]):
                out[key] = ("__explode__", val)
            else:
                out[key] = list(val)
        elif isinstance(val, bytes):
            out[key] = val
        else:
            out[key] = val


def msg_to_rows(msg, bag_ns: int) -> list[dict]:
    base: dict = {"bag_ns": bag_ns}
    flatten(msg, "", base)
    explode = [(k, v[1]) for k, v in base.items() if isinstance(v, tuple) and v and v[0] == "__explode__"]
    for k, _ in explode:
        base.pop(k)
    if not explode:
        return [base]
    rows: list[dict] = []
    # 하나의 explode 리스트만 가정 (target_array, transforms). 여러 개면 첫 번째만 전개하고 나머지는 JSON.
    k0, lst = explode[0]
    for k, lst_other in explode[1:]:
        base[k] = json.dumps([_dc_to_plain(x) for x in lst_other], ensure_ascii=False, default=str)
    if not lst:
        row = dict(base)
        row["_idx"] = -1
        return [row]
    for i, item in enumerate(lst):
        row = dict(base)
        row["_idx"] = i
        sub: dict = {}
        flatten(item, k0 + ".", sub)
        for sk, sv in sub.items():
            if isinstance(sv, tuple):
                sv = json.dumps([_dc_to_plain(x) for x in sv[1]], ensure_ascii=False, default=str)
            row[sk] = sv
        rows.append(row)
    return rows


def _dc_to_plain(obj):
    d: dict = {}
    flatten(obj, "", d)
    return {k: (json.dumps([_dc_to_plain(x) for x in v[1]], default=str) if isinstance(v, tuple) else v) for k, v in d.items()}


def pointcloud_to_xyz(msg) -> tuple[np.ndarray, list[str]]:
    """PointCloud2 → (N, F) float32. fields 순서 그대로 (x, y, z, intensity ...)."""
    dtype_map = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    names, formats, offsets = [], [], []
    for f in msg.fields:
        names.append(f.name)
        formats.append(dtype_map[f.datatype])
        offsets.append(f.offset)
    dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})
    buf = np.frombuffer(bytes(msg.data), dtype=dt, count=msg.width * msg.height)
    arr = np.stack([buf[n].astype(np.float32) for n in names], axis=1)
    return arr, names


class TopicWriter:
    def __init__(self, out_dir: Path, topic: str):
        self.name = topic.strip("/").replace("/", "_")
        self.path = out_dir / f"{self.name}.parquet"
        self.rows: list[dict] = []
        self.writer: pq.ParquetWriter | None = None
        self.schema: pa.Schema | None = None
        self.n = 0

    def add(self, rows: list[dict]) -> None:
        self.rows.extend(rows)
        if len(self.rows) >= FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        cols: dict[str, list] = defaultdict(list)
        keys: list[str] = []
        for r in self.rows:
            for k in r:
                if k not in cols:
                    keys.append(k)
                    cols[k] = []
        for r in self.rows:
            for k in keys:
                cols[k].append(r.get(k))
        table = pa.table({k: _to_array(cols[k]) for k in keys})
        if self.writer is None:
            self.schema = table.schema
            self.writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        else:
            table = table.select(self.schema.names) if set(table.schema.names) == set(self.schema.names) else _align(table, self.schema)
            table = table.cast(self.schema)
        self.writer.write_table(table)
        self.n += len(self.rows)
        self.rows = []

    def close(self) -> None:
        self.flush()
        if self.writer:
            self.writer.close()


def _to_array(values: list):
    try:
        return pa.array(values)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
        return pa.array([json.dumps(v, default=str) if v is not None else None for v in values])


def _align(table: pa.Table, schema: pa.Schema) -> pa.Table:
    cols = []
    for field in schema:
        if field.name in table.schema.names:
            cols.append(table[field.name])
        else:
            cols.append(pa.nulls(table.num_rows, type=field.type))
    return pa.table(dict(zip(schema.names, cols)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--topics", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="토픽당 최대 메시지 수(테스트용)")
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--skip-clouds", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    writers: dict[str, TopicWriter] = {}
    counts: dict[str, int] = defaultdict(int)
    fails: dict[str, int] = defaultdict(int)
    t0 = time.time()

    with Reader(args.bag) as reader:
        store = build_typestore(reader)
        conns = [c for c in reader.connections if not args.topics or c.topic in args.topics]
        total = sum(c.msgcount for c in conns)
        print(f"extracting {len(conns)} topics, {total} msgs → {args.out}")
        done = 0
        for conn, ts, raw in reader.messages(connections=conns):
            topic = conn.topic
            if args.limit and counts[topic] >= args.limit:
                continue
            counts[topic] += 1
            done += 1
            if done % 100_000 == 0:
                print(f"  {done}/{total} ({100*done/total:.1f}%) {time.time()-t0:.0f}s", flush=True)
            if topic not in writers:
                writers[topic] = TopicWriter(args.out, topic)
            w = writers[topic]
            try:
                msg = store.deserialize_ros1(raw, conn.msgtype)
            except Exception as exc:  # noqa: BLE001
                fails[topic] += 1
                w.add([{"bag_ns": ts, "raw": raw, "error": f"{type(exc).__name__}: {exc}"[:200]}])
                continue

            mtype = conn.msgtype
            if mtype == "sensor_msgs/msg/CompressedImage":
                if args.skip_images:
                    continue
                d = args.out / w.name
                d.mkdir(exist_ok=True)
                (d / f"{ts}.jpg").write_bytes(bytes(msg.data))
                w.add([{"bag_ns": ts, "stamp_sec": msg.header.stamp.sec, "stamp_nsec": msg.header.stamp.nanosec,
                        "format": msg.format, "nbytes": len(msg.data), "file": f"{w.name}/{ts}.jpg"}])
            elif mtype == "sensor_msgs/msg/PointCloud2":
                arr, names = pointcloud_to_xyz(msg)
                row = {"bag_ns": ts, "stamp_sec": msg.header.stamp.sec, "stamp_nsec": msg.header.stamp.nanosec,
                       "frame_id": msg.header.frame_id, "n_points": int(arr.shape[0]), "fields": names}
                if topic in BIG_CLOUD_TOPICS:
                    if args.skip_clouds:
                        continue
                    d = args.out / w.name
                    d.mkdir(exist_ok=True)
                    np.savez_compressed(d / f"{ts}.npz", points=arr, fields=np.array(names))
                    row["file"] = f"{w.name}/{ts}.npz"
                else:
                    for i, n in enumerate(names):
                        row[n] = arr[:, i].tolist()
                w.add([row])
            else:
                w.add(msg_to_rows(msg, ts))

    for w in writers.values():
        w.close()
    summary = {t: {"rows": writers[t].n, "msgs": counts[t], "deser_fail": fails.get(t, 0), "file": writers[t].path.name}
               for t in writers}
    (args.out / "_extract_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s")
    for t, s in sorted(summary.items()):
        print(f"  {t:40s} rows={s['rows']:>9d} fail={s['deser_fail']}")


if __name__ == "__main__":
    main()
