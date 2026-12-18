#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扫描输入目录下全部 PDF/指定后缀文件，生成主索引并均分成 N 份。

用法：
  # 扫目录 + 按篇数均分（旧行为）
  python build_pdf_index.py \\
    --input  /NAS_TYSK/02Data/大模型三水论文/20261102提供 \\
    --output /NAS_TYSK/02Data/大模型三水论文/20261102提供/pdf_index_1102 \\
    --shards 3

  # 已有 all_pdfs.tsv：按文件大小重切分（不必重扫 PDF）
  # --balance bytes 后默认把每片再按体积从小到大排序，避免 MinerU 队首全是巨本
  python build_pdf_index.py \\
    --from-index /NAS_TYSK/02Data/大模型三水论文/20261102提供/pdf_index_1103/all_pdfs.tsv \\
    --output /NAS_TYSK/02Data/大模型三水论文/20261102提供/pdf_index_1104 \\
    --shards 5 \\
    --balance bytes \\
    --shard-order small-first

  # ≥10MiB 进 large_ge_10m.tsv，其余按 bytes 均分 10 片
  python build_pdf_index.py \\
    --input  /NAS_TYSK/02Data/大模型三水论文/20261120提供 \\
    --output /NAS_TYSK/02Data/大模型三水论文/20261120提供/pdf_index_1122_main10_large10m \\
    --shards 10 \\
    --large-bytes 10485760

  # <10MiB 均分 9 片 + ≥10MiB 再均分 2 片（共 11 卡）
  python build_pdf_index.py \\
    --input  /NAS_TYSK/02Data/大模型三水论文/20261216提供 \\
    --output /NAS_TYSK/02Data/大模型三水论文/20261216提供/pdf_index_1218_main9_large2_10m \\
    --shards 9 \\
    --large-bytes 10485760 \\
    --large-shards 2

  # Tx1.1 文本单独索引（rel_path 相对论文根）
  python build_pdf_index.py \\
    --input  /NAS_TYSK/02Data/大模型三水论文/20261120提供/中文/Tx1.1 \\
    --rel-root /NAS_TYSK/02Data/大模型三水论文/20261120提供 \\
    --output /NAS_TYSK/02Data/大模型三水论文/20261120提供/pdf_index_1122_main10_large10m \\
    --shards 1 \\
    --ext .txt \\
    --master-name all_txts.tsv

输出（自动创建 --output 目录）：
  all_pdfs.tsv          全量索引（可用 --master-name 改名）
  large_ge_10m.tsv      可选：--large-bytes 剥离出的大文件全量（升序）
  large_ge_10m_00.tsv…  可选：--large-shards>1 时大文件再均分
  shard_00.tsv ...      N 个主分片（--shards 1 时仅写全量索引）
  shards_manifest.tsv   分片清单（含 main + large）

索引列（TAB）：rel_path  bytes  mtime_ns  batch  lang  doc_id
索引一台建好即可复用；各机 MinerU：
  python mineru_local_multi_gpu.py \\
    --input <本机论文根目录> --file-list <共享>/shard_00.tsv --output ...
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path
from typing import Iterable, Iterator

INDEX_FIELDS = ("rel_path", "bytes", "mtime_ns", "batch", "lang", "doc_id")


def normalize_rel(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./")


def normalize_ext(ext: str) -> str:
    e = ext.strip().lower()
    if not e:
        raise ValueError("empty --ext")
    return e if e.startswith(".") else f".{e}"


def infer_batch_lang(rel: str) -> tuple[str, str]:
    parts = normalize_rel(rel).split("/")
    for i, p in enumerate(parts):
        if p in ("中文", "英文") and i + 1 < len(parts):
            return parts[i + 1], ("zh" if p == "中文" else "en")
        if p in (
            "Zw1.1", "HbA1.1", "OpA1.1", "Fx1.1", "Hy1.1", "Tx1.1", "Zw2.1",
            "HbA2-4.1", "OpA2-4.1", "Sc1.1", "Xw1.1", "Fx2.1", "HbA5-6.1", "OpA5-6.1",
        ):
            return p, ("zh" if p.startswith(("Zw", "Fx", "Hy", "Tx", "Sc", "Xw")) else "en")
    return "unknown", "unknown"


def row_bytes(row: dict[str, str]) -> int:
    try:
        return max(0, int(row.get("bytes") or 0))
    except ValueError:
        return 0


def row_from_file(path: Path, root: Path) -> dict[str, str]:
    rel = normalize_rel(str(path.relative_to(root)))
    batch, lang = infer_batch_lang(rel)
    try:
        st = path.stat()
        size = str(st.st_size)
        mtime_ns = str(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    except OSError:
        size, mtime_ns = "0", "0"
    return {
        "rel_path": rel,
        "bytes": size,
        "mtime_ns": mtime_ns,
        "batch": batch,
        "lang": lang,
        "doc_id": path.stem,
    }


# 兼容旧名
row_from_pdf = row_from_file


def write_index(path: Path, rows: Iterable[dict[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in INDEX_FIELDS})
            n += 1
    return n


def iter_index_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        first = f.readline()
        if not first:
            return
        if first.split("\t", 1)[0].strip() == "rel_path":
            f.seek(0)
            for row in csv.DictReader(f, delimiter="\t"):
                rel = normalize_rel(row.get("rel_path", ""))
                if not rel or rel.startswith("#"):
                    continue
                yield {
                    "rel_path": rel,
                    "bytes": row.get("bytes", "0") or "0",
                    "mtime_ns": row.get("mtime_ns", "0") or "0",
                    "batch": row.get("batch", "") or "",
                    "lang": row.get("lang", "") or "",
                    "doc_id": row.get("doc_id", "") or Path(rel).stem,
                }
            return

        def emit(line: str) -> dict[str, str] | None:
            line = line.strip()
            if not line or line.startswith("#"):
                return None
            rel = normalize_rel(line.split("\t")[0])
            # 旧版单列路径列表：允许任意后缀（含 .pdf / .txt）
            if not rel:
                return None
            batch, lang = infer_batch_lang(rel)
            return {
                "rel_path": rel,
                "bytes": "0",
                "mtime_ns": "0",
                "batch": batch,
                "lang": lang,
                "doc_id": Path(rel).stem,
            }

        row0 = emit(first)
        if row0:
            yield row0
        for line in f:
            row = emit(line)
            if row:
                yield row


def load_pdf_paths(
    file_list: Path,
    root: Path,
    *,
    check_exists: bool = False,
    progress_every: int = 100_000,
    progress_fn=None,
) -> tuple[list[Path], list[str]]:
    """供 mineru_local_multi_gpu 等调用：返回 (PDF 路径, 非法/缺失 rel_path)。

    默认不做逐文件 is_file（NAS 上对百万级路径极慢），只做安全路径拼接。
    需要强校验时传 check_exists=True。
    """
    root = root.resolve()
    out: list[Path] = []
    missing: list[str] = []
    seen: set[str] = set()
    n = 0
    for row in iter_index_rows(file_list):
        rel = row["rel_path"]
        if rel in seen:
            continue
        seen.add(rel)
        parts = Path(normalize_rel(rel)).parts
        if not parts or any(p == ".." for p in parts):
            missing.append(rel)
            continue
        pdf = root.joinpath(*parts)
        if check_exists and not pdf.is_file():
            missing.append(rel)
            continue
        out.append(pdf)
        n += 1
        if progress_every and progress_fn and n % progress_every == 0:
            progress_fn(n)
    return out, missing


def load_index_rows(index_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in iter_index_rows(index_path):
        rel = row["rel_path"]
        if rel in seen:
            continue
        seen.add(rel)
        rows.append(row)
    return rows


def sort_shard_rows(
    rows: list[dict[str, str]],
    shard_order: str,
) -> list[dict[str, str]]:
    """分片写入前的排序。small-first 避免 FIFO 消费时队首全是巨本。"""
    if shard_order == "as-is":
        return list(rows)
    if shard_order == "small-first":
        return sorted(rows, key=lambda r: (row_bytes(r), r.get("rel_path", "")))
    if shard_order == "large-first":
        return sorted(rows, key=lambda r: (-row_bytes(r), r.get("rel_path", "")))
    raise ValueError(f"unknown shard_order: {shard_order}")


def split_rows(
    rows: list[dict[str, str]],
    shards: int,
    balance: str,
) -> list[list[dict[str, str]]]:
    if shards < 1:
        raise ValueError("shards must be >= 1")
    if shards == 1:
        return [list(rows)]

    if balance == "count":
        n = len(rows)
        base, rem = divmod(n, shards)
        out: list[list[dict[str, str]]] = []
        start = 0
        for i in range(shards):
            size = base + (1 if i < rem else 0)
            out.append(rows[start:start + size])
            start += size
        return out

    if balance != "bytes":
        raise ValueError(f"unknown balance mode: {balance}")

    # 大文件优先 + 贪心放进当前累计 bytes 最小的桶，体积更均衡。
    # 注意：分配顺序是大→小，写入前需再用 shard_order 重排，否则队首全是巨本。
    buckets: list[list[dict[str, str]]] = [[] for _ in range(shards)]
    loads = [0] * shards
    ordered = sorted(rows, key=row_bytes, reverse=True)
    for i, row in enumerate(ordered):
        j = loads.index(min(loads))
        buckets[j].append(row)
        loads[j] += row_bytes(row)
        if (i + 1) % 500000 == 0:
            print(f"  ...已分配 {i + 1}/{len(ordered)}", flush=True)
    return buckets


def default_large_name(large_bytes: int) -> str:
    if large_bytes == 10 * 1024 * 1024:
        return "large_ge_10m.tsv"
    if large_bytes % (1024 * 1024) == 0:
        return f"large_ge_{large_bytes // (1024 * 1024)}m.tsv"
    return f"large_ge_{large_bytes}b.tsv"


def peel_large(
    rows: list[dict[str, str]],
    large_bytes: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """返回 (main_rows, large_rows)；large 为 bytes >= threshold。"""
    main: list[dict[str, str]] = []
    large: list[dict[str, str]] = []
    for row in rows:
        if row_bytes(row) >= large_bytes:
            large.append(row)
        else:
            main.append(row)
    return main, large


def _append_manifest_row(
    mf,
    *,
    name: str,
    ordered: list[dict[str, str]],
) -> tuple[int, int]:
    total_b = sum(row_bytes(r) for r in ordered)
    first_b = row_bytes(ordered[0]) if ordered else 0
    last_b = row_bytes(ordered[-1]) if ordered else 0
    mf.write(f"{name}\t{len(ordered)}\t{total_b}\t{first_b}\t{last_b}\n")
    print(
        f"  {name}: rows={len(ordered)}  bytes={total_b / 1e12:.3f} TB  "
        f"avg={total_b / max(len(ordered), 1) / 1e6:.2f} MB  "
        f"first={first_b / 1e6:.2f}MB last={last_b / 1e6:.2f}MB",
        flush=True,
    )
    return len(ordered), total_b


def write_shards(
    rows: list[dict[str, str]],
    output_dir: Path,
    shards: int,
    balance: str,
    *,
    shard_order: str = "small-first",
    master: Path | None = None,
    copy_master_from: Path | None = None,
    master_name: str = "all_pdfs.tsv",
    large_bytes: int | None = None,
    large_name: str | None = None,
    large_shards: int = 1,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = output_dir / master_name

    if copy_master_from is not None:
        src = copy_master_from.resolve()
        if src != master_path.resolve():
            print(f"[1/3] 复制全量索引: {src} -> {master_path}", flush=True)
            # CIFS/NAS 上 copy2 的 utime 常失败，只用内容复制
            shutil.copyfile(src, master_path)
        else:
            print(f"[1/3] 全量索引已在输出目录: {master_path}", flush=True)
    elif master is not None:
        # 扫描模式：master 已写好
        print(f"[1/3] 全量索引: {master}  ({len(rows)} 篇)", flush=True)
        if master.resolve() != master_path.resolve():
            # 扫描写到了别的路径时对齐到 master_name
            shutil.copyfile(master, master_path)
    else:
        print(f"[1/3] 写入全量索引: {master_path}  ({len(rows)} 篇)", flush=True)
        write_index(master_path, rows)

    shard_rows = rows
    large_rows: list[dict[str, str]] = []
    lname = large_name or (default_large_name(large_bytes) if large_bytes else "large.tsv")
    if large_bytes is not None and large_bytes > 0:
        large_path = output_dir / lname
        main_rows, large_rows = peel_large(rows, large_bytes)
        large_ordered = sort_shard_rows(large_rows, "small-first")
        write_index(large_path, large_ordered)
        large_total = sum(row_bytes(r) for r in large_ordered)
        print(
            f"[2/3] 大文件全量: {large_path}  rows={len(large_ordered)}  "
            f"threshold>={large_bytes}  bytes={large_total / 1e12:.3f} TB  "
            f"large_shards={large_shards}",
            flush=True,
        )
        shard_rows = main_rows
    else:
        print("[2/3] 未启用 --large-bytes，跳过 large 剥离", flush=True)

    if shards == 1 and large_shards <= 1:
        print(f"[3/3] shards=1，仅保留全量索引 {master_name}"
              + (f" + {lname}" if large_rows else ""), flush=True)
        return

    manifest = output_dir / "shards_manifest.tsv"
    with manifest.open("w", encoding="utf-8", newline="") as mf:
        mf.write("shard_file\trows\tbytes\tfirst_bytes\tlast_bytes\n")

        if shards >= 1 and (shards > 1 or not large_rows):
            if shards == 1:
                print(
                    f"[3/3] 主队列不分片（{len(shard_rows)} 篇）；继续写 large 分片",
                    flush=True,
                )
            else:
                print(
                    f"[3/3] 按 {balance} 分成 {shards} 份（主队列 {len(shard_rows)} 篇），"
                    f"片内顺序={shard_order} -> {output_dir}",
                    flush=True,
                )
                chunks = split_rows(shard_rows, shards, balance)
                width = max(2, len(str(shards - 1)))
                for i, chunk in enumerate(chunks):
                    ordered = sort_shard_rows(chunk, shard_order)
                    path = output_dir / f"shard_{i:0{width}d}.tsv"
                    write_index(path, ordered)
                    _append_manifest_row(mf, name=path.name, ordered=ordered)

        if large_rows and large_shards > 1:
            print(
                f"[3b/3] 大文件按 {balance} 再分成 {large_shards} 份"
                f"（{len(large_rows)} 篇），片内顺序={shard_order}",
                flush=True,
            )
            stem = Path(lname).stem  # e.g. large_ge_10m
            large_chunks = split_rows(large_rows, large_shards, balance)
            lwidth = max(2, len(str(large_shards - 1)))
            for i, chunk in enumerate(large_chunks):
                ordered = sort_shard_rows(chunk, shard_order)
                path = output_dir / f"{stem}_{i:0{lwidth}d}.tsv"
                write_index(path, ordered)
                _append_manifest_row(mf, name=path.name, ordered=ordered)
        elif large_rows and large_shards == 1:
            # 单片 large 也记入清单，便于对照
            ordered = sort_shard_rows(large_rows, shard_order)
            _append_manifest_row(mf, name=lname, ordered=ordered)

    print(f"完成。清单: {manifest}", flush=True)


def scan_files(
    input_dir: Path,
    output_dir: Path,
    *,
    ext: str = ".pdf",
    rel_root: Path | None = None,
    master_name: str = "all_pdfs.tsv",
) -> tuple[Path, list[dict[str, str]]]:
    scan_root = input_dir.resolve()
    if not scan_root.is_dir():
        sys.exit(f"输入目录不存在: {scan_root}")
    path_root = (rel_root.resolve() if rel_root is not None else scan_root)
    if not path_root.is_dir():
        sys.exit(f"rel-root 不存在: {path_root}")
    try:
        scan_root.relative_to(path_root)
    except ValueError:
        # 允许 scan_root == path_root；若 scan 不在 rel_root 下则报错
        if scan_root != path_root:
            sys.exit(f"--input 必须位于 --rel-root 之下: {scan_root} vs {path_root}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    master = output_dir / master_name
    ext_n = normalize_ext(ext)

    print(f"[scan] 扫描 {ext_n}: {scan_root}  (rel_root={path_root})", flush=True)
    rows: list[dict[str, str]] = []
    n = 0
    with master.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for p in scan_root.rglob("*"):
            if not (p.is_file() and p.suffix.lower() == ext_n):
                continue
            row = row_from_file(p, path_root)
            w.writerow(row)
            rows.append(row)
            n += 1
            if n % 200000 == 0:
                print(f"  ...已扫描 {n}", flush=True)
    print(f"  全量索引: {master}  ({n} 篇)", flush=True)
    return master, rows


def scan_pdfs(input_dir: Path, output_dir: Path) -> tuple[Path, list[dict[str, str]]]:
    """兼容旧接口：扫 PDF → all_pdfs.tsv。"""
    return scan_files(input_dir, output_dir, ext=".pdf", master_name="all_pdfs.tsv")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="扫描 PDF/指定后缀或从已有索引生成分片（支持按 bytes 均衡、大文件剥离）",
    )
    ap.add_argument("--input", "-i", type=Path, default=None, help="输入文件夹（递归找文件）；与 --from-index 二选一")
    ap.add_argument(
        "--from-index", type=Path, default=None,
        help="已有索引 TSV（如 all_pdfs.tsv）；指定则不扫盘，直接重切分片",
    )
    ap.add_argument("--output", "-o", type=Path, required=True, help="输出文件夹（自动创建）")
    ap.add_argument("--shards", "-n", type=int, required=True, help="待分数量（机器数）；1=只写全量索引")
    ap.add_argument(
        "--balance", choices=("count", "bytes"), default="bytes",
        help="分片策略：bytes=按文件大小贪心均分（默认）；count=按篇数均分",
    )
    ap.add_argument(
        "--shard-order",
        choices=("small-first", "large-first", "as-is"),
        default="small-first",
        help="每个分片写入顺序；bytes 均分时务必 small-first（默认），避免队首全是巨本",
    )
    ap.add_argument(
        "--large-bytes", type=int, default=0,
        help=">= 该字节数的文件写入 large 队列，不进入 shard；0=关闭（默认）",
    )
    ap.add_argument(
        "--large-name", type=str, default=None,
        help="large 队列文件名（默认 large_ge_10m.tsv 当阈值为 10MiB）",
    )
    ap.add_argument(
        "--large-shards", type=int, default=1,
        help="大文件再均分成几份（默认 1=只写 large_ge_10m.tsv；"
             ">1 额外写 large_ge_10m_00.tsv …）",
    )
    ap.add_argument(
        "--ext", type=str, default=".pdf",
        help="扫盘时匹配的文件后缀（默认 .pdf；文本索引用 .txt）",
    )
    ap.add_argument(
        "--rel-root", type=Path, default=None,
        help="rel_path 计算根目录；默认等于 --input（扫子目录时指向论文根）",
    )
    ap.add_argument(
        "--master-name", type=str, default="all_pdfs.tsv",
        help="全量索引文件名（默认 all_pdfs.tsv；文本可用 all_txts.tsv）",
    )
    args = ap.parse_args()

    if args.shards < 1:
        ap.error("--shards 必须 >= 1")
    if bool(args.input) == bool(args.from_index):
        ap.error("请只指定其中一个：--input（扫盘）或 --from-index（已有索引）")
    if args.large_bytes < 0:
        ap.error("--large-bytes 必须 >= 0")
    if args.large_shards < 1:
        ap.error("--large-shards 必须 >= 1")
    if args.large_shards > 1 and args.large_bytes <= 0:
        ap.error("--large-shards>1 需要同时指定 --large-bytes")

    output_dir = args.output.resolve()
    large_bytes = args.large_bytes if args.large_bytes > 0 else None

    if args.from_index is not None:
        index_path = args.from_index.resolve()
        if not index_path.is_file():
            sys.exit(f"索引不存在: {index_path}")
        print(f"[load] 读取索引: {index_path}", flush=True)
        rows = load_index_rows(index_path)
        print(f"  载入 {len(rows)} 篇", flush=True)
        write_shards(
            rows,
            output_dir,
            args.shards,
            args.balance,
            shard_order=args.shard_order,
            copy_master_from=index_path,
            master_name=args.master_name,
            large_bytes=large_bytes,
            large_name=args.large_name,
            large_shards=args.large_shards,
        )
        return

    assert args.input is not None
    master, rows = scan_files(
        args.input,
        output_dir,
        ext=args.ext,
        rel_root=args.rel_root,
        master_name=args.master_name,
    )
    write_shards(
        rows,
        output_dir,
        args.shards,
        args.balance,
        shard_order=args.shard_order,
        master=master,
        master_name=args.master_name,
        large_bytes=large_bytes,
        large_name=args.large_name,
        large_shards=args.large_shards,
    )


if __name__ == "__main__":
    main()
