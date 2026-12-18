# 金钟预训练数据集

流水线分两步。第一步把 PDF 转成 Markdown，第二步把 Markdown 整理成预训练样本。

| 顺序 | 脚本 | 作用 |
| --- | --- | --- |
| 0 | `build_pdf_index.py` | 扫 PDF → 全量索引 + N 分片（多机分配） |
| — | `copy_from_index.py` | 可选：按分片 TSV 拷 PDF，保持原始相对目录 |
| 1 | `01_mineru_local_multi_gpu.py` | PDF 递归转为 Markdown（可按索引分片） |
| — | `clean_md_output.py` | 可选：清理历史整包输出，保留 md/images/`.success` |
| — | `monitor_mineru_dingtalk.py` / `start_monitor_dingtalk.sh` | 可选：解析 `run_*.log` 推钉钉进度 |
| 2 | `02_generate_dataset.py` | Markdown 整理为 JSON，再汇总为 JSONL |

第一步的 `--output` 目录，就是第二步的 `--input-dir`。两个脚本使用不同的 conda 环境。

## 第一步：PDF 转 Markdown

`01_mineru_local_multi_gpu.py`（v1.5.6）把目录内 PDF 递归转为 Markdown。每张 GPU 独立跑本地 MinerU（无 Router / 无远程 API），支持断点续跑、进度条、**索引分片多机并行**。控制台日志带时间戳；索引模式默认不做逐文件 NAS `stat`，启动更快。中间临时目录默认在本地盘（`--temp-dir`，勿用 NAS）。多机共用 `--output` 时，批处理日志写在 `_logs/<run-id>/`（默认取分片文件名）。

**v1.5.6**：`--keep-output md` 可只落盘 `*.md`、不写 `images/`。

**v1.5.5**：默认 `--order size-balanced`（按体积 round-robin 分批，每批体量接近），避免 `small-first` 越往后越慢。

**v1.5.4**：跳过逻辑以**当前 `--output` 下的 `.success`** 为准；仅 TSV `ocr_status=ok` 但磁盘无 `.success` 会重做（`stale_tsv_ok_no_success`），避免换 OUT 后空跳过。

**v1.5.3**：默认 `--keep-output md-images`，落盘只留 `*.md` + `images/`；只要 md 不要图用 `--keep-output md`；需要整包时加 `--keep-output all`。可用 `clean_md_output.py` 清理历史整包输出。

**v1.5.2**：同卡多实例默认 `--engine-init-lock auto`，冷启 EngineCore 互斥，避免显存 profile 互踩。

**v1.5.1**：喂 mineru 前跳过空/坏 PDF（`bad_pdf.txt`），避免 PdfiumError 连坐整 chunk。

**v1.5.0**：`--order small-first` + `--max-bytes`；成功后回写 TSV `ocr_status`；同 shard 单写者；`.success` 可回填。

索引工具：`build_pdf_index.py`（扫 PDF → 全量索引 + N 分片；可用 `--balance bytes` / `--from-index` 重切；可用 `--large-bytes` / `--large-shards` 拆大文件；`--ext` 可扫非 PDF）。

本机对齐版本：`mineru==3.4.5`（conda 环境约 8.4G；参考依赖 `torch==2.11.0` / `vllm==0.20.2`）。

### 环境

- Python **3.10–3.13**（本机为 **3.12.14**）
- NVIDIA GPU + CUDA（本机 torch 为 `2.11.0+cu130`）
- 磁盘：环境约 **9G+**，另加输入 PDF / 输出 Markdown 空间

脚本与 MinerU 共用同一个环境。清华镜像：`-i https://pypi.tuna.tsinghua.edu.cn/simple`

```bash
conda create -n mineru python=3.12 -y
conda activate mineru
pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install uv -i https://pypi.tuna.tsinghua.edu.cn/simple
uv pip install "mineru[all]==3.4.5" -i https://pypi.tuna.tsinghua.edu.cn/simple
mineru --version   # 应为 3.4.5
```

首次使用如需下载模型：

```bash
mineru-models-download
```

请固定 `mineru==3.4.5`。不要设置 `MINERU_API_URL`；脚本会清除该变量，强制本地引擎。

### 索引分片（推荐：多机 / 百万级）

在仓库根目录执行：

```bash
# 扫 PDF → 全量索引 + N 分片（默认 --balance bytes，片内 --shard-order small-first）
python build_pdf_index.py \
  --input /path/to/pdf_root \
  --output /path/to/pdf_index \
  --shards 5

# 已有 all_pdfs.tsv：不必重扫，按体积重切 + 片内小→大
python build_pdf_index.py \
  --from-index /path/to/pdf_index_old/all_pdfs.tsv \
  --output /path/to/pdf_index_new \
  --shards 5 \
  --balance bytes \
  --shard-order small-first

# 可选：≥10MiB 拆到 large 分片（主分片 + large 分片）
python build_pdf_index.py \
  --input /path/to/pdf_root \
  --output /path/to/pdf_index \
  --shards 9 \
  --large-bytes 10485760 \
  --large-shards 2
```

生成：`all_pdfs.tsv`、`shard_00.tsv`…、可选 `large_ge_*.tsv`、`shards_manifest.tsv`。  
索引列：`rel_path bytes mtime_ns batch lang doc_id`（相对建索引时的论文根目录）。  
`--balance bytes`（默认）按文件大小贪心均分；`--shard-order small-first`（默认）保证每片 FIFO 先吃小文件。  
`bytes` 均分时分配算法内部是大文件优先入桶，**若不做片内重排，队首会全是巨本**。

**索引只需在一台机器上建好**，拷到共享盘或各机复用即可。  
需要把某个/某些分片的 PDF 落到本机盘（或另一台机器目录）时，用 `copy_from_index.py`：按 TSV 的 `rel_path` 拷贝，**目标目录结构与论文根一致**；已存在且同大小则 skip；多线程 + `.partial` 再 replace（NAS/CIFS 友好）。

```bash
SRC=/path/to/pdf_root
DEST=/path/to/local_pdf_root
IDX=/path/to/pdf_index
LOG=/path/to/_copy_logs
mkdir -p "$LOG"

nohup python -u copy_from_index.py \
  --input "$SRC" \
  --output "$DEST" \
  --file-list "$IDX"/shard_00.tsv "$IDX"/shard_01.tsv \
  --workers 16 \
  --log-dir "$LOG" \
  --copy-index-to pdf_index \
  > "$LOG/copy_from_index.log" 2> "$LOG/copy_from_index.err" &

echo "PID=$!"
tail -f "$LOG/copy_from_index.progress"
```

`--copy-index-to` 可选：把本次用到的 TSV 也拷到 `{output}/<子目录>/`。`--dry-run` 只估篇数/体积。

各机跑 OCR 时：`--input` 填**本机上的论文根目录**（同一套数据，挂载路径可以不同），`--file-list` 指向分到的那份 `shard_XX.tsv`。

```bash
# 多机：shard_00 …；先停旧进程再换 v1.4.0 参数
nohup python -u 01_mineru_local_multi_gpu.py \
  --input /path/to/pdf_root \
  --file-list /path/to/pdf_index/shard_00.tsv \
  --output /path/to/md_out \
  --gpus 1,2 \
  --batch-size 500 \
  --mineru-chunk-size 500 \
  --max-bytes 0 \
  --order size-balanced \
  --gpu-memory-utilization 0.45 \
  > /path/to/md_out/run_shard00.log 2>&1 &

tail -f /path/to/md_out/run_shard00.log
```

多机可共用同一 `--output`；各机换自己的 `shard_XX.tsv` 和 `run_shardXX.log` 即可。  
批处理日志自动落到 `{output}/_logs/shard_XX/`（由 file-list 文件名决定；也可用 `--run-id` 覆盖）。

### 用法（无索引，单机直接扫目录）

适合小数据或试跑；百万级请用上面的索引分片。在仓库根目录、`mineru` 环境中执行：

```bash
# 前台试跑（限制数量）
python 01_mineru_local_multi_gpu.py \
  --input /path/to/pdf_root \
  --output /path/to/md_out \
  --gpus 0,1 \
  --batch-size 100 \
  --limit 10

# 后台大批量
nohup python -u 01_mineru_local_multi_gpu.py \
  --input /path/to/pdf_root \
  --output /path/to/md_out \
  --gpus 0,1 \
  --batch-size 200 \
  --mineru-chunk-size 25 \
  --gpu-memory-utilization 0.45 \
  > /path/to/run.log 2>&1 &

tail -f /path/to/run.log
```

### 钉钉进度推送（可选）

解析 nohup 的 `run_*.log`（含 `[progress]` / `[live]`），定时推到钉钉自定义机器人。大日志会同时读文件头（`Found` 总数）和文件尾（最新进度）。

多机：各机把日志写到 NAS 同一目录且文件名互不覆盖（如 `run_shard00.log`），**一台机器**跑监控即可；或每机各自机器人 + 各自 `--log-glob`。

```bash
# 钉钉群 → 智能群助手 → 自定义机器人：复制 Webhook；若开了「加签」再设 SECRET
cp dingtalk.env.example dingtalk.env   # 填入真实 Webhook / SECRET（已 gitignore）

# 或直接 export
export DINGTALK_WEBHOOK='https://oapi.dingtalk.com/robot/send?access_token=xxx'
export DINGTALK_SECRET='SECxxx'   # 未开加签可省略
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

# 试跑（不发送）
python monitor_mineru_dingtalk.py --once --dry-run \
  --log-glob '/NAS_TYSK/02Data/大模型三水论文/run_shard*.log'

# 后台（默认每 30 分钟；可用 INTERVAL=1200 覆盖）
./start_monitor_dingtalk.sh
./start_monitor_dingtalk.sh status
./start_monitor_dingtalk.sh stop
```

停止：

```bash
# 若正在 tail 日志，先 Ctrl+C 退出查看

# 停掉批处理脚本及子进程 mineru（含临时 fast_api / EngineCore）
pkill -f 01_mineru_local_multi_gpu.py
pkill -f 'mineru -p'
pkill -f mineru.cli.fast_api

# 或按 nohup 打印的 PID：
# kill <PID>
# 几秒后仍在则：kill -9 <PID> && pkill -f 'mineru -p'

# 确认已停（无输出即干净）
pgrep -af '01_mineru_local_multi_gpu|mineru -p|mineru.cli.fast_api'
```

当前 `--output` 下已有 `.success` 的结果会保留，重跑会自动跳过；仅 TSV 已 `ok` 但 OUT 无 `.success` 不会跳过。

### 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--input` | 见脚本 | PDF 根 / 索引 `rel_path` 解析根 |
| `--file-list` | 无 | 索引或分片 TSV；指定后只处理列表内文件 |
| `--output` | 见脚本 | Markdown 输出根目录 |
| `--run-id` | file-list stem / 主机名 | `_logs/<run-id>/` 子目录；多机隔离日志 |
| `--temp-dir` | `/tmp/mineru_local_batches` | 本地临时目录（MinerU 中间结果）；勿指向 NAS |
| `--gpus` | `1,2` | GPU ID，逗号分隔、不可重复 |
| `--batch-size` | `200` | 调度/记账粒度 |
| `--mineru-chunk-size` | `25` | 单次 mineru CLI 篇数；隔离 EngineCore 挂掉连坐 |
| `--max-bytes` | `10485760` | 大于该体积延后到队尾；`0` 关闭 |
| `--order` | `size-balanced` | `size-balanced` / `small-first` / `large-first` / `as-is` |
| `--keep-output` | `md-images` | `md-images`=只留 md+images；`md`=只留 md；`all`=MinerU 整包 |
| （file-list 回写） | — | 成功后写 `ocr_status=ok`、`ocr_finished_at`；每批 flush |
| `--limit` | `0` | `>0` 时只处理前 N 个；`0` 表示全部 |
| `--backend` | `hybrid-engine` | 传给 `mineru -b` |
| `--gpu-memory-utilization` | `0.3` | GPU 显存占用比例 `(0,1]`；32GB 卡建议 `0.45` |
| `--progress-interval` | `30` | 总体进度心跳间隔（秒）；`0` 关闭 |

进度会写入 `run.log`：`[progress]` 总进度条 + ETA，`[GPU n]` batch 内 `task#` / 错误摘要，`[live]` 各卡当前 batch。更细的 MinerU 原文日志：

```bash
tail -f {output}/_logs/<run-id>/gpu*_batch*.log
```

超大文件延后清单：`{output}/_logs/<run-id>/deferred_large.txt`。

### 输出

- 每个 PDF → `{output}/{相对路径}/{stem}/`，默认内含 `*.md`、`images/` 与 `.success` 标记；`--keep-output md` 时无 `*.md`（及 `.success`）
- 当前 OUT 已有 `.success` → 跳过（可安全重跑）；TSV `ok` 仅作账本/回填，不足以单独跳过
- 日志目录：`{output}/_logs/<run-id>/`（默认 `shard_XX` 或主机名）
- 批日志：`gpu{N}_batchXXXXX.log`；失败列表：`failed_local.txt`（追加写入）

### 注意

1. **目录扫描模式**：同名 PDF（忽略大小写）在不同子目录会直接报错退出。**索引模式**按 `rel_path` 判重，允许不同目录同文件名。
2. 不要设置 `MINERU_API_URL`；脚本会清除该变量，强制本地引擎。
3. 请固定 `mineru==3.4.5`，勿随意升到 4.x（接口/行为可能不兼容本脚本）。
4. 多机并行时各分片 `--file-list` 必须互斥；索引可共享复用，`--input` 为本机论文根目录（能解析索引里的 `rel_path` 即可）。
5. `--temp-dir` 必须可写本地盘。把临时目录放在 NAS 上容易出现 `OSError: Input/output error`，导致整批失败。
6. 结果落到 CIFS/NAS 时脚本只拷贝文件内容（v1.3.4+），避免 `chmod` → `Operation not permitted`。
7. 勿在未停旧任务时换分片或改参数中途重启；先 `pkill` 干净再启。

## 第二步：Markdown 生成预训练数据

`02_generate_dataset.py` 把知网论文 Markdown 整理成预训练样本。每篇 Markdown 生成一个 JSON 数组，全部 JSON 再汇总成一个 JSONL。正文按本地标题切分；模型只负责学科分类，以及改写缺标点的段落。表格和公式保持原文。

一条记录的格式：

```json
{
  "paper_title": "论文题目",
  "text": "该章节正文，表格为 Markdown 管道表，公式为 LaTeX",
  "pdf_path": "20261102提供/中文/Zw1.1/pdf/工程科技Ⅱ辑/桥梁建设/Z2-3155377.pdf",
  "has_page_continuation": false,
  "has_formula": true,
  "has_table": false,
  "metadata": {
    "domain": "水文地质",
    "subdomain": "矿坑涌水预测",
    "language": "中文",
    "section_path": ["矿区水文地质条件", "矿床充水因素"]
  }
}
```

`pdf_path` 从 `--pdf-dir` 的最后一级目录名开始。`has_page_continuation` 表示这篇原文有转页标记。`has_formula`、`has_table` 表示这条正文里有 LaTeX 公式或表格。

中文论文的 `language` 为 `中文`，`domain` 和 `subdomain` 用简短中文。英文论文的 `language` 为 `English`，学科名用简短英文。

### 环境

生成脚本使用 Python 3.11 及以上，并安装 OpenAI SDK。本机对应 conda 环境 `openai_env`：

```bash
conda activate openai_env
pip install openai
```

开启 `--read-pdf-pages` 时，还需要系统里的 `pdftoppm`（Poppler）。Ubuntu 上可以安装：

```bash
sudo apt-get install poppler-utils
```

该开关把 PDF 页渲成图片后交给当前对话模型，不需要单独的 OCR 环境。

### 用法

在仓库根目录、`openai_env` 环境中执行。`--input-dir` 指向第一步的 Markdown 输出。默认读取 `/mnt/sdc/jinzhong_MD_local_final`，结果写到 `dataset_output/`。目录名里含 `_logs` 的 Markdown 会跳过。

```bash
python 02_generate_dataset.py --input-dir "md目录" --output-dir "输出目录"
```

常用例子：

```bash
# 先看会切成多少段，不调用模型
python 02_generate_dataset.py --dry-run --limit 20

# 小批量试跑
python 02_generate_dataset.py --limit 20 --concurrency 4 --output-dir dataset_output_trial

# 只重做某一篇
python 02_generate_dataset.py --match Z2-10105388 --limit 1 --overwrite --stage generate --output-dir /tmp/jz_one

# 转页稿用页面图重读版面
python 02_generate_dataset.py --read-pdf-pages --match Z2-10105388 --limit 1 --overwrite --stage generate

# 已有 JSON 时，只重新汇总 JSONL
python 02_generate_dataset.py --stage merge --output-dir dataset_output

# 本地规则自检，不访问模型
python 02_generate_dataset.py --self-test

# nohup启动脚本
mkdir -p "/nvme/大模型三水论文/sanshui_MD_1104_shard_04_05_jsonl"
nohup python -u 02_generate_dataset.py \
  --input-dir "/nvme/大模型三水论文/sanshui_MD_1104_shard_04_05" \
  --output-dir "/nvme/大模型三水论文/sanshui_MD_1104_shard_04_05_jsonl" \
  --base-url "http://192.168.141.11:8005/v1" \
  --model "Qwen3.8-27B-FP8" \
  --jsonl-name "sanshui_MD_1104_shard_04_05.jsonl" \
  --pdf-dir "/nvme/大模型三水论文/20261102提供" \
  --overwrite \
  --read-pdf-pages \
  > "/nvme/大模型三水论文/sanshui_MD_1104_shard_04_05_jsonl/nohup.log" 2>&1 &
echo "PID=$!"
# 需要覆盖已有 JSON 时，在 --read-pdf-pages 后追加 --overwrite
# --dry-run 和 --self-test 不要和这次生成一起用
```

已生成的 JSON 会跳过，中断后直接再跑即可继续。要覆盖旧结果，加上 `--overwrite`。质量过滤后变成空数组的文件同样会被跳过，需要重做时也要加 `--overwrite`。

跑完后日志给出总用时、并发数，以及平均每篇耗时。平均耗时按成功和失败的篇数计算，跳过的不计入。

### 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input-dir` | `/mnt/sdc/jinzhong_MD_local_final` | 论文 Markdown 根目录，即第一步的输出目录 |
| `--output-dir` | `dataset_output` | JSON、JSONL 和日志的输出目录 |
| `--base-url` | `http://192.168.141.11:8002/v1` | vLLM 的 OpenAI 兼容地址 |
| `--model` | `qwen3.8-27b` | 服务中的模型名 |
| `--api-key` | `empty` | 接口密钥。传入空字符串时改读环境变量 `OPENAI_API_KEY` |
| `--concurrency` | `16` | 同时发给模型的请求数 |
| `--limit` | `0` | 只处理前 N 篇，`0` 表示全部 |
| `--match` | 空 | 只处理路径中包含该字符串的文件 |
| `--overwrite` | 关闭 | 重做已经生成的 JSON |
| `--min-chars` | `40` | 短于该字数的片段不单独成条 |
| `--single-pass-chars` | `16000` | 不超过该长度的论文走单次整理 |
| `--chunk-chars` | `7000` | 超长论文按这个长度分块 |
| `--timeout` | `600` | 单次模型请求的超时时间，单位秒 |
| `--stage` | `all` | `all` 先生成再汇总；`generate` 只生成 JSON；`merge` 只汇总已有 JSON |
| `--jsonl-name` | `pretrain_qwen3.8_27b.jsonl` | 汇总文件名 |
| `--pdf-dir` | `/mnt/sdc/金钟大模型文献/中文10000样品/Pdf` | 与 Markdown 对应的原 PDF 根目录 |
| `--read-pdf-pages` | 关闭 | Markdown 含「上接第」「下转第」等转页标记时，把 PDF 页面图交给模型重读版面 |
| `--ocr-python` | 空 | 本地 OCR 用的 Python。留空时使用 `~/miniconda3/envs/ocr_env/bin/python` |
| `--dry-run` | 关闭 | 只统计切分，不调用模型 |
| `--self-test` | 关闭 | 运行本地文本规则自检 |

### 输出

```text
dataset_output/
├── json/信息科技/科技传播/Z2-10105388/hybrid_auto/Z2-10105388.json
├── pretrain_qwen3.8_27b.jsonl
├── failed.jsonl
└── run.log
```

`json/` 的相对路径与输入 Markdown 一致，后缀改为 `.json`。JSONL 中每一行是一条记录。失败篇目记在 `failed.jsonl`。开启 `--read-pdf-pages` 后，页面图缓存在 `output-dir/page_cache/<论文编号>/`。

输入 Markdown 不超过 20000 篇时，汇总为一个 `--jsonl-name` 指定的文件。超过 20000 篇时，按输入顺序每 20000 篇写成一个文件，文件名在扩展名前加序号，例如 `pretrain_qwen3.8_27b_00001.jsonl`、`pretrain_qwen3.8_27b_00002.jsonl`。最后一份可以少于 20000 篇。某一篇还没有 JSON 时，它仍占一个名额，后面的论文不会因此提前进入上一份文件。生成过程中，某一档里的论文全部处理完（成功、跳过或失败）就立刻落盘该档，不必等整个任务结束。结束时还会再汇总并检查一遍。

### 处理说明

同一文件里出现两篇题录（「文章编号」出现两次，并且有第二个一级标题）时，保留第一篇，去掉后面那篇，再生成 JSON。

转页标记默认只在文本里剔除串入的其他文章并接上断句。加上 `--read-pdf-pages` 后，才会按 Markdown 的相对路径到 `--pdf-dir` 找 PDF，把前 12 页渲成图片交给模型。模型不可用或没有对上论文题目时，仍使用原来的 Markdown。
