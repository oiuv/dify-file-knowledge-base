# Dify 外部文档知识库

把本地 Markdown / MDX / TXT 文档作为 Dify 的外部知识库。**一个文档一个主题；正常文档整篇检索、整篇返回，仅对超限文档自动拆分兜底，不截断内容。**

适合团队文档、产品说明、操作指南和技术手册。无需单独部署向量数据库或管理前端；文件夹即知识库，命令行更新，HTTP API 检索。默认启用 BM25 + 向量混合召回，再使用重排序模型精排。

## 快速开始

推荐 Python 3.12，支持 Python 3.10+。Windows 可直接使用下文的[一键启动脚本](#windows-一键启动)；手动安装步骤如下。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# 仅首次配置；保留已有 .env
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Linux / macOS 激活命令为 `source .venv/bin/activate`，首次复制配置可用 `test -f .env || cp .env.example .env`，保留已有文件。

编辑 `.env`：填写 `DASHSCOPE_API_KEY` 与自定义的 `DIFY_API_KEY`，按账号的地域和工作空间核对模型接口地址。默认模型为：

```dotenv
EMBEDDING_MODEL=qwen3.7-text-embedding-flash
RERANK_MODEL=qwen3.7-text-rerank
QUERY_EXPANSION_MODEL=qwen3.7-flash
QUERY_EXPANSION_ENABLED=false
```

将 UTF-8 文档放入一个知识库目录，例如：

```text
knowledge_base/
  handbook/
    installation.md
    troubleshooting.md
    api/authentication.md
```

```bash
# 只检查文档，不调用模型、不写索引
python generate_index.py handbook --check
# 建立/更新索引，会调用配置的 embedding API
python generate_index.py handbook
# 启动 HTTP 服务
python main.py
```

服务监听 `0.0.0.0:8080`，健康检查为 `GET /health`，接口说明为 `/docs`。

在 Dify 添加外部知识库 API：

- API 地址：Dify 能访问的 `http://服务器地址:8080`，不要附加 `/retrieval`。
- API Key：`.env` 中的 `DIFY_API_KEY`。
- 外部知识库 ID：目录名，例如 `handbook`。
- Top K 与分数阈值：按应用需要配置。Dify 容器中的 `127.0.0.1` 指向容器自身，请使用容器能访问的服务地址。

## Windows 一键启动

在项目根目录双击 **`start_service.bat`** 即可启动，也可在 PowerShell 执行 `./start_service.bat`。脚本自动切换到项目目录，路径包含空格也可使用，无需手动激活虚拟环境或调整 PowerShell 执行策略。

- 首次部署需安装 Python 3.10+（推荐 3.12，安装时启用 Python Launcher 或加入 PATH）。缺少 `.venv` 时自动创建，首次运行或检测到缺少依赖时执行 `pip install -r requirements.txt`，此时需要联网。
- 缺少 `.env` 且系统环境变量未提供两个 API Key 时，自动从 `.env.example` 创建配置并停止。填写 `DASHSCOPE_API_KEY`、`DIFY_API_KEY` 及所需模型配置后，再次双击即可。已有 `.env` 会保留。
- 监听地址读取 `.env` 的 `HOST`、`PORT`，默认 `0.0.0.0:8080`，系统环境变量优先。远程 Dify 使用 `http://服务器IP:8080`，并确保服务器防火墙允许该端口。
- 运行窗口显示服务日志，启动失败时保留窗口显示原因。保持窗口打开，按 `Ctrl+C` 停止；这是前台启动方式，未注册为 Windows 服务，也不提供注销后运行或开机自启。
- 启动脚本只启动 HTTP 服务。新增或更新文档后，另行执行 `.\.venv\Scripts\python.exe generate_index.py fluffos` 更新索引。

供自动化调用时可使用 `start_service.bat --no-pause`：正常运行方式不变，但退出时不等待按键，并保留服务退出码。

## 运维召回测试

先启动服务（`python main.py`）并完成知识库索引，再运行：

```powershell
# 默认 fluffos、Top K=3、Score threshold=0；进入交互模式
.\.venv\Scripts\python.exe scripts/query_knowledge.py
# 指定知识库、召回条数与分数阈值
.\.venv\Scripts\python.exe scripts/query_knowledge.py --knowledge-id fluffos --top-k 5 --score 0.3
# 单次查询，显示完整正文
.\.venv\Scripts\python.exe scripts/query_knowledge.py -q "如何创建 socket？" --full
# 测试远程部署并输出完整 JSON，方便保存或比较
.\.venv\Scripts\python.exe scripts/query_knowledge.py --url http://server:8080 -q "catch_tell" --json
```

脚本读取项目根目录 `.env` 的 `DIFY_API_KEY`，系统环境变量优先，不输出密钥；无需直接配置模型凭据。服务地址默认为 `http://127.0.0.1:8080`（端口跟随 `PORT`），可通过 `--url` 或 `DIFY_KNOWLEDGE_API_URL` 指定。基础地址自动追加 `/retrieval`，也接受完整接口地址。

交互时直接输入问题；`/top_k 5`、`/score 0.3` 可立即调整参数，`/quit` 退出。结果展示标题、分数、元数据、正文长度和请求耗时。默认每条只预览前 1200 字符；`--full` 与 `--json` 显示完整返回正文，此预览限制不影响服务召回。默认请求超时 120 秒，可用 `--timeout` 调整。`--json` 必须配合 `--query` 使用，仅向标准输出写响应 JSON；单次查询失败退出码为 1，参数或配置错误为 2。

默认知识库、Top K 和阈值也可直接修改脚本顶部的 `DEFAULT_*` 常量。此脚本通过真实 HTTP 调用知识库服务，正常检索会调用服务端配置的模型并消耗额度。它模拟 Dify 的外部知识库请求，不生成最终 AI 回答。

## 文档规范与大小限制

- 一篇文档围绕一个主题，使用明确标题和小标题。通常 2,000–8,000 字符即可清楚说明主题，不需要为了达到上限而扩写。
- 支持 `.md`、`.mdx`、`.txt`，扩展名不区分大小写；支持 UTF-8 BOM，统一换行。MDX 按文本读取，不执行 import、JSX 或 JavaScript，也不展开组件引用；这些语法原样保留在正文。
- 每条待向量化记录默认同时限制 **20,000 字符、65,536 字节（64 KiB）**，包含正文、标题和元数据。拆分时会预留标题和元数据空间。空白正文不入库；文件被清空时会移除旧记录。
- 默认 `OVERSIZED_DOCUMENT_POLICY=split`，仅超限记录自动拆分。原始文件另有 **2 MiB** 硬上限（`MAX_SOURCE_BYTES`），避免无限制读取。超过源文件硬上限、编码错误、YAML 格式错误或标题/元数据本身占满记录预算时，整库构建失败并保留旧索引。
- Markdown YAML 头部进入 metadata，不混入正文；整篇正文统一换行并去除首尾空白。超限拆分保留规范化正文的每个字符，无重叠、不摘要、不丢弃内容，原始文件不会被改写。
- 修改环境变量可调整大小上限。限制按字符与字节实现，**不是精确的 token 计数**，中文、英文、代码的换算不同。

2026-09-18 核对的 [Embedding API 文档](https://help.aliyun.com/en/model-studio/text-embedding-synchronous-api)列明：`qwen3.7-text-embedding-flash` 单条上限为 128,000 tokens；[Rerank API 文档](https://help.aliyun.com/en/model-studio/text-rerank-api)列明：`qwen3.7-text-rerank` 单条上限为 30,000 tokens，单次请求建议不超过 120,000 tokens。因此整篇检索的长度应以 rerank 为约束，建议单篇实际 token 控制在约 24,000 以内。字符/字节限制是便于维护的检查线，不能保证任意文本都在模型 token 上限内；上游拒绝超长输入时返回明确错误。

重排序按检索记录分批，默认每批最多 4 条、合计 80,000 字符，查询长度按每篇重复计入。这是应用层预算，也不等价于模型 token 预算。较长上下文有助于保留主题完整性，但单篇混杂多个主题仍会影响一个向量的检索精度；应由作者按主题组织文档。

服务将各批次重排序分数合并排序。[官方 Rerank 文档](https://help.aliyun.com/en/model-studio/text-rerank-api)说明不同请求的分数不宜直接比较，因此当前分批排序属于工程近似，可能与所有候选在同一请求内重排的结果不同。需要同批比较时，应在模型输入预算允许范围内同时调整 `RERANK_BATCH_SIZE` 和 `RERANK_MAX_BATCH_CHARS`；分数阈值也应通过实际查询测试确定。

### 仅超限时自动拆分

拆分优先选择 Markdown 标题边界，然后是段落和换行；无可用边界的超长段落按字符/字节上限强制切开，确保不切断 UTF-8 字符。优先避免拆开可完整容纳的 fenced code block；代码块本身超限时仍可能跨段。正文分段没有重叠，按编号拼接可恢复规范化后的完整正文。

每段继续使用原始文档标题，metadata 保留相对 `path` 和原有字段，并附加：

```json
{"path": "cli/lpcc.md", "chunk_index": 2, "chunk_count": 5}
```

`chunk_index` 从 1 开始，`chunk_count` 为总段数，这两个字段在分段记录中由服务生成。内部记录 ID 使用 `原始路径#chunk=000002`，不作为文件路径返回。普通整篇记录不会额外添加分段字段。Dify 的 `top_k` 按检索记录计数，同一长文档可能命中多段；响应按相关性排序，不按分段顺序排序。

`python generate_index.py --all --check` 会显示源文件数、检索记录数，以及每个超限文件的分段数。自动拆分后可正常执行建库；修改文档、缩短文档、删除文档或调整拆分上限时，会同步清理过期分段，未变化记录复用向量。

需要严格拒绝超限文档时，在 `.env` 设置：

```dotenv
OVERSIZED_DOCUMENT_POLICY=reject
```

此模式同时检查原始文件及待向量化输入的大小，超限即保留旧索引并报错。拆分兜底只处理本地字符/字节限制；不解析上游错误后盲目重试拆分，模型 token 限制仍需按所选模型配置。

## 元数据

无需配置即可从 YAML 头部读取元数据；标题按 `topic`、`title`、第一个一级标题、文件名依次回退。自动补充相对 `path`，有子目录时默认取首级目录作为 `category`。

```markdown
---
title: 安装指南
category: guide
tags: [installation, windows]
version: 2
updated: 2026-09-17
---
# 安装指南
完整的单主题正文……
```

可选 `knowledge_base/handbook/kb_config.json`，兼容原有规则：

```json
{
  "metadata_rules": {
    "category": {"source": "path_part", "index": 0},
    "sub_category": {"source": "path_part", "index": 1},
    "topic": {"source": "frontmatter", "key": "title"}
  }
}
```

`path_part` 从知识库内部的目录层级提取，索引从 0 开始，不包含文件名；`frontmatter` 从 YAML 字段提取；`file_name` 取无扩展名的文件名。找不到配置标题时仍会回退，确保返回非空字符串。YAML 日期转换成 ISO 字符串，列表、数字和嵌套对象均可保留。修改规则影响实际元数据时会重新生成相应向量。

## Dify API

实现官方 `POST /retrieval` 协议。必须发送：

```http
Authorization: Bearer <DIFY_API_KEY>
Content-Type: application/json
```

```json
{
  "knowledge_id": "handbook",
  "query": "Windows 如何安装？",
  "retrieval_setting": {"top_k": 3, "score_threshold": 0.0},
  "metadata_condition": {
    "logical_operator": "and",
    "conditions": [
      {"name": "category", "comparison_operator": "is", "value": "guide"},
      {"name": "tags", "comparison_operator": "contains", "value": "windows"}
    ]
  }
}
```

返回 HTTP 200：

```json
{
  "records": [{
    "content": "# 安装指南\n完整的单主题正文……",
    "score": 0.95,
    "title": "安装指南",
    "metadata": {"category": "guide", "path": "installation.md"}
  }]
}
```

- `top_k` 为正整数，返回数量不超过该值；`score_threshold` 必须为 0–1 的 JSON 数值（不接受布尔值或数字字符串），`0.0` 表示不过滤分数。
- 结果按分数降序排列，所有 score 在 0–1，metadata 始终是对象。无匹配时返回 `{"records": []}`。
- 默认采用重排序模型分数。关闭重排序时，混合检索采用归一化 RRF 分数，纯向量检索采用 `(cosine + 1) / 2`；这些分数含义不同，切换模式后需要重新调整阈值。
- 元数据条件约束 BM25 和向量两路候选，在各自选取 Top K 前应用，避免不符合条件的文档进入重排序。
- `metadata_condition` 可省略或为 null，默认 `and`，也支持 `or`；空条件列表不限制结果。
- 字段 `name` 是字符串。支持直接键名，也支持 `author.name` 这类嵌套路径，直接键名优先。

完整支持 18 个运算符：

| 运算符 | 本项目的比较规则 |
| --- | --- |
| `contains` / `not contains` | 字符串子串，或字符串在元数据列表中；区分大小写 |
| `start with` / `end with` | 字符串前缀/后缀 |
| `is` / `is not` | 原值相等/不等 |
| `in` / `not in` | value 必须为字符串数组；元数据为列表时检查是否有任一交集 |
| `empty` / `not empty` | 缺失、null、空字符串、空数组、空对象视为空；0 和 false 不为空 |
| `=` / `≠` / `>` / `<` / `≥` / `≤` | 有限数字比较，支持数字字符串并保留大整数精度；不把布尔值视为数字 |
| `before` / `after` | ISO-8601 日期/时间或 Unix 秒；没有时区时按 UTC |

除 `empty` / `not empty` 外必须提供 value。缺失或 null 字段不满足其他比较，包括否定运算符。字符串操作、数值及日期转换遇到不兼容类型时不匹配；`is` / `is not` 与 `in` / `not in` 使用原值相等或成员比较。不合法的请求条件返回 422。

错误始终使用非 200 状态及 `error_code`、`error_msg`：

| HTTP | error_code | 含义 |
| --- | --- | --- |
| 401 | 1001 | Authorization 缺失或格式错误 |
| 403 | 1002 | API Key 错误 |
| 404 | 2001 | 知识库不存在 |
| 422 | 1003 | 请求或筛选参数无效 |
| 503 | 2002 | 旧索引待迁移、索引不可用或 embedding 配置不匹配 |
| 502 | 3001 | embedding / rerank 调用失败或响应无效 |
| 500 | 5000 | 未预期内部错误 |

查询扩展由 `QUERY_EXPANSION_ENABLED` 控制，默认关闭，默认模型为 `QUERY_EXPANSION_MODEL=qwen3.7-flash`。开启后，该模型会生成最多 3 个同义或相关搜索问句，与原问题共同用于向量召回；BM25 和重排序仍使用原问题。它不生成最终回答，会增加模型调用和耗时；扩展失败时记录警告并回退到原问题。embedding 和 rerank 失败不会伪装成空结果。

## BM25 混合检索

默认流程：

```text
元数据过滤 → BM25 关键词召回 + 向量语义召回 → RRF 融合去重 → 重排序 → 阈值过滤
```

- 每路默认取 `RECALL_TOP_K=20` 条；若请求 top_k 更大，每路同步提升。BM25 只返回有关键词命中的记录，不用零匹配记录补足数量。
- RRF 按排名融合，不直接相加 BM25 原始分数与余弦相似度。融合后最多取 `max(HYBRID_TOP_K, top_k)` 条，默认 40 条，交给现有分批重排序。
- 关键词索引从 SQLite 当前快照中的标题和正文构建，在内存中随 revision 缓存和刷新，不新增持久化文件或依赖。已有新版 SQLite 索引无需重新生成向量，重启服务即可启用；旧版 FAISS 索引仍需迁移。
- 保留完整标识符，例如 `catch_tell`、`knowledge_id`，同时加入下划线、连字符、驼峰组成词。统一大小写及全半角，识别 Markdown 转义的下划线。中文采用单字和相邻双字匹配，不依赖词典分词。
- 标题、正文分别计算 BM25，标题权重默认 2。未开启词干还原或同义词扩展；语义表达和跨语言查询继续由向量召回补充。
- 查询扩展开启时，原查询及扩展查询共同形成一路向量排名；BM25 使用原查询，避免多个扩展查询重复获得融合权重。
- 删除、清空、缩短文档及拆分变化会更新 BM25 缓存。两路共享同一文档快照，元数据和结果 ID 保持一致。

```dotenv
BM25_ENABLED=true
RECALL_TOP_K=20
HYBRID_TOP_K=40
RRF_K=60
BM25_K1=1.2
BM25_B=0.75
BM25_TITLE_WEIGHT=2.0
```

`BM25_ENABLED=false` 恢复原有纯向量召回。修改以上参数不改变向量空间，不需要调用 embedding 重新建库；重启服务以加载配置。

`RERANK_ENABLED=true` 时，最终 score 和阈值仍使用重排序模型分数。关闭重排序且启用 BM25 时，分数为 `sum(1 / (RRF_K + rank)) / (2 / (RRF_K + 1))`：两路均第一名为 1，仅一路命中最高为 0.5。它表示排名一致程度，不是相关概率，也不等同于向量相似度；阈值设为 0 可先观察结果。没有关键词命中时仍使用向量候选；embedding 或 rerank 故障继续明确返回 502，不会静默掩盖为正常结果。

## 更新、迁移与存储

```bash
python generate_index.py handbook       # 新增、修改、删除、清空同步
python generate_index.py --all          # 更新全部知识库
python generate_index.py --all --check  # 全部预检查
python generate_index.py handbook --rebuild  # 强制重新生成所有向量
```

每个知识库保存为 `data/<knowledge_id>.sqlite3`：完整文档或兜底分段的正文、元数据与向量在一个事务中发布，消除双文件不同步和向量 ID 错配。未变化文档复用向量；配置、标题或元数据改变会更新受影响文档。变更 embedding 模型、接口地址或维度后，下次建库会自动重新向量化全部文档；查询服务在重建完成前明确返回 503，避免混用向量空间。模型供应商在同一模型名下升级向量空间时，请执行 `--rebuild`。

某些 OpenAI 兼容 embedding 接口会在批量响应中把所有记录编号都返回为 `index=0`。服务会丢弃这批无法可靠对应文档的向量，记录警告，并在当前模型客户端中改为逐条请求；其他编号异常仍报错。兜底会增加请求数，首次探测还会重复消耗这批输入的额度。已知接口存在此问题时，可设置 `EMBEDDING_BATCH_SIZE=1` 跳过批量探测。

在线召回从 SQLite 快照或内存缓存读取正文，不重新打开原始文件；`metadata.path` 仅用于来源标识。重排序模型与 Dify 接收实际正文，修改原始文件后须重新执行索引命令才会生效。

向量召回采用 NumPy 归一化点积，关键词召回采用本地 BM25 倒排索引，适合本地中小规模知识库。各进程缓存最多 `CACHE_SIZE` 个知识库，每次请求通过数据库 revision 检查更新，无需重启；增加文档量时请关注内存和线性扫描耗时。

从旧版升级时，原 `*_index.faiss`、`*_meta.db` 会保留，不尝试复用旧分块向量。先执行 `--check`，再正常建库生成新格式。默认不读取旧索引，避免返回截断文档或错配内容。普通超限文档默认自动拆分；原始文件超过 2 MiB 硬上限或启用严格模式时，按校验错误调整文档或配置。

同一知识库的并发构建会检测版本冲突，失败的任务应重新执行。`--all` 按知识库逐个处理，其中一个失败不会阻止其他库；任意失败时退出码为 1。备份、发布时以成功的数据库事务为准。

## 配置与运行

全部选项见 [.env.example](.env.example)。系统环境变量优先于项目根目录 `.env`；相对路径以项目根目录解析，不依赖启动所在目录。

| 配置 | 默认值 / 用途 |
| --- | --- |
| `EMBEDDING_MODEL` / `RERANK_MODEL` / `QUERY_EXPANSION_MODEL` | 模型名称 |
| `EMBEDDING_BASE_URL` / `RERANK_API_URL` / `QUERY_EXPANSION_BASE_URL` | 对应账号的接口地址 |
| `RERANK_API_FORMAT` | `dashscope`；也支持扁平请求/响应的 `compatible` 格式 |
| `EMBEDDING_DIMENSIONS` | 0 使用模型默认值 |
| `QUERY_EXPANSION_ENABLED` / `RERANK_ENABLED` | false / true |
| `RECALL_TOP_K` | 每路 20；自动提升到请求 top_k，最终不超过可用文档数 |
| `BM25_ENABLED` | true；false 恢复纯向量召回 |
| `HYBRID_TOP_K` / `RRF_K` | 融合候选上限 40（至少请求 top_k）/ 排名常数 60 |
| `BM25_K1` / `BM25_B` / `BM25_TITLE_WEIGHT` | 1.2 / 0.75 / 2.0 |
| `EMBEDDING_BATCH_SIZE` | 10 |
| `RERANK_BATCH_SIZE` / `RERANK_MAX_BATCH_CHARS` | 4 / 80000，按检索记录分批 |
| `MAX_DOCUMENT_BYTES` / `MAX_DOCUMENT_CHARS` | 65536 / 20000，每条向量化记录包含标题和元数据 |
| `OVERSIZED_DOCUMENT_POLICY` | `split` 自动拆分超限输入，`reject` 严格拒绝 |
| `MAX_SOURCE_BYTES` | 2097152，原始文件 2 MiB 硬上限 |
| `MAX_QUERY_CHARS` | 2000 |
| `REQUEST_TIMEOUT` / `MAX_RETRIES` | 每次模型请求 60 秒 / 最多重试 2 次 |
| `CACHE_SIZE` | 每进程最多缓存 8 个知识库 |
| `HOST` / `PORT` | 0.0.0.0 / 8080 |

修改 `requirements.txt` 或从旧版升级后，应先执行 `python -m pip install -r requirements.txt`。Windows 启动脚本会补装缺少的模块，但不会在每次启动时自动升级已有依赖。

默认保留传统 DashScope 地址以兼容旧配置。工作空间账号可能需要 `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1` 和对应的 `/api/v1/services/rerank/text-rerank/text-rerank`；请用控制台提供的 API Host，密钥、模型和地域必须匹配。更换同协议模型只需修改环境变量并重启；切换 embedding 还需建库。

服务使用一个共享 Dify API Key；按知识库分文件存储，不提供每库独立用户权限。模型处理通过配置的外部 API 完成，只有文档与索引存储在本地。无需配置生成回答的 LLM，该部分由 Dify 应用负责。

## 开发验证

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

`tests/test_dify_contract.py` 在 HTTP 层覆盖官方请求格式、全部 18 个运算符、必填字段、阈值边界和响应约定。测试使用临时目录和模拟 HTTP/模型响应，不消耗模型额度。覆盖完整 Dify 筛选运算符、鉴权、整篇返回、增量增删改、配置变更、失败保留旧索引、缓存更新、重排序分批、模型异常、超限拆分、UTF-8 字节限制、正文完整性、分段增删同步、关键词补召回、混合检索分数、关键词缓存刷新、MDX 文本入库、批量向量编号异常兜底，以及运维脚本的交互参数和 HTTP 错误处理等。

## 官方参考

- [Dify 文档索引](https://docs.dify.ai/llms.txt)
- [Dify External Knowledge API](https://docs.dify.ai/en/self-host/use-dify/knowledge/external-knowledge-api)
- [阿里云向量与重排序模型](https://help.aliyun.com/zh/model-studio/embedding-rerank-model)
- [阿里云文本向量 API](https://help.aliyun.com/en/model-studio/text-embedding-synchronous-api)
- [阿里云重排序 API](https://help.aliyun.com/en/model-studio/text-rerank-api)
