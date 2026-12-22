# kb-mesh

「多租户知识库中台」的 Python 后端实现:Milvus × Neo4j 双库融合检索、LangGraph 在线编排(中断/恢复 + 五层幻觉防御)、Celery 离线索引、评估双闭环与全链路可观测。

需求与设计依据见 [`docs/需求清单.md`](docs/需求清单.md) 与 [`docs/技术实现文档.md`](docs/技术实现文档.md);设计回填见技术文档 v0.2。

## 技术栈

| 层 | 选型 |
| --- | --- |
| Web | FastAPI + SSE(`sse-starlette`) |
| 编排 | LangGraph 1.2 + `AsyncPostgresSaver`(schema `lg`) |
| 存储 | PostgreSQL 16(业务/观测/检查点)、Milvus 2.5(向量 + 双 BM25)、Neo4j 5(图谱) |
| 异步 | Celery(Redis broker) |
| 模型 | 百炼兼容接口:qwen3.8-flash / text-embedding-flash / text-rerank / omni-flash |

## 目录

```
src/kbmesh/
  api/            FastAPI 应用、路由、SSE
  agents/         LangGraph 状态图、节点、五层防御、Runtime/检查点
  retrieval/      三路召回、RRF、图谱五步、融合精排
  ingest/         解析/切片/向量/图谱写入/Celery 管道
  eval/           四层指标、可续跑运行器、LLM judge、在线评估
  observability/  版本化单价表、按租户聚合
  db/             模型、仓储、Alembic 迁移
  security/       令牌、密码、租户中间件
scripts/          能力探针、三段式初始化、种子数据
tests/            验收测试(数据层/隔离/恢复全部打真引擎)
```

## 1 分钟离线产品演示

无需安装依赖、模型密钥或数据库，Python 3.11+ 即可运行。演示调用真实的引用守卫和评估指标，
并使用虚构客服文档、模拟检索结果及答案检查发布门禁：

```bash
python scripts/demo_eval.py               # 预期 gate: pass，退出码 0
python scripts/demo_eval.py --regression  # 注入回归，预期 gate: fail，退出码 1
```

输出按有证据/无证据两个场景列出检索召回、引用有效率、正确拒答及相对基线的变化。
这是确定性的评估流程示例，不是在线模型质量、完整 RAG 检索效果或生产跑分；完整服务仍需下文中间件和专用测试环境。

## 快速开始

```bash
# 1) 创建虚拟环境并按已检入锁文件安装（需 uv 和可访问锁文件的包源）
uv sync --locked --extra dev

# 2) 先按 docs/RELEASE_READINESS.md 配置独立测试环境的 .env 与 deploy/.env
# 本机 Milvus/Neo4j(只绑 127.0.0.1)
docker compose --env-file deploy/.env -f deploy/docker-compose.yml up -d

# 3) 建库/迁移/集合/约束(顺序即上线顺序)
.venv/bin/python scripts/bootstrap_stacks.py

# 4) 测试
.venv/bin/pytest

# 5) Lint
.venv/bin/ruff check src tests scripts

# 6) 仅独立开发数据库：可选演示租户及固定示例账号（生产、共享环境禁止）
.venv/bin/python scripts/seed_demo.py --confirm-development

# 7) 在独立终端启动 worker（默认队列；自定义时确保 worker 与 API 一致）
.venv/bin/celery -A kbmesh.core.celery_app:celery_app worker -Q kbmesh.ingest -l info

# 8) 后端
.venv/bin/uvicorn kbmesh.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

PG / Redis / 业务 MinIO 由部署环境提供,地址与凭据通过 `.env` 注入;本仓库只在本机 Docker 起 Milvus 与 Neo4j。`KBMESH_DASHSCOPE_API_KEY` 仓库内保持占位 `sk-xxx`,真模型验收只在临时注入环境变量的那一条命令上跑。

## 浏览器知识库工作台（SaaS 后端）

启动完整后端后，打开 `http://127.0.0.1:8000/workspace`。使用管理员分配的租户 ID、账号、密码登录；登录只用于获取签名访问令牌，所有业务接口仍由服务器验签与租户隔离。浏览器不保存令牌到本地存储，退出或刷新会清除内存令牌。仅在本机联调时使用 HTTP，任何外网部署必须使用 TLS、隔离环境配置及完整租户验收。

- 租户管理员：创建知识库、上传文档、轮询索引状态、确认后重索引。
- 读者：浏览授权知识库和文档、提问并确认改写、阅读回答或拒答及引用元数据。
- 问答通过真实 `/api/ask` + `/api/threads/{id}/resume` SSE 接口，引用可打开已授权的文档元数据；当前无原文预览接口。

本页面不提供自助注册或托管服务，也没有另建 SQLite、替代 Milvus/Neo4j 或使用模拟回答。完整后端、索引 worker、PostgreSQL、Redis、对象存储、Milvus、Neo4j 及模型配置都必须正常。在独立可丢弃的开发数据库中可通过 `python scripts/seed_demo.py --confirm-development` 初始化演示账号，严禁向生产环境写演示账号。浏览器接口合同测试：`node --test tests/workspace_contract.test.cjs`（Node 18+）。这不代替真实共享引擎隔离测试。工作台暂不提供文档编辑、物理删除或知识库删除；避免仅清除数据库记录而遗留共享索引与对象。

## 能力探针

以下探针只能在专用、可丢弃测试环境运行；部分会建/删除数据，模型探针会联网计费。
不要指向现有生产集合或使用真实数据。改 schema 或怀疑引擎行为时再跑:

```bash
.venv/bin/python scripts/verify_milvus.py
.venv/bin/python scripts/verify_neo4j.py
.venv/bin/python scripts/verify_checkpoint.py   # LangGraph 检查点 C1–C9
.venv/bin/python scripts/verify_models.py       # 真模型四类 structured 输出
```

## API 面(节选)

- `POST /api/auth/login` — 登录换令牌
- `POST /api/kbs/{kb_id}/documents`、`POST /api/documents/{id}/reindex` — 入库/重索引
- `POST /api/ask` — SSE 问答(route / rewrite_candidates / await_confirm / …)
- `POST /api/threads/{id}/resume` — 确认后续跑(支持断线/重启恢复)
- `POST /api/maintenance/expire-stale` — TTL 到期扫描(租户管理员)
- `GET /api/traces/stats` — 按租户聚合:量/P95/token/成本/拒答率/降级率/路命中
- `GET /api/traces/runs/{id}/online-eval`、`GET /api/online-evals/failures`
- 评估:`POST /api/eval-sets/from-feedback`、`POST /api/eval-runs/{id}/execute`、
  `GET /api/eval-runs/{id}/report`、`GET /api/eval-runs/{id}/regressions`、
  `GET /api/eval-runs/{id}/export.csv`

## 评估与可观测口径

- 四层指标(检索/答案/Agent/系统)在 `kbmesh.eval.metrics`,公式唯一,边界有单测。
- 离线运行器每完成一题提交 `eval_run.cursor_case_id`;中断后续跑不重复计分。
- 报告按 `group_key` 切片,并给出相对基线的逐项差值;劣化超过 `regression_gate` 的样本可导出 CSV。
- 在线评估:格式/引用/安全全量规则 + faithfulness/answer_relevancy 抽样 judge;结果落 `platform.eval_online`。
- 成本:`cost = token_in×单价 + token_out×单价 + rerank 次数×单价`;单价表版本号进 `trace_run.config_snapshot`。

## 安全边界(2026-11-06 安全评审后加固)

- 登录:账号不存在也跑一次 dummy bcrypt,避免时序枚举;bcrypt 放线程池并限并发。失败计数按 `(来源 IP, 账号)` 与账号两个维度在事务内原子累加,超阈值只对失败尝试返回 429;**合法口令永远放行**,不会被刷错密码锁死。单来源 IP 超过 `KBMESH_LOGIN_IP_MAX_FAILURES` 后直接 429、不再执行 bcrypt。`X-Forwarded-For` 仅采信 `KBMESH_TRUSTED_PROXIES` 内的代理,并从右往左取第一个非可信地址。
- 上传:默认单文档上限 50 MiB;ASGI 中间件在 multipart 解析前按 Content-Length/实际字节流拒绝,路由层再分块计数兜底,超限 413;部署时反向代理还应设置同级的 `client_max_body_size`。
- 评估导出:CSV 单元格以 `= + - @` 或制表/回车开头时加单引号,防表格公式注入。
- 图谱路:模型返回的 mentions 最多 5 条、label 最多 128 字符;链接词再按 10 条上限去重截断,避免外部查询扇出。
- 越权执行评估:先写 `role_denied` 审计再抛 403,与其它门禁同口径。

## 里程碑

M1–M4(索引/图谱/融合/多租户)、M5 后端(中断恢复)、M6 后端(评估/成本/降级)已完成;已补充同源浏览器知识库工作台；完整线上 SaaS 验收仍需真实共享引擎测试。

## 开源许可

本项目采用 Apache License 2.0，详见 [LICENSE](LICENSE)。第三方依赖仍适用其各自的许可条款。
