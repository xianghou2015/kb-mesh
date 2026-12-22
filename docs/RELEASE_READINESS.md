# 发布验收与部署准备

## 0.1.x 当前可交付范围

kb-mesh 是后端开发者工具。仓库带有可复现的离线评估演示和真实引擎适配代码，但没有独立的前端产品或经过本次验收的生产部署。请区分三个发布门槛，不把任何一项替代成另一项：

| 门槛 | 验收方式 | 本次目标 |
| --- | --- | --- |
| A：离线体验 | 真实指标函数 + 虚构样本通过；注入回归必失败 | 可交付 preview |
| B：安装包 | 锁文件安装、wheel 构建、迁移资源、安装后导入 | wheel 结构可验证；完整依赖安装待验 |
| C：完整服务 | 专用环境真引擎、工作器、租户隔离、索引/问答/恢复、备份恢复 | 未完成，完成前不得标为生产就绪 |

## A. 无凭据验收（无需联网）

从仓库根目录，使用 Python 3.11+：

```bash
python scripts/demo_eval.py
python scripts/demo_eval.py --regression
python -m unittest discover -s tests -p 'test_demo_eval.py' -v
```

普通演示退出 0，注入回归退出 1（预期行为），三个 unittest 通过（包括演示账号启动前的显式确认）。
报告中的所有答案、召回及分数均来自明确的虚构样本，不是生产质量或模型表现。
可将输出 JSON 作为发布演示证据。

## B. 安装与打包

用 uv 创建环境并按仓库中的锁文件安装：`uv sync --locked --extra dev`。
锁文件指定包源，应首先确认该包源可信可达；如需换源，应在审核后重新锁定并跑验收，而非悄悄跳过锁文件。
使用系统 Python 3.11+ 亦可运行 A，无需安装服务依赖。

构建通过的验收不等于运行依赖已经全部安装：

```bash
uv build --wheel
```

检查 wheel 中至少有 `kbmesh/api/app.py`、`kbmesh/eval/metrics.py`、
`kbmesh/db/migrations/env.py`、迁移 revisions 和 `script.py.mako`。在独立环境安装 wheel 后再执行导入和 lint。
服务初始化还使用仓库根的 `alembic.ini` 和部署脚本，当前的 wheel **不是** 单独可部署的容器或完整运维包。

## C. 服务集成验收（仅可丢弃的独立环境）

1. 准备独立 PostgreSQL 16 + pgvector（确认扩展及 search_path）、Redis/Celery、业务 S3/MinIO；
   Milvus 和 Neo4j 由 `deploy/docker-compose.yml` 提供。Milvus 专用 MinIO 和业务 MinIO 不可混用。
   现有 compose 为本地开发模板，不能直接作为生产容器编排。声明的容器内存上限合计约 5.25 GiB，
   **不含** PostgreSQL、Redis、业务 MinIO、API/worker 和操作系统；不要在 2 GiB 主机上启动这一套。
2. 从 `.env.example` 创建未入 Git 的 `.env`，替换所有示例端点、凭据和占位符；独立测试租户/数据、
   专用 collection、独立 Neo4j 数据库。为 compose 单独创建 `deploy/.env` 并设置
   `MILVUS_MINIO_PASSWORD` 与 `NEO4J_PASSWORD`。确保 API 的 Neo4j 凭据匹配。
   真实模型调用需要单独授权和预算；不使用真实用户数据作为演示资料。
3. 验证 Docker 镜像来源、磁盘容量和监听地址。明确目标库、collection、快照和备份后按 PG → Milvus → Neo4j
   顺序运行 `uv run python scripts/bootstrap_stacks.py`。这个命令会创建/迁移数据，禁止指向未知目标。
   再运行 `--check` 核对现状；它不是完整回归测试。
4. 执行 `uv run pytest`（真引擎集成测试可能写入/清理测试数据，请勿指向生产）及
   `uv run ruff check src tests scripts`。无数据库不应静默跳过数据层测试。
   `verify_milvus.py` 包含集合清理动作，仅允许在专用测试实例使用。
5. 在不同终端启动 API 与 worker（命令见 README）。验证 `/healthz` 和 `/readyz`。
   `/readyz` 只表示 PG 和 LangGraph 检查点就绪；HTTP 200 不证明检索、模型、队列或对象存储可用。
6. 用合成文档执行登录、上传、worker 索引、支持/不支持的问答及源引用核对、租户越权拒绝、
   中断/恢复、评估报告、费用边界和故障降级。保存精确 commit、依赖版本、通过/失败项。
7. 为上线准备 TLS、最小权限、反向代理请求限制、外部密钥管理、备份及回滚演练。默认演示账号密码
   **不得出现在任何共享或生产环境**；生产配置 `KBMESH_ENV=prod`，需要独立安全评审。

## 故障与放行条件

| 现象 | 处理 |
| --- | --- |
| 锁文件安装失败 | 保留失败记录，检查 Python/包源/锁版本；不要宣称构建完成 |
| 三段式初始化或 readiness 失败 | 停止启动业务，检查专用测试库与引擎；不指向生产重试 |
| worker 收不到任务 | 检查 broker、队列一致性与 worker 日志（不要输出连接串） |
| 答案无可验证引用 | 必须拒答，不放行伪造引用 |
| 测试依赖服务不可用 | 记录为未验收，不能把离线 demo 的绿色状态当集成通过 |

发布人只有在对应门槛全部通过并留存证据时才声明该级别可用。
