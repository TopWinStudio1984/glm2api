# GLM Studio

多 GLM 账号聚合网关 —— 把多个**智谱清言网页账号**和**智谱开放平台 API Key** 收进一个账号池，
统一调度轮询，对外只暴露一个 OpenAI 兼容接口和自己发放的 API Key。
管理界面参考了 [grok2api](https://github.com/chenyme/grok2api) 的交互风格（主页账号卡片 + 5h/7d 滚动窗口用量条 + 前端直接增删改）。

## 功能

- **双通道账号池**
  - `web`：chatglm.cn 网页账号（refresh_token），走网页逆向协议，支持 glm-5.4 / glm-5.3 / glm-5.3-flash / glm-5.2 / glm-4.7 / glm-4.6 等全套模型及 `-think` / `-search` 变体，自动刷新 token 并写回、device_id 自动轮换防风控
  - `guest`：游客模式（免登录，额度最低，适合试跑）
  - `official`：智谱开放平台 API Key 直连（[open.bigmodel.cn](https://open.bigmodel.cn)），OpenAI 兼容透传
- **调度**：同优先级轮询 / 优先级顺序，请求失败自动切换下一账号；认证失败冷却、连续失败自动禁用；每账号可设 5h / 7d Token 限额与每日请求限额
- **用量看板**：主页每个账号一张卡片，展示 5h / 7d 滚动窗口用量进度条、今日请求 / Token、7 天成功率、冷却倒计时
- **对外 Key 管理**：前端一键创建 / 禁用 / 删除，支持 RPM、每日请求限额、模型白名单
- **兼容接口**
  - `POST /v1/chat/completions`（流式 + 非流式，支持 tools）
  - `POST /v1/messages`（Anthropic 兼容，Claude Code 可直连）
  - `POST /v1/images/generations`（网页通道绘图）
  - `GET /v1/models`
- **请求日志**：每条请求记录 Key、模型、命中账号、Token、耗时、错误，保留 8 天
- **零构建前端**：管理面板纯静态文件，无 CDN 依赖，国内 VPS 直接可用
- **持久化**：SQLite（WAL），单文件，重启不丢配置

> 图片 / 文件附件：支持 OpenAI `image_url`（含 `data:image/...;base64,...`）与 `file` 附件，会先上传到
> chatglm.cn 官方 `productivity-api/file/chat_upload` 接口再按官网消息结构发送，并对同一文件做哈希缓存避免每轮重复上传。
> 官网该上传接口**要求已登录的 GLM 账号**（在「账号池」中添加的网页账号 refresh_token 即可，游客 token 会被上游拒绝）；
> 日志与提示词会自动剥离 base64 原文，避免刷屏与 token 膨胀。

网页通道的附件日志中，`本轮图片` 是最后一条用户消息里的图片条目数，`历史图片` 是更早用户消息中的条目数。`转发图片` 是最终发送给模型的图片引用数（按文件 ID 去重，含缓存命中），不是本次网络上传次数。

- 普通看图对话保留历史图片。允许 `exec_command` 或 `view_image` 的编程请求不重复附上历史截图，本轮仍可传多图。
- 本轮图片始终作为视觉附件正常发给模型（含带 `<image path="…">` 的 Codex 图片），避免模型看不到像素而转去调用内置 `open_url`；该本地路径只作为元数据保留，不作为图片链接。新返回的 `view_image` 内联图片单列为 `工具图片`，不把图片数据拼入文本。
- 若网页模型误调 `edit_image` 等内置绘图工具且没有正文或客户端工具调用，默认纠偏一次。`绘图纠偏=True` 时不再转发图片，保留文字、路径和文件；如果客户端也无法查看原图，可能需要补充文字说明。普通空回复或浏览器工具重试不会因此去掉本轮图片。

## 快速开始（macOS / Linux 本地）

```bash
cd glm-studio
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

ADMIN_KEY=你的管理密钥 .venv/bin/python server.py
# 默认监听 http://0.0.0.0:8000，管理面板 http://127.0.0.1:8000/admin
```

不设置 `ADMIN_KEY` 时，首次启动会自动生成随机密钥并打印到日志（同时存入数据库）。

## VPS 部署（Docker，推荐）

```bash
# 上传整个 glm-studio 目录到 VPS 后：
cd glm-studio
# 1. 改 docker-compose.yml 里的 ADMIN_KEY 为强随机值
# 2. 启动
docker compose up -d --build

# 查看日志
docker compose logs -f
```

公网访问：
- 管理面板：`http://<你的VPS IP>:8000/admin`
- API 端点：`http://<你的VPS IP>:8000/v1/chat/completions`

防火墙记得放行 8000 端口（或按需改 compose 端口映射）。生产环境建议前面挂 Nginx/Caddy 加 HTTPS。

## 使用流程

1. 打开 `/admin`，用 `ADMIN_KEY` 登录
2. **账号池 → 添加账号**：
   - **网页账号**：浏览器登录 [chatglm.cn](https://chatglm.cn) → F12 → Application → Cookies → 复制 `__Secure-next-auth.session-token` 的值，粘贴为 refresh_token
   - **官方 Key**：在 [open.bigmodel.cn](https://open.bigmodel.cn) 控制台创建 API Key 粘贴
   - 先点「测试」确认可用
3. **API Keys → 创建 Key**：得到 `sk-glm-...`，发给任何 OpenAI 兼容客户端
4. 客户端配置：
   - Base URL：`http://<host>:8000/v1`
   - API Key：`sk-glm-...`

> 注意：创建第一个 Key 之前 `/v1` 接口处于「开放模式」（无需鉴权），创建后立即强制鉴权。公网部署请第一时间把账号和 Key 配好。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `ADMIN_KEY` | 自动生成 | 管理面板登录密钥 |
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `8000` | 监听端口 |
| `DATA_DIR` | `data` | SQLite 数据目录 |

其余调度参数（策略、并发、自动禁用阈值、官方模型清单等）在管理面板「系统设置」里改，实时生效。

## 流式输出与工具调用稳定性（glm-5.4 / glm-5.3 / glm-5.3-flash）

- **思考深度（推理强度）说明**：对网页端新一代模型 `glm-5.4` / `glm-5.3` / `glm-5.3-flash`（含对应 `-think` 变体）：
  - 普通模型名（如 `glm-5.4`）在**携带客户端工具 `tools`** 时，为避免上游触发内置工具空转，默认强制使用 `main_chat` + `low`（即使客户端设置 `reasoning_effort="high"` 也会被覆盖）。
  - 想让**带工具请求走高思考深度**，使用 `-think` 后缀模型：`glm-5.4-think`、`glm-5.3-think`（或 `glm-5.3-flash-think`）。它们会绕过强制 `low`，发送 `chat_mode="deep_thinking"`，上游 `reasoning_effort` 为 `"max"`（未指定或 `low` 时）或客户端指定值（如 Codex 的 `"high"`）。
  - 为避免 `deep_thinking` 在带工具时反复触发上游内置工具空转，`-think` 首轮发生原生内置工具空转后，后续重试会自动降级到 `main_chat` + `low`（可用 `GLM_THINK_SPIN_DOWNGRADE=0` 关闭）。
  - `view_image` 工具返回的图像在当轮会作为视觉附件上传，并在 `tool_result` 文本中明确标注“像素已附带”；历史轮次或未重复附带像素时也会明确说明“并非返回空图像”，避免模型误判工具失败后反复调用平台内置工具导致 502、进而被上层网关标记冷却（503）。
  - 不带 `tools` 时，普通模型收到 `high` / `medium` 会走 `thinking` + `high`。
  - `glm-5.2` 属于旧一代网页协议：`-think` 变体通过 `chat_mode="zero"` 走旧版深度思考通道，与 5.3 / 5.4 的 `selected_model` + `deep_thinking` 机制不同。
- 已适配 chatglm 网页端「增量块 + finish 全量快照」的事件格式，流式输出与最终非流式结果保持一致（修复旧版按快照长度切片导致前半段正文/思考丢失的问题）。
- 上游 SSE 读取改为后台线程 + 队列轮询发送 keepalive，长思考（>30s）不会因 socket 超时后 `cannot read from timed out object` 断流。
- 带 `tools` 时普通正文实时下发；兼容 `<DSML|...>`、重复/交错 `<|DSML|` 标签等模型偶发畸形 DSML，并阻止上游原生 `finish` / 浏览器工具污染工具调用。
- 若上游只输出思考内容、无正文且无工具调用（或流中途 EOF 未产出结果），网关会返回 `upstream_error` 让上层客户端重试，而不是发送空 `stop` 使 Codex 提前结束回合。
- 单次请求默认同账号最多纠偏 3 次（`GLM_NATIVE_SPIN_RETRIES=3`，默认最多尝试 4 轮，`docker-compose.yml` 亦默认设为 3）；`open_url`、`execute_sandbox_code` 与 `generate_image`/`edit_image` 混合出现时也能走完无图重试，不会因第一次重试耗尽预算而直接 502。剥除图片像素重试时会同步移除 `<image path="...">` 本地路径文本，避免模型转去调用平台沙箱读取不存在的路径。
- 容器启动日志与 `/health` 返回 `version` 和 `build`（Git 提交号）。更新部署建议执行 `git pull --ff-only origin main && GLM_BUILD_REVISION=$(git rev-parse HEAD) docker compose up -d --build --force-recreate glm-studio`，再用 `curl -s http://127.0.0.1:8000/health` 核对提交号，避免容器仍在运行旧代码。
- 运行回归测试：`python3 -m unittest discover -s tests`

## 项目结构

```
glm-studio/
├── server.py               # 入口
├── glmstudio/
│   ├── app.py              # FastAPI 组装
│   ├── db.py               # SQLite 存储层
│   ├── pool.py             # 账号池 + 调度器（轮询/冷却/自动禁用/模型路由）
│   ├── public_api.py       # /v1/* 对外接口
│   ├── admin_api.py        # /admin/api/* 管理接口
│   └── glmcompat/          # GLM 网页协议层（vendor 自 glm2api-manage，AGPL-3.0）
├── static/                 # 管理面板（纯静态，无构建步骤）
├── Dockerfile
└── docker-compose.yml
```

## 致谢与许可

- GLM 网页协议实现（token 刷新、签名、SSE 翻译、工具调用转换）vendor 自
  [t479842598/glm2api-manage](https://github.com/t479842598/glm2api-manage)（AGPL-3.0，见 `glmstudio/glmcompat/LICENSE.glm2api-manage`），
  因此本项目整体按 **AGPL-3.0** 发布。
- 管理界面的交互与视觉风格参考 [chenyme/grok2api](https://github.com/chenyme/grok2api)（MIT），前端代码为独立实现。

## 风险提示

网页通道（`web` / `guest`）基于 chatglm.cn 私有网页接口，属于逆向协议：
官方改版可能随时失效；高频使用存在账号被风控的可能。生产关键业务建议以 `official`
官方 API Key 为主、网页账号为补充容量。
