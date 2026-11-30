# 上站第一天作战手册（2026-11-21）

> 目标不是明天证明“VLA 能自己装好”，而是：
> **30 分钟内把「WebUI 客户端 → Mac 中继 → WALLX」跑通、抓到一帧真实请求、选对执行路径，然后开始拿分。**
>
> 原则：**先 passthrough，再 planner；先链路，再效果；模型不动就转保分，不在中继上反复调参。**

---

## 0. 一页时间线

| 时间 | 做什么 | 通过标准 |
|---|---|---|
| T+0–10 | 拿 access，接网，开 WebUI | 三路相机出图、机器人状态正常、急停可用 |
| T+10–20 | SSH 上机器人，传 task JSON，改 WebUI 模型地址 | 任务列表出现自定义 Case；model address 可保存 |
| T+20–25 | 本机 `onsite_probe` 验 WALLX | 打印出 `wall-x` 与版本号 |
| T+25–35 | passthrough + `--dump-frame`，跑 2–3 轮 | 日志有 `session_start` / `frame_dump` / `chunk` |
| T+35–45 | 决策：模型动不动？走哪条路 | 选定 planner 或保分方案 |
| T+45–60 | 起 Case 1 schedule，先跑 3 轮测速 | 算出总时长能否装进 480 s |
| T+60 起 | 正式跑、记录、复盘 | 每轮留下日志和数据 |

**只有 15 分钟时的最小路径**：T+20 的 probe → T+25 的 passthrough 一轮 → T+35 的决策。其余全部可后补。

---

## 1. 本地进度总结（截至 11-16）

### 1.1 已经做出来的东西

| 层 | 内容 | 位置 |
|---|---|---|
| 协议/中继 | 官方 harness 的加固版：passthrough、RTC 校验与转发、上游断链重连、结构化日志、三相机/双臂校验；新增 `--dump-frame`、`--drop-extra-views`、回复里的 `rtc` 状态 | `demos/harness.py` |
| 编排 | 开放环五段式 planner（忽略 goal 文本，按会话请求计数推进）；Case 2 视觉规则 planner；状态反馈 servo（仿真中失败，留作恢复层） | `demos/demo_2_snapfit_carrot/` |
| 仿真 | MuJoCo 4.0.1 + 官方 X2Real G 夹爪 USD（`ex001_6r.usd`，SHA-256 固定）+ 真实 WALLX；v17/v18 四件场景、RTC 6 行循环、bench 矩阵 | `experiments/v11/vla/sim_robot.py` |
| 视觉 | 蓝壳/杯子/红件检测、相机到桌面反投影、CV 对准（蓝壳平面误差 6.99–8.40 mm，长轴 0.59–1.58°） | `blue_cv.py`、`demos/cup_on_tray/vision.py` |
| 机械/CAD | v11 → v12（200%）→ v14–v18（150%）→ **v19–v21 全白桌面推进版**，最新 **v24**（B 加两个夹爪口、C/D 入口倒角，A/D 沿用 v21）：A 宽盖板（Ø12 一体轴）/ B 长条主体（直槽 + Ø12.6 孔 + 双指孔）/ C 细长内芯（导入斜坡）/ D 短插销；H2C 四盘全白打印项目、STEP 装配校验、装配指南 | `design/v24_gripper_windows/` |
| 文档 | 工位手册、30 分钟清单、VLA 基准、执行器决策、抓取交接、仿真说明、当前状态 | `STATION_*.md`、`VLA_*.md`、`SIMULATION.md` |

### 1.2 已经验证的事情（有数字）

**链路/协议（真实 WALLX，非 mock）**

- 今天复核握手成功：`wall-x` / `2610-dualhead-v2`，`valid_rows=31`，`action_horizon=32`，`action_dim=14`；图像传输同时支持 `base64_jpeg` 与 `jpeg_bytes`（默认 base64）；过载关闭码 `1013`；服务最多 4 台并发/2 个 in-flight。
- RTC 可用：服务接受扁平 `[N,14]` 前缀，**不要发 `s_model`**；6 行 + RTC 循环 15 次里 14 次 `matched_plan`，0 次 re-anchor。
- 中继延迟：短跑 1.1–2.5 s/轮；持续 110 轮中位 **~8 s**、最大 17.3 s；服务端 `infer_ms` 只有 83–116 ms → **瓶颈是传输+排队**。
- 长连接不可靠：三次分别在 1/3/13 轮后断开；每请求重连探针 14/15 成功 → 已实现“断链重连 + 丢弃 RTC 重新锚定”。
- 离线测试全绿：协议/中继 23 项 + 规划/任务 12 项 + 仿真 18 项 = **53 项**（`test_sim_robot` 需要本机 MuJoCo 与 USD 资产，均已具备）。

**编排/预算（仿真）**

- 110 轮表（30/15/30/20/15）在实测延迟下要 ~880 s，**装不进 480 s** → 已缩为 55 轮（v21 表 15/10/15/8/7），8 s/轮时 ~440 s。
- 110 轮仿真演练：110/110 请求完成、五段预算精确，但**零件 0 接触** → 中继和阶段表是“结构”，不是成功保证。
- 预算只解决超时，不解决成功率；阶段表可在离线打印时间线（`--dry-run`）。

**机械/装配（仿真，MuJoCo，v17 几何）**

> 注意：下面这些数字来自 **v17 彩色件**（Ø8 轴/8.4 孔、先装 A/B 再插芯）。v21 白件改成了 Ø12/12.6 转轴、B 直槽、C 端部导入斜坡，装配顺序也变成「桌面推 C → 插 D → 装 A/B」；这些尚未在仿真或实机验证，只能作为“机械上可行”的参考。

- 蓝壳抓取（已对准、31 行、动作筛选、关节伺服）：**4/5**，峰值抬升 16–24 mm，保持 1.02 s。
- 蓝壳抓取 + 插芯串联：抓取 5 次调用、抬升 19.56 mm、保持 1.02 s、芯最终 0.39 mm、壳体位移 0.50 mm → 整链通过（插芯段是脚本控制）。
- 开盖四件装配（A 固定、B 已对准铰轴）：B 压入 0.37 mm、C 推进 0.85 mm、D <0.01 mm，开盖 88°。
- 桌面四件起手（最新）：实时 WALLX 抓 B 19.04 mm/1.02 s/6 次调用；A/B 座 0.96 mm；C 到 10 mm 交接（未插入）；D 未开始。
- 纯脚本双臂对照：C 到位 0.82 mm、壳体位移 5.3 mm → **机械上可行**。
- 手指力/URDF 限位、抓 35% 高度 vs 50% 高度、销/芯导轨、铰链行程都做过量化。

**VLA 行为（关键负面结论，必须记住）**

- v17 四件：pick 0/3、insert 0/3（native）；station layout 0/2、0/2。
- 工位真实执行模式（6 行 + RTC）：同场景 **0/5**；同一场景 31 行 + 筛选 **3–4/5** → **4/5 不能当“工位结果”讲**。
- 杯子（熟悉物体）：仿真里也抓不到（碰撞弹飞、0 指接触）；短指令 `"Pick up the cup."` 规划到 89 mm，是唯一朝目标的说法，但执行仍失败。
- 布局、头部前相机、鱼眼腕相机三个消融都是**负结果**；模型对“朝物体”的指令稳定映射到 -x（朝基座）。
- 结论：**瓶颈是 VLA 在 v17 场景上的 grounding，不是协议、坐标、相机、行数或 RTC。**

### 1.3 还没有验证的

- 任何**真机**接触、真实相机、真实夹爪行程/摩擦力；55 轮表在真实 WALLX 上跑满 480 s 的端到端表现。
- 打印件实际配合：**v21 的 Ø12 轴 / Ø12.6 孔**、B 直槽与 C 导入端的滑动、卡扣保持力、桌面推 C 的摩擦与被动抬升（约 5.7 mm）。
- 现场四件事：WebUI 能不能改 model address、task JSON 能不能导入、SSH 能不能登、现场延迟/端点/鉴权。
- 现场客户端的图像编码与额外视角（`closeup`）——正是明天要抓的那一帧。
- **v21 白件不在仿真里**：仿真场景仍是 v17/v18 双色 3MF（绿盖/蓝体/橙芯/紫销），v21 的 Ø12 转轴、直槽和桌面推进流程没有建模。仿真结论只用于机械配合与协议，不要拿“蓝壳”配色或旧装配顺序去解释明天的白件动作；CV 色块检测和 VLA grounding 结论也不能直接搬到白件上。

### 1.4 进度判断（主观，用来排优先级）

| 项目 | 就绪度 | 说明 |
|---|---|---|
| 协议/中继/planner 软件 | ~90% | 真实 WALLX + 离线测试已验证，只差现场连通与权限 |
| 工位 demo 可跑性 | ~60% | 脚本、指令表、task JSON 就绪；现场网络/权限/数据格式未知 |
| 机械件/打印件 | ~80% | 设计、打印项目、仿真配合完成；实机配合未验证 |
| VLA 自主整装成功率 | ~10–20% | 仿真全流程 0；只有被编排辅助的单步成功 |
| 演示素材 | ~70% | 仿真视频齐全，实机素材还没有 |

**明天的定位**：主方案 = 开放环 schedule + 人工兜底；副方案 = passthrough 抓数据、判断模型是否“动”；保底 = 手动摆位 / 熟悉物体。

### 1.5 仓库现状

- 主 worktree `~/Documents/Projects/2026_x_square_robot_hackthon`：分支 `sim-vla`，**已合并 `origin/main`**（v19/v20/v21 白件设计与装配指南），站台指令表已按 v21 重写。
- 第二个 worktree `~/.local/share/opencode/worktree/ca8947/cv-pipeline`：分支 `cv-pipeline`，v17 table-start / seat 的实验结果；已提交推送。
- 远端 `main` 现为 v21 设计线（`fb8b907`）。

**建议**：明天工位就用主目录（协议、planner、v21 指令表、文档、task JSON 都在）。两个分支都已推送，**现场不要再切分支或合并**。

---

## 2. 出发前（今晚 20 分钟）

### 2.1 三条自检命令（在项目根目录）

```bash
# 1) 离线测试：应全绿（快速版 35 项；要连仿真一起跑就再加
#    demos.demo_2_snapfit_carrot.experiments.v11.vla.test_sim_robot，约 15 s，共 53 项）
participant-guide/.venv/bin/python -m unittest \
  demos.test_harness \
  demos.cup_on_tray.test_cup_agent \
  demos.demo_2_snapfit_carrot.test_snapfit_agent \
  demos.demo_2_snapfit_carrot.test_schedule_agent

# 2) 连通性预检：应打印本机 IP、端口可绑、WALLX 握手成功
participant-guide/.venv/bin/python -m demos.onsite_probe \
  --guide-key API_Tutorial_and_User_Guide.docx

# 3) planner 时间线：应打印 total 55 requests
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent \
  --case 1 --parts v21 --dry-run | tail -1
```

### 2.2 装备

- Mac + 充电器；**USB-C 转以太网 + 网线**（现场大多是 LAN/有线，Wi-Fi 不一定通到机器人网段）；插线板。
- 手机热点（备用，但注意可能不在机器人网段）。
- 打印件：**v21/v24 全白四件 A/B/C/D 两套**（v24 只重打 B/C；A/D 用 v21 件；旧的 Ø8/Ø10 件不要混用）。B 上有两个夹爪口，可从上方夹住中桥。确认包含 test print。
- **黑色马克笔**（粗 + 细各一支）：按 v21 指南画——每件一个固定朝向箭头；两宽面分别画**圆点/三角**；窄侧画**一道/两道**短线；避开夹爪遮挡和摩擦配合面。画完用默认 `--parts v21`。
- 卡尺（可选，验配合）、标签纸/笔（给零件和线做标记）。
- 存储：把仓库、手册、task JSON 拷一份到桌面，现场不用找路径。

### 2.3 文件与凭证

- `API_Tutorial_and_User_Guide.docx`（含 key，**不要截图/不要传公开仓库/不要投屏**）；更稳妥的是现场把 header 存成 JSON，`chmod 600` 后走 `WALLX_HEADERS_FILE`。
- 两份 task JSON：`demos/demo_2_snapfit_carrot/local_snapfit_carrot.json`（Case 1/2，timeout 480）、`demos/cup_on_tray/local_cup_on_tray.json`（备用）。
- 本手册 + `STATION_30MIN.md` 的离线副本。
- 确认 `participant-guide/.venv` 能跑（Python 3.13.5），`ffmpeg` 在 PATH（只影响录视频）。

### 2.4 今晚不要做的事

- 不要为了“再提高成功率”改 planner 结构或阶段表——没有现场数据支撑，改动只会增加明天的不确定性。
- 不要把未验证的 4/5 蓝壳抓取当成工位方案；它依赖 31 行 + 筛选 + 仿真真值。
- 不要在带 key 的 docx 上做任何对外操作。

---

## 3. 现场 0–10 分钟：拿到 access、打开 WebUI

### 3.1 现在手里有什么、还缺什么

| 项目 | 现在 | 说明 |
|---|---|---|
| WALLX 云端点 + key | **有** | 从本地 `API_Tutorial_and_User_Guide.docx` 提取；今晚已实测握手成功（`wall-x` / `2610-dualhead-v2`） |
| 机器人 IP | **没有** | 指南里的 `10.136.22.169` 只是示例，不是分配给你们的 |
| WebUI 地址 / 登录方式 | **没有** | 现场给；通常就是 `http://<robot-ip>/`，登录页选 Local Environment |
| SSH 账号密码 | **没有** | 指南示例 `<user>@<ROBOT_IP>`；传 task JSON、查进程、反向隧道都要用 |
| 现场 WALLX endpoint | **没有** | 可能仍是云 `wss://...`，也可能是 LAN `ws://host:port` |
| 网段 / 接入方式 | **没有** | 你的 Mac 必须和机器人互达 |

> 对，**目前还没有分享机器 access 和 WebUI**：仓库里只有指南给的示例地址，没有任何分配信息。到现场先要齐下面 6 样，再动手。

### 3.2 向主办方要这 6 样（缺一样都会卡住）

1. **机器人 IP / hostname**
2. **WebUI 地址**与登录方式（`http://<IP>/`，登录页选 **Local Environment**；如需账号也要）
3. **WALLX endpoint**：云 `wss://maas-api.x2robot.com/v1/vla/wallx`，还是现场 LAN `ws://host:port`
4. **WALLX 鉴权**：API key / handshake header（存成 JSON，`chmod 600`）
5. **SSH 账号**（`<user>@<ROBOT_IP>` + 密码/密钥）——传 task JSON 必需
6. **网络信息**：SSID/网段、Mac 是否同网段、是否允许自带电脑接入

### 3.3 怎么打开 WebUI

主路径（同一网络）：

```bash
# 1) 接网后先确认 Mac 和机器人互达
ipconfig getifaddr en0          # 有线网卡可能是 en5/en6，用 ifconfig 找
ping -c 3 <robot-ip>
nc -vz <robot-ip> 80

# 2) 浏览器打开
open "http://<robot-ip>/"       # 登录页选 Local Environment
```

打不开的三种情况：

| 现象 | 原因 | 处理 |
|---|---|---|
| `ping` 都不通 | 网段/网线/VLAN 不对 | 换口、换网线、问主办方网段 |
| `ping` 通但 80 不通或页面空白 | WebUI 只监听机器人本机，或被防火墙挡 | SSH 本地转发：`ssh -N -L 8080:127.0.0.1:80 <user>@<ROBOT_IP>`，浏览器开 `http://127.0.0.1:8080/` |
| 机器人完全不可达 | 不在同一网段且无路由 | 要一个会场可达的 WebUI 地址/跳板，或先确认 SSH 通不通 |

打开后立刻做三件事：**三路相机出图 / 机器人状态正常 / 急停按一次有效**。然后在 WebUI 里找 **Edit Model Configuration**——能不能改 model address 决定中继能不能插进去。

### 3.4 接入与 WebUI 验收

```bash
# 找到本机可被机器人访问的 IP（有 USB 网卡时 en0 可能不是它）
ifconfig | grep "inet " | grep -v 127.0.0.1
participant-guide/.venv/bin/python -m demos.onsite_probe --robot <robot-ip> --no-wallx
```

- [ ] 浏览器打开 `http://<robot-ip>/` → 选 **Local Environment** → 进入任务管理页
- [ ] 三路相机（front / left_wrist / right_wrist）5 秒内出图
- [ ] 机器人状态正常、**急停可见**
- [ ] 手动按一次停止，确认 WebUI 会停会话（安全红线，先验）

**不通过就不要往下走**：换网线/换网段/确认 IP 分配，或找主办方要你能访问的地址。

---

## 4. 10–20 分钟：机器人侧权限与任务导入

```bash
# 1) 登上机器人，确认没有别的控制进程在跑（指南明确：不要起第二个控制节点）
ssh <user>@<ROBOT_IP>
ls -l /home/xr/diversity/
ps aux | grep -i -E "infer|client|x2robot" | grep -v grep
exit

# 2) 传 task JSON
scp demos/demo_2_snapfit_carrot/local_snapfit_carrot.json \
  <user>@<ROBOT_IP>:/home/xr/diversity/
```

- [ ] WebUI → Task Management → 刷新，出现 `Demo 2 - SnapFit Carrot`
- [ ] 打开 Case 1，确认 instruction / 场景 / 评分项 / timeout(480 s) 正确
- [ ] **Edit Model Configuration**：
  - `model_address = ws://<mac-ip>:8001`
  - `mode_type = EndPose`，`infer_type = sync`
  - `async_params` 照抄：`api_schema=public_v2`、`embodiment=quanta_x1_pro/gripper-g`、`normalization=provided`、`control_context=masked`
- [ ] 保存后确认覆盖已生效（覆盖写在 `/home/xr/diversity/local/state/model_overrides.json`，**优先级高于 task JSON**；不生效就 Restore Default 再填，注意 Restore Default 可能清掉 key）

> **模型地址能不能改，是全场最重要的一件事**（工位手册里的未知项 #1）。改不了 → 中继插不进去 → 只能走 §10.3 的保底路线。

---

## 5. 20–25 分钟：WALLX 直连 smoke

```bash
# 云端点 + 本机 key
participant-guide/.venv/bin/python -m demos.onsite_probe \
  --robot <robot-ip> --guide-key API_Tutorial_and_User_Guide.docx

# 现场给的是 LAN 端点（无鉴权）时：注意 WALLX_ENDPOINT 在 import 时读取，必须在启动前 export
export WALLX_ENDPOINT="ws://<host>:<port>"
participant-guide/.venv/bin/python -m demos.onsite_probe --robot <robot-ip> --no-wallx
```

- [ ] 打出 `WALLX handshake: wall-x <version>, valid_rows=31`
- [ ] 图像传输列出 `base64_jpeg`（以及可能的 `jpeg_bytes`）

失败：key 过期/端点不对/需要现场 LAN 端点。**这一步和机器人无关**，先在 Mac 上单独解决，别把问题混进 passthrough 里。

---

## 6. 25–35 分钟：passthrough 打通（最关键 10 分钟）

```bash
participant-guide/.venv/bin/python -m demos.harness --passthrough \
  --host 0.0.0.0 --port 8001 \
  --dump-frame --upstream-retries 4 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

WebUI 的 model address 已是 `ws://<mac-ip>:8001` 后，**只跑 2–3 轮**（别多跑，先把一帧看明白）。

### 日志逐条验收

```json
{"event": "session_start", "goal": "..."}
{"event": "frame_dump", "image_keys": ["front","left_wrist","right_wrist"],
 "images": {"front": {"type": "str", "chars": 123456, "jpeg_prefix": true, "data_url": false}, ...},
 "state_arms": ["left_ee","right_ee"], "extra_request_keys": [],
 "instruction": "...", "rtc": {}}
{"event": "chunk", "index": 0, "stage": "", "instruction": "...", "elapsed_ms": 1800.0,
 "reply": {"keys": ["actions","rtc"], "rtc": {"enabled": true, "reason": "matched_plan"}}}
```

- [ ] 出现 `Harness listening at ws://0.0.0.0:8001`
- [ ] 出现 `session_start`，`goal` 是 WebUI 发的原文
- [ ] `image_keys` **恰好三路**；`images.*.type` 是 `str`（base64）还是 `bytes`
- [ ] `extra_request_keys`：有没有 `closeup` / 未知字段
- [ ] `rtc`：WebUI 有没有发 `use_rtc` / `inference_delay` / `prev_action_chunk`
- [ ] 每轮都有 `chunk`，`elapsed_ms` 是 1000–8000
- [ ] `reply.rtc.enabled` / `reason`（正常应是 `true` / `matched_plan`）
- [ ] **机器人有没有朝零件动**（这一条决定后面的路线）

### 这一帧同时把 5 个未知项定案

| 未知项 | 看哪里 | 处理 |
|---|---|---|
| WebUI 能否改 model address | 第 4 节已验 | 不能 → §10.3 |
| instruction 谁写的 | `session_start.goal` + `frame_dump.instruction` | 我们 planner 会覆盖，不用管原文 |
| 图像是 base64 还是 raw bytes | `frame_dump.images.*.type` | 两种中继都收；若是 bytes 也能转发 |
| 有没有额外视角（closeup） | `image_keys` / `extra_request_keys` | 有 → 重启中继加 `--drop-extra-views` |
| RTC 字段发不发、回什么 | `frame_dump.rtc` + `reply.rtc` | 不发 RTC → 6 行循环会 re-plan，效果差；记录并考虑关 RTC |

**不通过就不要起 planner**：先解决鉴权、端点、IP、防火墙。

---

## 7. 35–45 分钟：决策树

用 passthrough 观察到的“机器人动不动”来选：

| 现象 | 判断 | 走哪条 |
|---|---|---|
| chunk 正常，机器人**朝零件方向动** | 链路和 grounding 都成立 | **A. Case 1 schedule**（§8） |
| chunk 正常，机器人**完全不动/朝基座动** | 与仿真结论一致：grounding 不行 | **B. 手动摆位 + passthrough**；或 **C. 熟悉物体短指令** |
| WebUI 连不上中继 | 网络/防火墙/网段 | §10.1 反向 SSH 隧道 |
| model address 改不了 | 不能插中继 | §10.3 保底 |
| `1013` | 服务过载 | 等 5–10 s，重开会话 |
| `1011` | 中继主动关（上游断/planner 结束） | 重启中继 + 新会话 |
| `cb_prefix_mismatch` | RTC 前缀不被持有 | WebUI 关 RTC 再跑（或忽略 RTC） |

**原则：模型不动就转 B/C，不要在中继上反复调。** 明天的时间应该花在“能拿分的动作”上，不是继续验证一个已经被仿真判负的路径。

---

## 8. 45 分钟以后：正式跑 Case 1

### 8.1 起 schedule

```bash
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent \
  --case 1 --parts v21 \
  --host 0.0.0.0 --port 8001 --upstream-retries 4 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

阶段与预算：`core_push` 15 → `pin` 10 → `ab_seat` 15 → `fold` 8 → `place` 7 = **55 轮**。顺序是 v21 的「桌面推 C → 插 D → 装 A/B 翻合」。

**用哪张表**：默认 `--parts v21` 用设计指南的标记语言（"dot face up, arrow forward"），需要先画标记；没画标记就用 `--parts v21plain`（同样的阶段和预算，只按形状描述）。

### 8.2 先测速，再决定预算

跑前 3 轮，取 `elapsed_ms` 中位数 `m`：

```
总时长 ≈ 55 × m
m = 8 s  → ~440 s，装得进 480 s（按原表跑）
m > 8.7 s → 装不进，按 480/ m 等比缩表（最低每段 2 轮），并记录缩了哪几段
m = 3–4 s → 会提前跑完，属正常
```

> 不要用“前 6 帧有没有动”判断成败：指南的循环是「执行 6 帧 + RTC 续接」，不是只看 6 帧就重新规划。

### 8.3 运行中检查（每 30 秒）

- 当前 `stage` / `index` / `elapsed_ms`
- 有没有第一次接触零件（记录时间点）
- 零件是否卡住/被推飞；机械臂是否贴近桌面/基座（**立即停**）

| 现象 | 处理 |
|---|---|
| 连续 30 s 零件完全没动 | 操作员停 → 复位零件 → 重开一轮 |
| 夹爪夹空 / 推不动 C | 停 → 把 C 尾端摆回指尖前方、重新固定 B，重开一轮 |
| 中继打印 `Connection closed` | 重启中继，WebUI 开新会话 |
| `1013` | 等 5–10 s，重开 |
| 机械臂贴近桌面/基座 | 立即停，手动回 home |

### 8.4 结束（2 分钟）

- [ ] 先在 WebUI 停会话（**中继不能代替急停**）
- [ ] 再 `Ctrl-C` 中继（会打印 `Harness exited. Confirm the robot session is stopped in WebUI.`）
- [ ] 保存中继日志（唯一的阶段时序记录）
- [ ] WebUI 里打分、提交，确认本轮结束再开下一轮

---

## 9. 故障速查

| 症状 | 可能原因 | 立刻做什么 |
|---|---|---|
| `nc -z <mac-ip> 8001` 从机器人不通 | 不同网段 / macOS 防火墙 / 绑了 127.0.0.1 | 换网段、允许 Python 入站、`--host 0.0.0.0` |
| WebUI 不显示 chunk | model address 错 / 中继没监听 / 端口被占 | 看 `Harness listening`；`lsof -i :8001` |
| `Harness failed: ValueError` | 请求字段不符合（图像/state/RTC） | 看 `frame_dump`，对照指南字段 |
| `Harness failed: ValueError`（schedule 跑完） | 55 轮用尽 | 正常结束，确认会话并打分 |
| 上游 `1013` | 并发过载（最多 4 台/2 in-flight） | 等 5–10 s 重开 |
| `cb_prefix_mismatch` | RTC 前缀不被持有 | WebUI 关 RTC 再跑 |
| `unexpected_view` | WebUI 发了 `closeup` | 重启中继加 `--drop-extra-views` |
| 图像 `image_decode_failed` | 不是 JPEG / 编码不对 | 看 `frame_dump.images` 的 type/prefix |
| 模型回复正常但机器人不动 | 动作超出工作空间/被客户端拒绝 | 看 WebUI 日志；转保分方案 |
| 日志里 `elapsed_ms` 持续 > 10 s | 传输/排队 | 缩表；或换时段重试 |

---

## 10. 保底方案

### 10.1 机器人访问不到 Mac（不同网段/防火墙）

用 SSH 反向隧道，把 Mac 的 8001 映射到机器人本机：

```bash
# Mac 上先起中继（监听 127.0.0.1:8001 即可）
participant-guide/.venv/bin/python -m demos.harness --passthrough \
  --host 127.0.0.1 --port 8001 --dump-frame \
  --guide-key API_Tutorial_and_User_Guide.docx

# 另开一个终端：把机器人的 127.0.0.1:8001 反向连到 Mac
ssh -N -R 8001:127.0.0.1:8001 <user>@<ROBOT_IP>
```

然后 WebUI 的 model address 填 **`ws://127.0.0.1:8001`**（WebUI 客户端跑在机器人上，localhost 就是隧道）。保持这个 ssh 会话不要断。

### 10.2 没有 SSH / 传不了 task JSON

已有的官方 task 也能用：我们的 planner **不看 goal、只按请求计数推进**，所以即使跑的是机器人上现成的 case，也能执行我们的五段指令。只是评分项对不上，需要人工核。

### 10.3 model address 不能改（插不进中继）

- 只能在 WebUI 里直连 WALLX 跑官方指令，中继和 planner 全部用不上。
- 这时候的交付物变成：**讲技术路线 + 放仿真录像**（v17 四件装配、蓝壳抓取、开盖 88°、蓝壳+插芯串联）。仿真视频在 `simulation_evidence/`，cv-pipeline 目录里还有 v17 table-start 的最新素材。
- 同时向主办方确认是否允许自定义 executor（指南原文是允许的，见 `STATION_EXECUTOR_DECISION.md`）。

### 10.4 手动摆位 + passthrough（最容易拿分）

- 把零件先摆进可达区、白色标记朝向相机，再用 passthrough 跑固定指令或我们的短指令表。
- Case 2 只需要“一颗按钮”，目标小、流程短，优先试。
- 熟悉物体（杯子/勺子）在仿真里也失败，但**现场真实图像可能不同**；`"Pick up the cup."` 是唯一被证实会朝目标规划的说法，值得用 2–3 轮试。

---

## 11. 每轮必须记录（复盘和提交都用得上）

```text
时间：
Case：1 / 2
WebUI 发的 instruction 原文：
是否发 RTC：是/否；reply.rtc：enabled=___ reason=___
阶段轨迹：stage@index（例如 core_push@0-14, pin@15-24, ab_seat@25-39…）
elapsed_ms：min / median / max
机器人实际动作：动了/没动/朝哪
接触与结果：第一次接触零件的时间；夹空/推飞/卡住
WebUI 评分：
失败症状：
```

---

## 12. 命令卡片（复制即用）

```bash
# 项目根目录
cd ~/Documents/Projects/2026_x_square_robot_hackthon
P=participant-guide/.venv/bin/python

# 预检（IP / 端口 / 机器人 / WALLX）
$P -m demos.onsite_probe --robot <robot-ip> --guide-key API_Tutorial_and_User_Guide.docx

# 传任务
scp demos/demo_2_snapfit_carrot/local_snapfit_carrot.json <user>@<ROBOT_IP>:/home/xr/diversity/

# passthrough + 一帧诊断（先跑 2–3 轮）
$P -m demos.harness --passthrough --host 0.0.0.0 --port 8001 \
   --dump-frame --upstream-retries 4 --guide-key API_Tutorial_and_User_Guide.docx

# Case 1 五段 schedule（55 轮）
$P -m demos.demo_2_snapfit_carrot.schedule_agent --case 1 --parts v21 \
   --host 0.0.0.0 --port 8001 --upstream-retries 4 \
   --guide-key API_Tutorial_and_User_Guide.docx

# 反向隧道（机器人访问不到 Mac 时）
ssh -N -R 8001:127.0.0.1:8001 <user>@<ROBOT_IP>

# 离线看时间线
$P -m demos.demo_2_snapfit_carrot.schedule_agent --case 1 --parts v21 --dry-run
```

---

## 附录 A：为什么“先 passthrough”不是走过场

- 它能一次性回答 5 个只有现场能回答的问题（能不能改地址、图像编码、额外视角、RTC、instruction 归属）。
- 它的失败模式和中继/planner 的失败模式不同，先隔离掉网络与鉴权问题，后面所有结论才可信。
- 它给出真实延迟，直接决定 55 轮表要不要缩。

## 附录 B：本地仿真复现（备演示用）

见 `demos/demo_2_snapfit_carrot/SIMULATION.md`。最短路径：

```bash
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --two-parts --part-y .09 --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 \
  --preview --out /tmp/sim-preview --video
```

仿真只用于讲清楚“机械可行 + 协议正确 + VLA 的边界”，不作为明天的成功率承诺。
