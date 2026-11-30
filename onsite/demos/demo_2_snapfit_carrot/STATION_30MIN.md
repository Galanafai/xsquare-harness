# 上站 30 分钟执行手册（v21 白件版）

一页版。按时间倒排，能打勾就打勾。命令都在项目根目录执行。

---

## T-30 · 摆台与检查（5 分钟）

- [ ] 四件 **v21/v24 全白**零件去毛刺：A 宽盖板（Ø12 一体轴）、B 长条主体（直槽 + Ø12.6 孔 + 两个夹爪口）、
      C 细长内芯（导入斜坡 + D 入口倒角）、D 短插销
- [ ] **A/B 必须是配套的 Ø12/Ø12.6**；不要混用旧 Ø8/Ø10 件（v24 只重打 B/C，A/D 用 v21 件）
- [ ] 黑色记号笔按 v21 指南画：每件固定朝向箭头；两宽面分别画**圆点/三角**；
      窄侧画**一道/两道**短线；避开夹爪遮挡区和摩擦配合面
- [ ] B、C **宽面朝上**平放，C 的厚钝导入端对准 B 的直槽口（"圆点面朝上、箭头朝前"）
- [ ] 用另一只臂或桌面挡块固定 B；确认 C 推进时能沿斜坡自然抬起约 5.7 mm
- [ ] A 宽盖板平放，**Ø12 一体轴朝上**；D 放在旁边，圆点端朝上
- [ ] 三视图都能看到零件和黑色标记：`front` / `left_wrist` / `right_wrist`
- [ ] 夹爪：用指尖能推 C 的尾端（不要夹紧 C 再锁死高度）
- [ ] 急停按一次，确认 WebUI 会话会停
- [ ] Mac 的 IP 能被机器人访问（不要用 `127.0.0.1`）
- [ ] 本机预检通过：`participant-guide/.venv/bin/python -m demos.onsite_probe --robot <robot-ip> --guide-key API_Tutorial_and_User_Guide.docx`

---

## T-25 · 起 passthrough，验证链路（5 分钟）

```bash
participant-guide/.venv/bin/python -m demos.harness --passthrough \
  --host 0.0.0.0 --port 8001 --dump-frame --upstream-retries 4 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

- [ ] WebUI 的 model address 改成 `ws://<mac-ip>:8001`
- [ ] 只跑 **2–3 轮**，不要多
- [ ] 日志出现 `Harness listening at ...`
- [ ] 日志出现 `{"event": "session_start", "goal": ...}`
- [ ] 日志出现 `{"event": "frame_dump", ...}`：图像编码、额外视角、RTC 一次看清
- [ ] 每轮出现 `{"event": "chunk", "index": ...}`，`reply.rtc` 也在里面
- [ ] `instruction` 和 WebUI 发的一致（passthrough 不该改）
- [ ] `elapsed_ms` 在 1000–8000 之间

**这一步失败就不要往下走。** 先解决鉴权、端点、IP。

---

## T-20 · 看 RTC 和关闭码（5 分钟）

- [ ] 如果 WebUI 发 RTC，回复里应看到 `rtc.enabled: true` 和 `reason: matched_plan`
- [ ] 看到 `cb_prefix_mismatch`：WebUI 的前缀格式不对，**记录它**，并在 WebUI 里关掉 RTC 再跑
- [ ] 看到 `1013`：服务过载，等 5–10 秒重开
- [ ] 看到 `1011`：中继主动关闭，重启中继和新会话

> **6 帧是正常的。** 指南的循环是“执行 6 帧 + RTC 续接”，不是只看前 6 帧就重新规划。
> 不要用前 6 帧有没有动来判断成败。

---

## T-15 · 决定用哪个模式（5 分钟）

看 passthrough 下机器人有没有朝零件移动：

- [ ] **朝零件动** → 用 Case 1 schedule（下一步）
- [ ] **完全不动** → 先在 WebUI 里换一句：
      `Push the thin white bar forward into the long white body.`
      看是否靠近；这一步是判断“真实图像下模型会不会 grounding”
- [ ] **还是不动** → 转保分策略：手动摆位 + passthrough，优先完成 A/B 和芯体

---

## T-10 · 起 Case 1 schedule（5 分钟）

```bash
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent \
  --case 1 --parts v21 \
  --host 0.0.0.0 --port 8001 --upstream-retries 4 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

- [ ] 没画黑色标记 → `--parts v21plain`（顺序和预算相同，只是不引用标记）
- [ ] 日志出现 `stage`：`core_push` → `pin` → `ab_seat` → `fold` → `place`
- [ ] 预算 55 轮（15 / 10 / 15 / 8 / 7）
- [ ] 按 8 s/轮估算约 440 s，480 s 内完成
- [ ] 如果站上更快（3–4 s/轮），会提前结束，属正常
- [ ] planner 不会自己固定 B、也不会自己摆 C：这两步靠摆台/操作员

---

## T-0 · 正式跑

- [ ] 再确认一次急停可用
- [ ] 开始 Case 1
- [ ] 每 30 秒看一眼：当前 `stage`、`index`、`elapsed_ms`
- [ ] 记录第一次接触零件的时间点（如果有）

### 运行中什么时候干预

| 现象 | 处理 |
|---|---|
| 连续 30 s 零件完全没动 | 操作员停 → 复位零件 → 重开一轮 |
| 夹爪夹空 / 推不动 C | 停 → 把 C 的尾端摆回指尖前方、B 重新固定，重开一轮 |
| 中继打印 `Connection closed` | 重启中继，WebUI 开新会话 |
| `1013` 过载 | 等 5–10 s，重开 |
| 机械臂贴近桌面/基座 | 立即停，手动回 home |

---

## 结束（2 分钟）

- [ ] 先在 WebUI 停会话
- [ ] 再 `Ctrl-C` 中继
- [ ] 保存中继日志（唯一的阶段时序记录）
- [ ] 记录结果

---

## 必须记录的 3 件事

1. **WebUI 发的 `instruction` 原文**（决定 planner 要不要覆盖它）
2. **是否发 RTC**，以及回复里的 `rtc.enabled` / `reason`
3. **每轮的 `elapsed_ms`**（决定下一轮预算要不要缩）

---

## 一句话提醒

> **先 passthrough，再 planner。**
> **6 帧不是问题，RTC 才是关键。**
> **模型不动就转保分，不要在中继上反复调。**
