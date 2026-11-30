# 工位执行能力决策（2026-11-15）

## 问题

蓝壳抓取的 4/5 结果依赖仿真侧的 31 行、动作预演筛选和关节伺服约束；
而 WebUI 默认的 6 行 + RTC 执行路径在同一场景是 0/5。因此需要先回答：

> 工位能不能运行一个自定义 executor，在返回动作前做筛选和约束？

## 结论

**可以。** 参与者指南明确允许参赛者在自己的电脑上启动一个**兼容模型协议**的
WebSocket 服务，让机器人客户端连接它：

- `Hackathon_Participant_Guide.docx`：
  "Participants can launch a WebSocket service compatible with the model
  protocol on their own computer. The robot client connects to this service,
  while the harness connects to the WALLX API."
- 同一份指南在动作执行一节还专门列出：
  "When implementing a custom executor, additionally verify the coordinate
  system, left/right arm mapping, gripper range, model sampling interval, and
  execution clock."

因此工位并不是只能"中继 + 原样转发 6 行"。可以把 `demos.harness` 从纯中继
升级为一个 **model-protocol executor**：

```
WebUI client  --ws-->  our executor  --ws-->  WALLX
                         |
                         +-- 读 observation（三路图像 + 双臂 state）
                         +-- 调 WALLX 拿 32 行
                         +-- 在本地/仿真/几何模型上筛选前缀
                         +-- 只返回可执行的 6 行给 WebUI client
```

这不改变官方客户端，也不替换机器人控制进程；所有动作仍由 WebUI client
按协议执行。

## 边界

1. **协议兼容是硬要求**：服务必须返回 `actions.left_ee/right_ee` 的
   `position[32,3]`、`rotation_rpy[32,3]`、`gripper[32]`，最后一行重复。
   客户端只执行它收到的行，因此 executor 可以只返回 6 行有效动作
   （其余行重复或保持）。
2. **不能用仿真真值**：工位没有 MuJoCo 里的接触力、物体真值位姿和抓取
   oracle。仿真中依赖这些信号的筛选必须替换为：
   - 前相机 / 双腕相机的视觉位姿估计（`blue_cv.py` 已在仿真中做到 7–9 mm）；
   - 机器人 state 与上一段动作的执行结果；
   - 保守的几何包络与 IK 可达性检查。
3. **RTC 仍可用**：executor 可以继续发送 `use_rtc`、`inference_delay` 和
   `prev_action_chunk`，也可以像仿真里一样在 `cb_prefix_mismatch` 时
   re-anchor；筛选只影响返回给客户端的行。
4. **安全停止仍由 WebUI 负责**：指南明确平台停止、回零和评分不由模型 API
   完成；executor 不能替代操作员按停止。

## 对当前工作的直接影响

- `VLA_BLUE_GRASP_HANDOFF.md` 的 4/5 **可以作为可迁移结果继续推进**，但
  必须把打分入口从"仿真 contact oracle"换成"视觉 + state + 几何"。
- 纯 `demos.harness --passthrough` 的 0/5 不再是最终答案：它只说明
  "不筛选的中继路径不行"。
- 下一步的实现优先级：
  1. 把 `BlueGraspFeedback` 里依赖仿真真值的判断抽成可替换的
     `ProgressEstimator`；
  2. 先提供仿真 estimator（现有行为，作为回归基线）；
  3. 再提供 CV estimator（前相机蓝壳中心/主轴 + 腕部图像 + state），
     在仿真中要求达到与真值 estimator 接近的抓取成功率；
  4. 最后把 executor 接到 `demos.harness`，在工位用 6 行协议复测。

## 当前决策

短期演示**保留两条路径**：

- 工位若允许自定义 executor：走上面的 6 行筛选路径；
- 若现场只允许原样中继：使用官方/熟悉物体，不把蓝壳 4/5 当作工位结果。

本次继续做仿真串联（蓝壳抓取 → 内芯推进），先把机械和编排链路跑通，
再按上面的接口替换 estimator。
