# Demo 1: Mood on the Rocks (调酒 Demo)

基于通用阶段监督器（`demos.cups` + `demos.harness`）的调酒任务 Harness，包含：
- **快路径直通 + 同步 VLM 体检门控**（`SyncGateJudge`）：平时 ~70ms 放行，异常或周期节点同步体检纠偏；
- **阶段级非作业臂锁定**（`--stage-arm-filter`）：倒水前三阶段锁定左臂在初始位防止换手，拿勺子与搅拌阶段自动放开双臂（`"arm": "either"`）。

## 桌面道具
- 矿泉水瓶（首轮测试建议先拧开瓶盖，摆放在桌面右侧偏中）
- 红色塑料杯（杯口朝上，摆放在桌面中央）
- 勺子（摆放在桌面易抓取位置）

## 阶段流程（`plans/mood_on_the_rocks.json`）
1. `pick_bottle`（`arm: right`）：右夹爪握住水瓶中段直立提起离桌。
2. `pour`（`arm: right`）：移至红杯口正上方倾斜倒水，掉瓶自动回退重抓。
3. `place_bottle`（`arm: right`）：水瓶回正直立放回桌面并松手。
4. `pick_spoon`（`arm: either`）：自动放开双臂，抓起桌上的勺子柄。
5. `stir`（`arm: either`）：将勺子伸入红杯内画圈搅拌。

## 启动方式（示例：端口 `8003`）
```bash
python -u -m demos.demo_1_mood_on_the_rocks.run \
  --progress-file /tmp/cybermagic_andrew/two_stage_runs/mood_progress.json \
  --reset-progress \
  --final-mode error \
  --gate-model google/gemini-2.5-flash \
  --gate-every 5 \
  --gate-cooldown 2.5 \
  --host 127.0.0.1 \
  --port 8003 \
  --record-dir /tmp/cybermagic_andrew/two_stage_trials \
  --record-tag mood_on_the_rocks_v1_spoon \
  --prewarm \
  --dump-frame
```
