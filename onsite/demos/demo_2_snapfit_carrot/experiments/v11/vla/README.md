# v11 WALLX 装配实验

使用 v11 的四件 STL 和仓库给出的装配、桌面拾取变换。实验脚本复用项目 Harness 的 MessagePack 和观测校验，直接调用官方 WALLX。工位用的 Case 2 Agent 未修改。

## 复跑

在项目根目录，用已有虚拟环境安装 Pillow。鉴权可使用 `WALLX_HEADERS_FILE` 或 `WALLX_API_KEY`。如果只有组织方私有指南，可传入 `--guide-key` 和本地 DOCX 路径。脚本不会把鉴权写入实验产物。

```sh
participant-guide/.venv/bin/python -m pip install Pillow
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.run \
  --out /tmp/v11-staged
```

- 默认从散件跑分阶段闭环，首个超预算的阶段会停止闭环。随后为十个阶段分别预置前置状态并独立探测一次。
- `--mode closed --direct` 从同一桌面起点只发总目标。阶段仍用于记录是否推进。
- `--mode probe --near --probe-chunks 2` 为抓取阶段将目标臂移到抓取点上方 35 mm。其余阶段从距目标 21.6 mm、朝向已对齐的位置开始。
- `--render-only` 保存十个阶段的三视角 JPEG，无需联网。

每次推理保存三张图、双臂状态和指令、WALLX 原始动作回包、以及每块执行后的指标。动作回包为双臂各 32 个末端目标帧，每次最多执行前 6 帧，随后重新渲染。抓取检查要求夹爪接近抓取点并闭合，且随后将零件提起至少 15 mm。移动和放开使用 12 mm、20° 的目标门槛，放开阶段还需夹爪打开。

## 实测结果

| 模式 | 真实动作回包 | 观察到的进展 |
|---|---:|---|
| 分阶段闭环 | 6 | 第一阶段抓蓝色主件未通过。执行帧中右夹爪离抓取点最近 124.2 mm。 |
| 只发完整装配目标 | 6 | 同样未通过第一阶段，最近 107.4 mm。 |
| 十阶段独立探测 | 10 | 所有阶段均收到动作，每阶段仅执行一块，未通过完成门槛。 |
| 十阶段近距离探测 | 20 | 预先夹持的蓝色主件通过定位阶段，最终误差 8.5 mm / 2.0°。预先夹持的滑芯最接近目标 14.5 mm。预先夹持的销从 21.6 mm 推近到 7.6 mm，第二块结束为 9.6 mm / 6.8°，夹爪始终未松开。 |

合计 42 次推理。完整闭环未完成装配。近距离定位通过只适用于该预置场景，不能计作从散件完成的阶段。

## 解释边界

相机和初始末端姿态为合成近似，未用工位实拍做标定。仿真用末端运动带动夹持件，用世界坐标中的 CAD 目标检测阶段完成。它没有关节 IK、接触、重力、合盖铰链或碰撞，零件释放后停在当前位置，成功放开时吸附到目标。插销只检查姿态和释放，不模拟实际扣合。阶段目标和抓取臂由脚本指定。一次结果混合了模型、合成图像、坐标约定和动作执行预算的影响。

本机结果位于 `runs/wallx-staged`、`runs/wallx-direct` 和 `runs/wallx-near`。这些目录包含原始回包和图像，已设置为不纳入 Git。

## 混合闭环迭代

```sh
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.run \
  --mode closed --hybrid --pregrasp --frames 18 --chunks 1 --out /tmp/v11-hybrid
```

混合模式在仿真副本里试跑连续的 WALLX 动作前缀，只执行使当前阶段推进的前缀。固定非执行臂，避免它在持有主件时跟随无关动作。可选的 `--pregrasp` 把开着的夹爪移到抓取点上方 12 mm，交给 WALLX 尝试闭合、抬起。模型动作未通过阶段时，使用已知 CAD 抓取点和装配坐标生成末端轨迹。补位通过夹持件随末端移动实现，混合模式不对零件做位姿吸附。最终要求四件均在 1 mm / 1° 内，并释放两只夹爪。

前两轮混合闭环分别测试 12 帧和 18 帧加预抓取。两轮都走完十个装配阶段，十个阶段的通过事件均来自 CAD 补位。第一轮主件定位有一个模型动作块使位置误差从 148.1 mm 降到 60.6 mm，仍需补位修正姿态。早期日志把非执行臂的预测位移也写入 delta，当前版本记录实际执行位移，并用 `wallx_active_arm` 标识混合模式中筛选后的模型动作。

最终释放只验证此运动学模型里的夹爪和零件状态。模型不计算松手后零件会不会落下、铰链会不会脱开或卡扣能否承载。轨迹依赖仿真的精确 CAD 位姿，不能直接作为真机控制。

第三轮 `runs/wallx-hybrid-03` 从散件开始，10 次真实推理中采用了 3 个动作前缀，拒绝 7 个。十个装配阶段及最后的支撑臂释放均由 CAD 补位完成。最终四件满足 1 mm / 1° 判定，左右夹爪均未持有零件。

### 最后 10 mm 的交接实验

给上述复跑命令加 `--preseat`，Harness 会在滑芯和销各距最终位置 10 mm 时交给 WALLX，保留夹持。当前版本的两条指令明确要求沿导向直推并松开左夹爪。模型动作仍以原本的位姿和释放条件判定。新实验同时保存参数和每类动作来源的计数。

第四轮 `runs/wallx-hybrid-04` 使用原阶段措辞作为对照。12 次推理采用 2 个动作前缀。滑芯原始预测前 24 帧最大沿轴位移为 3.0 mm，当时横向偏移 5.2 mm。销分别为 6.4 mm 和 17.4 mm。两阶段均由 CAD 补位完成。最终四件在 1 mm / 1° 内，两只夹爪均释放。

第五轮 `runs/wallx-hybrid-05` 使用直推提示，并给第一块无进展的阶段一次额外推理机会。20 次推理采用了 7 个前缀，无法单独归因于提示词。滑芯从 10.0 mm 接近到 7.2 mm，未达到放开门槛。销的两个动作块均未采用。十个阶段和支撑臂释放仍由 CAD 补位完成，四件最终通过 1 mm / 1° 验收，两只夹爪均释放。

## 仅观测闭环

```sh
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.observed \
  --policy pick --frames 6 --chunks 12 --table-height .21 --out /tmp/v11-observed
```

`direct` 持续发送完整目标，`pick` 隔离首步抓取，`vision` 用独立视觉服务按当前画面确认阶段。配置 `AGENT_CHAT_URL` 和 `AGENT_MODEL` 后才可运行 `vision`。连续两个不同推理周期的观测均确认完成时才切换阶段。此策略已用模拟视觉响应测试，尚未连接真实视觉服务。

每次执行 WALLX 动作前缀后，从同一个更新后的仿真状态重渲染三视角。每轮记录图像、双臂状态及原始模型回包。没有 CAD 动作排序、补位或目标吸附。零件网格用于渲染和近接抓取判定，CAD 装配位姿只用于末尾计算相对装配误差。

| 实验 | 推理轮数 | 抓取事件 |
|---|---:|---:|
| 总目标、每轮 6 帧 | 8 | 0 |
| 首步指令、每轮 6 帧 | 8 | 0 |
| 首步指令、每轮 18 帧 | 8 | 0 |
| 首步指令、较低桌面与末端桌面限位 | 12 | 0 |

这四组使用真实 WALLX，均未完成装配。第四组同时改了桌高、桌面限位和轮数，不能独立归因。仿真模拟近接抓取、刚性夹持和释放后的竖向重力，仍缺少零件之间的碰撞、关节、接触摩擦和卡扣约束。它可用于定位首步抓取问题，后续真实感装配需要这些相互作用或工位观测。原始记录见 `runs/observed-*`。

## v12 Trial200 实验

`--design v12` 直接加载两色 3MF 的两个材质体。零件已经是 200% 尺寸，无二次缩放。观察图保留白色抓取区及方向箭头。几何测试核对四件实际外形尺寸和桌面姿态。

- `v12-baseline`、`v12-white-grip`、`v12-overhead` 各执行十轮。右夹爪离蓝件表面最近分别为 86.77、52.58、132.92 mm，均未抓取。俯视方案同时改变正面和腕部相机。这些是单次试跑结果。
- `v12-visual-approach` 从正面相机分割蓝件和白色区域，用已知相机参数和桌面上方 48 mm 的高度先验反投影。开着的右夹爪到达蓝件表面约 9.93 mm 内。交给 WALLX 后仍未发生抓取。
- `v12-visual-grasp` 由图像引导控制夹紧和抬起，随后 WALLX 保持了蓝件八轮。要求 WALLX 同时抓绿盖的 `v12-cover-probe` 中，右夹爪放掉了蓝件。
- `--dual-pick` 用同样的相机方法引导两只夹爪，固定非执行臂直到两件拾取结束，然后将合盖指令交给 WALLX。两件均通过近接夹持判定。每个接近、闭合和抬升动作之间重新渲染。该拾取方法使用相机标定、颜色阈值、高度先验和夹爪状态，未读取零件目标位姿。

复跑双件拾取及合盖实验：

```sh
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.observed \
  --design v12 --policy pick --white-grip --visual-approach --visual-grasp \
  --dual-pick --table-height .21 --chunks 12 --out /tmp/v12-hinge-probe
```

这里的仿真可以测接近、抓取、持有和放开，但放开后的零件只受重力和桌面限制，不能形成或维持真实铰链与锁扣。后续完整装配验收需要接触与关节约束。不得把夹爪松手或单帧位姿接近计为已完成装配。

双件持有后的三组实验各跑 12 个真实 WALLX 动作块。相对最终合盖姿态的误差为：合盖整体指令 122.8 mm / 166.5°，只要求对齐转轴 32.4 mm / 159.1°，加入白箭头并单独要求调整方向 107.4 mm / 161.7°。三组结束时均仍持有两件。角度是相对最终闭合姿态的误差，不能当作转轴接合角度。共完成九组 90 次推理，完整装配零次。

## Mac MuJoCo 兼容性试跑

`mac_robot.py` 从官方 SDK 的 Quanta X1 URDF（`6361019`）读取双臂关节链、限位、夹爪网格和手指联动系数，加载 v12 蓝件的双色几何。本地用 MuJoCo 4.0.1 对桌面、夹指和蓝件做接触计算，通过逆运动学把真实 WALLX 的末端目标转换为关节位置。每个动作块执行前六帧，再发送三路新图和末端状态。

```sh
python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.mac_robot \
  --urdf /path/to/sdk_robot/urdf/quanta_x1/ex001_robot.urdf --chunks 6 --out /tmp/v12-mac
python demos/demo_2_snapfit_carrot/experiments/v11/vla/render_mac_replay.py /tmp/v12-mac
```

运行环境需安装 MuJoCo、Pillow、项目依赖和 ffmpeg，并配置 WALLX 鉴权。试跑使用官方旧版 SDK URDF，G 夹爪的比赛版 USD 尚未移植。当前使用估计 TCP、相机外参、工作台高度和底座位置。双臂是关节位置驱动近似，夹指碰撞使用网格凸包，其他连杆仅显示。这次单零件场景验证 API 和本地执行链路，不验证孔槽或完整装配。

## 官方 G 夹爪 USD 完整仿真（`sim_robot.py`）

`sim_robot.py` 是当前默认的仿真入口。它加载官方 X2Real 资产包里的
`simready/robots/ex001/v00.05.05/ex001_6r.usd`（SHA-256
`8e263854…acb4`，与公开清单一致），用 MuJoCo 的 OpenUSD 导入器读入官方机械臂与
G 夹爪的网格、惯量、关节限位、手指 mimic 连杆和腕部相机安装坐标系；三路相机改成
MuJoCo 离屏渲染，场景带桌面、房间、三点光源与阴影。

```sh
# 一次性取回官方资产（478 MB 分片 + 95 MB 机器人，双重校验，缓存在 .cache/）
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.fetch_official_assets

# 离线预览（不联网）
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --two-parts --part-y .09 --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 \
  --preview --out /tmp/sim-preview --video

# 真实 WALLX + 官方 RTC 续接
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --two-parts --part-y .09 --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 \
  --chunks 4 --instruction "Pick up the blue part with the right gripper." \
  --guide-key API_Tutorial_and_User_Guide.docx --out /tmp/sim-live --video

# 经由 demos/harness.py 中继
participant-guide/.venv/bin/python -m demos.harness --passthrough --port 8011 \
  --guide-key API_Tutorial_and_User_Guide.docx &
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --relay ws://127.0.0.1:8011 --chunks 3 --two-parts --part-y .09 \
  --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 --out /tmp/sim-relay --video
```

### 与真机对齐的部分和近似部分

官方的部分：网格、惯量、关节限位、G 夹爪手指数值律
（`finger_deg = 4.1827 − 0.5·drive_deg`、驱动量程 `[0,1.89]`、API 量程
`[0,1.526]`、TCP 偏移 `[0.217,0,−0.01]`）、三路图像与执行约定（每周期执行
0–5 帧，共 32 帧）。

近似或未标定的部分：正面相机外参（手工放在 `(1.25,0,1.05)`，垂直 FOV 52°）、腕部
相机用 101° 透视近似 5756 模组的 137° 等距鱼眼、机械臂用位置伺服近似真机柔性控制、
夹爪手指按 mimic 律运动学跟随而不是用等式约束（2 ms 步长下不稳定）、零件用凸包碰撞
且没有铰链/卡扣约束。

**wire 位姿坐标系**：官方 `x2real` 把 `*_arm_gripper_base_link` 当作 EE 帧交给
IK，再叠加 217 mm TCP 偏移。旧脚本 `mac_robot.py` 上报的是指尖点，等于让模型看到的
每个位姿整体前移 217 mm。改成基座坐标系后，本场景的初始状态与官方 API 文档示例基本
吻合（右侧 `0.269,−0.055,0.413` 对文档的 `0.2825,−0.0510,0.3906`）。俯仰角符号仍是
唯一未确认项：同一姿态本场景测得 `+0.45`，文档写 `−0.5094`。

### 仿真暴露并已修复的中继问题

1. `validate_request` 直接拒绝 `use_rtc` / `inference_delay` / `prev_action_chunk`，
   官方"每周期 6 帧 + 续接"的闭环根本无法经过中继。
2. 部署服务还要求文档未列出的 `s_model`（上一份计划已执行的行数），缺了会返回
   `cb_invalid_request: s_model must be an integer`；带上 `s_model=6` 后返回
   `rtc: {enabled: true, reason: matched_plan, effective_delay: 4}`。
3. 计划过期时服务返回 `cb_prefix_mismatch`，现在会丢一次 RTC 重新锚定，而不是中断会话。
4. 中继原先只认 `WALLX_HEADERS_FILE`，现在与实验脚本一致，支持 `WALLX_API_KEY` 和
   `--guide-key`。

另外补了两个由仿真结果驱动的保护：TCP 不低于桌面的工作空间钳制，以及 IK 误差超过
`--max-ik-error-mm`（默认 10 mm）时拒绝整块动作，避免陈旧或越界动作把机械臂拖到关节限位。

### 当前实测结果

场景、官方机器人、RTC 闭环、中继与录制全链路可用；模型能稳定接近零件并让夹指接触
（最近指尖到白色抓取区 42.8 mm，指尖与蓝件双侧接触），但**仍未闭合夹爪完成抓取**，
与仓库此前九轮双件实验零成功的结论一致。下一步优先排查正面相机标定与请求里缺失的
`control_context`，而不是继续调物理参数。

完整说明（含每次运行的指标与诊断字段）见
[`../../SIMULATION.md`](../../SIMULATION.md)。

### 已完成的 v12 合盖装配（短视频）

纯 VLA 闭环在本场景仍未完成装配（§6），但仓库里有一条可离线复现、实测通过的
合盖装配路径：`hinge_demo.py`（立体视觉伺服，无 WALLX 调用），约 20 秒完成。

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.hinge_demo --out /tmp/hinge-fresh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.render_hinge_replay /tmp/hinge-fresh
```

复跑结果：`passed: true`，转轴间隙 3.30 mm、轴误差 1.99°、闭合姿态误差
1.21 mm / 2.15°。视频为三视角 8.4 秒，已保存为
`demos/demo_2_snapfit_carrot/simulation_evidence/snapfit-cover-assembly-pass.mp4`。

边界说明：该跑使用立体视觉伺服而非 WALLX 动作，且 `retention_model` 为
`idealized rigid retention after hinge alignment`（合盖后保持是模型给的，不是真实
卡扣/铰链约束）。它证明 v12 几何能闭合、转轴对齐可测量，不能证明 VLA 能完成。

### 真实 VLA + 官方夹爪的合盖实验（`close_cover_vla.py`）

场景使用**仓库里真实的 v12 四件套 CAD**（由 `design/v12_trial200` 的 3MF 双色体加载，
外形尺寸与 `checks/validation.json` 完全一致：66.06×53.83×200、80×51.87×200、
54×17.26×176.7、20×20.4×54 mm），机器人仍是官方 X2Real G 夹爪 USD。盖子挂在
**真实转轴**上：v12 装配变换是绕 (6.733, 0) mm 竖直轴旋转 180°，仿真里的铰链就是
这根轴，并加了很弱的开位弹簧与轴摩擦形成双稳位（开 75° / 合 0°）。

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.close_cover_vla \
  --chunks 9 --arc-deg 12 --part-y .10 --home-y .14 --home-x .24 --home-z .40 \
  --home-pitch 35 --guide-key API_Tutorial_and_User_Guide.docx \
  --out /tmp/cover-vla --video
```

每周期把三路相机和双臂状态发给真实 WALLX，再用“沿闭合切线是否前进”来仲裁：
前进的 32 帧动作块执行，否则由 Harness 执行一段受限圆弧并把该块记为拒绝。汇总里
分别报告模型块数、接受数和拒绝数，避免视频掩盖模型其实没参与。

本机两次实跑（同命令，模型有随机性）：

| 视频 | 模型块 | 接受 | 拒绝 | 释放后转角 | 判为闭合 | 释放后保持 |
|---|---:|---:|---:|---:|---|---|
| `vla-cover-closure-3chunks-accepted.mp4` | 9 | 3 | 6 | −3.8° | 是 | 是 |
| `vla-cover-closure-wide-view.mp4` | 6 | 0 | 6 | −4.0° | 是 | 是 |

起点 −75°，即盖子转了约 71° 并在夹爪松开后保持闭合。第一次跑是诚实的混合：
真实模型有 3 个动作块被判为沿切线推进并执行，其余由 Harness 补齐；第二次跑模型
0 次被采纳，但同样完成了闭合——这正是要同时报告接受/拒绝数的原因。

边界：官方夹爪、真实 v12 几何、真实转轴和真实模型都参与了，闭合能完成并保持；
但**不是模型独立完成装配**，弧段大部分由 Harness 驱动，滑芯插入与插销尚未接入。

### 四件套完整装配（`assemble_vla.py`）

一次跑完四件套装配，机器人是官方 G 夹爪 USD，几何是仓库真实 v12，每个零件保留
**真实装配自由度**：盖板在 CAD 转轴上（绕 (6.733, 0) mm 轴 180°），滑芯在沿本体轴的
移动副上（按设计检查位拉出 69 mm），插销在自身轴的移动副上（拉出 25 mm）。本体夹在
桌面上方夹具里——就是设计说明里“把两件拿在手上合盖”的夹具版；夹具还会在每个阶段开始
前把该零件固定在起始位，所以没有哪一次插入是“免费”的。

阶段顺序是 **滑芯 → 插销 → 盖板**：滑芯在本体外壳内行走，先合盖再插滑芯会把盖顶开，
这个顺序是实测唯一能走通的，代码里已注明。

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_vla \
  --chunks 10 --step-mm 6 --step-deg 15 --part-y .10 --home-y .14 --home-x .24 \
  --home-z .40 --home-pitch 35 --guide-key API_Tutorial_and_User_Guide.docx \
  --out /tmp/assemble --video
```

本机实跑（`simulation_evidence/vla-full-assembly.mp4` + `summary-full-assembly.json`）：

| 指标 | 数值 |
|---|---|
| 模型动作块 | 7 |
| 采纳 / 拒绝 | 0 / 7 |
| 释放后盖板角 | −0.63° |
| 滑芯偏移 | −0.11 mm |
| 插销偏移 | +0.06 mm |
| `assembled` | **true** |

结论要说清楚：装配能完成并保持，官方夹爪、真实 CAD、真实自由度都在环里；但这一次
模型的 7 个动作块全部被判为无进展，关节是 Harness 推的。也就是说**机械链路与仲裁
逻辑已经打通，零样本策略还产不出这个场景会接受的动作**。上一节单阶段合盖实验里模型
曾有 3/9 个块被采纳，可作为对照。

## v17 VLA benchmark（2026-11-14，第一阶段：C 内芯装入 B 主体）

新增 `bench_v17.py`（重复实验 + 汇总）、`check_recognition.py`（离线识别/白标可见性）、
`analyze_v17_runs.py`（从 trace/scene 补算末端到零件距离）。`sim_robot.py` 的 live 入口
现在支持 `--design {v12,v17,v17step}`、`--place`、`--guide {none,table,fixture}`、
`--snap off`、`--place-ys`，并改成只发送 `front/left_wrist/right_wrist` 三路图
（多发的 `closeup` 会被服务以 `unexpected_view` 拒绝）。

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.bench_v17 \
  --task pick --layout native --repeats 3 --chunks 20 --video \
  --out /tmp/bench-v17/pick-native --guide-key API_Tutorial_and_User_Guide.docx
```

首轮结果：**Pick 0/6、Insert 0/5**，全部 trial 都没有抬起/推动；native 布局下模型
几乎不动，station 布局下会发出不可达动作（最多 7/12 块被 IK 监督拒绝）。同场地的
v12 正对照能把模型带到白垫 34.3 mm 内但仍不闭合。机械侧的两臂脚本（右臂扶住自由
本体）已经通过（核心距座 0.82 mm、本体位移 5.3 mm）。详细表格、识别可见性数据和
下一步 CAD 改动见 [`VLA_BENCHMARK_V17.md`](../../VLA_BENCHMARK_V17.md)，原始产物见
`simulation_evidence/v17_vla/`。
