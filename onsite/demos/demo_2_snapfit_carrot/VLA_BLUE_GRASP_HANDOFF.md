# 蓝色壳体抓取实验交接

## 结论

2026-11-15，实时 WALLX VLA 在 **v17 单壳体、低桌、夹爪已对准并悬在夹取位置上方约 30 mm** 的仿真条件下，经闭环编排，5 次独立试跑中有 4 次完成下探、闭夹和抬升，并保持离桌 1.02 秒。4 次成功的峰值抬升为 17.01–21.61 mm。两次成功各用了一次重试，另一次在下探阶段耗尽预算。

这说明 WALLX 能为这些短指令生成可用动作，编排在这套配置下可以重复完成抓取。原始起始姿态下，单纯状态反馈和加入动作筛选的两组试跑各为 0/5。整套拼装和实机表现仍待验证。v18 沿用 v17 机械配合，但更新了相机可见的白色标记。下文另有 v18 外观对照。

## 实验条件

- 编排器读取仿真里的夹爪工具中心点、壳体位置和双指接触，决定何时切换阶段。每次试跑允许一次回退重试。
- 模拟器预演 WALLX 返回的动作段，筛选能推进当前阶段的前缀。下探和抬升采用 VLA 给出的竖直动作分量，闭夹采用它给出的夹爪开合指令。机械臂由关节伺服驱动。
- 计分要求壳体先抬升至少 15 mm，再在右夹爪双指接触下连续 1 秒与桌面保持至少 5 mm 间隙。验证期间保持最后接受的动作目标。五次都未启用零件焊接或卡扣辅助。

## 复跑

从仓库根目录执行。依赖和官方机器人 USD 资产的准备方法见 [SIMULATION.md](SIMULATION.md)。第一个终端启动中继，认证沿用现有配置。

```sh
participant-guide/.venv/bin/python -m demos.harness \
  --passthrough --port 8011 --upstream-retries 4 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

第二个终端执行以下五次独立试跑。前两次使用相同布局，后三次微调壳体的起始位置。每次执行会创建新场景和输出目录。

```sh
run_root="$(mktemp -d /tmp/wallx-blue-grasp.XXXXXX)"
trial=0
for placement in .280:-.110 .280:-.110 .275:-.110 .285:-.107 .280:-.114; do
  trial=$((trial + 1))
  participant-guide/.venv/bin/python -m \
    demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
    --design v17 --place blue --snap off --no-rtc \
    --blue-grasp-feedback --blue-grasp-screen --blue-grasp-constrain \
    --table 0 --home-x .28 --home-y .11 --home-z .26 \
    --home-pitch 90 --home-yaw 90 --home-opening 1.5 \
    --part-x "${placement%:*}" --place-ys "blue=${placement#*:}" \
    --chunks 48 --frames 31 --max-ik-error-mm 20 \
    --relay ws://127.0.0.1:8011 --out "$run_root/trial-$trial"
done
printf 'Results in %s\n' "$run_root"
```

用每次输出的 `summary.json` 中的 `blue_grasp_result.passed` 计分。原始回复、轨迹和相机画面也保存在试跑目录。历史结果是第 1 次失败、第 2–5 次成功。实时推理结果可能随试跑变化。

相关实现见 [抓取编排](experiments/v11/vla/blue_grasp_feedback.py) 和 [仿真入口](experiments/v11/vla/sim_robot.py)。详细消融记录见 [工位运行手册](STATION_RUNBOOK.md#10-isolated-blue-shell-grasp-with-live-wallx-2026-11-15)。

## 从默认姿态接入对准

用上面的五次试跑命令，删去所有 `--home-*` 参数，将预算改为
`--chunks 60`，继续使用 `--table 0`，其余布局和评分保持一致。

- 加 `--blue-grasp-align`，由 WALLX 提议对准动作。编排器用模拟器里的
  相对位置更新指令和筛选动作。夹爪须张开，水平误差不超过 15 mm，
  在壳体质心上方 20–55 mm，向下倾角误差不超过 15°，
  夹指跨壳方向误差不超过 20°，才进入下探。
- 再加 `--blue-grasp-geometric-align`，由模拟器用壳体真值和关节伺服先
  移到壳体上方，再把下探、闭夹和抬升交给 WALLX。用
  `geometric_alignment_reached` 检查交接是否到达下探门槛，用
  `blue_grasp_result.passed` 计整次抓取。

两组均使用 v17 和相同的五个位置。仅 WALLX 对准时，0/5 通过对准并
抓起，五次都卡在接近阶段（`.cache/blue-align.e3sKVv`）。几何辅助对准
5/5 到达下探门槛，完整抓取 3/5。通过的是第 1、2、5 次，峰值抬升
20.25–23.51 mm，均保持 1.02 秒。第 3、4 次耗尽下探重试预算
（`.cache/blue-geometric-align.Fu6Dmg`）。

## v18 外观对照

在上述任一批次命令中加 `--blue-v18-visual`，保留 `--design v17 --place blue`。
相机渲染加载 [v18 蓝色壳体最终双色打印项目](design/v18_face_marks/H2C_projects/H2C_v18_Plate2_B_Main_150pct.3mf)
中的蓝白两个体积并应用组件变换。质量、接触和摩擦继续使用 v17 的仿真设置，
用来单独检验视觉标记变化。右腕相机首帧已确认可见新增白色三角。

| 起始姿态 | v17 历史对照 | v18 外观 |
|---|---:|---:|
| 已对准，距夹取位置约 30 mm | 4/5 | 4/5 |
| 默认姿态，由 WALLX 对准 | 0/5 | 0/5 |

v18 已对准组第 1、2、3、5 次通过，峰值抬升 16.12–20.82 mm，
各保持 1.02 秒；第 4 次耗尽下探预算。默认组五次都未通过对准门槛。
这十次试跑使用相同的五个壳体位置，原始输出位于
`.cache/v18-blue-comparison.hsSNzj`。这组结果仅检验模拟相机里的新标记，
尚无实机数据。

## 从默认姿态拆分自主对准

复用 v18 外观组的五个位置、默认起始姿态和抓取计分。加
`--blue-grasp-split-align` 之后，先从 WALLX 回复中取夹爪工具中心点的
平移并保持朝向，再取腕部旋转并保持工具中心点目标。最终仍用原有
15 mm 水平误差、15° 倾角误差、20° 夹指朝向误差及高度门槛判定对准。
记录 `reached_above`、`reached_aligned` 和 `passed`，
分别表示达到 15 mm 水平门槛和高度范围、位置与朝向同时达标、放行后成功抓起。

实验选项可在分阶段模式上逐步叠加。以下是相对于上文默认姿态命令的
新增参数，保留 `--blue-v18-visual` 和 `--blue-grasp-align`。

| 模式 | 新增参数 | 最多请求 |
|---|---|---:|
| 分阶段对准 | `--blue-grasp-split-align` | 90 |
| 从实测姿态应用相对动作 | 再加 `--blue-grasp-reanchor-align` | 90 |
| 逐轴预演筛选 | 再加 `--blue-grasp-axis-screen` | 130 |
| 角度反馈指令 | 在逐轴组上加 `--blue-grasp-directional-align` | 130 |
| 绝对目标与相对动作对照 | 在逐轴组上加 `--blue-grasp-compare-targets` | 165 |
| 抬升后保持预演 | 在目标对照组上加 `--blue-grasp-screen-hold` | 165 |
| 对准后精细居中 | 在目标对照组上加 `--blue-grasp-fine-center` | 165 |
| 按剩余高度提示下探 | 在目标对照组上加 `--blue-grasp-descent-feedback` | 165 |

相对动作模式允许在水平误差 35 mm 内先转腕，最终对准仍要求 15 mm。
各组都禁用几何对准辅助。逐轴模式只选择 WALLX 已给出的运动分量，
轨迹筛选和阶段切换依赖模拟器位姿。

| 模式 | 到达壳体上方 | 通过自主对准 | 完整抓取并保持 |
|---|---:|---:|---:|
| 分阶段对准 | 3/5 | 0/5 | 0/5 |
| 从实测姿态应用相对动作 | 0/5 | 0/5 | 0/5 |
| 逐轴预演筛选 | 4/5 | 4/5 | 1/5 |
| 角度反馈指令 | 1/5 | 0/5 | 0/5 |
| 绝对目标与相对动作对照 | **5/5** | **5/5** | 2/5 |
| 抬升后保持预演 | 3/5 | 2/5 | 2/5 |
| 对准后精细居中 | 5/5 | 5/5 | 1/5 |
| 按剩余高度提示下探 | 4/5 | 4/5 | 0/5 |

目标对照组原始记录位于 `.cache/v18-compare-align.AHUciB`。第 2、4 次
分别抬升 24.77 和 28.52 mm，均保持 1.02 秒；第 3、5 次耗尽下探预算，
第 1 次抬升 22.34 mm 后在 0.544 秒时失去保持。单组的对准和抓取结果都
按五次独立重置统计，抓取门槛仍是 4/5。
目标对照组用 72–104 次推理通过对准，整段试跑用 77–118 次推理。
保持预演和精细居中组各有一次连接握手失败，重跑同一位置后计入结果。
按剩余高度提示下探组的首轮抬升 26.21 mm、保持 0.884 秒，三次耗尽
下探预算，一次卡在朝向。原始输出位于 `.cache/v18-descent-feedback-align.KVQh63`。

## 共用 CV 对准的传统控制 / WALLX 配对对照

从默认姿态和前相机开始。单独加载蓝壳体，渲染 v18 最终打印外观，碰撞
和质量仍用 v17。复用杯子 demo 的蓝色分割和相机标定，把像素投影到
壳体中高平面，用轮廓中心和主轴设定对准目标。到达壳体上方约 31 mm
后分叉，一组由本地位置伺服下探、闭夹和抬升，另一组用 WALLX 提议
这三个阶段的动作。两组均限一次抓取尝试，保持 1 秒的计分标准相同。
壳体真实位置和方向用于事后计分；WALLX 阶段推进使用相机估出的中心
和模拟夹爪接触反馈。无几何真值驱动的对准、焊接或卡扣辅助。

沿用前文中继命令和端口，在第二个终端从仓库根目录执行：

```sh
run_root="$(mktemp -d /tmp/wallx-v18-cv-ab.XXXXXX)"
for layout in fixed rotated; do
  trial=0
  for placement in .280:-.110:-20 .280:-.110:20 .275:-.110:-10 .285:-.107:10 .280:-.114:15; do
    trial=$((trial + 1))
    x_pos=${placement%%:*}
    tail=${placement#*:}
    y_pos=${tail%:*}
    yaw=${tail##*:}
    if [ "$layout" = fixed ]; then yaw=0; fi
    for controller in scripted wallx; do
      participant-guide/.venv/bin/python -m \
        demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
        --design v17 --place blue --blue-v18-visual --blue-cv-grasp "$controller" \
        --blue-yaw-offset "$yaw" --table 0 --snap off --no-rtc \
        --part-x "$x_pos" --place-ys "blue=$y_pos" --frames 31 --chunks 36 \
        --max-ik-error-mm 20 --relay ws://127.0.0.1:8011 \
        --out "$run_root/$layout-$trial-$controller"
    done
  done
done
printf 'Results in %s\n' "$run_root"
```

在 `summary.json` 中核对 `cv_aligned_state_sha256`、`cv_alignment_reached`、
`blue_grasp_result.passed`、`wallx_calls` 和 `trial_wall_s`。
耗时从首帧采集算到计分结束，包含仿真、渲染和 WALLX 等待时间，
不含场景初始化和中继启动。旋转组只改变初始偏航，未模拟遮挡或夹偏干扰。

| 布局 | CV 对准 | 传统抓取 | WALLX 抓取 | 传统抓取耗时中位数 | WALLX 抓取耗时中位数 |
|---|---:|---:|---:|---:|---:|
| 固定朝向 | 5/5 对 | 5/5 | 1/5 | 1.87 秒 | 8.12 秒 |
| 旋转 −20° 至 +20° | 5/5 对 | 5/5 | 2/5 | 1.87 秒 | 7.96 秒 |

原始输出位于 `.cache/v18-cv-ab.gvQ13C`。十对试跑的对准结束状态哈希
逐对一致。估计中心相对仿真壳体质心的平面误差 6.99–8.40 mm，
长轴误差 0.59–1.58°，对准耗时中位数 0.86 秒。传统组无 WALLX 调用；
WALLX 组每次 6–14 次调用，七次失败均耗尽下探预算。所有成功试跑维持
双指接触并离桌 1.02 秒。该结论适用于已知颜色、单壳体、无遮挡的仿真布局。

## 下探回放与修正

重建上节 WALLX 七次失败的 CV 对准状态，重放全部 70 个已归档回复。
逐段复核了筛选出的行数。56 个回复的最低绝对工具中心点仍在当前高度或
更高，只有 3 个提出至少 10 mm 的绝对下探。8 个动作段获准执行，其中
7 段的实际竖直位移与最终下发目标相差不到 3 mm；一段约落后 7.5 mm。
同一回复以第一行动作为起点、从实测位姿执行相对位移时，额外 4 段
可以通过筛选。逐段记录在 `.cache/blue-descent-replay.json`。

另做了五对仅改变 WALLX 前相机输入的首段探针。每对 CV 对准状态哈希一致。
默认和头部视角各 0/5 产生可执行的首段下探，两路腕部图像保持一致。
这是近似头部视角的单段诊断，原始数据在 `.cache/v18-cv-camera-probe.zSxa3V`。

固定朝向、同样的 CV 对准状态和一次尝试预算：

| 方式 | 完成下探 | 完整抓取 |
|---|---:|---:|
| 原版绝对工具中心点目标 | 1/5 | 1/5 |
| 同时筛选相对工具中心点位移 | 3/5 | 3/5 |
| 再按实测深度提示下探 | 1/5 | 1/5 |
| 加入相对腕部竖直位移候选 | **5/5** | **4/5** |

腕部位移候选只保留 WALLX 回复里的竖直平移，夹爪朝向和开口沿用
对准时的实测状态。下探深度受 CV 估计的夹取平面限制，预演筛选仍用
实际运动。五个对准状态的哈希均与原版匹配。该组唯一失败抬升 17.02 mm
后保持了 0.816 秒。复跑时在上节 WALLX 命令加
`--blue-cv-reanchor --blue-cv-screen-wrist-translation`。原始输出在
`.cache/v18-cv-wrist-tune.5lj5ej`，相对工具中心点与深度提示对照在
`.cache/v18-cv-descent-tune.hhEtb5`。

同一套修改的旋转验证为 3/5，两次失败都在 ±20° 的下探。在同一预算内，
下探阶段同时请求完整抓取轨迹，再按原有阶段约束提取竖直动作，固定和
旋转布局各 4/5，两组均无额外几何对准改动。36 段为整场上限，单阶段仍
限 10 段。固定组失败卡在下探，旋转组失败卡在下探；成功均保持 1.02 秒。

复跑方法是在上节 CV＋WALLX 的命令加
`--blue-cv-reanchor --blue-cv-screen-wrist-translation --blue-cv-pick-prompt`。
固定和旋转记录分别在 `.cache/v18-cv-pick-fixed.vXldi8` 和
`.cache/v18-cv-pick-prompt.myIAOu`。同组姿态与原版配对哈希一致；
调用数 7–17 次，总耗时中位数分别为 12.15 和 12.85 秒。
单独增加保持预演得到固定组 3/5，暂不作为默认配置。旋转腕位移组和
保持预演组位于 `.cache/v18-cv-wrist-validation.XU3EYD`。
`--blue-cv-wallx-head-view --chunks 1` 可复跑前相机首段探针。

## 隔离插芯推进

复跑原有双臂机械对照，内芯已在导轨口、右手持壳时，脚本把内芯推进到距
就位点 0.82 mm，记录在 `.cache/v17-insert-control.7me5He`。第一次
WALLX 推进探针改用固定壳体和预对准的左夹爪，从约 50 mm 未就位的状态
开始。先跑同姿态的传统控制，再执行 WALLX 提出的动作。编排器预演并比较
模型的绝对 TCP 目标、相对 TCP 位移、相对腕部位移，沿导轨轴线执行
能实测推进的分量。卡扣执行器关闭，以距就位点小于 2 mm 为通过条件。

```sh
out="$(mktemp -d /tmp/v17-core-push.XXXXXX)/run"
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.probe_core_push \
  --repeats 5 --chunks 6 --guide-key API_Tutorial_and_User_Guide.docx --out "$out"
```

这组只测插芯的最后推进动作。预对准和导轨是诊断条件，后续仍需验证
从桌面抓取和搬运内芯、导轨口对准、双臂持壳和推进能否连续完成。

固定夹具控制最终距就位点 0.53 mm。五次 WALLX 试跑全部进入 2 mm
阈值，最终绝对误差 0.03–1.38 mm，每次调用 2–5 次。该组原始记录
在 `.cache/v17-core-push-validation.sMC3C9/run`。

加 `--held-body --chunks 8` 可将固定夹具替换为传统控制预先建立的
右手持壳，内芯从约 90 mm 未就位开始。左手预对准后，推进量仍由
WALLX 提议；用模拟器测得的壳体轴线限制推进方向。另可加
`--distance-hint`，隔一段用测得的剩余行程改写提示，动作预算保持一致。

右手持壳、原提示组就位 3/5。壳体均保持双指接触，最终位置偏移
0.78–1.51 mm；失败的两次剩余 44.73 和 62.43 mm。增加剩余距离提示后
就位 0/5，最近到 2.90 mm。传统控制在同样持壳条件下推进到距就位 0.52 mm。
结果分别位于 `.cache/v17-held-push-validation.gX6Bjl/run` 和
`.cache/v17-held-push-distance.DJPKYK/run`。未将这一步与蓝壳体
抓取连起来。抓取和插芯结果均在 Mac 仿真中获得，推理执行每段最多
31 行并启用动作筛选，工位的六行 RTC 模式需单独验证。

## 蓝壳抓取 + 内芯推进串联（2026-11-15）

**范围说明：这一组只测 B 蓝壳 + C 内芯，不是完整装配顺序。** 当前
v17/v18 工位顺序是 `A/B 坐轴 -> 翻合 -> C 内芯 -> D 插销 -> 放置`
（`STATION_RUNBOOK.md` 第 6 节）；本场景没有 A 红壳，也没有 D 插销。
它验证的是抓取和推芯两个基本动作，不能当成 A/B 先装好的完整流程。

新增 `assemble_blue_core.py`，在同一场景里把蓝壳抓取和插芯推进串起来：
v17 两件、内芯在导轨口拉出 90 mm、蓝壳自由放在桌面；右臂用前相机 CV 对准
后由实时 WALLX 完成下探、闭夹和抬升，然后把壳体放回桌面、在质心白带位置
重新夹紧并向桌面压 4 mm，最后左手闭夹沿内芯端面推到就位。

| 指标 | 结果 |
|---|---:|
| WALLX 抓取调用 | 5 |
| 蓝壳峰值抬升 | **19.56 mm** |
| 离桌保持 | **1.02 s** |
| 内芯最终距就位点 | **0.39 mm** |
| 插芯时壳体位移 | **0.50 mm** |
| 焊接 / 卡扣辅助 | 无 / 无 |
| 整条链判定 | **通过** |

视频与原始结果：
[`simulation_evidence/v17_vla/blue-core-chain/`](simulation_evidence/v17_vla/blue-core-chain/README.md)。

从问题到修改的对应关系：

1. **左臂初始姿态不适合跨到内芯端面**——右手继续用已验证的
   `.28, -.11, .26, pitch/yaw 90` 抓取姿态，左臂在抓取前单独停到脚本双臂
   使用的 `.22, +.17, .42, pitch 45`；
2. **抓住后内芯悬空，壳体俯仰约 13°，内芯端面低 21 mm**——抓取后先回到
   记录的桌面 brace 位姿，再由右臂重新在质心夹紧；
3. **插芯反力把壳体推走**——重夹后额外下压 4 mm 提高桌面摩擦，壳体位移从
   15 mm 降到 0.5 mm；
4. **3 mm 推进步会顶过就位点并反推壳体**——把闭手推进的 nudge 改成
   1.2 mm 可选参数，默认脚本路径不变。

WALLX 在本场景里也尝试了直接推进（`--push wallx`，20 段、每段限 5 mm、
带 2–4 mm 壳体位移筛选）。它只推进约 10 mm，之后要么模型不再给出轴向动作，
要么把壳体拖动 12–20 mm；限制过严时所有候选都被拒绝。因此当前视频中的
推进仍由已验证的闭手控制器完成，WALLX 的独立推进结果（固定夹具 5/5、
右手持壳 3/5）不直接等同于串联结果。工位若要运行这套编排，需要按
[`STATION_EXECUTOR_DECISION.md`](STATION_EXECUTOR_DECISION.md) 把仿真接触
反馈替换成视觉/状态估计。
