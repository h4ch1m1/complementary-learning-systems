# McClelland (2013) 模型复现

论文：*Incorporating rapid neocortical learning of new schema-consistent information into complementary learning systems theory*，DOI [10.1037/a0033812](https://doi.org/10.1037/a0033812)。

已实现并实际运行模拟 1、2、2′、3，以及更新效率和冻结连接分析。固定种子 0–31；所有种子都保留。**目前复现了主要机制与部分定量结果，但不能宣称与原论文全部数值一致。** 公开资料的几处不一致详见 [来源审计](../../data/schema2013/PROVENANCE.md)。

查看对比报告：[完整中文对比报告（修订版）](../../outputs/schema2013/full_v2/comparison.html)（同时保留初次运行基线 [outputs/schema2013/full/comparison.html](../../outputs/schema2013/full/comparison.html) 供逐项回归核对）。原文数值、近似读图点（附读图不确定度）、本次均值、标准差、逐种子结果和曲线误差均可追溯。

## 安装与运行

在 `papers` 仓库根目录使用已激活的虚拟环境运行（Python 3.10+）：

```sh
python -m pip install -r notebooks/schema2013/requirements.txt
python -m unittest discover -s notebooks/schema2013 -v
python notebooks/schema2013/run_all.py --seeds 32 --workers 1 --output outputs/schema2013/my_run
python notebooks/schema2013/analyze.py --results outputs/schema2013/my_run
python notebooks/schema2013/audit_results.py --results outputs/schema2013/my_run
```

`--workers 1` 为兼容受限 Windows 环境的推荐运行方式；允许创建子进程的环境可以增加 `--workers`。`--resume` 只在代码和训练材料的哈希与原记录一致时复用已完成的种子（新清单统一使用正斜杠路径与换行规范化哈希 `lf_normalized_sha256_v1`，同时向后兼容旧版原始字节清单；下载的原始 PDPTool 材料始终保留原始字节 SHA-256 校验）。已有结果不会被普通运行覆盖。

完整的 32 种子运行耗时约 2–3 分钟（不含绘图时间），具体取决于解释器与硬件。运行环境版本、Git 状态（不可用时记为 `unknown`）及源码哈希均记录在输出目录 `run_manifest.json` 中。

## 文件

| 文件 | 用途 |
| --- | --- |
| `model.py` | NumPy float64 的逐样例反向传播、竞争学习（基于净输入选胜者）及分层连接变化指标 |
| `materials.py` | 基础数据、三个新动物、三个新环境项目、显式关键评估属性声明与校验、目标屏蔽、测试指标 |
| `experiments.py` | 预训练、各模拟分支、冻结实验（同时记录首次全对与截至第 100 轮持续全对）、独立随机流、逐 epoch 记录 |
| `run_all.py` | 批量运行、恢复、跨平台路径与哈希清单、Git 状态记录 |
| `analyze.py` | 原文对比、双口径指标与图例、中文 HTML 报告；不被训练代码导入 |
| `test_models.py` | 有限差分、下溢胜者不变量、关键属性校验、清单兼容及端到端流程等 16 项检查 |
| `audit_results.py` | 源数据原始字节往返核对、新旧清单兼容校验、checkpoint 与曲线一致性审计 |

## 实验设置

- **模拟 1**：9 个项目输入（8 旧 + 1 预留）、4 个关系、8 个表征单元、15 个隐藏单元、36 个输出。先预训练 1000 epoch，再从同一个快照分别学习 trout/cardinal/penguin；集中与交错学习各 100 epoch。每 epoch 新样例均为 2 个；总更新次数分别为 2 和 34，结果中分别记录。
- **模拟 2**：独立预训练一个 11 项目输入网络。OPA、NPA、NM 均为 6 个样例，训练 5 epoch。OPA/NM 各 4 种样例顺序；NPA 的 trout/cardinal 各 2 次。四次内层重复先平均，再统计独立预训练种子间波动。输出层同时导出 576 参数主分母（含 36 个固定偏置）与 540 可训练权重对照。
- **模拟 2′**：NPA、NN 全新网络、NU 重置输入/输出连接。NU 保留表征到隐藏连接和两层内部偏置。NN/NU 使用结构化旧样例，按原文各运行 4 次。
- **机制分析**：并列导出两种进入表征层的更新效率 EI 口径（含表征层共享偏置 vs 仅项目→表征连接）；冻结实验只允许一个新输入到表征层的 8 个权重更新，其他参数完全不动，覆盖全部 28×2 个有效目标（含目标为 0 的输出，屏蔽未知名称），分别记录首次全对轮数与“截至第 100 轮持续全对”轮数。
- **模拟 3**：25 个输入、5 个竞争单元，行模式 100 epoch 后切换到列模式 100 epoch。gamma=1.7、C=4、epsilon=0.1。主版本使用论文 `x/n`，另保存来自公开 PDPTool 更新约定的 `x` 诊断对照，同时保留 `start/end` 两种偏置更新时间以及固定探针（`row_probe`/`column_probe`）与最大探针（`row_max`/`column_max`）。所有对照的初始权重、样例顺序相同。

BP 目标 0/1、学习率 .1、初始化 U(-.45,.45)、输出偏置固定 -2；没有动量、权重衰减、批量梯度平均或人为的学习率调度。测试不学习。新名称输出采用 mask；不把未知名称当作负例。

## 已得到的主要结果

- 一致项目在第 20 epoch 学习误差较小、在第 100 epoch 旧知识干扰较少，以及交错学习减少企鹅干扰，均出现于 32/32 个种子。
- NPA 的表征层连接变化大于 NM：24/32 个种子；不能声称完全稳健复现（部分种子的预训练 `rep_bias` 漂移与初始饱和目前作为待验证解释保留）。
- EI（原文报告 0.93、0.27）：含共享偏置主口径为 NPA **0.882 ± 0.061**、NM **0.316 ± 0.079**；仅项目→表征连接口径为 NPA **0.944 ± 0.045**、NM **0.457 ± 0.088**。
- 冻结实验：第 20 epoch 全对为 trout 18/32、cardinal 12/32（均为截至第 100 轮持续全对）；企鹅及三个 NM 项目在第 20 epoch 均 0/32。在 100 epoch 窗口内，部分不一致项目曾短暂全对后回跳（如 `penguin` seed 5 在第 55 轮首次全对但随后复错，`zxyyz` seed 31 在第 14 轮首次全对、第 26 轮起截至第 100 轮持续全对），均如实保留且不据此声称第 100 轮后的渐近收敛。
- 竞争模型：论文印刷的 `x/n` 版本受严格数学上界（每轮端点 L1 变化 ≤ 1.0）限制，无法复现图 9 约 1.43 的峰值；公开 PDPTool `x` 更新约定的诊断对照（尤其 `pdptool_end`：均值曲线峰值 1.421、单种子最大观测值 1.436）在动力学上更接近原图近似读数，但仍标为未获作者代码证实的诊断对照，且固定探针与最大探针的近似读图误差各有高低，详见报告表格。

## 保存的结果

- `outputs/schema2013/full/` 与 `outputs/schema2013/pilot/`：初次运行原始基线（完整保留，未覆盖）。
- `outputs/schema2013/full_v2/` 与 `outputs/schema2013/pilot_v2/`：本次代码修订后重跑的完整 32 种子与 seed 0 核对产物，并附新旧基线逐项数值回归核对记录 `regression_check.json`。

## 交互可视化

网站第 4 章现已接入用户提供的完整 tutorial，见下节。此前基于 `full_v2` 的[复现结果探索器](../../website/schema_reproduction.html)仍然保留：它只回放已保存的数据，不拟合模型。以下导出、审计命令及说明针对该结果探索器。

- **学习新动物**：同一预训练网络的两个副本分别学习鳟鱼和企鹅，并排显示 8 个表征单元、4 个属性预测及旧概念 robin 的变化；可切换集中/交错训练。
- **查看表征**：在固定 0–1 色标下比较全部 9 个概念的 8 个表征单元；固定 PCA 投影作为展开查看的补充。
- **跟随更新**：逐次显示 isa/can 更新箭头，比较鳟鱼和企鹅的更新方向；箭头共用固定坐标，EI 从完整 8 维项目权重的 L1 距离计算。
- **冻结共享连接**：32 个圆点对应 32 个种子，区分当前全对、截至第 100 轮持续全对和曾全对后复错。
- **测试竞争单元**：选择 10 种行/列输入之一，显示 5 个单元的感受野、实际响应和胜者。测试不学习；默认展示明确标注的 PDPTool 诊断分支，保留印刷公式与两种偏置更新时间供比较。

```sh
python notebooks/schema2013/analyze.py --results outputs/schema2013/full_v2
python notebooks/schema2013/export_website_data.py
python notebooks/schema2013/audit_website_data.py
python -m http.server 8765 --bind 127.0.0.1
```

随后打开 `http://127.0.0.1:8765/website/schema_reproduction.html`。页面也可直接以本地 HTML 打开；数据为本地 JS，无 CDN 依赖。统计结果为 32 种子均值与标准差，表征/感受野动画固定使用预先指定的 seed 0。主曲线保留 4 位小数、权重网格保留 3 位；竞争响应由未舍入的权重与偏置重算，保留 5 位小数，胜者按完整精度净输入选出。下载的原始结果保留完整精度。

“跟随更新”演示从 seed 0 的 checkpoint 克隆开始，额外进行 10 次固定 isa/can 交替更新，明确区别于原模拟 2 的随机六样例方案。它不改变原训练结果。PCA 是额外解释性可视化，坐标轴仅在预训练旧概念上拟合一次。

`analysis_manifest.json` 记录分析代码、读图参考、输入和报告产物的原始字节哈希；`website_manifest.json` 记录可视化导出程序、输入快照与浏览器数据的哈希。两者独立于训练清单，不需要重新训练。

环境须区分运行批次：原 `full` 使用 Python 3.13.14 / NumPy 2.5.4；`full_v2` 训练清单记录 Python 3.12.16 / NumPy 2.5.3。`requirements-lock.txt` 对应原训练及本次可视化环境，不能当作 v2 训练环境锁定文件；分析和导出清单记录各自实际版本。

`audit_website_data.py` 独立核对浏览器曲线与原始种子结果，并从权重快照重算属性预测、全部竞争测试响应与胜者，检查数据精度与来源哈希。`test_visualization.cjs` 使用 Playwright 检查并排学习、条件切换、竞争输入、冻结后的复错、播放、键盘、下载和手机布局（本地服务开启后运行；需要本机 Node、Playwright 和 Chromium，可通过 `PLAYWRIGHT_MODULE`、`CHROME_PATH` 指定现有安装）。验证记录与预览截图保存在 `full_v2/preview/`。

## 用户 tutorial 整合（2026-12-10）

[网站第 4 章](../../website/schema_consistent_learning.html)采用 `mcclelland2013_tutorial_package.zip` 中的内容、交互和视觉设计，接入全站四章导航、前后章节链接及手机菜单。`#intro` 和此前的 `#learning`、`#representations`、`#plasticity`、`#freezing`、`#competitive` 链接仍可定位到对应内容；支持浏览器前进/后退和 `file://` 直接打开。

| 文件 | 用途 |
| --- | --- |
| `website/schema_consistent_learning.html` | 整合后的章节内容与页面结构 |
| `website/schema_tutorial.css` | 用户原有视觉样式与全站布局适配 |
| `website/schema_tutorial.js` | 用户的动物实验动画、语义模型、推箱子与竞争学习交互；补充路由及离开页面时暂停 |
| `website/schema_tutorial_data.js` | 从用户 JSON 导出的浏览器数据，与旧 `schema_data.js` 分开 |
| `notebooks/schema2013/mcclelland2013_tutorial.ipynb` | 原样保留的已执行 notebook，可从页面下载 |
| `notebooks/schema2013/mcclelland2013_web_data.json` | 用户包的原始汇总数据与初始权重 |
| `notebooks/schema2013/build_pilot_web.py` | 只更新 tutorial 数据 JS，不覆盖整合后的 HTML/CSS/JS |
| `notebooks/schema2013/test_tutorial_integration.cjs` | 全站接入、交互、本地链接及响应式布局验收 |

用户包的数据不是既有 `full_v2` 批次，本次未混合两套数值或重新执行 notebook。动物路径/IEG 仪表、推箱子属于教学示意。后续 `schema_consistent_learning_clean.zip` 更新将竞争沙盒默认值改为 γ=1.7，权重更新目标从 `x/5` 改为 `x`，并采用固定 0–1 权重色标；权重和因此不再约束为 1。沙盒仍使用原有偏置步长 0.005 与浏览器随机流，不能与 Python 原参数复现或 `pdptool_end` 批次等同。冻结圆点展示汇总计数，不代表可识别的逐种子记录。

更新 tutorial 数据：`python notebooks/schema2013/build_pilot_web.py`。使用已有 Node/Playwright/Chrome 环境执行 `node notebooks/schema2013/test_tutorial_integration.cjs`，报告与截图保存在 `outputs/schema2013/tutorial_integration/`。

完整原包解压副本在工作区 `网站项目资料/开发资料/McClelland2013/tutorial_package_2026-12-10/`；替换前网页备份在 `网站项目资料/历史备份/schema2013_整合tutorial前_2026-12-10/`。原包中依赖临时绝对路径的独立生成器保存在解压副本中，仓库内生成器改为相对自身位置寻找输入。
