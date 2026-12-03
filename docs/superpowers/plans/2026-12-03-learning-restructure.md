# SuperMimic Learning Restructuring Implementation Plan

> **For agentic workers:** Use `superpowers:executing-plans` to implement this plan task by task in the existing remote execution conversation. Steps use checkbox syntax for tracking. The user has authorized execution; do not ask for approval again for in-scope work.

**Goal:** 让现有 SuperMimic learning 的职责、对象所有权和依赖清晰，同时保留已验收的多机器人 ManagerBased 行为。

**Architecture:** 沿唯一 Trainer 和 ReplayBuffer 拆分网络、采样、冷路径与应用组合。复用 RobotSpec/TaskLayout；保留有价值的行为 Mixin，以最小静态协议显式声明依赖。迁移旧入口时只保留有限兼容导出，不引入另一套学习实现。

**Tech Stack:** Python、PyTorch、Isaac Lab v3.0.0、Newton、pytest；原生验证使用既有固定环境和私有本地配置。

**Spec:** [结构审查、设计与自审](../specs/2026-12-03-learning-restructure-design.md)。先读设计，再执行本清单。

## Global Constraints

- 审查代码基线：`382e95f5342829e6f5faedb3db541e3e18495782`（PR #25）。方案同步提交只改文档；执行前记录实际 main SHA，检查其相对该基线的源码变化。
- 当前授权是学习代码及必要相邻依赖的结构改进，已完成的多机器人功能验收不重开。
- 保留 ORIGINAL ManagerBased、唯一 Trainer、唯一 Replay 存储所有者、共享 FK、RobotSpec/TaskLayout 和按名称解析的映射。
- 不改算法、网络结构/参数注册顺序、奖励、termination、recovery、控制、后端及 CLI 默认值；TN、多后端、感知产品化、SOMA 均不在范围。
- 不启动正式训练，不分析策略质量，不重建 RX-P2 动作，不扩大物理等价研究；已有 G1 实验与评测保持原样。
- 保留扁平 TrainingConfig 序列化、checkpoint 字段和恢复语义；resume 仍按原行为 refill Replay，不承诺完整模拟器状态恢复。
- 保留采样候选顺序、调用次数、缓存失效、RNG 状态、detach/recompute 边界、normalizer 与 optimizer 更新次序。
- 不引入 GodContext、第二套规格对象、动态 `sys.modules` alias、逐步运行期协议校验或额外 GPU tensor 副本。
- 不改 IsaacLab 子模块和顶层包名；不为缩短路径搬迁整个扩展，不搬全部测试。
- 按 AGENTS 的 commit/push 循环执行；分支使用 `hpx_codex/`。保留无关工作，不 force-push。
- 公共仓库只放源码、配置、文档和紧凑结果；私有资产、机器路径、连接信息、完整日志、数据、checkpoint、`*.local.json` 不入库。
- 检查 allowlist 与数值行为守卫；不得批量重置摘要以规避真实变化审查。

## Review Focus

| 易遗漏条件 | 预期与负责批次 |
|---|---|
| 旧模块路径、旧 checkpoint、resume 与 init_weights | 批次 1/2/4/5 保留已承诺入口、严格加载和不同恢复语义 |
| 小机器人、非前缀 action、超过 29 关节、hist=1/2/10 | 批次 2/3/4 覆盖维度、索引、梯度及历史边界 |
| Replay 环绕、异步 reset、terminal/clip 最后一帧、缓存重建 | 批次 3 保持候选/掩码/权重和 RNG；不得静默丢末帧 |
| 日志 diagnostics 消耗 Replay RNG，真实与想象历史噪声不同入口 | 批次 4 保持调用位置和次数，对照完整训练周期 |
| 不支持的历史能力、原生初始化失败和历史控制身份 | 批次 1/5 明确能力边界、关闭已创建资源、保持限速/控制恢复策略 |

## 文件归属与接口规则

下文 `SRC` 仅表示仓库相对路径 `mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic`，不是环境变量。`TEST` 表示 `mimic_baseline/tests/g1`。完整目标树见设计文档。

| 目标 | 责任与接口 |
|---|---|
| `SRC/learning/trainer.py` | 原公开 Trainer 接口、训练顺序、模型/optimizer/计数所有权 |
| `SRC/learning/interfaces.py` | 仅实际消费的 Protocol/TypedDict；明确读取、写入字段，不包住整个 Trainer |
| `SRC/learning/networks/{normalization,world_model,policy,critic,factory}.py` | 原类与 `build_models(cfg, *, layout, small_model=False)`；构造签名、返回结构不变 |
| `SRC/learning/models.py` | 原模型类的有限兼容导出；内部新导入使用 networks |
| `SRC/learning/replay/{__init__,buffer,schema,indexing,sampling}.py` | `ReplayBuffer` 保持 add、sample_windows、sample_starts、clear、close 及原有可选 API；buffer 持有唯一存储与缓存 |
| `SRC/learning/updates/{collection,world_model,actor_critic}.py` | 原 CollectionMixin、WorldModelUpdateMixin、PolicyUpdateMixin；方法签名与更新顺序不变 |
| `SRC/learning/{metrics,checkpoint}.py` | 已计算指标的聚合；checkpoint 编解码与 I/O。diagnostics 仍由 Trainer 触发 |
| `SRC/contracts/execution.py` | execution_contract、robot_contract、validate_robot_contract 及其纯比较助手；保持原签名 |
| `SRC/envs/control_contract.py` | `control_signature(env)` 从原生环境读取控制快照 |
| `SRC/runtime/{preparation,provenance}.py` | resolve_inputs、validate_prepared_inputs、validate_mdp_contract、input_provenance；保持原签名 |
| `SRC/runtime/configuration.py` | restore_run_config、resolve_backend、task_config_arguments 与必要兼容导出 |
| `SRC/cli/train.py` | 参数解析、已有模式的具名函数和资源生命周期；入口不变 |

不得同时保留 `learning/replay.py` 与 `learning/replay/`。`config.py`、instrumentation、distributed、perception 和 perception_loss 保持现有归属；不为少量 helper 新建 infrastructure 层。共享 `_mlp` 的归属随真实网络依赖确定，不能为拆文件复制实现。新增内部 helper 的签名应由实际最小输入决定，并在对应提交说明所有权，不伪造统一大接口。

## 验证约定

在仓库根、已激活的固定环境执行通用检查：

```bash
python .github/check_repository.py
python -m compileall -q mimic_baseline/source mimic_baseline/scripts tools/assets
python -m pytest -q mimic_baseline/tests/g1
```

预期所有支持测试通过；逐项记录 skip 的依赖原因。行为指纹检查包含在现有架构测试中。新增测试如果放在新目录，必须同步接入 CI；本轮优先在现有 TEST 内新增，避免测试存在但没有运行。

逐批做迁移前后的同条件对照，基线从固定 Git revision 的隔离 checkout 加载，不复制第二份生产学习实现。先在旧代码上固定契约/数值，再迁移；新模块导入测试在新文件未创建时应失败，语义测试则用于证明迁移前后都成立，不为纯重构刻意改坏算法。GPU 对照失败时保留证据，先判别随机性与实现变化，不放宽阈值掩盖失败。

## Task 1: 固定支持边界与基线

**Files:** 新增 `docs/learning-architecture.md`、`TEST/test_learning_contracts.py`；按实际使用新增 `SRC/learning/interfaces.py`；必要时更新发布 allowlist。

**Interfaces:** 消费现有 Trainer、ReplayBuffer、模型与 configuration 的接口；产出被后续批次调用的兼容清单和对照 fixture。Protocol 只在存在消费者时增加，防止空壳抽象。

- [ ] 检查状态、读取 AGENTS 与两份计划文档；从最新 main 创建独立 `hpx_codex/` 工作分支，保留旧工作区和已有实验。
- [ ] 在固定服务器环境运行通用检查，记录代码、Python、Torch、IsaacLab、Newton、设备与 allocator 信息；单独标记历史 Mac/服务器结果。
- [ ] 清点并记录公开导入、方法签名、模型 state_dict 键/形状/顺序、TrainingConfig 默认与 checkpoint 键；核对全部仓内消费者。
- [ ] 增加 `test_supported_learning_imports_do_not_start_simulator`：在干净子进程导入学习接口，断言不创建模拟器/渲染器；现有合法兼容导入保持可用。
- [ ] 增加 `test_serialized_config_defaults_and_checkpoint_schema_preserved`，固定必要字段/默认/模型键；记录 proprioceptive、recurrent、PMG、perception 的实际支持级别，不把源码保留误写成原生支持。
- [ ] 运行新增测试及现有 architecture、robot_learning、robot_checkpoint、reset_history_noise 测试。检查无运行期热路径开销后，审查、commit、立即 push。

## Task 2: 网络与模型工厂

**Files:** 新增 networks 下五个职责模块及 `__init__.py`；修改 `SRC/learning/models.py`、`SRC/runtime/configuration.py` 和实际调用方；新增 `TEST/test_network_relocation.py`。

**Interfaces:** 原 RunningNorm、WorldModel、RecurrentWorldModel、Policy、DepthPolicy、Critic、HeightCritic；`build_models(cfg, *, layout, small_model=False)` 和 `build_g1_models(cfg, *, small_model=False)` 的调用结果不变。规范归属为 networks/factory，旧 runtime 导出保持兼容。

- [ ] 编写 `test_network_relocation_preserves_initialization_and_parameter_order`：固定 seed，对照旧/新类，逐项断言 named_parameters 顺序、state_dict 键/形状/值、构造后 RNG 相等。
- [ ] 编写 `test_network_relocation_preserves_forward_backward` 和 `test_old_state_dict_loads_strictly`；覆盖 G1、5 关节非前缀动作及 30/37 关节、hist=1/2/10，另对保留的派生模型做可运行的构造/数学测试。
- [ ] 移动类定义和共享 helper，保留 nn.Module 属性层级和初始化顺序。更新内部导入，只在已清点的旧路径显式再导出。
- [ ] 运行新增对照、robot_learning、robot_checkpoint、reset_history_noise 和通用检查；更新守卫定位与 allowlist，逐项解释必要的 AST 摘要变化。
- [ ] 结果、梯度和 RNG 对照通过后审查、commit、立即 push。

## Task 3: Replay 存储、索引与采样

**Files:** 迁移 `SRC/learning/replay.py` 到 replay 包；新增 `TEST/test_replay_contracts.py`，按需要复用批次 1 的 fixture。

**Interfaces:** 保持 ReplayBuffer 全部现有公开方法、异常与返回字典字段；索引/采样助手显式接收所需 tensor、标量、随机源和缓存，不接收 Trainer。存储、缓存的可变所有权集中在 buffer。

- [ ] 编写 `test_replay_wrap_reset_and_terminal_parity`，比较环绕覆盖、异步 reset、末帧、clip 端点及 hist=1/2/10 的返回样本/掩码。
- [ ] 编写 `test_replay_sampling_rng_and_cache_parity`，比较 uniform/weighted 的候选顺序、索引、权重、缓存更新/失效和调用后的 RNG；对已有 mixed/PMG/recurrent helper 以可用 fixture 固定原行为，不声称补齐缺失部署能力。
- [ ] 编写 `test_replay_helpers_share_storage`，断言 helper 不持有另一份 ring，clear/close、覆盖写入及缓存引用仍服从单一所有者。
- [ ] 先迁移 buffer 和 schema，再提取索引/掩码与采样；保持 sample_windows 与 sample_starts 的不同语义，不调整抽样算法或随机调用次数。
- [ ] 运行新增测试、robot_learning、reset_history_noise 与通用检查。若需要拆成多个可独立验收提交，每个验证通过即 commit/push，不留到整批结束。

## Task 4: Trainer 冷路径与更新模块

**Files:** 修改 `SRC/learning/{trainer,checkpoint,interfaces}.py`；新增 metrics 和 updates；新增 `TEST/test_training_cycle_parity.py`，扩展 checkpoint/历史噪声测试。

**Interfaces:** Trainer 保持 train、run_healthcheck、checkpoint、save_checkpoint、load_checkpoint、load_weights 及现有更新方法；唯一所有者不变。Mixin 静态协议列出实际读取和写入字段，纯指标助手只能消费已计算的结果。

- [ ] 建立小规模固定 collect→WM→actor/critic 周期 fixture，旧实现先运行，保存用于同环境对照的参数、loss、梯度、optimizer/normalizer、计数、采样与 RNG 状态。
- [ ] 增加 `test_training_cycle_and_logging_rng_parity`：包括普通日志与 final 日志；diagnostics 在旧位置、旧频率消费 Replay，指标提取不得追加一次采样。
- [ ] 增加 `test_resume_and_weights_only_preserve_distinct_semantics`：严格权重、optimizer/normalizer/计数恢复和 Replay refill 行为分别断言，不把仅权重初始化当 resume。
- [ ] 提取指标聚合/格式化与 checkpoint 数据/I/O 边界；搬迁三类更新模块并声明最小宿主协议和副作用。保留数值 Mixin，不改变 detach、activation recompute 或更新顺序。
- [ ] 验证真实采集/想象初始化噪声一致性、完整周期数值及保存恢复；通过通用检查后审查、commit、立即 push。

## Task 5: 必要依赖归属与 CLI 组合

**Files:** 按文件表新增 contracts/execution、envs/control_contract、runtime/preparation、runtime/provenance；修改 runtime/configuration、cli/train 及相关消费者；扩展既有 execution_contract、preparation_validation、task_configuration、evaluation_cli、robot_checkpoint 测试。

**Interfaces:** 文件表所列函数保持已有签名及返回结构；CLI 仅把现有 prepare/check/train/evaluate 分支提取为具名函数，参数优先级与资源所有权保持。

- [ ] 增加 `test_mode_extraction_preserves_argument_precedence` 与 `test_mode_failure_closes_owned_resources`，覆盖配置恢复、CLI 覆盖和初始化中途失败。
- [ ] 增加 `test_unsupported_capability_fails_before_simulator_start`；针对实际入口可选择但依赖缺失的能力给出清楚错误，不删旧序列化字段，不改变当前支持路径。
- [ ] 迁移模型/执行身份/原生快照/路径预检/provenance 的归属；新内部调用不回绕兼容门面，纯类型导入使用 TYPE_CHECKING。
- [ ] 验证 legacy imports、resume/init_weights、控制器别名、历史 Newton 限速策略、输入 hash、strict/full_clean 及完整轨迹端点；保留固定评测入口。
- [ ] 通用检查通过，逐项审查 allowlist/行为守卫后，commit、立即 push。

## Task 6: 原生验收、文档与集成

**Files:** 更新 `docs/learning-architecture.md`、`docs/architecture.md`、`docs/repository-layout.md`；新增紧凑 `docs/results/2026-12-03-learning-restructure.md`；按真实迁移更新发布与行为守卫。

**Interfaces:** 复用既有 source/native tests、训练短测入口和 `scripts/run_g1_evaluation.py --config <local-config>`。本地路径与配置只在私有环境使用。

- [ ] 在干净提交与固定服务器运行时重跑通用检查及相关原生测试；G1 与公开 synthetic 的加载、短训练、保存恢复和评测入口均覆盖。复用已有私有 RX-P2 资产检查受影响的装配边界，缺真实动作不是扩建数据集的理由。
- [ ] 保留固定评测协议。需要 G1 评测时选择明确 checkpoint，strict 与 full_clean 全 40 段、原始长度；核对 status.json complete 和 summary/report，full_clean 覆盖不等于跟踪成功。不新写临时评测入口，不追成功率。
- [ ] 若本轮改变学习热路径，使用既有 profiler 做成对比较：2560 env、10 iterations、5 warmup、`--no-cprofile`，相同 checkpoint、参数、allocator 和运行时。报告 allocated/reserved、吞吐、OOM/retry 与数值；只有纯文件搬迁时不捏造加速结论。
- [ ] 自审单一所有权、依赖方向、有限兼容门面与测试覆盖；检查公开变更没有私有路径/资产/日志/凭据，没有随迁移改变算法或默认。
- [ ] 更新职责文档和结果表，逐批记录 SHA、测试命令、结果与限制；验证后的修改立即 commit/push。创建 PR，修复属于本轮的实际审查问题，CI 通过后按既有授权集成。
- [ ] 核对测试版本与合并版本的源码/配置树；如果集成产生实际代码差异，重跑受影响检查。核对本地 main 与远端 SHA、main CI，再完成最终清单。
- [ ] 六批次验收完成后结束本轮，不继续策略、termination、数据、物理后端或正式训练工作。

## 计划自审

- 设计中的 A–G 问题均有对应批次；长包路径、其他后端和策略效果明确不在范围。
- 模型、Replay 和 Trainer 各保留一个生产实现；测试基线来自固定 revision，不成为永久第二套实现。
- 冷路径提取不等于不影响 RNG；日志诊断已纳入周期级对照。静态接口不增加逐步检查或复制张量。
- 所有新测试都接入现有测试入口；摘要迁移、旧导入和配置 ABI 不是靠“测试绿了”自动放行。
- 六个批次是验收边界，不要求刚好六次提交；每个独立验证的修改立即 commit/push。
- 这里的复跑和验收项均为待办；方案制定时的 293 passed/6 skipped 和历史 PR #25 结果不能充当新重构证据。

## 交付完成条件

- [ ] 六个批次完成，或有证据说明某项原设计无需改动，并在结果文档给出对应验收。
- [ ] 源码、必要原生/数值/性能验证通过，限制如实记录，既有 G1 实验未被覆盖。
- [ ] 文档能说明每一层职责、公开入口、兼容路径和新增机器人如何使用现有契约。
- [ ] 所有验收修改已 commit/push，PR 已集成，main CI 通过，本地远端一致。
