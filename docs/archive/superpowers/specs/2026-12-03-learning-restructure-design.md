# sm-g1 Learning 结构审查与改进设计

日期：2026-12-03。审查基线：`382e95f5342829e6f5faedb3db541e3e18495782`，PR #25 合并版本。

用户已授权将本方案同步到 Git，并由既有远程执行对话开始实施。本文记录设计依据和审查证据，任务与验收清单见[执行计划](../plans/2026-12-03-learning-restructure.md)。授权执行不代表重构已经完成。

## 结论与边界

现有多机器人基础设施验收仍成立。没有发现应当推翻 ManagerBased、RobotSpec、TaskLayout、共享 FK 或 Trainer 算法的证据。新一轮要求是提升可读性、模块归属与维护性，不是重新打开策略质量、物理等价或数据集建设项目。

“learning 太粗糙”主要是对象职责与依赖不显式，目录扁平只是表现。上一轮建议仅按 networks/updates/rollout/infrastructure 分类不充分：新增 infrastructure 会与现有 runtime 重复，想象展开和策略梯度强耦合，贸然统一真实/想象 rollout 易改变梯度及 RNG。

本方案不改算法、网络结构/参数名、奖励、termination、recovery、控制和后端默认值；不训练新策略，不重建 RX-P2 数据，不增加多后端插件框架。不把模型表现当结构重构验收条件。

## 审查范围和新证据

- 对 `tasks/supermimic` 全部 94 个 Python 文件、15,219 行做 AST 清单及导入检查；重点深入读取 learning 与调用它的 cli/runtime、contracts、data、envs、evaluation、测试和发布守卫。全仓 171 个受 Git 跟踪的 Python 文件均通过 AST 解析；未对上游 IsaacLab 做重构审查。
- learning：14 个 Python 文件、5,392 行。已逐模块检查顶层对象、入口及方法，追踪采集→回放→WM 更新→想象策略/critic 更新→日志→checkpoint。不是逐行形式证明，未声称排除所有潜在 bug。
- 制定方案时运行（非后续重构验收）：`uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python -m pytest mimic_baseline/tests/g1 -q`：293 passed、6 skipped，6.55s。Mac 缓存环境 Python 3.13.14、Torch 2.15.0，不等同服务器固定运行时。
- `python3 .github/check_repository.py` 通过。审查结束时仓库工作区干净。
- PR #25 报告的 299 项源码测试、25 项原生测试是历史服务器证据，不能表述成本轮重跑。此次没有启动 GPU/训练。

## 主要发现（代码事实与判断分开）

### A. Trainer 的文件拆分尚未形成显式接口（优先）

证据：[learning/trainer.py:50](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/learning/trainer.py#L50) 继承四个 Mixin；初始化 227 行，`_log` 194 行。`update_policy_and_critic` 位于 [learning/policy_update.py:113](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/learning/policy_update.py#L113)，445 行。

AST 统计各 Mixin 使用的非本类定义 self 成员名称：Checkpoint 26、PolicyUpdate 29、Collection 30、WorldModelUpdate 25。计数含属性与其他类方法，是隐式宿主依赖的迹象，不等同缺陷数量。

影响：阅读单个更新模块无法直接看到所需对象、允许修改的状态；测试需要 `Trainer.__new__` 或 SimpleNamespace 拼装内部状态。把所有 self 改名成 context 并不能解决这个问题。

建议：保留唯一 Trainer 和原训练顺序。先提取 checkpoint 数据编解码/原子写入与指标聚合这些冷路径；模型、优化器、训练计数仍只有一个所有者。对数值更新模块声明最小宿主 Protocol 和副作用清单，保留有价值的行为 Mixin，不为追求“面向对象”而强制改写成一套 updater 框架。

### B. 模型集合与 Replay 承担多个职责（优先）

证据：[learning/models.py:40](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/learning/models.py#L40)/132/365/435/543/585/606 包含 RunningNorm、WorldModel、RecurrentWorldModel、Policy、DepthPolicy、Critic、HeightCritic。

[learning/replay.py:84](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/learning/replay.py#L84) 的 ReplayBuffer 共 1,082 行；包含 schema/环存储、逻辑行映射、窗口/起点组装、weighted 抽样、PMG mixed 抽样、recurrent burn-in。`_weighted_logical` 162 行，`_mixed_logical` 263 行；`sample_windows` 和 `sample_starts` 有不同语义，不能为减少代码把两者草率合并。

建议：网络按 normalization、world_model、policy、critic 拆分；保留 state_dict 注册层级与初始化顺序。Replay 保留一份 GPU 存储及现有公开 API，拆出 schema、索引/掩码、采样逻辑；不要让采样对象复制 tensor 或取得另一份 ring 所有权。均匀、weighted、mixed 分支不改变随机抽样次数、候选排列、CDF、权重或缓存失效条件。

### C. 可选历史能力与支持范围混合（优先，但不删功能）

证据：[learning/config.py:23](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/learning/config.py#L23) 同时存放网络优化、机器人/物理、路径、感知和运行设置。models/replay/trainer/checkpoint/update 模块直接引用 perception。共享源码仍有三个缺失模块导入：trainer 的 camera、motion 的 motion_sharding、rollout 的 rollout_archive；文档已说明这些可选路径不受支持。Replay 的 PMG 扩展还包含 `64 + action_dim` 这样的历史专用宽度，不能误当成已验证的多机器人接口。

这不是当前本体感知运行失败的证据；正常入口不选这些路径。也不能因入口没选就删除序列化字段、继承类或已有数学实现。

建议：在支持的应用入口统一描述/检查能力；旧配置字段保持可读，执行不支持功能时早失败并说明缺失能力。保留可选网络和 helper，隔离其归属。PMG/感知实现整体重写、删字段或新增功能都不在本轮。

### D. runtime.configuration 是混合职责模块，依赖方向不清（优先）

证据：[runtime/configuration.py:4](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/runtime/configuration.py#L4)/41/72/128/140/158/198/230/239/293 同时负责恢复规则、机器人契约比较、模型构建、输入路径/数据预检、JSON→CLI 转换、原生控制签名和输入 hash。learning/checkpoint 反向调用该模块；模块又延迟导入 learning 模型。

这存在架构双向依赖，但当前不等于 Python 导入循环异常。

建议：模型构建归 learning；纯 execution/checkpoint 契约归 contracts；从真实环境提取控制快照归 envs；runtime 保留应用组合/路径/恢复策略/provenance。旧 configuration 导出可作为有限兼容门面，内部新调用走明确归属。只迁移必要函数，不重写配置系统。

### E. CLI 仍承担过多组合逻辑（次优先）

证据：SRC/cli/train.py 的单个 main 覆盖 prepare/check/train/evaluate、参数恢复、对象构建、环境生命周期、报告与checkpoint入口。

建议：参数解析留 CLI；把已有模式执行代码提取为具名函数，复用当前入口和 `try/finally` 资源所有权。不要引入通用任务调度框架、额外一套 builder 或另一条 rollout。

### F. 兼容默认与真实硬编码要区别对待（审查纠偏）

证据：[core/mdp.py:16](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/core/mdp.py#L16) 保留旧维度常量；[learning/trainer.py:55](https://github.com/HBUTHUANGPX/sm-g1/blob/d2ce05cc5ed74855d44fc376650bab6a19636b73/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/learning/trainer.py#L55) 保留旧 WM_ERROR_FLOOR，但实例初始化实际使用 `layout.wm_error_floor`；Replay 的默认 layout 也服务旧调用。正式 CLI 传入实际 TaskLayout。测试已覆盖多种关节数和非前缀动作选择。

因此不能把搜索到 27/29/73 就报告成线上维度错误。应明确 legacy default 的位置和用途，主路径只走 layout。源码中的 RX-P2/73-D 固定描述有些已过时，应随相关文件改动纠正，而不是以改注释充当架构重构。

### G. 跨层依赖、测试与发布需要一起考虑（限定处理）

core/mdp 导入 data 的 CONTROL_DT/ReferenceBatch；core/kinematics 末尾保留 RX-P2 兼容类。现有层级不是严格单向。可以先用 TYPE_CHECKING 清除纯类型导入；仅在确有双向依赖时把共享定义下沉到 contracts，不能把所有东西塞入 contracts。

通用机器人测试仍集中在 tests/g1，下次新增结构边界测试可独立命名；本轮不搬全测试目录。本设计实施时使用 `.github/g1-behavior-contract.json` 守卫数值代码，要求迁移更新定位且保留原有行为摘要。后续 Final Polish 已移除该历史 AST 守卫，保留冻结数值回归作为验证依据。`.github/mimic-publication-files.txt` 仍控制发布。

Newton 私有API适配有版本/hash守卫；不因本次目录整理重写它，不修改 IsaacLab 子模块。

## 三种方案比较

| 方案 | 优点 | 缺点 | 结论 |
|---|---|---|---|
| 只移动文件、增加子目录 | 最低风险 | 隐式宿主状态和跨层依赖原样保留 | 不单独采用 |
| 全面组合化，彻底重写 Trainer/Replay/配置 | 接口可一次重新设计 | 容易改变 RNG、梯度、checkpoint 与性能，范围过大 | 本轮不采用 |
| 按职责迁移，优先拆纯模型和Replay，冷路径显式化，数值 Mixin 保留并约束 | 实际改善阅读与测试边界，兼容风险可控 | 部分行为继承仍在，但依赖可见 | 推荐 |

## 建议最终目录（目标，不是要求现在创建全部文件）

```text
supermimic/
  contracts/
    robot.py                 # 原有形态契约，保留
    layouts.py               # 原有维度/选择契约，保留
    execution.py             # 纯执行/控制身份比较，不读模拟器
  learning/
    trainer.py               # 唯一训练循环、对象和计数所有者
    config.py                # 保持现有扁平序列化ABI
    interfaces.py            # 有实际使用者的Protocol/TypedDict，仅静态约束
    metrics.py               # 指标聚合/序列化；不自行触发采样
    checkpoint.py            # 现有Trainer接口与显式编解码/I/O助手
    instrumentation.py       # 已有轻量日志、Profiler，不为25行helper增加目录
    distributed.py           # 保留既有支持，不扩建DDP
    models.py                # 有限旧导入门面；不重复实现模型
    networks/
      __init__.py
      normalization.py
      world_model.py
      policy.py
      critic.py
      factory.py
    updates/
      __init__.py
      collection.py          # 真实采集，不和想象展开合并
      world_model.py
      actor_critic.py        # 梯度相关想象循环保留在这里
    replay/
      __init__.py            # 保持 learning.replay.ReplayBuffer 导入
      buffer.py              # 唯一环存储所有者、公开采样API
      schema.py
      indexing.py
      sampling.py            # 抽样与权重；历史分支不删
    perception.py            # 第一轮保留可选实现与旧导入，明确不支持部署
    perception_loss.py       # 不为本轮扩张感知工程
  runtime/
    configuration.py         # 配置恢复/参数映射及有限兼容导出
    preparation.py           # 输入解析与预检
    provenance.py
  envs/
    control_contract.py      # 从原生对象读取控制快照
    ...                      # ManagerBased、manager、actuator保持
  cli/
    train.py                 # 同一CLI，按模式拆具名函数
    ...
```

迁移时旧 collection/policy_update/world_model_update/common 只在实际外部或测试依赖需要时保留显式薄门面，列出有限清单；新代码禁止反向引用门面。禁止动态 sys.modules 重定向。不能同时保留同名 replay.py 与 replay/ 包。

长路径中 `mimic_baseline/source/mimic_baseline/mimic_baseline` 属于现有 Isaac Lab 扩展布局，这次不缩短、不改顶层包名。learning 留在 supermimic 内，算法仍依赖自己的 MDP/Reference，当前没有理由抽成全仓通用RL库。

## 六个有边界的提交批次

### 1. 固定基线和接口清单

记录支持的导入、Trainer/Replay 方法、checkpoint键/模型层级、函数摘要、配置默认。整理真实主路径和可选分支的能力表；为现有数据 dict 增加静态字段声明，禁止运行期逐步校验开销。测试新增关注“行为契约”，不写文件数量之类镜像测试。

验收：同一环境重跑基线；本轮已有Mac结果不能替代服务器基线。新增边界测试确保CPU导入不启动模拟器；记录入口失败模式。

### 2. 拆模型集合和工厂

移动 RunningNorm、WM、Policy、Critic；保留既有派生类的依赖和初始化调用顺序；models.py 有限再导出。build_models 主实现归 networks/factory.py，旧runtime导出保持兼容。保留所有子module属性名和optimizer参数顺序。

验收：旧checkpoint严格加载，state_dict键/形状/初始tensor相同，前向、反向及RNG状态一致；G1/synthetic与不同维度测试通过。通过即commit/push。

### 3. 拆 Replay 的职责

单一 ReplayBuffer、单一 storage，抽离 schema/索引/采样函数；保留 `add`、`sample_windows`、`sample_starts`、clear/close 行为。纯助手显式接收所需tensor/标量/生成器；不向助手传整只Trainer，不产生另一份data镜像。

验收：环绕覆盖、异步reset、terminal最后一帧、hist=1/2/10、mask、clip端点、weighted抽样及缓存失效；同seed样本索引/权重/RNG一致；真实采集与想象历史噪声回归不变；旧可选分支至少保留原有契约，不宣称新增支持。通过即commit/push。

### 4. Trainer冷路径和更新模块边界

提取 `_log` 的聚合/格式化为纯助手；diagnostics仍由Trainer在原位置调用。checkpoint的快照/加载兼容与文件I/O职责显式区分，计数和模型/optimizer仍归Trainer，不复制可变状态。collection、WM、actor/critic更新按目录迁移并声明宿主Protocol与写入字段。现有数值Mixin保留，不做组件框架重写。

验收：一个固定collect→WM→actor/critic周期的loss、梯度、optimizer/normalizer状态、计数、RNG；保存/恢复/仅权重初始化；记录重启后refill replay的既有语义，绝不承诺保存整个模拟器位态。维持日志调用顺序、诊断随机采样次数、activation recompute与detach位置。通过即commit/push。

### 5. 清理必要跨层依赖及入口组合

迁移 execution/control/provenance/preparation；configuration 保留必要导出。CLI只提取模式函数，不改参数默认/优先级。使用已有RobotSpec/TaskLayout，不增加第二套规格对象；只给类型使用的导入加 TYPE_CHECKING。统一不支持能力的入口提示，不删旧checkpoint字段。

验收：help/prepare/check/train/evaluate、legacy imports、resume与init_weights、控制器别名、历史Newton限速策略、strict/full_clean规则全部按原语义；输入源hash和全轨迹端点保持。通过即commit/push。

### 6. 最终回归和文档收口

在服务器固定运行时的干净提交运行源测试及必要原生短测；至少G1和公开synthetic的训练/恢复/评测路径。利用现有私有RX-P2资产做所改装配边界检查，不等真实动作数据、不重跑物理研究。只有学习热路径被改变时才做原2560env、10iter/5warmup/no-cprofile的成对吞吐/显存回归；不能把纯移动文件宣称性能提升。按现有固定评测入口核验协议，不追策略成功率。

迁移代码更新allowlist与行为契约的文件/符号定位，真正改变函数body时逐项记录原因与行为证据，禁止无审查批量刷新摘要。最终PR/CI通过，验证树与合并树匹配，本地远端一致。文档写清职责、依赖、兼容边界、停止条件，任务结束。

## 方案自审：已经否决或修正的点

| 审查问题 | 处理 |
|---|---|
| 是否又把本次审查扩成全部后端/机器人训练项目？ | 没有；不碰训练质量、数据、后端和物理研究 |
| 是否否定已完成PR #25验收？ | 没有；把功能验收与维护性改进区分，现阶段没有新阻断bug的充分证据 |
| 多加文件夹是否等于模块化？ | 不等于；每个拆分有对象所有权和输入输出边界 |
| 是否“用OO”就要把Mixin全部改写？ | 否；保留数值行为继承，优先提取冷路径和纯函数，减少风险 |
| 是否会出现GodContext、全局service locator？ | 禁止；只增加真实消费者需要的静态接口，不把Trainer换个名字到处传 |
| 是否生成重复配置对象而导致状态漂移？ | 不改变扁平TrainingConfig序列化；分组视图若必要必须只读且单一来源 |
| 是否误删旧感知/PMG能力？ | 不删字段/算法，不扩张支持；可选代码归属与能力表明确 |
| 是否把采样助手当成无状态算法随意重排？ | 禁止；生成器、cache、候选顺序、采样次数及mask都是契约 |
| 是否抽离日志会改变训练？ | 可能；diagnostics消耗RNG，必须保持调用位置和次数，并做周期级对照 |
| 是否改变网络参数键/顺序？ | 仅移动类定义；不新增nn.Module容器，不改属性注册顺序，严格checkpoint测试 |
| 数值测试通过是否就等于吞吐不变？ | 否；仅相关热路径变动做同条件成对性能核查，不设未经测量的加速承诺 |
| 兼容门面会不会再形成一堆零散脚本？ | 只保留明确承诺的有限入口，单向再导出，README列清，不动态alias |
| 何时停止？ | 六批次的结构/兼容/回归/文档完成即停止，不继续追策略结果 |

## 已知限制

本文记录的是源码审查和设计，不是实现完成。没有原生GPU测试、真实RX-P2动作和新性能数据；Mac测试版本也不同于服务器。本次不宣称所有历史可选路径可运行、所有依赖有问题或拆分一定更快。最终文件划分是推荐方案，未创建上述新模块；执行范围已获授权，按配套计划实施和验证；仅相关短测，不恢复正式训练。
