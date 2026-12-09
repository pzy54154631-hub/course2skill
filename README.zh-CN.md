# Course2Skill（课堂到工业界远迁移图谱与实战沟通实验台）

> **「1 Org · 3 仓」开源套件第三阶段（`TransferFit` → `SyllabusGuard` → `Course2Skill`）**  
> 面向全体美本 STEM / 数据科学本科生的课堂→工业界远迁移图谱、假设破坏（Assumption-Delta）诊断演练与技术沟通实验台（内置可插拔国际生求职 Overlay）。  
> [English README](./README.md) · [贡献指南](./CONTRIBUTING.md) · [路线图](./ROADMAP.md) · [MIT 协议](./LICENSE)

## 核心研究问题

*美本 STEM/DS 核心概念从课堂到工业界的观测远迁移鸿沟（$\Delta_{\text{transfer}}$）有多大？显式针对“教科书假设 → 生产环境破坏”的远迁移演练，能否在无提示实战诊断上显著优于等时长的课堂概念复习？*

## 60 秒核心架构特性

1. **Barnett & Ceci (2002) 远迁移图谱（`graph_engine.py`）**
   - 构建 `CourseConcept → IndustrySkill → TargetRole` 可检验图谱，每条边必须携带完整的 5 元组 **`assumption_delta[]`**（教科书假设、生产违背、检测手段、统计/工程后果、合理应对），显式暴露课外前置技能缺口（`external_prerequisites[]`），并采用独立四维评分量表（`concept_selection`、`assumption_diagnosis`、`method_adaptation`、`verification`）。
   - 图谱覆盖六组核心 APPM/DS 远迁移技能族。
     1. 假设检验与功效 → 在线 A/B 实验诊断
     2. SVD、条件数与投影 → 稳定估计与防数据泄漏预处理
     3. 多元梯度与泰勒余项 → 优化稳定性与重尾风险诊断
     4. 贝叶斯定理 → 考虑误判成本的欺诈拦截决策
     5. 最大似然估计 → 含右删失的生存分析与风险率模型检验
     6. 偏差与方差权衡 → 非平稳时间序列的验证与模型复杂度选择
   - **绝不输出编造的“78% 求职就绪度”或录用概率**。
2. **上下文分离 Near/Far PFA 与诚实迁移鸿沟度量（`transfer_models.py`）**
   - 严格分离课堂近迁移（$N$）与无提示实战远迁移（$F$）状态，**绝不使用课堂掌握度 $N$ 初始化工业界远迁移掌握度 $F$**；可选 BKT 在构造期强制检验 $G + S < 1$。
   - 采用**服务端托管的 Far-before-Near 诊断会话**：首题下发前冻结题目集合与等权权重，按步提交后才揭示配对近迁移题干与评分指南，并动态追踪测验中途的卡片暴露；始终同时报告绝对 Near、绝对 Far、观测迁移差 $\Delta_{\text{transfer}}$ 与置信区间（`observed_battery_gap`）。
3. **EVSI 瓶颈探针选择器（`evsi.py`）**
   - 严格区分**信息获取探针**（Near 概念探针 vs Far 假设破坏探针）与**终端干预动作**（概念复习、假设破坏演练或课外前置技能推荐），绝不编造外部课程的训练增益。
4. **通用职场沟通教练 + 可插拔国际生求职 Overlay（`comm_coach.py`）**
   - 默认全英文通用核心覆盖 3 类高频场景：技术面试追问、结论先行的非技术干系人沟通、Standup / PR 礼貌技术分歧（支持直率度与正式度调节，绝不评判口音或“母语感”）。
   - 可选 **International Recruiting Overlay**（`community/overlays/intl_us_recruiting.json`）提供 8–10 月美企秋招提前雷达、高语境转 STAR 个人影响力表达、Coffee Chat 模板以及附带独立**非法律建议 + DSO/ISSS 核实声明**的条件式 CPT / 12 个月 OPT + 24 个月 STEM OPT 沟通演练，且绝不改变技术能力评审标准。
5. **物理非干扰导入白名单与规范词表（`schemas/public_concept_handoff.schema.json`）**
   - 仅接受来自配套 **`syllabusguard`** 仓库且在版本化公共概念注册表内的 `concept_ids[]` 与 UI/岗位偏好（`additionalProperties: false`）；任意未注册标识符以及作业原文、大纲条款、提交记录、成绩、课堂 BKT 掌握度、人格特质、GPA、预算或签证信息一律返回 `HTTP 422`（零敏感值回显）。

## 可复现离线评测结果

合成基准用 80 名模拟学习者的数据训练模型，再对 40 名留出学习者在 6 对题目上的 480 次作答逐次预测。

| 模型 | Log-Loss | Brier Score | ECE (10 bins) |
| :--- | ---: | ---: | ---: |
| Pooled Single-Context PFA | 0.6451 | 0.2268 | **0.0219** |
| **Context-Specific Near/Far PFA** | **0.5531** | **0.1844** | 0.0354 |

首次施测的绝对得分与观测差距如下。方括号为按学习者重抽样得到的 95% 置信区间。

| 施测顺序 | Near | Far | 观测差距（Near − Far） |
| :--- | :---: | :---: | :---: |
| 全部模拟学习者 | 0.704 [0.633, 0.775] | 0.325 [0.258, 0.392] | 0.379 [0.292, 0.463] |
| `far_first` （无提示） | 0.708 [0.608, 0.808] | 0.292 [0.192, 0.400] | 0.417 [0.308, 0.517] |
| `near_first` （有提示） | 0.700 [0.592, 0.792] | 0.358 [0.258, 0.459] | 0.342 [0.192, 0.467] |

- **随机对照试验功效与分析框架**（`python -m eval.run_randomized_eval_design`）：效应量 $d = 0.5$、80% 检验力、15% 脱落率下建议每组随机 76 人；真实试点 CSV 保持空表头，**零伪造真实学生数据**。

## 零 API 密钥快速启动

```bash
pip install -e ".[test]"
uvicorn course2skill.api:app --reload
# 浏览器打开 http://127.0.0.1:8000 体验迁移图谱、假设破坏卡片、服务端 Far-before-Near 诊断、EVSI、沟通教练与国际生 Overlay

# CLI 与 Stdio MCP Server
course2skill --help
python -m course2skill.mcp_server

# 运行全部 7 个测试集与离线评测
pytest -q
python -m eval.run_transfer_benchmark
python -m eval.run_randomized_eval_design
```

## 从课堂概念到实习与校招

在图谱中用中文课程名搜索，或导入 SyllabusGuard 的公开概念 ID。在桥接面板可直接进入诊断，也可展开假设卡片和关联开源任务。查看卡片会记录该技能族的提示暴露。开源任务库可按类别和技能族筛选，条目附原始出处与许可说明。

语言选择器与双语术语表分别设置。在沟通练习中启用国内校招支持，即可查看招聘日历并选择四个业务面试场景。在线辅导支持 DeepSeek、通义千问、月之暗面和智谱。离线导出、Apple Silicon 和 CUDA 微调步骤见[训练指南](training/README.md)。

## Model Card 与边界声明

- 本仓库用于本科 STEM/DS 远迁移教学与面试沟通练习，**不预测录用概率，也不构成移民或法律建议**；任何 CPT/OPT 相关表述均须先向本校 DSO/ISSS 与 USCIS 官方指南确认。
- 在完成跨题项锚定标定前，$\Delta_{\text{transfer}}$ 严格标注为 `observed_battery_gap`；若学生在提交远迁移作答前（含测验中途或重复施测）打开了对应技能族的 Assumption-Delta 卡片或评分指南，系统会动态标记该观测为“已提示练习”而非无提示基线测量。
- **合成基准边界**：当前 PFA 对比曲线与顺序效应仅在含预设提示效应的合成轨迹上验证估计量分离，真实干预效果需通过 `eval/run_randomized_eval_design.py` 开展前瞻性随机对照试验检验。
