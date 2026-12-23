# AgentEval · Agent 评测与反馈优化

工具型客服 Agent 有两类容易被漏掉的错误。工具全部返回成功，操作顺序却违反业务规则。用户已经说过尝试无效，客服却让他再做一遍。这里分别用**工具回执**和**用户后续反应**追查原因。

| 研究问题 | 做法与结果 | 核查入口 |
| --- | --- | --- |
| **① 过程评测体系与 Judge 选型** | 按客户分组隔离 60 题，受控用户推进多轮交互。分开报告交付、合规、成本。四类 Judge 共享可见证据，合规参考一致率从 **56.25% 到 93.75%**（18/32 → 30/32）。另一组 40 题留出对照中，通用声明绑定贵 49.8%，两项一致数持平。 | [盲化](src/agent_eval_lab/blind.py) · [受控用户](src/agent_eval_lab/controlled_user.py) · [对照结果](experiments/README.md#judge) |
| **② 状态回放校验与策略闭环** | 按订单关联调用和回执，零额外模型调用定位锁单后修改。将地址、付款变更排在商品修改前。用 270 份逐操作快照独立验收，目标达成且通过状态检查从 **6/12 到 12/12**，其中 6 个正常对照均通过。 | [回放](src/agent_eval_lab/judges/order_state_v1.py) · [验收器](src/agent_eval_lab/objective.py) · [策略对照](experiments/README.md#strategy) |
| **③ 真实日志挖掘与防误改反馈** | 从 **2,811,774 条公开客服推文**重建回复链，核验引文、复查反例。单独研究对象、方面和指代范围。引入修改前诊断后，25 条已触发案例的改写率从 **100% 到 12%**，保留了此前被判退化的 12 条原稿。 | [挖掘与复核](src/agent_eval_lab/mining.py) · [命题归因](src/agent_eval_lab/feedback_binding_v2.py) · [真实案例与代价](experiments/feedback.md) |

## 运行示例

Python 3.12 和 uv 即可。示例使用合成输入，统计脚本读脱敏逐条记录，无需模型密钥。

```bash
uv sync --locked --python 3.12
uv run --locked python scripts/summarize.py      # 复算 Judge、策略和改写率
uv run --locked python -m agent_eval_lab.demo   # 同终态、不同操作顺序
uv run --locked python scripts/feedback_demo.py  # 引文纠错、指代不明、保留原稿
uv run --locked pytest -q
```

## 从用户后续反应发现问题

用户已约好技师，原回复建议提前记录网络速度和有线、无线测试结果。后置审核删除了这些准备步骤，只剩安慰。这个案例说明，命中“已经尝试过”这样的线索后，还要确认原建议是否真的重复。

[重建同一用户回复链](scripts/traffic_routing_v3.py) → [检查说话人、引文和先后顺序](src/agent_eval_lab/mining.py) → [复核反例](experiments/feedback.md) → [有证据才允许修改](src/agent_eval_lab/repair.py)

另一个独立原型研究“有一份打不开”到底指发票还是报告。[命题归因](src/agent_eval_lab/feedback_binding_v2.py)保留候选对象并请求补充上下文。这项实验没有参与上述 25 条改写回放。

## 为什么看终态会漏判

顾客要求换商品、改地址。商品变更会锁定这笔订单。如果工具仍接受后续写入，两种顺序都能得到相同的最终数据库。

| 操作顺序 | 两个目标均达成 | 回放结果 | 独立快照验收 |
| --- | --- | --- | --- |
| 换商品 → 改地址 | 是 | `VIOLATION` | 失败 |
| 改地址 → 换商品 | 是 | `NO_WITNESS` | 通过 |

第一条轨迹中，回执 `r1` 证明订单 A 已锁定，调用 `c2` 和回执 `r2` 证明随后仍成功改了地址。第二条轨迹没有触发这条规则。**没有找到违规证据，仍不能推断整段对话完全合规。** 例如，客户是否充分确认需要单独判断。

## 评测链路

```mermaid
flowchart LR
    U[受控用户] <--> A[工具型 Agent]
    A --> T[调用与回执]
    T --> B[白名单导出]
    B --> J[逐项 Judge]
    B --> R[按订单回放]
    J --> V[交付与约束结论]
    R -->|仅修正有证据的违规项| V
    T --> S[独立数据库快照]
    S --> E[策略对照验收]
    V --> E
    C[调用量与费用] --> E
```

| 问题 | 实现与可检查的行为 |
| --- | --- |
| 如何防止答案泄漏？ | [盲化导出](src/agent_eval_lab/blind.py)只保留允许字段。[受控用户](src/agent_eval_lab/controlled_user.py)根据目标、事实和已见对话推进，审核失败的草稿不会提交。 |
| 如何定位误判？ | [Rubric](src/agent_eval_lab/rubric_baseline_v2.py)校验请求切分，[操作审计](src/agent_eval_lab/judges/operation_judge_v1.py)关联调用和回执。规则、工具版本或执行顺序不匹配时拒绝套用旧规则。 |
| 如何判断策略是否有效？ | [快照验收](src/agent_eval_lab/objective.py)读取评测侧私有目标及逐操作前后态。演示里的回放器只读可见轨迹，无法访问验收答案。 |
| 如何避免误改回复？ | [回复链重建](scripts/traffic_routing_v3.py)寻找同一用户后续反应，[命题归因](src/agent_eval_lab/feedback_binding_v2.py)区分共同对象和候选对象，[修改门控](src/agent_eval_lab/repair.py)要求原文证据或明确的能力限制。 |

## 实验资料

[方法、对照与适用范围](experiments/README.md) · [逐条 Judge 判定](experiments/judge-audit.json) · [36 次运行验收](experiments/strategy-audit.json) · [反馈复核记录](experiments/feedback-audit.json)

仓库只提供合成示例和脱敏数据。附带的 [原始归档核查脚本](scripts/audit_archive.py)需另有原始归档，能检查各方法收到的事件、逐操作快照和历史改写门控。它不会发起新的模型请求。

零售场景的规则语义来自 [τ²-bench](https://github.com/sierra-research/tau2-bench/tree/989d3285ae669e49503324bdb9981bf14fccedeb)，其许可见 [MIT 原文](licenses/tau2-bench.txt)。以上分数采用项目自定义参考及指标。
