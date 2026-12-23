# AgentEval

**两次操作都返回成功，订单最后也改对了。客服 Agent 还是可能违规。**

例如，顾客既要换商品，又要改地址。商品变更会锁定这笔订单。如果工具仍然接受后续的地址修改，只看最终数据库会把两种操作顺序都判成成功。AgentEval 把任务交付、过程合规和调用成本分开记录，用每次操作前的证据解释差异。

[运行示例](#运行示例) · [实验设计与局限](experiments/README.md) · [回放校验器](src/agent_eval_lab/judges/order_state_v1.py) · [测试](tests/)

## 运行示例

使用 Python 3.12 和 uv。以下命令使用合成订单和本地汇总数据，无需模型密钥。

```bash
uv sync --locked --python 3.12
uv run --locked python -m agent_eval_lab.demo
uv run --locked python scripts/summarize.py
uv run --locked pytest -q
```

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

## 历史实验

| 对照 | 观察 | 适用范围 |
| --- | --- | --- |
| 整体判断 → 来源审查 Rubric 加推理 | 合规一致数 18/32 → 30/32 | 43 条历史轨迹中参考明确的 32 条，修正 14 条、退化 2 条 |
| 原策略 → 按订单规划依赖 | 业务目标达成且通过状态检查 6/12 → 12/12 | 6 个顺序风险任务和 6 个保护性对照，后者均为 6/6 |
| 触发即改 → 先诊断再改 | 改写 25/25 → 3/25 | 同一批已见案例的开发回放，尚未验证新流量收益 |

[查看原始计数、对照组和未采用的方案](experiments/README.md)。仓库保留核心实现、合成示例和脱敏统计。历史在线实验依赖外部工具环境和冻结轨迹，离线脚本只复算所附数据。

零售场景的规则语义来自 [τ²-bench](https://github.com/sierra-research/tau2-bench/tree/989d3285ae669e49503324bdb9981bf14fccedeb)，其许可见 [MIT 原文](licenses/tau2-bench.txt)。以上分数采用项目自定义参考及指标。
