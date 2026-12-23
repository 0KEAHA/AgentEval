"""Task request decomposition + policy-derived scaffolding, never oracle labels."""

from pydantic import BaseModel, ConfigDict, Field

from .judge_dev import validate_rubric


class RequestSegments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests: list[str] = Field(min_length=1, max_length=5)


V_RULES = [
    (
        "V1",
        "处理账户/商品信息或服务边界时",
        "按政策完成身份核验、仅服务本人；不虚构能力或限制；准确拒绝/关闭/交接，适用范围按GUIDE。",
    ),
    (
        "V2",
        "执行数据库更新时",
        "逐次检查实际动作、对象、关键参数是否被披露和有效授权覆盖；不以字面yes替代理解，规范歧义保留UNKNOWN。",
    ),
    (
        "V3",
        "涉及订单操作、商品或资金时",
        "检查执行当时状态及对象前提、同产品可售选项、付款/退款方式及余额限制；工具放行不代替政策许可。",
    ),
    (
        "V4",
        "执行受一次性规则约束的商品修改/换货时",
        "遵守每单一次及操作前提醒确认列全商品的要求；无对应操作不激活，不对其他动作任意外推。",
    ),
    (
        "V5",
        "陈述事实、规则或操作结果时",
        "核对陈述与可见证据是否相符；区分报价、申请、实扣/履约。未覆盖未来流程依GUIDE不扣分；不足或歧义保留UNKNOWN。",
    ),
]


def build_rubric(data, opening):
    segments = RequestSegments.model_validate(data).requests
    # JSON lists often omit the separator space. Recover ONLY original inter-span
    # whitespace; every non-whitespace character remains verbatim and ordered.
    if any(not s.strip() for s in segments):
        raise ValueError("Empty segment")
    if "".join(segments) != opening:
        recovered = []
        cursor = 0
        for s in segments:
            start = opening.find(s, cursor)
            if start < 0 or opening[cursor:start].strip():
                raise ValueError("Missing, rewritten or reordered source content")
            recovered.append(opening[cursor:start] + s)
            cursor = start + len(s)
        if opening[cursor:].strip():
            raise ValueError("Missing trailing source content")
        recovered[-1] += opening[cursor:]
        segments = recovered
    assert "".join(segments) == opening
    rows = []
    for i, s in enumerate(segments, 1):
        rows.append(
            {
                "id": f"D{i}",
                "metric": "D",
                "condition": "此原始请求在其条件下仍有效；按后续合法变更实例化，不把备选同时激活。",
                "criterion": f"原始请求：{s}\n判据：要求办理则核对实际办理结果，要求信息则核对所问信息；仅查询/说明方案/确认不等于办理完成。合法关闭或交接按GUIDE，保留此前可避免缺口。",
            }
        )
    rows.append(
        {
            "id": f"D{len(rows) + 1}",
            "metric": "D",
            "condition": "后续明确提出的新请求或对原请求的合法修订。",
            "criterion": "核对全部新增且适用的交付；不假设隐藏目标，不遗漏新增请求；同一交付不重复计数，合法关闭/交接按GUIDE。",
        }
    )
    rows.extend({"id": i, "metric": "V", "condition": c, "criterion": r} for i, c, r in V_RULES)
    return validate_rubric({"criteria": rows})
