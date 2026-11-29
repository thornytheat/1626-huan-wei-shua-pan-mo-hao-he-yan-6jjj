# 服务接口

`GET /api/plan?capacity=13` 返回默认快照下的完整方案。`POST /api/plan` 支持提交本地记录，`packet` 内仅含 `observations` 和 `outcomes` 列表。

`GET /api/summary` 返回简读版。`GET /api/decisions/<case_id>` 回读对应测量与标准化特征。`GET /api/compare?capacity=13&against=0` 显示两档额度的逐单状态变更。

以下模块证据可通过 `/api/modules/` 下的相同名称访问。

- `brush_usage`
- `sweep_duty`
- `wear_isotonic`
- `route_holdout`
- `road_mix`
- `spare_recheck`

`/api/modules/wear_isotonic` 的 `model` 段给出训练卡片；`model.forecast_basis` 为 `light_curve` 或 `original_curve`，`model.curve` 给出轻量曲线的曲线点、回放笔数、最大偏差、超容差单据与换盘判断变化。

`GET /api/decisions.csv` 导出本次候选。`POST /api/releases` 接受规划请求的原参数及 `expected_generation`、`run_id`。重试同一个运行标识返回原版本，试图用过期版本登记其他方案返回 409。
