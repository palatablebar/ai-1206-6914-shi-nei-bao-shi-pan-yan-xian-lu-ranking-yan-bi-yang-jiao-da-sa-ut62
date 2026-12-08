# 室内抱石攀岩线路精排与岩壁仰角打散及定线时效重排设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：基于 Python 3.11 纯标准库构建室内抱石攀岩线路精排、岩壁仰角滑动打散与定线换线时效重排后端服务，结合 SQLite WAL 事务版本管理与原子文件导出保证线上策略切换一致。
- 目标场景：攀岩馆定线团队与会员推荐系统根据会员臂展、V 级能力与历史完攀记录，从在壁候选线路中过滤已下线线路、按新线衰减加权并均衡输出平板/垂直/仰角/屋檐线路终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `climber_ctx_prep` | 岩友臂展、V 级水平与历史完攀请求归一化及异常隔离 | `CLI recommend` / `POST /api/climbers/prepare` | `src/boulder_gym_rank/climber_ctx_prep/service.py` | `tests/test_climber_ctx_prep.py` |
| `hold_welford_norm` | 单趟 Welford 岩点间距/倾角稳健标准化与零方差防除零 | `POST /api/features/welford` | `src/boulder_gym_rank/hold_welford_norm/service.py` | `tests/test_hold_welford_norm.py` |
| `send_prob_ranker` | 平移 LogSumExp/Softmax 完攀概率校准与掩码批不变精排 | `POST /api/rank/send-prob` | `src/boulder_gym_rank/send_prob_ranker/service.py` | `tests/test_send_prob_ranker.py` |
| `wall_angle_div_mix` | Decimal 最大余额法角度配额守恒与滑动窗不连屏打散 | `POST /api/mix/wall-angle` | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py` |
| `reset_age_rerank` | 定线换线 `[set_at, strip_at)` 半开区间过滤与半衰期衰减 | `POST /api/rerank/reset-age` | `src/boulder_gym_rank/reset_age_rerank/service.py` | `tests/test_reset_age_rerank.py` |
| `route_policy_vault` | 仰角配额与衰减政策 WAL 乐观锁发版/回切及配置哈希失效 | `CLI policy-publish` / `POST /api/policy/publish` | `src/boulder_gym_rank/route_policy_vault/service.py` | `tests/test_route_policy_vault.py` |
| `boulder_rank_log` | 线路重排与换线拦截台账持久化及 `os.replace` 原子导出 | `GET /api/audit/logs` / `POST /api/audit/export` | `src/boulder_gym_rank/boulder_rank_log/service.py` | `tests/test_boulder_rank_log.py` |
| `climb_ndcg_eval` | 离线 NDCG@K、MRR 与仰角覆盖率评测及空集除零保护 | `CLI eval` / `POST /api/eval/offline` | `src/boulder_gym_rank/climb_ndcg_eval/service.py` | `tests/test_climb_ndcg_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端大/小完攀 Logits（如 `±500`） | 直接指数运算触发 `OverflowError` 或 `NaN` | 计算平移最大值锚点 `max(valid_logits)` 后再做 `exp` 与分段稳定 Sigmoid | `src/boulder_gym_rank/send_prob_ranker/service.py` | `tests/test_send_prob_ranker.py::TestSendProbRanker::test_extreme_logits_shifted_softmax_stability` |
| 大常数偏置或全相同岩壁特征列 | 双趟平方差出现负方差 `NaN` 或零方差除零崩溃 | 单趟 Welford 在线累积均值与 `M2`，并在 `sqrt(var + eps)` 加稳定项、常数列置零 | `src/boulder_gym_rank/hold_welford_norm/service.py` | `tests/test_hold_welford_norm.py::TestHoldWelfordNorm::test_zero_variance_and_large_offset_stability` |
| 混合无效填充位批推理 | 批内重新统计或未屏蔽填充位导致同一线路得分漂移 | 推理态锁定冻结 Welford 统计量，逐条元素打分且无效掩码严格排除出 Softmax 分母 | `src/boulder_gym_rank/send_prob_ranker/service.py` | `tests/test_send_prob_ranker.py::TestSendProbRanker::test_masked_batch_invariance_vs_single` |
| 换线拆线日临界时刻 `t == strip_at` | 闭区间判断误将当日已拆线路继续推荐给会员 | 强制半开区间 `[set_at, strip_at)` 与 `strip_dt <= set_dt` 退化区间拦截 | `src/boulder_gym_rank/reset_age_rerank/service.py` | `tests/test_reset_age_rerank.py::TestResetAgeRerank::test_half_open_boundary_excludes_strip_at` |
| 仰角目标比例循环小数舍入 | 各仰角独立四舍五入后总配额偏离目标 `top_k` | 全程 `Decimal` 运算配合最大余额法分配余数并校验守恒和 | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py::TestWallAngleDivMix::test_decimal_largest_remainder_quota_conservation` |
| 仰角滑窗长度多算一位 | 窗内含候选共 `window_size + 1` 个位置，误伤合法排位 | 仅取末尾 `window_size - 1` 个已选条目参与检查，违规统计同样按精确窗长切片 | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py::TestWallAngleDivMix::test_sliding_window_counts_exact_configured_length` |
| 拆线/过滤后候选池变化 | 无候选仰角仍占幻影配额，守配额则扎堆、打散则超配额 | 全部配比仰角显式携带可用数（缺失即 0）重算配额；各仰角入选数不得超过配额硬上限，让步顺序为先定线员错开再仰角滑窗，并在推单 `mix_reason` 注明让步原因 | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py::TestWallAngleDivMix::test_angle_hard_cap_never_exceeded` |
| 同一定线员候选连排 | 推单连续出现同一定线员作品，体验扎堆 | 滑窗检查同长设定，能错开同一定线员就不连排（`max_consecutive_same_setter`），不可避免时降级为 `SETTER_STAGGER_RELAXED` | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py::TestWallAngleDivMix::test_same_setter_staggered_when_possible` |
| 候选输入顺序扰动 | 打乱候选顺序后入选线路或排位漂移 | 确定性排序键 `(-rerank_score, -send_probability, route_id)` + 全量重洗配额，任意重试入选与排位一致 | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py::TestWallAngleDivMix::test_input_permutation_invariance_with_setters_and_shuffles` |
| 离线评测资格与线上不一致 | 已拆失效线路混入推单无法识别 | 评测按线上推荐时的拆线拦截台账对齐资格，推单中误推的失效线路标记进 `invalid_pushed_route_ids` 并汇总 | `src/boulder_gym_rank/climb_ndcg_eval/service.py`、`src/boulder_gym_rank/rerank_engine.py` | `tests/test_end_to_end.py::TestEndToEnd::test_e2e_eval_alignment_flags_stripped_pushes` |
| 策略版本并发写入冲突 | 携带旧版本号的提交无条件覆盖当前生效配额规则 | SQLite WAL `BEGIN IMMEDIATE` 事务内校验 `expected_version`，冲突抛出异常并回滚 | `src/boulder_gym_rank/route_policy_vault/service.py` | `tests/test_route_policy_vault.py::TestRoutePolicyVault::test_stale_version_publish_rejected` |
| 策略换版/回切后下游缓存复用 | 精排计划、换线过滤和台账摘要仍命中旧配置哈希结果 | 重算 `config_hash` 并向 `send_prob_ranker`、`reset_age_rerank`、`boulder_rank_log` 广播失效 | `src/boulder_gym_rank/route_policy_vault/service.py` | `tests/test_route_policy_vault.py::TestRoutePolicyVault::test_config_hash_broadcast_invalidation` |
| 离线评测无相关完攀或空候选集 | 直接除以 `IDCG` 或 `len(relevant)` 触发 `ZeroDivisionError` | 显式分桶 `EMPTY_CANDIDATES`、`EMPTY_RELEVANT`、`ALL_ZERO_GAINS` 并安全返回 `0.0` | `src/boulder_gym_rank/climb_ndcg_eval/service.py` | `tests/test_climb_ndcg_eval.py::TestClimbNdcgEval::test_empty_candidates_and_empty_relevant_safe_return` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`policy_revisions` 版本号在 `BEGIN IMMEDIATE` 事务内严格递增，仅允许单一 `is_active = 1` 修订生效；每次发布或回切必刷新 `config_hash` 并同步清空下游三个缓存持有人。
- **批不变性与配置配额守恒**：同一会员与有效候选线路在 `batch=1` 与混合无效填充位批推理中，校准得分与 Softmax 权重差异 `< 1e-9`；任意正权仰角配置下分配的名额总和恒等于 `min(target_k, available_count)`。
- **仰角硬上限与让步有序**：各仰角最终入选数永不超过配额硬上限；软约束按"定线员错开 → 仰角滑窗"顺序让步，让步条目在推单中以 `mix_reason` 显式注明，候选输入顺序不影响入选线路与排位。
- **原子持久化与可重放性**：台账导出先写入同目录临时文件并调用 `os.fsync()`，再通过 `os.replace()` 原子替换目标路径；所有核心算法与样例数据在确定性输入下重复执行结果完全一致。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖外网模型权重、GPU 或外部数据库服务。
- 已知非目标范围：不包含攀岩馆传感器硬件串口采集、实时视频动作识别与在线梯度训练调度。
