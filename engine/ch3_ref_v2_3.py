"""Ad Intel 核心数学与决策引擎参考实现（生产校准版 v2.3）。仅依赖 numpy 与标准库。

本模块在 Claude 第三章重写版 v2.2 参考实现（ch3_ref.py）基础上，合入了基于 VialCove 真实生产快照库
`ad_brain_v3_snapshot_20261217.sqlite` 全量实跑取证得出的 6 项生产级修复补丁，并 100% 向下兼容 v2.2 全部参考算例
（调用 `legacy_v2_2_params()` 即可逐位复现 v2.2 的 33 组实例算例、4 条路径算例与 32 组函数级算例）。

v2.3 六项生产级修复摘要：
  1. 消除零单期结账单调性反转悖论（Patch 1）：
     - 默认决策主干启用 `merge_34=True`（访客发起结账率 x_34 = H/V，κ_34 = 20.0，φ_34 = 1.04）；
     - 第 5 级付款率回归站点×通道属性，网格上移为 `kappa_w_grid = (200.0, 500.0, 1000.0)`（实库 MLE = 1024），
       同时提供 `check_checkout_monotonicity()` 强制校验 min(κ_5) ≥ κ_4·h̄；
     - 新增 `split_triage_when_merged=True`：在主抽样序列末尾独立抽取拆分级 (a_split, h_split)，既保证决策指数 D
       对发起结账数 H 严格单调递增（保住头号赢家 s0009_C0018），又在 `triage()` 中保留“③ 进站不加购”与
       “③′ 加购不结账”的四级精细分诊能力。
  2. 先验与过度离散拟合池脏样本清洗（Patch 2）：
     - 新增 `sanitize_prior_pool()`，在调用 `overdispersion()` 与 `fit_shared()` 前自动剔除违反输入校验或触发
       跨系统计数失真（V/K > 2.5·r̄ 或 K ≥ 50 且 V/K < 0.25·r̄，如漏导 CSV 或裸链丢参）的异常实例；
     - 默认先验与离散系数更新为实库去脏后拟合基线：κ = (4.0, 5.66, 45.25, 90.51)，φ = (4.01, 1.73, 1.20, 1.0)。
  3. 第三方托管收银台全会话分母与回调竞态漏单检测（Patch 3）：
     - 新增 `c2_c3_session_counts()`：被动监控 C2/C3 以全量生成外部收银会话的去重订单数（含 UNPAID_CHECKOUT /
       CANCELLED）为尝试分母 X，解决 repay.global / PayPal 白屏无终态回执导致 C2/C3 永不报警的盲区；
     - 新增 `detect_callback_race_orders()`：确定性扫描网关已回执 paid/confirmed 但订单状态非 PAID 的掉单竞态。
  4. 多肽货盘角色过滤断言求值与实购篮子价格水位指数（Patch 4）：
     - 新增 `evaluate_claims_v2_3()`：求值 `MIN_PRICE_CLAIM` 时自动剔除 `DILUENT_ACCESSORY`（如 $10 抑菌水/乙酸水），
       防止配件低价掩盖核心多肽涨价后的过期承诺；同时拦截任何 BNPL 分期付款禁用词；
     - 新增 `compute_basket_price_index()`：基于近 30 天真实已付首单成交行项目（而非广告门面合规瓶）计算有效价格
       水位指数 I_price 与新纪元重算锚点中心 M_0。
  5. 多肽 1-1-3 赛马 48h 首轮保护、实测花费跃迁阶段触发与跨纪元赢家平滑继承（Patch 5）：
     - `decide_at()` / `decide()` 支持 `in_first_48h`：首轮测试 48h 内在 $50 检查点对进站正常、前段上分位未崩盘的
       零单新图挂“48h首轮保护期”暂缓强杀（且单广告判停只关广告不改同组预算）；
     - 新增 `should_advance_phase_by_spend()`：改由“出 ≥2 单后近 2 日实测日均花费 ≥ 首单前 2.5 倍且 ≥ $100”触发新阶段，
       彻底摆脱 48.1% 导出 CSV 缺预算列及横向铺 27 个小 ABO 组导致的误折半；
     - 新增 `carryover_epoch_winner()`：调价切纪元时对承诺未过期的在跑赢家保留 0.5 倍前段计数并切换新纪元锚点 M_0，
       无需砍广告组预算从 0 休克重测。
  6. 180 天滚动压款风险折现与轻量留存对照（Patch 6）：
     - 新增 `effective_order_margin(m_acct, m_cash, gamma_reserve=0.5)`：支持压款预期回收折现率 γ_reserve ∈ [0, 1]；
     - 留存对照参数瘦身为 `holdout_rate=0.15`、美区封顶 `$120` / 波多黎各封顶 `$80`、主评估门槛 `60` 条。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


class DataQualityError(ValueError):
    """输入违反 3.1 的数据约定。这类实例当日不判定，显示"数据待核"，并剔除出先验拟合池。"""


# ----------------------------------------------------------------------------
# 参数定义（v2.3 实库校准默认值 + legacy_v2_2_params 完全兼容工厂）
# ----------------------------------------------------------------------------

DEFAULT_BNPL_BANNED_TERMS: Tuple[str, ...] = (
    "klarna",
    "afterpay",
    "affirm",
    "sezzle",
    "pay in 4",
    "4-pay",
    "4 pagos",
    "buy now pay later",
    "分期付款",
)


@dataclass(frozen=True)
class Params:
    n_draws: int = 100000
    # 实库去脏后拟合基线（v2.2 盲猜值为 20, 30, 25, 20）
    kappa_click: float = 4.0
    kappa_r: float = 5.66
    kappa_a: float = 45.25
    kappa_h: float = 90.51
    # 第 5 级回归站点/通道层级（实库 MLE = 1024.0），封死 κ5 < κ4·h̄ 单调性反转
    kappa_w_grid: tuple = (200.0, 500.0, 1000.0)
    kappa_w_prior: tuple = (0.2, 0.3, 0.5)
    kappa_mu: float = 3.0
    sigma_m: float = 95.0
    # 实库逐日过度离散系数（v2.2 临时默认为 1, 1, 1, 1）
    phi: tuple = (4.01, 1.73, 1.20, 1.00)
    basis_mult: float = 1.0
    basis_mult_max: Optional[float] = None
    s_eff: float = 400.0
    checkpoints: tuple = (25.0, 50.0, 100.0, 150.0, 200.0)
    run_step: float = 100.0
    no_stop_before: float = 50.0
    c_max0: float = 300.0
    pi_up: float = 0.70
    pi_keep: float = 0.60
    min_orders_up: int = 2
    red_robust: float = 0.80
    front_tag: float = 0.80
    triage_ratio: float = 0.8
    triage_tail: float = 0.9
    triage_suspect: float = 0.8
    mu_floor: float = 1.0
    edge_abs: float = 5.0
    ess_min: float = 5000.0
    rerun_mult: int = 4
    kappa_mu_alt: float = 10.0
    # Patch 1: 决策主干默认用合并级 x_34 = H/V，同时在 triage 中保留拆分诊断
    merge_34: bool = True
    kappa_x34: Optional[float] = 20.0
    phi_x34: float = 1.04
    split_triage_when_merged: bool = True
    # Patch 5 & 6: 多肽 48h 首轮保护、180d 压款风险折现与轻量留存对照
    enable_48h_guard: bool = True
    guard_48h_max_cp: float = 50.0
    guard_48h_min_r_ratio: float = 0.50
    guard_48h_min_front_q90: float = 0.60
    gamma_reserve: float = 0.50
    holdout_rate: float = 0.15
    holdout_cap_us: float = 120.0
    holdout_cap_pr: float = 80.0
    holdout_target_n: int = 60


def legacy_v2_2_params(**overrides) -> Params:
    """返回与 Claude v2.2 完全逐位一致的参数配置，用于 100% 复现原 33 组算例与 32 组函数测试向量。"""
    base = Params(
        n_draws=100000,
        kappa_click=20.0,
        kappa_r=30.0,
        kappa_a=25.0,
        kappa_h=20.0,
        kappa_w_grid=(5.0, 10.0, 20.0, 40.0, 80.0),
        kappa_w_prior=(0.2, 0.2, 0.2, 0.2, 0.2),
        kappa_mu=3.0,
        sigma_m=90.0,
        phi=(1.0, 1.0, 1.0, 1.0),
        merge_34=False,
        kappa_x34=None,
        phi_x34=1.0,
        split_triage_when_merged=False,
        enable_48h_guard=False,
        gamma_reserve=1.0,
        holdout_rate=0.50,
        holdout_cap_us=200.0,
        holdout_cap_pr=200.0,
        holdout_target_n=160,
    )
    return replace(base, **overrides) if overrides else base


@dataclass(frozen=True)
class Instance:
    """一个投放实例在某个观测时刻的累计数据与参照值。"""
    cost: float
    clicks: float
    visitors: float
    atc: float
    checkouts: float
    eff_checkouts: float
    orders: float
    margin_sum: float
    ref_lam: float
    ref_r: float
    ref_a: float
    ref_h: float
    site_alpha: object
    site_beta: object
    anchor_mean: float
    anchor_se: float
    clean_cost: Optional[float] = None
    guard_cost: Optional[float] = None
    orders_seen: Optional[int] = None
    ref_x34: Optional[float] = None


def seed_from(instance_id: str, obs_day: str, prior_version: str, basis: str) -> int:
    """随机种子：四个字段按 JSON 数组编码（UTF-8，不转义非 ASCII，无多余空格）后取 SHA-256，
    前 8 字节按大端读成无符号整数。随机数发生器固定为 numpy 的 PCG64（default_rng）。"""
    for k in (instance_id, obs_day, prior_version, basis):
        if not isinstance(k, str):
            raise TypeError("种子的四个字段都必须是字符串")
    payload = json.dumps([instance_id, obs_day, prior_version, basis],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def check_checkout_monotonicity(p: Params, ref_h: float) -> bool:
    """校验零单期发起结账单调性条件：若未启用 merge_34，必须满足 min(κ_5) >= κ_4 · h̄，
    否则会出现发起结账越多、后验期望 POAS 反而严格下降的反转悖论。"""
    if p.merge_34:
        return True
    min_k5 = min(float(v) for v in p.kappa_w_grid)
    return min_k5 >= p.kappa_h * ref_h - 1e-9


# ----------------------------------------------------------------------------
# 数值工具
# ----------------------------------------------------------------------------


def _lgamma(x):
    z = np.array(x, dtype=float, copy=True)
    shift = np.zeros_like(z)
    for _ in range(8):
        m = z < 8.0
        if not m.any():
            break
        shift = shift + np.where(m, np.log(np.where(m, z, 1.0)), 0.0)
        z = np.where(m, z + 1.0, z)
    zi = 1.0 / z
    zi2 = zi * zi
    series = zi * (1.0 / 12.0 - zi2 * (1.0 / 360.0 - zi2 * (1.0 / 1260.0 - zi2 / 1680.0)))
    return (z - 0.5) * np.log(z) - z + 0.5 * math.log(2.0 * math.pi) + series - shift


def _lbeta_vec(a, b):
    return _lgamma(a) + _lgamma(b) - _lgamma(np.asarray(a, float) + np.asarray(b, float))


def wmean(v, wt) -> float:
    return float(np.dot(v, wt))


def wquantile(v, wt, qs=(0.1, 0.5, 0.9)) -> list:
    order = np.argsort(v, kind="stable")
    cw = np.cumsum(wt[order])
    cw = cw / cw[-1]
    idx = np.minimum(np.searchsorted(cw, np.asarray(qs), side="left"), len(v) - 1)
    return [float(t) for t in v[order][idx]]


# ----------------------------------------------------------------------------
# §3.4 后验与校验
# ----------------------------------------------------------------------------


def _clean(x: Instance) -> float:
    return x.cost if x.clean_cost is None else x.clean_cost


def _guard(x: Instance) -> float:
    return _clean(x) if x.guard_cost is None else x.guard_cost


def _seen(x: Instance) -> float:
    return x.orders if x.orders_seen is None else x.orders_seen


def _ref_x34(x: Instance) -> float:
    return x.ref_a * x.ref_h if x.ref_x34 is None else x.ref_x34


def _validate(x: Instance) -> None:
    eps = 1e-9
    vals = [x.cost, x.clicks, x.visitors, x.atc, x.checkouts, x.eff_checkouts, x.orders, x.margin_sum,
            x.anchor_mean, x.anchor_se, x.ref_lam, x.ref_r, x.ref_a, x.ref_h]
    vals += [v for v in (x.clean_cost, x.guard_cost, x.ref_x34) if v is not None]
    vals += [float(v) for v in np.ravel(np.asarray(x.site_alpha, float))]
    vals += [float(v) for v in np.ravel(np.asarray(x.site_beta, float))]
    if x.orders_seen is not None:
        vals.append(x.orders_seen)
    if not all(math.isfinite(v) for v in vals):
        raise DataQualityError("输入含非数（NaN）或无穷大")
    if (min(x.cost, x.clicks, x.visitors, x.atc, x.checkouts, x.eff_checkouts) < -eps or x.orders < 0
            or (x.guard_cost is not None and x.guard_cost < -eps)
            or (x.orders_seen is not None and x.orders_seen < 0)):
        raise DataQualityError("计数或花费为负")
    site = [float(v) for v in np.ravel(np.asarray(x.site_alpha, float))]
    site += [float(v) for v in np.ravel(np.asarray(x.site_beta, float))]
    rates = [x.ref_a, x.ref_h] + ([x.ref_x34] if x.ref_x34 is not None else [])
    if min([x.ref_lam, x.ref_r] + site) <= 0 or not all(0 < v < 1 for v in rates):
        raise DataQualityError("参照值或站点基准超出取值范围")
    if x.atc > x.visitors + eps:
        raise DataQualityError("加购访客数大于访客数（A > V）")
    if x.checkouts > x.atc + eps:
        raise DataQualityError("发起结账访客数大于加购访客数（H > A）")
    if x.eff_checkouts > x.checkouts + eps:
        raise DataQualityError("有效暴露量大于发起结账访客数（Ẽ > H）")
    if x.orders == 0 and abs(x.margin_sum) > eps:
        raise DataQualityError("已付首单数为 0 而净贡献合计不为 0")
    if x.clean_cost is not None and x.clean_cost < -eps:
        raise DataQualityError("洁净花费为负")
    if x.clean_cost is not None and x.clean_cost > x.cost + eps:
        raise DataQualityError("洁净花费大于花费")
    if x.guard_cost is not None and x.guard_cost > _clean(x) + eps:
        raise DataQualityError("护栏花费大于洁净花费")
    if x.anchor_se < 0 or x.anchor_mean <= 0:
        raise DataQualityError("锚点必须为正，标准差不能为负")
    if x.clicks > 0 and x.cost <= 0:
        raise DataQualityError("有点击而花费为 0")
    if x.visitors > 0 and x.clicks <= 0:
        raise DataQualityError("有访客而点击为 0")


def posterior_draws(x: Instance, p: Params, seed: int) -> dict:
    """六级后验抽样。主干抽样顺序严格锁死：λ、r、(a, h 或 x_34)、κ5 网格序号、w̄、w、M、μ。

    当 `p.merge_34=True` 且 `p.split_triage_when_merged=True` 时，在主干全部抽样完成后，利用同一发生器
    追加抽取拆分诊断用的 `a_split` 与 `h_split`（完全不改变主干任何随机数序列，同时支持四级精细死因分诊）。
    """
    _validate(x)
    rng = np.random.default_rng(seed)
    n = p.n_draws
    f1, f2, f3, f4 = p.phi

    lam = rng.gamma(p.kappa_click + x.clicks / f1,
                    1.0 / (p.kappa_click / x.ref_lam + x.cost / f1), n)
    r = rng.gamma(p.kappa_r * x.ref_r + x.visitors / f2,
                  1.0 / (p.kappa_r + x.clicks / f2), n)
    if p.merge_34:
        k34 = p.kappa_a if p.kappa_x34 is None else p.kappa_x34
        m34 = _ref_x34(x)
        a = rng.beta(k34 * m34 + x.checkouts / p.phi_x34,
                     k34 * (1 - m34) + (x.visitors - x.checkouts) / p.phi_x34, n)
        h = np.ones(n)
    else:
        a = rng.beta(p.kappa_a * x.ref_a + x.atc / f3,
                     p.kappa_a * (1 - x.ref_a) + (x.visitors - x.atc) / f3, n)
        h = rng.beta(p.kappa_h * x.ref_h + x.checkouts / f4,
                     p.kappa_h * (1 - x.ref_h) + (x.atc - x.checkouts) / f4, n)

    grid = np.asarray(p.kappa_w_grid, float)
    kidx = rng.choice(len(grid), size=n, p=np.asarray(p.kappa_w_prior, float))
    kap = grid[kidx]
    sa = np.broadcast_to(np.asarray(x.site_alpha, float), grid.shape)[kidx]
    sb = np.broadcast_to(np.asarray(x.site_beta, float), grid.shape)[kidx]
    wbar = np.clip(rng.beta(sa, sb), 1e-12, 1 - 1e-12)
    fail = max(x.eff_checkouts - x.orders, 0.0)
    a0, b0 = kap * wbar, kap * (1 - wbar)
    w = rng.beta(a0 + x.orders, b0 + fail)
    logw = _lbeta_vec(a0 + x.orders, b0 + fail) - _lbeta_vec(a0, b0)
    wt = np.exp(logw - logw.max())
    wt = wt / wt.sum()

    M = np.maximum(x.anchor_mean + x.anchor_se * rng.standard_normal(n), p.mu_floor)
    mu_mean = np.maximum((p.kappa_mu * M + x.margin_sum) / (p.kappa_mu + x.orders), p.mu_floor)
    mu_var = p.sigma_m ** 2 / (p.kappa_mu + x.orders)
    shape = np.maximum(mu_mean ** 2 / mu_var, 1.0)
    mu = rng.gamma(shape, mu_mean / shape)

    front = lam * r * a * h
    phi = front * w * mu
    res = dict(lam=lam, r=r, a=a, h=h, w=w, mu=mu, front=front, phi=phi,
               wt=wt, kidx=kidx, ess=float(1.0 / np.sum(wt ** 2)), merged=bool(p.merge_34))

    if p.merge_34 and p.split_triage_when_merged:
        res["a_split"] = rng.beta(p.kappa_a * x.ref_a + x.atc / f3,
                                  p.kappa_a * (1 - x.ref_a) + (x.visitors - x.atc) / f3, n)
        res["h_split"] = rng.beta(p.kappa_h * x.ref_h + x.checkouts / f4,
                                  p.kappa_h * (1 - x.ref_h) + (x.atc - x.checkouts) / f4, n)
    return res


def summarize(x: Instance, p: Params, d: dict) -> dict:
    wt = d["wt"]
    bphi = p.basis_mult * d["phi"]
    ref_front = x.ref_lam * x.ref_r * (_ref_x34(x) if d.get("merged") else x.ref_a * x.ref_h)
    mean = wmean(bphi, wt)
    out = dict(
        poas_mean=mean,
        poas_q10_q50_q90=wquantile(bphi, wt),
        pi_win=wmean((bphi >= 1).astype(float), wt),
        gain=wmean(np.maximum(bphi - 1, 0), wt),
        loss=1.0 - mean,
        breakeven_mult=float(1.0 / wmean(d["phi"], wt)),
        front_ratio_q10_q50_q90=wquantile(d["front"] / ref_front, wt),
        p_front_better=wmean((d["front"] >= ref_front).astype(float), wt),
        ess=d["ess"],
    )
    out["front_tag"] = bool(out["p_front_better"] >= p.front_tag)
    if p.basis_mult_max is not None:
        out["p_loss_at_bmax"] = wmean((p.basis_mult_max * d["phi"] < 1).astype(float), wt)
    return out


# ----------------------------------------------------------------------------
# §3.6 决策（含 Patch 5: 48h 首轮赛马保护、实测花费阶段触发、跨纪元平滑继承）
# ----------------------------------------------------------------------------


def checkpoint_at(clean_cost: float, p: Params) -> Optional[float]:
    if not math.isfinite(clean_cost):
        return None
    cps = list(p.checkpoints)
    last = cps[-1]
    if clean_cost >= last - 1e-9:
        k = math.floor((clean_cost - last) / p.run_step + 1e-9)
        return last + k * p.run_step
    hit = [c for c in cps if c <= clean_cost + 1e-9]
    return hit[-1] if hit else None


def ladder_step(checkpoint: float, p: Params) -> float:
    cps = list(p.checkpoints)
    if checkpoint < cps[0] - 1e-9:
        return cps[0] - checkpoint
    for i in range(len(cps) - 1):
        if abs(checkpoint - cps[i]) < 1e-9:
            return cps[i + 1] - cps[i]
    return p.run_step


def decide_at(x: Instance, p: Params, d: dict, checkpoint: Optional[float],
              prev_action: Optional[str] = None, scale_suspended: bool = False,
              in_first_48h: bool = False) -> dict:
    """在刚越过的检查点上给出动作。v2.3 新增 `in_first_48h` 首轮赛马保护门禁。"""
    s = summarize(x, p, d)
    cp = 0.0 if checkpoint is None else float(checkpoint)
    b = ladder_step(cp, p)
    wt = d["wt"]
    bphi = p.basis_mult * d["phi"]
    G, L = s["gain"], s["loss"]
    D = p.s_eff * G - b * L
    contrib = p.s_eff * np.maximum(bphi - 1, 0) + b * (bphi - 1)
    D_se = float(np.sqrt(np.sum(wt ** 2 * (contrib - D) ** 2)))
    can_stop = cp >= p.no_stop_before - 1e-9
    seen = _seen(x)
    guard_48h_active = False

    if prev_action == "停":
        action, why = "停", "此前已停"
    elif seen == 0 and _guard(x) >= p.c_max0 - 1e-9:
        action, why = "停", "零单护栏"
    elif can_stop and D < 0:
        # Patch 5: R_PLAYBOOK_ABO_48H_GUARD 48h 首轮保护（仅保护非断链、非极端高 CPM 崩盘的新图在 $50 关口不早死）
        r_obs = (x.visitors / x.clicks) if x.clicks > 0 else 0.0
        front_q90 = s["front_ratio_q10_q50_q90"][2]
        if (p.enable_48h_guard and in_first_48h and seen == 0
                and cp <= p.guard_48h_max_cp + 1e-9
                and x.clicks > 0
                and r_obs >= p.guard_48h_min_r_ratio * x.ref_r
                and front_q90 >= p.guard_48h_min_front_q90):
            action, why = "继续测试", "48h首轮保护期"
            guard_48h_active = True
        else:
            action, why = "停", "D<0"
    elif (checkpoint is not None and seen >= p.min_orders_up and not scale_suspended
          and (s["pi_win"] >= p.pi_up or (prev_action == "可加量" and s["pi_win"] >= p.pi_keep))):
        action, why = "可加量", "Π_win 达标"
    elif cp < p.checkpoints[-1] - 1e-9:
        action, why = "继续测试", ""
    else:
        action, why = "保持", ""

    sens = {}
    for name, g in (("kappa5_lo", 0), ("kappa5_hi", len(p.kappa_w_grid) - 1)):
        m = d["kidx"] == g
        wg = wt[m] / wt[m].sum()
        bg = bphi[m]
        Gg = wmean(np.maximum(bg - 1, 0), wg)
        Lg = 1.0 - wmean(bg, wg)
        sens[name] = dict(kappa5=float(p.kappa_w_grid[g]), pi_win=wmean((bg >= 1).astype(float), wg),
                          D=float(p.s_eff * Gg - b * Lg))
    prior_sensitive = bool(can_stop and (sens["kappa5_lo"]["D"] < 0) != (sens["kappa5_hi"]["D"] < 0))

    out = dict(action=action, why=why, checkpoint=checkpoint, b=float(b), D=float(D), D_se=D_se,
               edge=bool(abs(D) < p.edge_abs), prior_sensitive=prior_sensitive,
               guard_48h_active=guard_48h_active,
               regime="零单期" if seen == 0 else "已出单", **s, **sens)
    if action == "停" and "p_loss_at_bmax" in s:
        out["stop_label"] = "稳健" if s["p_loss_at_bmax"] >= p.red_robust else "补计敏感"
    return out


def decide(x: Instance, p: Params, instance_id: str, obs_day: str, prior_version: str, basis: str,
           checkpoint="auto", prev_action: Optional[str] = None, scale_suspended: bool = False,
           in_first_48h: bool = False) -> dict:
    seed = seed_from(instance_id, obs_day, prior_version, basis)
    cp = checkpoint_at(_clean(x), p) if isinstance(checkpoint, str) else checkpoint
    big = replace(p, n_draws=p.n_draws * p.rerun_mult)
    pp, rerun = p, None
    try:
        d = posterior_draws(x, pp, seed)
    except DataQualityError as e:
        return dict(action=None, status="数据待核", why=str(e), checkpoint=cp, ess=None,
                    n_draws_used=0, rerun=None)
    if d["ess"] < p.ess_min:
        pp, rerun = big, "有效样本数不足"
        d = posterior_draws(x, pp, seed)
        if d["ess"] < p.ess_min:
            return dict(action=None, status="数据待核", why="有效样本数不足", checkpoint=cp,
                        ess=d["ess"], n_draws_used=pp.n_draws, rerun=rerun)
    dec = decide_at(x, pp, d, cp, prev_action, scale_suspended, in_first_48h=in_first_48h)
    can_stop = cp is not None and cp >= p.no_stop_before - 1e-9
    dec["edge_mc"] = False
    if can_stop and abs(dec["D"]) < 2.0 * dec["D_se"]:
        if rerun is None:
            pp, rerun = big, "|D| 小于 2 倍抽样标准误"
            d = posterior_draws(x, pp, seed)
            dec = decide_at(x, pp, d, cp, prev_action, scale_suspended, in_first_48h=in_first_48h)
        dec["edge_mc"] = bool(abs(dec["D"]) < 2.0 * dec["D_se"])
        dec["edge"] = bool(dec["edge"] or dec["edge_mc"])
    dec.update(status="ok", n_draws_used=pp.n_draws, rerun=rerun)
    if dec["action"] == "可加量":
        pa = replace(pp, kappa_mu=p.kappa_mu_alt)
        alt = summarize(x, pa, posterior_draws(x, pa, seed))["pi_win"]
        dec["pi_win_kappa6_alt"] = float(alt)
        dec["anchor_sensitive"] = bool(alt < p.pi_keep)
    return dec


def run_path(snapshots, p: Params, instance_id: str, prior_version: str, basis: str) -> list:
    """逐日回放一个实例。snapshots 支持可选第 5 元 `in_first_48h` 布尔标志。"""
    out, last_cp, action, phase = [], 0.0, None, None
    for item in snapshots:
        day, x = item[0], item[1]
        judgeable = True if len(item) < 3 else bool(item[2])
        ph = item[3] if len(item) > 3 else None
        in_48h = bool(item[4]) if len(item) > 4 else False
        if action == "停":
            break
        if ph is not None:
            if phase is not None and ph != phase:
                last_cp = 0.0
            phase = ph
        try:
            _validate(x)
        except DataQualityError:
            continue
        cp = checkpoint_at(_clean(x), p)
        cpv = 0.0 if cp is None else cp
        if cpv < last_cp - 1e-9:
            last_cp = cpv
        if not judgeable or cp is None or cp <= last_cp + 1e-9:
            continue
        dec = decide(x, p, instance_id, day, prior_version, basis, cp, prev_action=action, in_first_48h=in_48h)
        if dec["action"] is None:
            continue
        action, last_cp = dec["action"], cp
        out.append(dict(day=day, **dec))
    return out


def rejudge(x: Instance, p: Params, instance_id: str, obs_day: str, prior_version: str, basis: str,
            prev_before_stop: Optional[str] = None, checkpoint="auto", scale_suspended: bool = False) -> dict:
    dec = decide(x, p, instance_id, obs_day, prior_version, basis, checkpoint, prev_before_stop, scale_suspended)
    dec["recheck"] = "不判定" if dec["action"] is None else ("维持停" if dec["action"] == "停" else "建议恢复")
    return dec


def combine_phase(old: Instance, new: Instance, delta: float = 0.5) -> Instance:
    if not 0.0 <= delta <= 1.0:
        raise ValueError("delta 必须在 [0, 1]")
    add = lambda name: delta * getattr(old, name) + getattr(new, name)
    return replace(new, cost=add("cost"), clicks=add("clicks"), visitors=add("visitors"), atc=add("atc"),
                   checkouts=add("checkouts"), eff_checkouts=add("eff_checkouts"), orders=add("orders"),
                   margin_sum=add("margin_sum"), clean_cost=_clean(new), guard_cost=_guard(new),
                   orders_seen=int(round(_seen(old) + _seen(new))))


def should_advance_phase_by_spend(orders_seen: int, pre_order_daily_spend: float,
                                  recent_2d_daily_spend: float, phases_in_epoch: int,
                                  mult: float = 2.5, min_daily_spend: float = 100.0,
                                  max_phases_per_epoch: int = 2) -> bool:
    """Patch 5: 基于实测含费日花费跃迁触发另起阶段（替代依赖 Meta CSV 组预算列且误伤多组横向复制的旧规则）。"""
    if orders_seen < 2 or phases_in_epoch >= max_phases_per_epoch:
        return False
    base = max(float(pre_order_daily_spend), 10.0)
    return float(recent_2d_daily_spend) >= max(min_daily_spend, mult * base)


def carryover_epoch_winner(old_inst: Instance, new_epoch_template: Instance,
                           claims_matched: bool = True, carry_delta: float = 0.5) -> Instance:
    """Patch 5: 纪元切换时，承诺未过期的在跑老赢家不砍组预算、前段引流计数按 `carry_delta` 折算继承，
    仅将第 5、6 级订单与锚点切换为新纪元先验中心 M_0。若承诺已过期（claims_matched=False），则从 0 起算。"""
    if not 0.0 <= carry_delta <= 1.0:
        raise ValueError("carry_delta 必须在 [0, 1]")
    if not claims_matched:
        return replace(new_epoch_template, cost=0.0, clicks=0.0, visitors=0.0, atc=0.0,
                       checkouts=0.0, eff_checkouts=0.0, orders=0.0, margin_sum=0.0,
                       clean_cost=0.0, guard_cost=0.0, orders_seen=0)
    return replace(
        new_epoch_template,
        cost=carry_delta * old_inst.cost,
        clicks=carry_delta * old_inst.clicks,
        visitors=carry_delta * old_inst.visitors,
        atc=carry_delta * old_inst.atc,
        checkouts=carry_delta * old_inst.checkouts,
        eff_checkouts=0.0,
        orders=0.0,
        margin_sum=0.0,
        clean_cost=0.0,
        guard_cost=0.0,
        orders_seen=0,
    )


def zero_data_index(x0: Instance, p: Params, seed: int) -> dict:
    d = posterior_draws(x0, p, seed)
    s = summarize(x0, p, d)
    b = ladder_step(p.no_stop_before, p)
    D0 = p.s_eff * s["gain"] - b * s["loss"]
    s_need = b * s["loss"] / s["gain"] if s["gain"] > 0 else float("inf")
    return dict(D0=float(D0), poas_mean=s["poas_mean"], s_eff_needed=float(s_need), alert=bool(D0 < 0))


# ----------------------------------------------------------------------------
# §3.7 分诊（支持决策合并级 + 分诊四级精细拆解双模式）
# ----------------------------------------------------------------------------

STAGE_KEYS = ("lam", "r", "a", "h")
STAGE_NAMES = {
    "lam": "① 点击成本高",
    "r": "② 落地跳失",
    "a": "③ 进站不加购",
    "h": "③′ 加购不结账",
}
MERGED_NAME = "③ 进站后不发起结账"
NO_CAUSE = "证据不足，不定死因"


def triage(x: Instance, p: Params, d: dict, suspect_enabled: bool = False) -> dict:
    """死因分诊。若 `d` 含 `a_split` 与 `h_split`（v2.3 默认），即使决策主干合并了第 3、4 级，
    分诊仍输出完整的 ①②③③′ 四级定位；若关闭 `split_triage_when_merged`（v2.2 兼容模式），则合并为三级。"""
    wt = d["wt"]
    use_split = ("a_split" in d and "h_split" in d) or (not bool(d.get("merged")))
    if use_split:
        draws_map = dict(lam=d["lam"], r=d["r"],
                         a=d["a_split"] if "a_split" in d else d["a"],
                         h=d["h_split"] if "h_split" in d else d["h"])
        refs = dict(lam=x.ref_lam, r=x.ref_r, a=x.ref_a, h=x.ref_h)
        names = STAGE_NAMES
        keys = STAGE_KEYS
    else:
        draws_map = dict(lam=d["lam"], r=d["r"], a=d["a"])
        refs = dict(lam=x.ref_lam, r=x.ref_r, a=_ref_x34(x))
        names = dict(STAGE_NAMES, a=MERGED_NAME)
        keys = STAGE_KEYS[:3]

    out, causes, suspects = {}, [], []
    cum = np.ones_like(d["lam"])
    for k in keys:
        ratio = draws_map[k] / refs[k]
        cum = cum * ratio
        tail = wmean((ratio < p.triage_ratio).astype(float), wt)
        cum_med = wquantile(cum, wt, (0.5,))[0]
        gap = [float(1.0 / q) for q in reversed(wquantile(ratio, wt))]
        out[k] = dict(ratio_q10_q50_q90=wquantile(ratio, wt), tail=tail, cum_median=cum_med,
                      gap_q10_q50_q90=gap)
        if cum_med < 1.0:
            if tail >= p.triage_tail:
                causes.append(k)
            elif suspect_enabled and tail >= p.triage_suspect:
                suspects.append(k)
    out["causes"] = [names[k] for k in causes]
    out["suspects"] = [names[k] for k in suspects]
    out["verdict"] = "、".join(out["causes"]) if causes else NO_CAUSE
    return out


# ----------------------------------------------------------------------------
# §3.3 通道与 Patch 3（全会话尝试分母 + 回调竞态掉单检测）
# ----------------------------------------------------------------------------


def chain_break_n(base_rate: float, events_per_day: float, alpha_month: float = 0.05,
                  n_min: int = 5) -> int:
    g = min(max(base_rate, 0.05), 0.95)
    arg = alpha_month / (30.0 * events_per_day * g)
    if arg >= 1.0:
        return n_min
    n = math.log(arg) / math.log(1.0 - g)
    return max(n_min, int(math.ceil(n - 1e-9)))


def instance_break_n(base_rate: float, alpha: float = 0.05, n_min: int = 5) -> int:
    g = min(max(base_rate, 0.05), 0.95)
    return max(n_min, int(math.ceil(math.log(alpha) / math.log(1.0 - g) - 1e-9)))


def n_lpv(base_ratio: float, level: float = 0.01, n_min: int = 20) -> int:
    g = min(max(base_ratio, 0.05), 0.95)
    return max(n_min, int(math.ceil(math.log(level) / math.log(1.0 - g) - 1e-9)))


def binom_cdf(k: int, n: int, q: float) -> float:
    return float(sum(math.comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(0, k + 1)))


def c3_yellow(attempts: int, successes: int, base_rate: float, alpha: float = 0.05,
              min_attempts: int = 20, base_attempts: Optional[int] = None, min_base: int = 30):
    if attempts < min_attempts or (base_attempts is not None and base_attempts < min_base):
        return None, None
    tail = binom_cdf(int(successes), int(attempts), base_rate)
    return bool(tail <= alpha), tail


def c2_c3_session_counts(orders: Iterable[Mapping[str, Any]]) -> dict:
    """Patch 3: 针对第三方托管跳转收银台（repay.global / PayPal）计算被动监控分母 X 与成功数 P。

    以全量非测试去重收银会话订单（PAID + FAILED + UNPAID_CHECKOUT + CANCELLED）为尝试分母 X，
    防止收银页白屏或卡组静默拒付因无 FAILED webhook 回调而使表观成功率虚高至 100%。
    """
    seen_ids = set()
    x_total = 0
    p_paid = 0
    explicit_failed = 0
    silent_unpaid = 0
    for o in orders:
        if o.get("is_internal_test"):
            continue
        oid = o.get("order_id")
        if oid is not None:
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
        st = str(o.get("payment_status") or "").upper()
        stn = str(o.get("payment_status_norm") or "").upper()
        att = str(o.get("last_attempt_state") or "").lower()
        x_total += 1
        if st == "PAID" or stn == "PAID":
            p_paid += 1
        elif stn == "FAILED" or att == "failed":
            explicit_failed += 1
        else:
            silent_unpaid += 1
    rate = (p_paid / x_total) if x_total > 0 else 0.0
    return dict(attempts_all_sessions=x_total, paid=p_paid, explicit_failed=explicit_failed,
                silent_unpaid=silent_unpaid, session_success_rate=float(rate))


def detect_callback_race_orders(orders: Iterable[Mapping[str, Any]]) -> List[Any]:
    """Patch 3: 确定性扫描网关尝试状态已为 paid/confirmed、但订单主状态仍非 PAID 的回调掉单竞态。"""
    anomalies = []
    for o in orders:
        if o.get("is_internal_test"):
            continue
        st = str(o.get("payment_status") or "").upper()
        stn = str(o.get("payment_status_norm") or "").upper()
        att = str(o.get("last_attempt_state") or "").lower()
        if st != "PAID" and stn != "PAID" and att in ("paid", "confirmed"):
            anomalies.append(o.get("order_id"))
    return anomalies


def default_delay_cdf(age_days: float) -> float:
    if not (age_days == age_days):
        raise DataQualityError("时长不是数")
    if age_days < 0:
        return 0.0
    if age_days >= 3:
        return 1.0
    return (0.5, 0.8, 0.9)[int(age_days)]


def eff_exposure(checkouts, delay_cdf=default_delay_cdf, weights=None) -> float:
    tot = 0.0
    for i, (tau, in_outage) in enumerate(checkouts):
        if in_outage:
            continue
        rho = 1.0 if weights is None else float(weights[i])
        if not 0.0 <= rho <= 1.0:
            raise DataQualityError("折算权重不在 [0, 1]")
        tot += rho * delay_cdf(tau)
    return float(tot)


def eff_checkouts_daily(daily_checkouts, healthy_ages_days, outage_frac, delay_cdf=default_delay_cdf,
                        weights=None) -> float:
    if not (len(daily_checkouts) == len(healthy_ages_days) == len(outage_frac)):
        raise DataQualityError("三个序列长度不一致")
    if weights is not None and len(weights) != len(daily_checkouts):
        raise DataQualityError("权重序列长度不一致")
    tot = 0.0
    for i, (hd, ad, od) in enumerate(zip(daily_checkouts, healthy_ages_days, outage_frac)):
        if not 0.0 <= od <= 1.0:
            raise DataQualityError("故障占比不在 [0, 1]")
        rho = 1.0 if weights is None else float(weights[i])
        if not 0.0 <= rho <= 1.0:
            raise DataQualityError("折算权重不在 [0, 1]")
        tot += rho * hd * delay_cdf(ad) * (1 - od)
    return float(tot)


# ----------------------------------------------------------------------------
# §3.5 先验与 Patch 2（先验拟合池清洗）
# ----------------------------------------------------------------------------


def sanitize_prior_pool(records: Iterable[Mapping[str, Any]],
                        min_clicks_low_r: float = 50.0,
                        r_lo_mult: float = 0.25,
                        r_hi_mult: float = 2.50) -> dict:
    """Patch 2: 在拟合先验强度 κ 与过度离散系数 φ 前清洗跨系统断链/漏导 CSV 脏样本。

    records 每项至少含: id, market, cost, clicks, visitors, atc, checkouts。
    剔除条件：
      1) 计数为负，或花费<=0，或违反漏斗单调性 (A > V 或 H > A)，或 V > 0 但 K == 0；
      2) K > 0 且 V/K > r_hi_mult * r̄_mkt（如跨户共用链接但漏导 Meta CSV）；
      3) K >= min_clicks_low_r 且 V/K < r_lo_mult * r̄_mkt（如广告贴裸链丢 ?cr= 或被斗篷拦截）。
    """
    raw_list = list(records)
    # 先按市场算稳健合并基准 r̄_mkt（排除极端 V/K > 5 的明显漏导行）
    mkt_v = {}
    mkt_k = {}
    for rec in raw_list:
        c, k, v = float(rec["cost"]), float(rec["clicks"]), float(rec["visitors"])
        mkt = str(rec["market"])
        if c > 0 and k > 0 and 0 <= v / k <= 5.0:
            mkt_v[mkt] = mkt_v.get(mkt, 0.0) + v
            mkt_k[mkt] = mkt_k.get(mkt, 0.0) + k
    ref_r = {m: (mkt_v[m] / mkt_k[m] if mkt_k.get(m, 0.0) > 0 else 0.70) for m in set(r["market"] for r in raw_list)}

    clean, rejected = [], []
    eps = 1e-9
    for rec in raw_list:
        c = float(rec["cost"])
        k = float(rec["clicks"])
        v = float(rec["visitors"])
        a = float(rec["atc"])
        h = float(rec["checkouts"])
        mkt = str(rec["market"])
        r_bar = ref_r.get(mkt, 0.70)
        reason = None
        if min(c, k, v, a, h) < -eps or c <= 0:
            reason = "negative_or_zero_cost"
        elif a > v + eps or h > a + eps:
            reason = "monotonicity_violation"
        elif v > 0 and k <= 0:
            reason = "visitors_without_clicks"
        elif k > 0 and (v / k) > r_hi_mult * r_bar:
            reason = f"high_vk_ratio({v/k:.2f}>{r_hi_mult*r_bar:.2f})"
        elif k >= min_clicks_low_r and (v / k) < r_lo_mult * r_bar:
            reason = f"low_vk_tracking_break({v/k:.2f}<{r_lo_mult*r_bar:.2f})"
        if reason is not None:
            rejected.append(dict(id=rec.get("id"), market=mkt, reason=reason))
        else:
            clean.append(rec)
    return dict(clean=clean, rejected=rejected, ref_r_prelim=ref_r)


def site_baseline(market_mean: float, others, kappa_site: float, kappa_grid) -> tuple:
    if not 0.0 < market_mean < 1.0:
        raise DataQualityError("市场均值不在 (0, 1)")
    alphas, betas = [], []
    for k5 in kappa_grid:
        a = kappa_site * market_mean
        b = kappa_site * (1 - market_mean)
        for o_j, e_j in others:
            dj = 1.0 + (max(e_j, 1.0) - 1.0) / (k5 + 1.0)
            a += o_j / dj
            b += max(e_j - o_j, 0.0) / dj
        alphas.append(a)
        betas.append(b)
    return tuple(alphas), tuple(betas)


def _lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def bb_loglik(y, n, mu, kappa, wts=None) -> float:
    if not 0.0 < mu < 1.0:
        raise ValueError("mu 不在 (0, 1)")
    a, b = mu * kappa, (1 - mu) * kappa
    tot = 0.0
    for i, (yi, ni) in enumerate(zip(y, n)):
        wi = 1.0 if wts is None else wts[i]
        tot += wi * (_lbeta(a + yi, b + max(ni - yi, 0.0)) - _lbeta(a, b))
    return tot


def gp_loglik(y, e, mu, kappa, wts=None) -> float:
    if mu <= 0:
        raise ValueError("mu 必须为正")
    a, b = mu * kappa, kappa
    tot = 0.0
    for i, (yi, ei) in enumerate(zip(y, e)):
        if ei <= 0:
            if yi > 0:
                raise DataQualityError("暴露量为 0 而成功数为正")
            continue
        wi = 1.0 if wts is None else wts[i]
        tot += wi * (math.lgamma(a + yi) - math.lgamma(a) + a * math.log(b / (b + ei))
                     + yi * math.log(ei / (b + ei)))
    return tot


def _golden_max(f, lo, hi, tol=1e-9):
    g = (math.sqrt(5) - 1) / 2
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    while hi - lo > tol:
        if fc < fd:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
        else:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
    xm = (lo + hi) / 2
    return xm, f(xm)


def _log_prior_bb(mu, prior):
    if prior is None:
        return 0.0
    m0, c = prior
    n0 = max((1.0 - m0) / (c * c * m0) - 1.0, 2.0)
    return (m0 * n0 - 1.0) * math.log(mu) + ((1.0 - m0) * n0 - 1.0) * math.log(1.0 - mu)


def _log_prior_gp(mu, prior):
    if prior is None:
        return 0.0
    m0, c = prior
    shape = 1.0 / (c * c)
    return (shape - 1.0) * math.log(mu) - shape * mu / m0


def _profile(loglik_of_t, to_mu, kappa_grid, bounds) -> dict:
    mus, lls = [], []
    for k in kappa_grid:
        t, ll = _golden_max(lambda t: loglik_of_t(t, k), bounds[0], bounds[1])
        mus.append(to_mu(t))
        lls.append(ll)
    j = int(np.argmax(lls))
    return dict(kappa_grid=list(kappa_grid), mu_at_kappa=mus, profile_loglik=list(lls),
                kappa_best=kappa_grid[j], mu_best=mus[j])


def fit_bb(y, n, kappa_grid, wts=None, prior=None) -> dict:
    sig = lambda t: 1.0 / (1.0 + math.exp(-t))
    return _profile(lambda t, k: bb_loglik(y, n, sig(t), k, wts) + _log_prior_bb(sig(t), prior),
                    sig, kappa_grid, (-12.0, 12.0))


def fit_gp(y, e, kappa_grid, wts=None, prior=None) -> dict:
    rates = [yi / ei for yi, ei in zip(y, e) if ei > 0 and yi > 0]
    if prior is not None:
        rates.append(prior[0])
    if not rates:
        raise DataQualityError("全部实例的成功数都是 0，无法估计")
    lo, hi = math.log(min(rates)) - 5.0, math.log(max(rates)) + 5.0
    return _profile(lambda t, k: gp_loglik(y, e, math.exp(t), k, wts) + _log_prior_gp(math.exp(t), prior),
                    math.exp, kappa_grid, (lo, hi))


def fit_shared(kind: str, pools, kappa_grid, priors=None, kappa_prev: Optional[float] = None,
               min_gain: float = 2.0) -> dict:
    if kind not in ("bb", "gp", "gp1"):
        raise ValueError("kind 只能是 bb、gp、gp1")
    priors = [None] * len(pools) if priors is None else list(priors)
    if len(priors) != len(pools):
        raise ValueError("priors 与 pools 长度不一致")

    def one(y, n, prior, k):
        if kind == "bb":
            sig = lambda t: 1.0 / (1.0 + math.exp(-t))
            t, ll = _golden_max(lambda t: bb_loglik(y, n, sig(t), k) + _log_prior_bb(sig(t), prior), -12.0, 12.0)
            return sig(t), ll
        rates = [yi / ni for yi, ni in zip(y, n) if ni > 0 and yi > 0]
        if prior is not None:
            rates.append(prior[0])
        if not rates:
            raise DataQualityError("全部实例的成功数都是 0，无法估计")
        lo, hi = math.log(min(rates)) - 5.0, math.log(max(rates)) + 5.0
        rate_of = (lambda m: k / m) if kind == "gp1" else (lambda m: k)
        t, ll = _golden_max(lambda t: gp_loglik(y, n, math.exp(t), rate_of(math.exp(t)))
                            + _log_prior_gp(math.exp(t), prior), lo, hi)
        return math.exp(t), ll

    def at(k):
        res = [one(y, n, pr, k) for (y, n), pr in zip(pools, priors)]
        return [m for m, _ in res], float(sum(ll for _, ll in res))

    mus, objs = [], []
    for k in kappa_grid:
        m, o = at(k)
        mus.append(m)
        objs.append(o)
    j = int(np.argmax(objs))
    out = dict(kappa_grid=list(kappa_grid), mu_at_kappa=mus, objective=objs,
               kappa_best=kappa_grid[j], mu_best=mus[j])
    if kappa_prev is not None:
        m_prev, o_prev = at(kappa_prev)
        update = bool(objs[j] - o_prev > min_gain)
        out.update(kappa_prev=kappa_prev, objective_prev=o_prev, update=update,
                   kappa_use=kappa_grid[j] if update else kappa_prev,
                   mu_use=mus[j] if update else m_prev)
    return out


def overdispersion(y_daily, n_daily, by_instance, binomial: bool, floor: float = 1.0) -> dict:
    y = np.asarray(y_daily, float)
    n = np.asarray(n_daily, float)
    g = np.asarray(by_instance)
    chi, df = 0.0, 0
    for u in np.unique(g):
        m = (g == u) & (n > 0)
        if m.sum() < 2:
            continue
        ys, ns = y[m], n[m]
        rate = ys.sum() / ns.sum()
        if rate <= 0 or (binomial and rate >= 1):
            continue
        var = rate * ns * ((1 - rate) if binomial else 1.0)
        corr = (ns.sum() - 1.0) / ns.sum() if binomial else 1.0
        chi += corr * float((((ys - rate * ns) ** 2) / var).sum())
        df += int(m.sum()) - 1
    if df <= 0:
        return dict(raw=None, phi=1.0, df=df)
    return dict(raw=float(chi / df), phi=float(max(floor, chi / df)), df=df)


def anchor_update(prev_mean: Optional[float], n: int, xbar: Optional[float], sigma: float,
                  c_epoch: float = 0.5, order_counts=None, kappa_mu: float = 3.0) -> tuple:
    if sigma <= 0:
        raise ValueError("sigma 必须为正")
    if n > 0:
        ssq = float(n) if order_counts is None else float(sum(c * c for c in order_counts))
        if order_counts is not None and abs(sum(order_counts) - n) > 1e-9:
            raise DataQualityError("各实例的首单笔数之和不等于 n")
        s2 = sigma ** 2 / n * (1.0 + ssq / (n * kappa_mu))
    if prev_mean is None:
        if n <= 0 or xbar is None:
            raise DataQualityError("第一个纪元且没有订单：锚点必须由配置给出")
        return float(xbar), math.sqrt(s2)
    if prev_mean <= 0:
        raise DataQualityError("先验中心必须为正")
    s0sq = (c_epoch * prev_mean) ** 2
    if n <= 0:
        return float(prev_mean), math.sqrt(s0sq)
    prec = 1.0 / s0sq + 1.0 / s2
    return (prev_mean / s0sq + xbar / s2) / prec, math.sqrt(1.0 / prec)


def anova_within_between(groups) -> dict:
    k = len(groups)
    ns = [len(g) for g in groups]
    N = sum(ns)
    if k < 2 or min(ns) < 1:
        raise DataQualityError("至少要两个有订单的实例")
    means = [sum(g) / len(g) for g in groups]
    grand = sum(sum(g) for g in groups) / N
    dfw = N - k
    ssw = sum(sum((v - m) ** 2 for v in g) for g, m in zip(groups, means))
    msb = sum(n * (m - grand) ** 2 for n, m in zip(ns, means)) / (k - 1)
    n0 = (N - sum(n * n for n in ns) / N) / (k - 1)
    msw = ssw / dfw if dfw > 0 else None
    tau2 = (msb - msw) / n0 if msw is not None else None
    return dict(msw=msw, msb=msb, n0=n0, tau2=tau2, df_within=dfw)


def stage_log_var(stage: int, kappa: float, market_ref: float = 1.0) -> float:
    if stage == 1:
        return 1.0 / kappa
    if stage == 2:
        return 1.0 / (kappa * market_ref)
    if stage in (3, 4):
        return (1.0 - market_ref) / (kappa * market_ref)
    raise ValueError("stage 只能是 1 到 4")


def cell_reference(y, n, market_ref: float, tau_k2: float, phi_k: float = 1.0, tau_site: float = 0.2,
                   binomial: bool = False) -> float:
    y = np.atleast_1d(np.asarray(y, float))
    n = np.atleast_1d(np.asarray(n, float))
    if y.shape != n.shape:
        raise DataQualityError("成功数与暴露量长度不一致")
    keep = n > 0
    y, n = y[keep], n[keep]
    Y, N = float(y.sum()), float(n.sum())
    if Y <= 0 or N <= 0:
        return float(market_ref)
    xhat = Y / N
    ck = (1.0 - xhat) if binomial else 1.0
    s2 = phi_k * ck / Y + tau_k2 * float(np.sum(n ** 2)) / N ** 2
    W = tau_site ** 2 / (tau_site ** 2 + s2)
    return float(math.exp(W * math.log(xhat) + (1 - W) * math.log(market_ref)))


def indep_contrast(up_y, up_n, down_y, down_n, n_perm: int, seed: int, min_n: float = 30.0,
                   alpha: float = 0.05, ratio_bound: float = 1.3) -> dict:
    uy, un, dy, dn = (np.asarray(v, float) for v in (up_y, up_n, down_y, down_n))
    keep = un >= min_n
    uy, un, dy, dn = uy[keep], un[keep], dy[keep], dn[keep]
    m = len(un)
    if m < 9:
        return dict(n=m, stat=None, p=None, ratio=None, merge=False, status="样本不足")
    order = np.argsort(uy / un, kind="stable")
    lo, hi = order[: m // 3], order[m - m // 3:]
    if min(dy[hi].sum(), dy[lo].sum(), dn[hi].sum(), dn[lo].sum()) <= 0:
        return dict(n=m, stat=None, p=None, ratio=None, merge=False, status="样本不足")

    def stat(idx):
        a, b = dy[idx][hi].sum() / max(dn[idx][hi].sum(), 1e-12), dy[idx][lo].sum() / max(dn[idx][lo].sum(), 1e-12)
        return math.log(max(a, 1e-12)) - math.log(max(b, 1e-12))

    obs = stat(np.arange(m))
    rng = np.random.default_rng(seed)
    cnt = sum(abs(stat(rng.permutation(m))) >= abs(obs) - 1e-12 for _ in range(n_perm))
    pval = float((cnt + 1) / (n_perm + 1))
    return dict(n=m, stat=float(obs), p=pval, ratio=float(math.exp(obs)),
                merge=bool(pval < alpha and abs(obs) > math.log(ratio_bound)), status="ok")


# ----------------------------------------------------------------------------
# §3.8 跨纪元变化 + Patch 4（多肽货盘承诺断言求值 & 实购篮子价格水位指数）
# ----------------------------------------------------------------------------


def evaluate_claims_v2_3(claims: Sequence[Mapping[str, Any]],
                         catalog_skus: Mapping[str, Mapping[str, Any]],
                         free_ship_threshold_usd: Optional[float] = None,
                         max_discount_pct: float = 0.0,
                         active_gift_skus: Iterable[str] = (),
                         raw_copy_text: str = "",
                         banned_bnpl_terms: Sequence[str] = DEFAULT_BNPL_BANNED_TERMS) -> dict:
    """Patch 4: 多肽货盘承诺断言求值器（物理剔除稀释水配件 DILUENT_ACCESSORY，并硬拦截 BNPL 分期付款词条）。

    catalog_skus[sku_code] = {'retail_price_usd': float, 'sku_role': str, 'is_active': bool}
    sku_role 取值: 'CORE_PEPTIDE_SINGLE', 'CORE_PEPTIDE_KIT', 'DILUENT_ACCESSORY', 'PRIVATE_ONLY_BLOCKED'。
    """
    failed_claims = []
    gift_set = {str(g).upper() for g in active_gift_skus}
    lower_copy = (raw_copy_text or "").lower()
    for term in banned_bnpl_terms:
        if term.lower() in lower_copy:
            failed_claims.append(dict(type="NO_BNPL_VIOLATION", detail=f"命中禁用分期词条: {term}"))

    core_prices = [
        float(info["retail_price_usd"])
        for info in catalog_skus.values()
        if info.get("is_active", True)
        and info.get("sku_role", "CORE_PEPTIDE_SINGLE") not in ("DILUENT_ACCESSORY", "PRIVATE_ONLY_BLOCKED")
        and float(info.get("retail_price_usd") or 0.0) > 0
    ]
    min_core_price = min(core_prices) if core_prices else float("inf")

    for c in claims:
        ctype = str(c.get("type") or "").upper()
        val = c.get("value")
        sku_target = str(c.get("sku") or "").upper()
        if ctype == "MIN_PRICE_CLAIM":
            # 除非显式声明针对配件，否则默认只拿核心多肽单瓶/整盒最低价对比，绝不被 $10 抑菌水击穿
            scope = str(c.get("scope") or "CORE_PEPTIDE").upper()
            if scope == "CORE_PEPTIDE" and min_core_price > float(val) + 1e-9:
                failed_claims.append(dict(type=ctype, claimed=val, actual_min_core=min_core_price))
        elif ctype == "EXACT_SKU_PRICE_CLAIM" and sku_target:
            info = catalog_skus.get(sku_target)
            if not info or not info.get("is_active", True):
                failed_claims.append(dict(type=ctype, sku=sku_target, detail="SKU下架或不存在"))
            elif abs(float(info["retail_price_usd"]) - float(val)) > 1e-6:
                failed_claims.append(dict(type=ctype, sku=sku_target, claimed=val, actual=info["retail_price_usd"]))
        elif ctype == "FREE_SHIP_THRESHOLD_CLAIM" and free_ship_threshold_usd is not None:
            if float(free_ship_threshold_usd) > float(val) + 1e-9:
                failed_claims.append(dict(type=ctype, claimed=val, actual=free_ship_threshold_usd))
        elif ctype == "DISCOUNT_PCT_CLAIM":
            if float(max_discount_pct) + 1e-9 < float(val):
                failed_claims.append(dict(type=ctype, claimed=val, actual=max_discount_pct))
        elif ctype == "GIFT_SKU_CLAIM" and sku_target:
            if sku_target not in gift_set:
                failed_claims.append(dict(type=ctype, sku=sku_target, detail="赠品不在当前活动池"))

    return dict(delta_match=1 if not failed_claims else 0, failed_claims=failed_claims,
                min_core_peptide_price=min_core_price if core_prices else None)


def compute_basket_price_index(first_orders_30d: Sequence[Mapping[str, Any]],
                               old_prices: Mapping[str, float],
                               new_prices: Mapping[str, float],
                               epoch_trigger_pct: float = 0.05,
                               incentive_changed: bool = False) -> dict:
    """Patch 4: 基于近 30 天真实已付首单成交行项目（而非广告图门面合规瓶）计算跨纪元有效价格水位指数变动。"""
    old_total = 0.0
    new_total = 0.0
    n_items = 0
    for o in first_orders_30d:
        for it in o.get("items", ()):
            sku = str(it.get("sku") or "")
            qty = float(it.get("qty") or 0.0)
            if qty <= 0 or sku not in old_prices or sku not in new_prices:
                continue
            p_old = float(old_prices[sku])
            p_new = float(new_prices[sku])
            if p_old > 0 and p_new > 0:
                old_total += qty * p_old
                new_total += qty * p_new
                n_items += 1
    if old_total <= 0:
        return dict(price_index_ratio=1.0, rel_change=0.0, trigger_new_engine_epoch=bool(incentive_changed), n_items=0)
    ratio = new_total / old_total
    rel_change = abs(ratio - 1.0)
    trigger = bool(incentive_changed or rel_change >= epoch_trigger_pct)
    return dict(price_index_ratio=float(ratio), rel_change=float(rel_change),
                trigger_new_engine_epoch=trigger, n_items=n_items)


def mh_log_ratio(y1, x1, y2, x2, binomial: bool, phi: float = 1.0):
    y1, x1, y2, x2 = (np.asarray(v, float) for v in (y1, x1, y2, x2))
    t = x1 + x2
    ok = (x1 > 0) & (x2 > 0)
    y1, x1, y2, x2, t = y1[ok], x1[ok], y2[ok], x2[ok], t[ok]
    num = float(np.sum(y2 * x1 / t))
    den = float(np.sum(y1 * x2 / t))
    if num <= 0 or den <= 0:
        return None, None
    if binomial:
        v = float(np.sum(((y1 + y2) * x1 * x2 - y1 * y2 * t) / t ** 2))
    else:
        v = float(np.sum((y1 + y2) * x1 * x2 / t ** 2))
    return math.log(num / den), math.sqrt(phi * max(v, 0.0) / (num * den))


_FRONT_SPECS = (("lam", "clicks", "cost", False), ("r", "visitors", "clicks", False),
                ("a", "atc", "visitors", True), ("h", "checkouts", "atc", True),
                ("front", "checkouts", "cost", False))


def epoch_report(rows_e1, rows_e2, pooled_e1, pooled_e2, seed: int, n_draws: int = 100000,
                 min_cost: float = 30.0, min_total: float = 300.0, z: float = 1.96, phi=None,
                 merge_34: bool = False) -> dict:
    phi = dict(phi or {})
    if len(rows_e1) != len(rows_e2):
        raise DataQualityError("两个纪元的匹配实例数不一致")
    keep = [i for i in range(len(rows_e1))
            if rows_e1[i]["cost"] >= min_cost and rows_e2[i]["cost"] >= min_cost]
    out = dict(n_matched=len(keep))
    tot1 = sum(rows_e1[i]["cost"] for i in keep)
    tot2 = sum(rows_e2[i]["cost"] for i in keep)
    out["matched_cost"] = [tot1, tot2]

    def label(lo, hi):
        return "下降" if hi < 0 else ("上升" if lo > 0 else "看不出变化")

    if not keep or min(tot1, tot2) < min_total:
        out["front_status"] = "匹配样本不足，无法比较"
    else:
        out["front_status"] = "ok"
        specs = _FRONT_SPECS if not merge_34 else (
            _FRONT_SPECS[0], _FRONT_SPECS[1], ("x34", "checkouts", "visitors", True), _FRONT_SPECS[4])
        for name, num, den, binom in specs:
            est, se = mh_log_ratio([rows_e1[i][num] for i in keep], [rows_e1[i][den] for i in keep],
                                   [rows_e2[i][num] for i in keep], [rows_e2[i][den] for i in keep], binom,
                                   float(phi.get(name, 1.0)))
            if est is None:
                out[name] = dict(label="样本不足")
            else:
                lo, hi = est - z * se, est + z * se
                out[name] = dict(est=est, lo=lo, hi=hi, se=se, mdc=2.8 * se, label=label(lo, hi))

    rng = np.random.default_rng(seed)
    qs = (0.025, 0.5, 0.975)
    e1, e2 = pooled_e1, pooled_e2
    if min(e1["eff_checkouts"], e2["eff_checkouts"]) < 1.0:
        out["w"] = dict(label="样本不足")
    else:
        def bet(pl):
            return rng.beta(0.5 + pl["orders"], 0.5 + max(pl["eff_checkouts"] - pl["orders"], 0.0), n_draws)
        dw = np.log(bet(e2)) - np.log(bet(e1))
        lo, med, hi = (float(v) for v in np.quantile(dw, qs))
        out["w"] = dict(est=med, lo=lo, hi=hi, label=label(lo, hi))
    if min(e1["orders"], e2["orders"]) < 2:
        out["mu"] = dict(label="订单不足")
    else:
        def mean_draw(pl):
            nn = pl["orders"]
            t = rng.standard_t(nn - 1, n_draws)
            return np.maximum(pl["margin_mean"] + pl["margin_sd"] / math.sqrt(nn) * t, 1.0)
        dm = np.log(mean_draw(e2)) - np.log(mean_draw(e1))
        lo, med, hi = (float(v) for v in np.quantile(dm, qs))
        out["mu"] = dict(est=med, lo=lo, hi=hi, label=label(lo, hi))
    return out


# ----------------------------------------------------------------------------
# §3.9 迁移系数与改版卡
# ----------------------------------------------------------------------------


def transfer_coef(z, y, v, tau2: float) -> tuple:
    z, y, v = (np.asarray(t, float) for t in (z, y, v))
    w = 1.0 / (v + tau2)
    zb, yb = np.sum(w * z) / np.sum(w), np.sum(w * y) / np.sum(w)
    sxx = float(np.sum(w * (z - zb) ** 2))
    if sxx <= 0:
        raise DataQualityError("父稿的偏离没有差异，无法估计")
    theta = float(np.sum(w * (z - zb) * (y - yb)) / sxx)
    return theta, float(yb - theta * zb)


def transfer_reference(ref_dst: float, theta_lower80: float, z_parent: float) -> float:
    theta = min(1.0, max(theta_lower80, 0.0))
    return float(ref_dst * math.exp(theta * z_parent))


def revision_card(h_old: float, c_old: float, h_new: float, c_new: float, seed: int,
                  n_draws: int = 100000, min_checkouts: float = 5.0) -> dict:
    if min(h_old, h_new) < min_checkouts or min(c_old, c_new) <= 0:
        return dict(card=False, label="不出卡片", p_rev=None, log_ratio_q10_q50_q90=None)
    rng = np.random.default_rng(seed)
    old = rng.gamma(0.5 + h_old, 1.0 / c_old, n_draws)
    new = rng.gamma(0.5 + h_new, 1.0 / c_new, n_draws)
    p = float(np.mean(new > old))
    q = [float(v) for v in np.quantile(np.log(new) - np.log(old), (0.1, 0.5, 0.9))]
    label = "改版更好" if p >= 0.9 else ("改版更差" if p <= 0.1 else "证据不足")
    return dict(card=True, label=label, p_rev=p, log_ratio_q10_q50_q90=q)


# ----------------------------------------------------------------------------
# §3.10 预测校准、留存对照与 Patch 6（180天压款折现 & 分市场轻量封顶）
# ----------------------------------------------------------------------------


def effective_order_margin(m_acct: float, m_cash: float, gamma_reserve: float = 0.5) -> float:
    """Patch 6: 计算含 180 天滚动保证金风险折现的有效单笔净贡献。
    gamma_reserve = 1.0 为纯账面口径；0.0 为纯即时现金口径；默认 0.5 为五折压款现值口径。"""
    if not 0.0 <= gamma_reserve <= 1.0:
        raise ValueError("gamma_reserve 必须在 [0, 1]")
    return float(m_cash + gamma_reserve * (m_acct - m_cash))


def holdout_cap_for_market(market: str, p: Params) -> float:
    """Patch 6: 按市场返回留存对照不执行停的花费封顶（默认美区 $120，波多黎各 $80）。"""
    return float(p.holdout_cap_pr if str(market).upper() == "PR" else p.holdout_cap_us)


def predict_orders(d: dict, n_new: float) -> tuple:
    wt, w = d["wt"], d["w"]
    m = wmean(w, wt)
    var_w = wmean((w - m) ** 2, wt)
    return n_new * m, n_new * wmean(w * (1 - w), wt) + n_new ** 2 * var_w


def calib_zr(obs, pred_mean, pred_var) -> tuple:
    obs, pm, pv = (np.asarray(t, float) for t in (obs, pred_mean, pred_var))
    return float(np.sum(obs - pm) / math.sqrt(np.sum(pv))), float(np.sum((obs - pm) ** 2) / np.sum(pv))


def stage5_moments(orders: float, fail: float, kap, wbar) -> tuple:
    a0, b0 = kap * wbar, kap * (1 - wbar)
    logw = _lbeta_vec(a0 + orders, b0 + fail) - _lbeta_vec(a0, b0)
    wt = np.exp(logw - logw.max())
    wt = wt / wt.sum()
    tot = kap + orders + fail
    e1 = (a0 + orders) / tot
    e2 = e1 * (a0 + orders + 1) / (tot + 1)
    m1, m2 = float(np.sum(wt * e1)), float(np.sum(wt * e2))
    return m1, m1 - m2, m2 - m1 * m1


def g2_band(instances, p: Params, seed: int, n_rep: int = 2000, n_prior: int = 4000,
            level: float = 0.90, near_z: float = 0.15, near_r: float = 0.08, n_rep_near: int = 20000) -> dict:
    rng = np.random.default_rng(seed)
    grid = np.asarray(p.kappa_w_grid, float)
    prior = np.asarray(p.kappa_w_prior, float)
    sites, sab = [], {}
    for it in instances:
        if it["site"] not in sab:
            sites.append(it["site"])
            sab[it["site"]] = (np.broadcast_to(np.asarray(it["site_alpha"], float), grid.shape),
                               np.broadcast_to(np.asarray(it["site_beta"], float), grid.shape))
    pri = {}
    for sname in sites:
        kidx = rng.choice(len(grid), size=n_prior, p=prior)
        wbar = np.clip(rng.beta(sab[sname][0][kidx], sab[sname][1][kidx]), 1e-12, 1 - 1e-12)
        pri[sname] = (grid[kidx], wbar)
    cache = {}

    def moments(sname, o_tot, fail):
        key = (sname, round(o_tot, 9), round(fail, 9))
        if key not in cache:
            cache[key] = stage5_moments(o_tot, fail, *pri[sname])
        return cache[key]

    def zr(orders_of):
        num = sq = den = 0.0
        for i, it in enumerate(instances):
            o_tot, e_tot = float(it["pre_orders"]), float(it["pre_eff"])
            for j, seg in enumerate(it["segs"]):
                n_eff, o = float(seg[0]), float(orders_of(i, j))
                if seg[2]:
                    m1, q, v = moments(it["site"], o_tot, max(e_tot - o_tot, 0.0))
                    num += o - n_eff * m1
                    sq += (o - n_eff * m1) ** 2
                    den += n_eff * q + n_eff ** 2 * v
                o_tot, e_tot = o_tot + o, e_tot + n_eff
        return num / math.sqrt(den), sq / den

    z_obs, r_obs = zr(lambda i, j: instances[i]["segs"][j][1])
    zs, rs = np.empty(n_rep), np.empty(n_rep)
    for t in range(n_rep):
        g = int(rng.choice(len(grid), p=prior))
        wb = {sname: min(max(float(rng.beta(sab[sname][0][g], sab[sname][1][g])), 1e-12), 1 - 1e-12)
              for sname in sites}
        sim = []
        for it in instances:
            o0, e0 = float(it["pre_orders"]), float(it["pre_eff"])
            w = rng.beta(grid[g] * wb[it["site"]] + o0, grid[g] * (1 - wb[it["site"]]) + max(e0 - o0, 0.0))
            sim.append([int(rng.binomial(int(math.floor(seg[0] + 0.5)), w)) for seg in it["segs"]])
        zs[t], rs[t] = zr(lambda i, j: sim[i][j])
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    zb = [float(v) for v in np.quantile(zs, [lo, hi])]
    rb = [float(v) for v in np.quantile(rs, [lo, hi])]
    if n_rep < n_rep_near and (min(abs(z_obs - zb[0]), abs(z_obs - zb[1])) < near_z
                               or min(abs(r_obs - rb[0]), abs(r_obs - rb[1])) < near_r):
        return g2_band(instances, p, seed, n_rep=n_rep_near, n_prior=n_prior, level=level,
                       near_z=near_z, near_r=near_r, n_rep_near=n_rep_near)
    pz, pr_ = bool(zb[0] <= z_obs <= zb[1]), bool(rb[0] <= r_obs <= rb[1])
    return dict(Z=float(z_obs), R=float(r_obs), z_band=zb, r_band=rb, pass_z=pz, pass_r=pr_,
                passed=bool(pz and pr_), n_rep_used=int(n_rep),
                n_windows=int(sum(1 for it in instances for seg in it["segs"] if seg[2])),
                z_sd=float(np.std(zs)))


def holdout_dho(records, seed: int, n_boot: int = 2000) -> dict:
    r = np.asarray(records, float).reshape(-1, 4)

    def d_of(a):
        cs, cm, ss, sm = a.sum(axis=0)
        return None if cs <= 0 or ss <= 0 else float(cm / cs - sm / ss)

    d = d_of(r)
    if d is None:
        return dict(status="无可比数据", d_ho=None, lo=None, hi=None, n=len(r))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = d_of(r[rng.integers(0, len(r), len(r))])
        if v is not None:
            vals.append(v)
    lo, hi = (float(t) for t in np.quantile(vals, (0.1, 0.9)))
    verdict = "通过" if lo > 0 else ("降级" if hi < 0 else "区间跨 0")
    return dict(status="ok", d_ho=d, lo=lo, hi=hi, n=len(r), n_boot_used=len(vals), verdict=verdict)


def with_params(p: Params, **kw) -> Params:
    return replace(p, **kw)
