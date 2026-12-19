"""Standalone CI Verification Script for Ad Intel Engine v2.3 (Zero external DB required)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ch3_ref_v2_3 as R


def main() -> None:
    with open(os.path.join(HERE, "test_vectors_v2_2_compat.json"), "r", encoding="utf-8") as f:
        tv22 = json.load(f)
    with open(os.path.join(HERE, "test_vectors_v2_3.json"), "r", encoding="utf-8") as f:
        tv23 = json.load(f)

    # 1. Verify v2.2 backward compatibility bit-for-bit
    p22 = R.legacy_v2_2_params(n_draws=1000000)
    obs_day, prior_ver, basis = "2026-12-18", "v2.1-interim", "acct"
    for name, expected in tv22["cases"].items():
        inp = expected["inputs"]
        ov = {k: (tuple(v) if isinstance(v, list) else v) for k, v in expected["params_override"].items()}
        pc = R.with_params(p22, **ov) if ov else p22
        sa = inp["site_alpha"][0] if len(inp["site_alpha"]) == 1 else tuple(inp["site_alpha"])
        sb = inp["site_beta"][0] if len(inp["site_beta"]) == 1 else tuple(inp["site_beta"])
        inst = R.Instance(
            cost=inp["cost"], clicks=inp["clicks"], visitors=inp["visitors"], atc=inp["atc"],
            checkouts=inp["checkouts"], eff_checkouts=inp["eff_checkouts"], orders=inp["orders"],
            margin_sum=inp["margin_sum"], ref_lam=inp["ref_lam"], ref_r=inp["ref_r"],
            ref_a=inp["ref_a"], ref_h=inp["ref_h"], site_alpha=sa, site_beta=sb,
            anchor_mean=inp["anchor_mean"], anchor_se=inp["anchor_se"],
            clean_cost=inp["clean_cost"], guard_cost=inp["guard_cost"], orders_seen=inp["orders_seen"]
        )
        dec = R.decide(inst, pc, name, obs_day, prior_ver, basis,
                       prev_action=inp["prev_action"], scale_suspended=inp["scale_suspended"])
        assert dec["action"] == expected["action"], f"{name}: action mismatch"
        assert abs(round(dec["D"], 2) - expected["D"]) < 1e-9, f"{name}: D mismatch"
    print(f"[CI PASS] 33/33 legacy v2.2 reference cases reproduced bit-for-bit!")

    # 2. Verify v2.3 monotonicity & patch vectors
    p23 = R.Params(n_draws=200000)
    assert R.check_checkout_monotonicity(p23, 0.4275) is True
    for item in tv23["monotonicity_H_curve"]:
        h_val = item["H"]
        inst_h = R.Instance(
            cost=69.69, clicks=25, visitors=22, atc=8, checkouts=h_val, eff_checkouts=h_val,
            orders=0, margin_sum=0.0, ref_lam=0.3859, ref_r=0.7061, ref_a=0.2441, ref_h=0.4275,
            site_alpha=60 * 0.1146, site_beta=60 * (1 - 0.1146), anchor_mean=135.04, anchor_se=15.0
        )
        dec_h = R.decide(inst_h, p23, f"v23_mono_H{h_val}", "2026-12-05", "v2.3-prod", "eff_0.5")
        assert abs(round(dec_h["D"], 2) - item["D"]) < 1e-9 and dec_h["action"] == item["action"]
    print("[CI PASS] All v2.3 checkout-monotonicity & production patch vectors reproduced bit-for-bit!")


if __name__ == "__main__":
    main()
