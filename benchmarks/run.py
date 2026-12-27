"""Benchmark tables for forceblind-lab (exact Fractions, stdlib only).

Run:  python3 -m benchmarks.run
"""

from fractions import Fraction as F

from forceblind.core import (
    TAU, census, curation_frontier, evaluate, gd_beta, observer,
    sign_beta,
)


def fmt(x):
    return f"{float(x):.4f}"


def table1_policies():
    print("== 1. Policies (q=1/2, perfect cue, no wear) ==")
    print(f"{'policy':<16}{'trainMSE':>9}{'sens':>8}{'detect':>8}{'FA':>8}")
    for name in ("original", "naive", "clean", "no_cue",
                 "oracle_force", "estimate_input"):
        r = evaluate(name)
        print(f"{name:<16}{fmt(r['train_mse']):>9}"
              f"{fmt(r['sensitivity']):>8}{fmt(r['detection']):>8}"
              f"{fmt(r['false_alarm']):>8}  coef="
              f"{[str(c) for c in r['coef']]}")


def table2_contamination():
    print("\n== 2. Contamination rate q (perfect cue, naive) ==")
    print(f"{'q':>6}{'beta':>6}{'MSE orig':>10}{'MSE naive':>10}"
          f"{'sens':>8}{'detect':>8}")
    for q in (F(1, 50), F(1, 20), F(1, 10), F(1, 4), F(1, 2)):
        r = evaluate("naive", train_q=q)
        o = evaluate("original", train_q=q)
        print(f"{str(q):>6}{str(r['coef'][1]):>6}"
              f"{fmt(o['train_mse']):>10}{fmt(r['train_mse']):>10}"
              f"{fmt(r['sensitivity']):>8}{fmt(r['detection']):>8}")


def table3_cue_strength():
    print("\n== 3. Cue strength (q=1/2, naive) ==")
    print(f"{'p0':>6}{'p1':>6}{'beta':>8}{'sens':>8}{'detect':>8}"
          f"{'trainMSE':>10}")
    for p0, p1 in ((F(0), F(1)), (F(1, 8), F(7, 8)),
                   (F(1, 4), F(3, 4)), (F(3, 8), F(5, 8)),
                   (F(1, 2), F(1, 2))):
        r = evaluate("naive", p0=p0, p1=p1)
        print(f"{str(p0):>6}{str(p1):>6}{str(r['coef'][1]):>8}"
              f"{fmt(r['sensitivity']):>8}{fmt(r['detection']):>8}"
              f"{fmt(r['train_mse']):>10}")


def table4_ridge():
    print("\n== 4. Ridge penalty on cue coefficient only ==")
    print(f"{'lambda':>8}{'beta':>8}{'sens':>8}{'detect':>8}"
          f"{'trainMSE':>10}")
    for lam in (F(0), F(1, 100), F(1, 20), F(1, 4), F(1), F(4)):
        r = evaluate("naive", ridge=lam)
        print(f"{str(lam):>8}{str(r['coef'][1]):>8}"
              f"{fmt(r['sensitivity']):>8}{fmt(r['detection']):>8}"
              f"{fmt(r['train_mse']):>10}")


def table5_estimate_noise():
    print("\n== 5. Force-estimate input, estimate noise variance ==")
    print(f"{'Var(eta)':>9}{'beta':>8}{'delta':>8}{'sens':>8}"
          f"{'detect':>8}{'trainMSE':>10}")
    for nv in (F(0), F(1, 8), F(1, 2), F(2)):
        r = evaluate("estimate_input", est_noise=nv)
        print(f"{str(nv):>9}{str(r['coef'][1]):>8}"
              f"{str(r['coef'][2]):>8}{fmt(r['sensitivity']):>8}"
              f"{fmt(r['detection']):>8}{fmt(r['train_mse']):>10}")


def table6_wear():
    print("\n== 6. Wear w=1/2 present in fine-tuning and deployment ==")
    print(f"{'policy':<16}{'coef':<28}{'sens':>8}{'detect':>8}{'FA':>8}")
    for name in ("original", "naive", "clean", "no_cue",
                 "estimate_input"):
        r = evaluate(name, wear=F(1, 2))
        print(f"{name:<16}{str([str(c) for c in r['coef']]):<28}"
              f"{fmt(r['sensitivity']):>8}{fmt(r['detection']):>8}"
              f"{fmt(r['false_alarm']):>8}")


def table7_command_leak():
    print("\n== 7. Controller compensation leaks force into u "
          "(no-cue model) ==")
    print(f"{'u_response':>11}{'alpha':>8}{'sens':>8}{'detect':>8}")
    for ur in (F(0), F(1, 4), F(1, 2), F(1)):
        r = evaluate("no_cue", u_response=ur)
        print(f"{str(ur):>11}{str(r['coef'][0]):>8}"
              f"{fmt(r['sensitivity']):>8}{fmt(r['detection']):>8}")


def table8_optimizer():
    print("\n== 8. Optimizer dynamics, q=1/50 perfect cue "
          "(beta* = 2) ==")
    print(f"{'steps':>6}{'GD beta':>10}{'sign beta':>10}"
          f"{'GD sens':>9}{'sign sens':>10}")
    for t in (1, 5, 10, 20, 50, 100):
        beta_gd, _, _ = gd_beta(F(1, 50), F(0), F(1), t)
        beta_sign, _ = sign_beta(F(1, 50), F(0), F(1), t)
        print(f"{t:>6}{fmt(beta_gd):>10}{fmt(beta_sign):>10}"
              f"{fmt(1 - beta_gd / 2):>9}{fmt(1 - beta_sign / 2):>10}")


def table9_observer():
    print("\n== 9. Momentum observer vs instant residual "
          f"(tau={TAU}, tug lasts 4 steps) ==")
    print(f"{'kappa':>7}{'response':>10}{'min tug':>10}"
          f"{'noise var':>11}")
    for kappa in (F(1, 8), F(1, 4), F(1, 2), F(1)):
        resp, f_min, var = observer(kappa, 4)
        print(f"{str(kappa):>7}{fmt(resp):>10}{fmt(f_min):>10}"
              f"{fmt(var):>11}")


def table10_census_curation():
    cells = census()
    blind = sum(1 for c in cells
                if c["mse_improves"] and c["sens_naive"] < F(1, 10))
    print("\n== 10. Census (40 cells) + data curation frontier ==")
    print(f"naive MSE improves in "
          f"{sum(c['mse_improves'] for c in cells)}/40 cells; "
          f"of those, sensitivity < 0.1 in {blind}; "
          f"estimate-input sensitivity = 1 in "
          f"{sum(c['sens_est'] == 1 for c in cells)}/40")
    cur = curation_frontier()
    print(f"{'sensor':>7}{'clean':>7}{'contam':>8}{'sens':>8}"
          f"{'detect':>8}{'FA':>8}{'deployMSE':>11}")
    for n in range(13):
        cand = [c for c in cur if c["sensor"] == n]
        if not cand:
            continue
        best = max(cand, key=lambda c: (c["sensitivity"],
                                        -c["deploy_mse"]))
        print(f"{n:>7}{best['clean']:>7}{best['contam']:>8}"
              f"{fmt(best['sensitivity']):>8}"
              f"{fmt(best['detection']):>8}"
              f"{fmt(best['false_alarm']):>8}"
              f"{fmt(best['deploy_mse']):>11}")


if __name__ == "__main__":
    table1_policies()
    table2_contamination()
    table3_cue_strength()
    table4_ridge()
    table5_estimate_noise()
    table6_wear()
    table7_command_leak()
    table8_optimizer()
    table9_observer()
    table10_census_curation()
