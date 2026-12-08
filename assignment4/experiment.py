"""과제4: 스트리밍 알고리즘 3종(Bloom Filter, Count-Min Sketch, HyperLogLog) 비교 실험

데이터: MovieLens 1M ratings.dat (1,000,209건, "UserID::MovieID::Rating::Timestamp")
- 파일을 한 줄씩 읽는 제너레이터로 스트림처럼 처리 (전체를 메모리에 올리지 않음)
- Ground Truth(set / dict)는 같은 스트림으로 따로 계산해 비교

실행:  python experiment.py      (먼저 ../download_data.py 로 data/ml-1m 준비)
출력:  outputs/figures/*.png, outputs/results.json
"""
import json
import math
import platform
import random
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
from matplotlib.ticker import FuncFormatter

from sketches import BloomFilter, CountMinSketch, HyperLogLog, hash64, hash128

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
RATINGS = BASE_DIR / "data" / "ml-1m" / "ratings.dat"
OUT = BASE_DIR / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for font in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
    if any(font == f.name for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False

R = {}
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 로그 축 눈금을 일반 숫자로 (한글 폰트의 − 기호 깨짐 방지)


def stream():
    """ratings.dat를 한 줄씩 읽어 (user, movie) 바이트 키를 내보내는 스트림"""
    with open(RATINGS, encoding="latin-1") as f:
        for line in f:
            u, m, _r, _t = line.split("::")
            yield u, m


def timed(build):
    """시간 측정 (tracemalloc을 켜면 할당마다 추적해서 느려지므로 끈 상태로 잰다)"""
    t = time.perf_counter()
    obj = build()
    return obj, time.perf_counter() - t


def traced_mem(build):
    """tracemalloc 기준 메모리 증가량 (정확한 set/dict처럼 객체가 흩어진 구조용)"""
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    obj = build()
    mem = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    return obj, mem


def gt_build(build):
    obj, mem = traced_mem(build)
    _, sec = timed(build)
    return obj, sec, mem


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


R["env"] = {"os": f"{platform.system()} {platform.release()}", "cpu": platform.processor(),
            "cores": psutil.cpu_count(logical=True),
            "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
            "python": sys.version.split()[0]}

# ------------------------------------------------------------------ Ground Truth
print("[GT] exact structures")
N = sum(1 for _ in stream())
gt_pairs, t_pairs, m_pairs = gt_build(lambda: {f"{u}:{m}".encode() for u, m in stream()})
gt_movies, t_movies, m_movies = gt_build(lambda: Counter(m.encode() for _u, m in stream()))
gt_users, t_users, m_users = gt_build(lambda: {u.encode() for u, _m in stream()})
R["data"] = {"records": N, "distinct_pairs": len(gt_pairs), "distinct_movies": len(gt_movies),
             "distinct_users": len(gt_users), "file_mb": round(RATINGS.stat().st_size / 2 ** 20, 1),
             "top_movie_count": gt_movies.most_common(1)[0][1],
             "median_movie_count": sorted(gt_movies.values())[len(gt_movies) // 2]}
R["gt"] = {
    "pairs_set": {"sec": round(t_pairs, 2), "mem_mb": round(m_pairs / 2 ** 20, 2)},
    "movie_counter": {"sec": round(t_movies, 2), "mem_mb": round(m_movies / 2 ** 20, 3)},
    "users_set": {"sec": round(t_users, 2), "mem_mb": round(m_users / 2 ** 20, 3)},
}
print(" ", R["data"], R["gt"])

# 음성 질의 집합: 실제로는 없는 (user, movie) 쌍 100,000개
rng = random.Random(SEED)
users = sorted(int(u) for u in gt_users)
movies = sorted(int(m) for m in gt_movies)
negatives = set()
while len(negatives) < 100_000:
    k = f"{rng.choice(users)}:{rng.choice(movies)}".encode()
    if k not in gt_pairs:
        negatives.add(k)
negatives = list(negatives)
positives = rng.sample(sorted(gt_pairs), 100_000)

# ------------------------------------------------------------------ 1. Bloom Filter
print("[BF] main run (target FPR 1%)")


def build_bf():
    bf = BloomFilter.for_capacity(len(gt_pairs), 0.01)
    for u, m in stream():
        bf.add(f"{u}:{m}".encode())
    return bf


bf, t_bf = timed(build_bf)
t = time.perf_counter()
fn = sum(1 for k in positives if k not in bf)
fp = sum(1 for k in negatives if k in bf)
t_q = time.perf_counter() - t
R["bf_main"] = {"m_bits": bf.m, "k": bf.k, "bits_per_elem": round(bf.m / bf.n, 2),
                "fn": fn, "fp": fp, "fpr": round(fp / len(negatives), 5),
                "fpr_theory": round(bf.theoretical_fpr(), 5),
                "struct_mb": round(bf.nbytes() / 2 ** 20, 3), "obj_mb": round(sys.getsizeof(bf.bits) / 2 ** 20, 3),
                "sec": round(t_bf, 2), "throughput": round(N / t_bf),
                "query_us": round(t_q / 200_000 * 1e6, 2)}
print(" ", R["bf_main"])

print("[BF] parameter sweep (single pass, all configs fed together)")
n = len(gt_pairs)
size_cfgs = [(bpe, max(1, round(bpe * math.log(2)))) for bpe in (2, 4, 6, 8, 10, 12, 16)]
k_cfgs = [(8, k) for k in (1, 2, 3, 4, 5, 6, 8, 10, 12)]
bfs = {cfg: BloomFilter(int(cfg[0] * n), cfg[1]) for cfg in dict.fromkeys(size_cfgs + k_cfgs)}
for u, m in stream():
    h = hash128(f"{u}:{m}".encode())
    for f in bfs.values():
        f.add_hashed(*h)
neg_h = [hash128(k) for k in negatives]
sweep = []
for (bpe, k), f in bfs.items():
    fpr = sum(1 for h in neg_h if f.contains_hashed(*h)) / len(neg_h)
    sweep.append({"bits_per_elem": bpe, "k": k, "fpr": round(fpr, 5),
                  "fpr_theory": round(f.theoretical_fpr(), 5), "mb": round(f.nbytes() / 2 ** 20, 2)})
R["bf_sweep"] = sweep
print(" ", sweep)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
s1 = [r for r in sweep if (r["bits_per_elem"], r["k"]) in size_cfgs]
ax = axes[0]
ax.plot([r["mb"] for r in s1], [r["fpr"] * 100 for r in s1], "o-", label="측정 FPR")
ax.plot([r["mb"] for r in s1], [r["fpr_theory"] * 100 for r in s1], "s--", label="이론 FPR")
for r in s1:
    ax.annotate(f"{r['bits_per_elem']}b/원소, k={r['k']}", (r["mb"], r["fpr"] * 100),
                textcoords="offset points", xytext=(4, 4), fontsize=7)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(PLAIN)
ax.set_xlabel("비트 배열 크기 (MB)")
ax.set_ylabel("False Positive Rate (%)")
ax.set_title("Bloom Filter: 메모리 ↑ → FPR ↓ (k는 최적값)")
ax.legend()
s2 = [r for r in sweep if r["bits_per_elem"] == 8]
s2.sort(key=lambda r: r["k"])
ax = axes[1]
ax.plot([r["k"] for r in s2], [r["fpr"] * 100 for r in s2], "o-", label="측정 FPR")
ax.plot([r["k"] for r in s2], [r["fpr_theory"] * 100 for r in s2], "s--", label="이론 FPR")
ax.axvline(8 * math.log(2), color="gray", ls=":", lw=1)
ax.text(8 * math.log(2) + 0.2, max(r["fpr"] for r in s2) * 100 * 0.9, "최적 k = (m/n)·ln2 = 약 5.5",
        fontsize=8)
ax.set_xlabel("해시 함수 개수 k (원소당 8비트 고정)")
ax.set_ylabel("False Positive Rate (%)")
ax.set_title("Bloom Filter: k를 늘린다고 계속 좋아지지 않음")
ax.legend()
save_fig("fig1_bloom.png")

# ------------------------------------------------------------------ 2. Count-Min Sketch
print("[CMS] main run (eps=0.001, delta=0.01)")


def build_cms():
    c = CountMinSketch.for_error(0.001, 0.01)
    for _u, m in stream():
        c.add(m.encode())
    return c


cms, t_cms = timed(build_cms)


def cms_errors(c):
    est = {k: c.estimate(k) for k in gt_movies}
    err = [est[k] - v for k, v in gt_movies.items()]
    rel = [(est[k] - v) / v for k, v in gt_movies.items()]
    bound = c.epsilon * c.N
    top_true = [k for k, _ in gt_movies.most_common(20)]
    top_est = sorted(est, key=est.get, reverse=True)[:20]
    hit_true = {k for k, v in gt_movies.items() if v >= 1000}
    hit_est = {k for k, v in est.items() if v >= 1000}
    return {"w": c.w, "d": c.d, "eps": round(c.epsilon, 5), "delta": round(c.delta, 4),
            "bound_epsN": round(bound, 1), "mean_abs_err": round(sum(err) / len(err), 2),
            "max_err": max(err), "mean_rel_err_pct": round(sum(rel) / len(rel) * 100, 2),
            "exact_pct": round(sum(e == 0 for e in err) / len(err) * 100, 1),
            "within_bound_pct": round(sum(e <= bound for e in err) / len(err) * 100, 2),
            "underestimate": sum(e < 0 for e in err),
            "top20_overlap": len(set(top_true) & set(top_est)),
            "hh1000_precision": round(len(hit_true & hit_est) / max(1, len(hit_est)), 3),
            "hh1000_recall": round(len(hit_true & hit_est) / max(1, len(hit_true)), 3),
            "kb": round(c.nbytes() / 1024, 1)}, est


cms_res, cms_est = cms_errors(cms)
t = time.perf_counter()
for k in gt_movies:
    cms.estimate(k)
q_us = (time.perf_counter() - t) / len(gt_movies) * 1e6
R["cms_main"] = {**cms_res, "sec": round(t_cms, 2), "throughput": round(N / t_cms),
                 "obj_kb": round(sum(sys.getsizeof(r) for r in cms.rows) / 1024, 1), "query_us": round(q_us, 2)}
top10 = [{"movie": k.decode(), "true": gt_movies[k], "est": cms_est[k]}
         for k, _ in gt_movies.most_common(10)]
R["cms_top10"] = top10
print(" ", R["cms_main"])

print("[CMS] parameter sweep")
w_cfgs = [(w, 5) for w in (50, 136, 272, 544, 1088, 2719, 5437)]
d_cfgs = [(544, d) for d in (1, 2, 3, 4, 5, 7)]
sk = {cfg: CountMinSketch(*cfg) for cfg in dict.fromkeys(w_cfgs + d_cfgs)}
for _u, m in stream():
    h = hash128(m.encode())
    for c in sk.values():
        c.add_hashed(*h)
cms_sweep = [cms_errors(c)[0] for c in sk.values()]
R["cms_sweep"] = cms_sweep

fig, axes = plt.subplots(1, 3, figsize=(15, 3.7))
sw = sorted([r for r in cms_sweep if r["d"] == 5], key=lambda r: r["w"])
ax = axes[0]
ax.plot([r["w"] for r in sw], [r["mean_abs_err"] for r in sw], "o-", label="평균 절대 오차 (측정)")
ax.plot([r["w"] for r in sw], [r["max_err"] for r in sw], "^-", label="최대 오차 (측정)")
ax.plot([r["w"] for r in sw], [r["bound_epsN"] for r in sw], "s--", label="이론 상한 εN")
ax.set_xscale("log")
ax.xaxis.set_major_formatter(PLAIN)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(PLAIN)
ax.set_xlabel("width w (d = 5)")
ax.set_ylabel("과대 추정량 (건)")
ax.set_title("CMS: w ↑ → 오차 ↓, 메모리 ↑")
ax.legend(fontsize=8)
sd = sorted([r for r in cms_sweep if r["w"] == 544], key=lambda r: r["d"])
ax = axes[1]
ax.plot([r["d"] for r in sd], [r["mean_abs_err"] for r in sd], "o-", label="평균 절대 오차")
ax.plot([r["d"] for r in sd], [r["max_err"] for r in sd], "^-", label="최대 오차")
ax.set_xlabel("depth d (w = 544)")
ax.set_ylabel("과대 추정량 (건)")
ax.set_title("CMS: d ↑ → 오차 ↓ (줄어드는 폭은 감소)")
ax.legend(fontsize=8)
ax = axes[2]
xs = [gt_movies[k] for k in gt_movies]
ys = [cms_est[k] for k in gt_movies]
ax.scatter(xs, ys, s=4, alpha=0.4)
lim = max(xs) * 1.05
ax.plot([0, lim], [0, lim], "r--", lw=1, label="y = x (완벽한 추정)")
ax.set_xlabel("실제 평점 수")
ax.set_ylabel("CMS 추정값")
ax.set_title(f"CMS 추정 vs 실제 (w={cms.w}, d={cms.d})")
ax.legend(fontsize=8)
save_fig("fig2_cms.png")

# ------------------------------------------------------------------ 3. HyperLogLog
print("[HLL] main run (b=12, m=4096)")


def build_hll(keyfn, b=12):
    def run():
        h = HyperLogLog(b)
        for u, m in stream():
            h.add(keyfn(u, m))
        return h
    return run


hll_rows = []
for label, keyfn, truth in [("(user, movie) 쌍", lambda u, m: f"{u}:{m}".encode(), len(gt_pairs)),
                            ("영화", lambda u, m: m.encode(), len(gt_movies)),
                            ("사용자", lambda u, m: u.encode(), len(gt_users))]:
    h, t_h = timed(build_hll(keyfn))
    est = h.count()
    hll_rows.append({"target": label, "true": truth, "est": round(est),
                     "rel_err_pct": round((est - truth) / truth * 100, 3),
                     "kb": round(h.nbytes() / 1024, 1), "obj_kb": round(sys.getsizeof(h.reg) / 1024, 1),
                     "sec": round(t_h, 2), "throughput": round(N / t_h),
                     "se_theory_pct": round(h.standard_error * 100, 3)})
R["hll_main"] = hll_rows
print(" ", hll_rows)

# 병합 실험: 스트림을 서버 A(앞 절반)·B(뒤 절반)로 나눠 영화 고유 개수를 각자 HLL로 → 레지스터 max 병합
# (같은 영화가 두 서버에 모두 나타나므로 단순 합은 중복을 두 번 센다)
ha, hb, hall = HyperLogLog(12), HyperLogLog(12), HyperLogLog(12)
sa, sb = set(), set()
for i, (u, m) in enumerate(stream()):
    key = m.encode()
    if i < N // 2:
        ha.add(key)
        sa.add(key)
    else:
        hb.add(key)
        sb.add(key)
    hall.add(key)
R["hll_merge"] = {"A": round(ha.count()), "A_true": len(sa), "B": round(hb.count()), "B_true": len(sb),
                  "A+B (단순 합)": round(ha.count() + hb.count()),
                  "merge(A,B)": round(HyperLogLog(12).merge(ha).merge(hb).count()),
                  "single": round(hall.count()), "true": len(gt_movies)}
print(" ", R["hll_merge"])

print("[HLL] register-count sweep (5 hash salts)")
bs = (4, 6, 8, 10, 12, 14, 16)
salts = [f"s{i}".encode() for i in range(5)]
hs = {(b, s): HyperLogLog(b, s) for b in bs for s in salts}
for u, m in stream():
    key = f"{u}:{m}".encode()
    for s in salts:
        x = hash64(key, s)
        for b in bs:
            hs[(b, s)].add_hashed(x)
hll_sweep = []
for b in bs:
    errs = [(hs[(b, s)].count() - len(gt_pairs)) / len(gt_pairs) for s in salts]
    hll_sweep.append({"b": b, "m": 1 << b, "kb": round((1 << b) / 1024, 3),
                      "mean_abs_rel_err_pct": round(sum(abs(e) for e in errs) / len(errs) * 100, 3),
                      "rmse_pct": round(math.sqrt(sum(e * e for e in errs) / len(errs)) * 100, 3),
                      "se_theory_pct": round(104 / math.sqrt(1 << b), 3)})
R["hll_sweep"] = hll_sweep
print(" ", hll_sweep)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
ax.plot([r["m"] for r in hll_sweep], [r["rmse_pct"] for r in hll_sweep], "o-", label="측정 RMSE (5회)")
ax.plot([r["m"] for r in hll_sweep], [r["se_theory_pct"] for r in hll_sweep], "s--",
        label="이론 표준 오차 1.04/√m")
ax.set_xscale("log", base=2)
ax.xaxis.set_major_formatter(PLAIN)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(PLAIN)
ax.set_xlabel("레지스터 수 m (메모리 = m 바이트)")
ax.set_ylabel("상대 오차 (%)")
ax.set_title("HLL: m을 4배 늘려야 오차가 절반")
ax.legend(fontsize=8)
ax = axes[1]
labels = [r["target"] for r in hll_rows]
ax.bar(labels, [r["rel_err_pct"] for r in hll_rows], color=["#5b7fbf", "#4c9a6a", "#d9a35f"])
ax.axhline(0, color="black", lw=0.8)
for i, r in enumerate(hll_rows):
    ax.text(i, r["rel_err_pct"], f"{r['est']:,} / {r['true']:,}", ha="center",
            va="bottom" if r["rel_err_pct"] >= 0 else "top", fontsize=8)
ax.set_ylabel("상대 오차 (%)")
ax.set_title("HLL (m = 4096, 4KB) 추정 / 실제")
save_fig("fig3_hll.png")

# ------------------------------------------------------------------ 메모리·시간 종합
comp = [
    ("포함 여부\n(Bloom vs set)", R["gt"]["pairs_set"]["mem_mb"], R["bf_main"]["struct_mb"],
     R["gt"]["pairs_set"]["sec"], R["bf_main"]["sec"]),
    ("영화별 빈도\n(CMS vs dict)", R["gt"]["movie_counter"]["mem_mb"], R["cms_main"]["kb"] / 1024,
     R["gt"]["movie_counter"]["sec"], R["cms_main"]["sec"]),
    ("고유 쌍 수\n(HLL vs set)", R["gt"]["pairs_set"]["mem_mb"], hll_rows[0]["kb"] / 1024,
     R["gt"]["pairs_set"]["sec"], hll_rows[0]["sec"]),
]
R["compare"] = [{"task": c[0].replace("\n", " "), "exact_mb": c[1], "sketch_mb": round(c[2], 4),
                 "ratio": round(c[1] / c[2], 1), "exact_sec": c[3], "sketch_sec": c[4]} for c in comp]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
x = range(len(comp))
ax = axes[0]
ax.bar([i - 0.2 for i in x], [c[1] for c in comp], 0.4, label="정확한 자료구조 (set / dict)")
ax.bar([i + 0.2 for i in x], [c[2] for c in comp], 0.4, label="스트리밍 스케치")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(PLAIN)
ax.set_xticks(list(x))
ax.set_xticklabels([c[0] for c in comp], fontsize=8)
ax.set_ylabel("메모리 (MB, 로그)")
ax.set_title("메모리 비교")
ax.legend(fontsize=8)
ax = axes[1]
ax.bar([i - 0.2 for i in x], [N / c[3] / 1000 for c in comp], 0.4, label="정확한 자료구조")
ax.bar([i + 0.2 for i in x], [N / c[4] / 1000 for c in comp], 0.4, label="스트리밍 스케치 (순수 파이썬)")
ax.set_xticks(list(x))
ax.set_xticklabels([c[0] for c in comp], fontsize=8)
ax.set_ylabel("처리량 (천 건/초)")
ax.set_title("처리 속도 비교 (파일 읽기 포함)")
ax.legend(fontsize=8)
save_fig("fig4_memory_time.png")

with open(OUT / "results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print("done")
