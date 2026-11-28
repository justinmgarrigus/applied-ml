"""Job list for the Ne8 floor-sampling compute request (MinSR vs SPRING).

Every job is one independent training run followed by exact (ED) evaluation.
Physics/model/sampling settings are shared; jobs differ only in optimizer
variant and seeds. Run `python jobs.py` to print the table.
"""
import os

# PIPELINE_CHECK_STEPS=N shrinks every job to N updates and writes to pipeline_check/
# (a dry run of the whole pipeline; never mixed with real results).
CHECK_STEPS = int(os.environ.get("PIPELINE_CHECK_STEPS", "0"))
OUTPUT = "pipeline_check/" if CHECK_STEPS else ""

# SPRING settings of the group's Ne8 floor run (slides: ne8_cartesian_floor_102k):
# batch 32, lr 0.01, damping 0.01, update cap 0.03, mu 0.9, floor a = 1/3.
MATCHED = dict(batch=32, learning_rate=0.01, damping=0.01, max_norm=0.03)

# variant -> (method, optimizer settings)
VARIANTS = {
    "spring": ("spring", dict(MATCHED, mu=0.9)),               # the group's SPRING reference
    "minsr-matched": ("minsr", dict(MATCHED, mu=0.0)),         # identical except memory
    "minsr-stepcap": ("minsr", dict(MATCHED, learning_rate=0.1, mu=0.0)),  # lr raised so steps reach the same 0.03 cap
}
ALL_VARIANTS = list(VARIANTS)

GROUPS = {
    # A/B: the paired comparison on the slides' seeds (one initialization, sampling seeds 71 and 137)
    "A": dict(variants=["spring"], seeds=[(7, 71), (7, 137)], steps=102_000, every=250, keep_parameters=True,
              purpose="SPRING reproduction on the slides' seeds (should be close to E = 0.263 / 0.428 V1)"),
    "B": dict(variants=["minsr-matched", "minsr-stepcap"], seeds=[(7, 71), (7, 137)], steps=102_000, every=250,
              keep_parameters=True, purpose="MinSR on the same seeds; matched lr and step-cap-matched lr"),
    # C: spread over initializations for all three variants
    "C": dict(variants=ALL_VARIANTS, seeds=[(i, 10 * i + 1) for i in (11, 23, 37, 41, 53)], steps=102_000,
              every=500, keep_parameters=False, purpose="Seed spread: 5 new (init, sampling) seed pairs"),
    # D (optional): short runs on many seeds for an error histogram
    "D": dict(variants=ALL_VARIANTS, seeds=[(1000 + k, 5000 + k) for k in range(100)], steps=20_000,
              every=5000, keep_parameters=False, purpose="Optional histogram: 100 seeds x 3 variants at 20k updates"),
}


def jobs():
    """Return {name: job} in priority order (A, B, C, D)."""
    table = {}
    for group, spec in GROUPS.items():
        for variant in spec["variants"]:
            method, settings = VARIANTS[variant]
            for init_seed, seed in spec["seeds"]:
                name = f"{group}-{variant}-i{init_seed}-s{seed}"
                steps, every = (CHECK_STEPS, CHECK_STEPS // 2) if CHECK_STEPS else (spec["steps"], spec["every"])
                table[name] = dict(name=name, group=group, variant=variant, method=method, settings=settings,
                                   init_seed=init_seed, seed=seed, steps=steps, every=every,
                                   keep_parameters=spec["keep_parameters"])
    return table


if __name__ == "__main__":
    table = jobs()
    for group, spec in GROUPS.items():
        names = [n for n, j in table.items() if j["group"] == group]
        print(f"{group}: {len(names):3d} jobs x {spec['steps']:,} updates  {spec['purpose']}")
    print(f"total: {len(table)} jobs")
