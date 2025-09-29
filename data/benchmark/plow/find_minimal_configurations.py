import json
import itertools as it

from sys import argv
from operator import  itemgetter
from collections import defaultdict


from process_support import and_fn, ms_from_ns,generate_nmacro_tiles_entry,create_filter_fn_from_dict


if __name__ == "__main__":
    with open(argv[1],"r") as bench_f:
        benchmarks = json.load(bench_f)["benchmarks"]

    filtered_benchmarks = list(filter(lambda benchmark: not "error_occurred" in benchmark, benchmarks))
    
    base_gap_pows =[]
    for benchmark in filtered_benchmarks:
        base_gap_pow = (benchmark["base_gap pow2"],benchmark["base_gap pow3"])
        if base_gap_pow not in base_gap_pows:
            base_gap_pows.append(base_gap_pow)

    base_gap_pows.sort()
    for pow2,pow3 in base_gap_pows:
        f1 = list(filter(create_filter_fn_from_dict({"base_gap pow2":pow2,"base_gap pow3":pow3}),filtered_benchmarks))
        best = None
        for benchmark in f1:
            if best is None or benchmark["cpu_time"]< best["cpu_time"]:
                best=benchmark
        if best is not None:
            print(f"""{int(pow2)} {int(pow3)} ({int(best["nchains_per_block"])},{int(best["nthreads_per_chain"])},{int(best["nmacro_tiles"])}) {ms_from_ns(best["cpu_time"])}""")
        else:
            print(list(f1))
