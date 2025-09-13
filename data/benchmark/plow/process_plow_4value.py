import json
import itertools as it
import re
import csv
import math
from sys import argv
from operator import  itemgetter
from collections import defaultdict

from process_support import and_fn, ms_from_ns,generate_nmacro_tiles_entry,create_filter_fn_from_dict
#regular expression to parser the name of the benchmark

name_re = re.compile(r"BM_plow_(.*)_e20M/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)")





if __name__ == "__main__":
    with open(argv[1],"r") as bench_f:
        benchmarks = json.load(bench_f)["benchmarks"]

    benchmarks = [generate_nmacro_tiles_entry(b) for b in benchmarks]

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
            print(f"""{pow2} {pow3} ({best["nchains_per_block"]},{best["nthreads_per_chain"]},{best["nmacro_tiles"]}) {ms_from_ns(best["cpu_time"])} \n""")
        else:
            print(list(f1))
    
    exit()
    for i in [0,2,4,6,8,10,12,14,16]:
        for j in [32,64]:
            f2=filter(lambda b: int(b["nchains_per_block"])*int(b["nthreads_per_chain"])==j, f1)
            best = None
            for benchmark in f2:
                if best is None or benchmark["cpu_time"]< best["cpu_time"]:
                    best=benchmark
            if best is not None:
                print(f"""{i} ({best["nchains_per_block"]},{best["nthreads_per_chain"]},{best["nmacro_tiles"]}) {ms_from_ns(best["cpu_time"])} \n""")
            else:
                print(list(f2))
    
