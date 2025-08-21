import json
import itertools as it
import re
import csv
import math
from sys import argv
from operator import  itemgetter
from collections import defaultdict

#regular expression to parser the name of the benchmark
name_re = re.compile(r"BM_plow_(.*)_e20M/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)")

def and_fn(*fns):
    """combines multiple boolean functions

    useful to combine filters
    """
    def inner_and(arg):
         for fn in fns:
             if not fn(arg):
                return False
         return True
    return inner_and

def ms_from_ns(value):
    """convert ns to ms"""
    return value/1000_000.0



def create_filter_fn_from_dict(dict_):
    """
    takes a dictionary and creates a function that tests its input if all fields in the dictionary exist in the argument and are equal to the corresponding values in the dictionary 
    """
    def filter_fn(benchmark):
        for key,value in dict_.items():
            if (key not in benchmark
                or benchmark[key] != value):
                return False
        return True    
    return filter_fn

def generate_nmacro_tiles_entry(benchmark):
    match = name_re.match(benchmark["name"])
    if match:
        benchmark["nmacro_tiles"] = int(match.group(6))
    return benchmark

def write_2Dtable_data(fields, benchmarks, fout):
    sorted_lists = sorted(( [ str(benchmark[field]) for field in fields] for benchmark in benchmarks), key=lambda x: int(x[0])  )
    for list_ in sorted_lists:
        fout.write(",".join(list_)+"\n")

if __name__ == "__main__":
    with open(argv[1],"r") as bench_f:
        benchmarks = json.load(bench_f)["benchmarks"]

    benchmarks = [generate_nmacro_tiles_entry(b) for b in benchmarks]

    for nthreads_per_block in [32,64]:
        with open(f"plow_0_0_{argv[2]}_{nthreads_per_block}_2D.data", "w") as fout:
            write_2Dtable_data(
                ["nmacro_tiles", "cpu_time"],
                filter(
                    and_fn(
                        create_filter_fn_from_dict({"base_gap pow2":0,"base_gap pow3":0 }),
                        lambda b:b["nchains_per_block"]*b["nthreads_per_chain"]==nthreads_per_block
                    ),
                    benchmarks
                ),
                fout
            )


    for i in [0,2,4,6,8,10,12,14,16]:
        f1 = list(filter(create_filter_fn_from_dict({"base_gap pow2":i}),benchmarks))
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
    
