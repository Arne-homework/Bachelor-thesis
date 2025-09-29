import json
import itertools as it

from sys import argv
from operator import  itemgetter
from collections import defaultdict


from process_support import and_fn, ms_from_ns,generate_nmacro_tiles_entry,create_filter_fn_from_dict





if __name__ == "__main__":
    input_filename, output_filename = argv[1:3]
    pow2,pow3,nchains_per_block,nthreads_per_chain = (int(x) for x in argv[3:7])

    with open(input_filename,"r") as f:
        benchmarks = json.load(f)["benchmarks"]
        selected_benchmarks = sorted(filter(create_filter_fn_from_dict({
            "base_gap pow2":pow2,
            "base_gap pow3":pow3,
            "nthreads_per_chain":nthreads_per_chain,
            "nchains_per_block":nchains_per_block,
        }), benchmarks), key = lambda b: b["nmacro_tiles"])
    print(len(selected_benchmarks))
    with open(output_filename,"w") as f:
        for benchmark in selected_benchmarks:
            f.write(f"""{int(benchmark["nmacro_tiles"])} {ms_from_ns(benchmark["real_time"])}\n""")
    
