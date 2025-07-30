import json
import itertools as it
import re
import csv
import math

from collections import defaultdict

parse_re = re.compile(r"BM_plow_combined_simple_configuration_e20M/(\d+)/(\d+)/(\d+)")

class Table:
    def __init__(self):
        self._items = defaultdict(lambda : {})

    def add_tuple(self, x, y, z):
        self._items[x][y] = z

    def write_to_stream(self, f):
        for x in sorted(self._items.keys()):
            for y in sorted(self._items[x].keys()):
                f.write(f"{x} {y} {self._items[x][y]}\n")
            f.write("\n")

def ms_from_ns(value):
    return value/1000_000

if __name__ == "__main__":
    benchmarks = json.load(open("bench.json"))["benchmarks"]
    tables = defaultdict(Table) 
    for benchmark in benchmarks:
        x_limits = (0,0)
        y_limits = (0,0)
        match = parse_re.match(benchmark["name"])
        match.group(0) #throws if match is None
        pow2 = int(match.group(1))
        nthreads_per_chain = int(match.group(2))
        nmacro_tiles = int(match.group(3))
        tables[pow2].add_tuple(
            nthreads_per_chain,
            nmacro_tiles,
            math.floor(ms_from_ns(benchmark["real_time"])*10)/10
        )

    for pow2,table in tables.items():
        
        with open(f"bench_{pow2}.data","w") as f:
            tables[pow2].write_to_stream(f)

    for pow2,table in tables.items():
        min_tuple = (0,0,float("inf"))
        for x in table._items:
            for y in table._items[x]:
                if table._items[x][y]<min_tuple[2] and table._items[x][y]>0:
                    min_tuple = (x,y,table._items[x][y])
        print(pow2, min_tuple)
    
