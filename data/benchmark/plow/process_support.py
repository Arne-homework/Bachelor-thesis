import json
import itertools as it
import re
import csv
import math
from sys import argv
from operator import  itemgetter
from collections import defaultdict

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


