import math



def generate_gap_space(N):
    ll =[]

    j=1

    li = []
    i=j
    li.append(i)    
    while 3*i < N:
        i*=3
        li.append(i)
    ll.append(li)

    while j*2 <N:
        j *=2
        li = []
        i=j
        li.append(i)    
        while 3*i < N:
            i*=3
            li.append(i)
        ll.append(li)
        
    return ll

def format_gap_space(gap_space, format_fn):
    height = max((len(li) for li in gap_space))
    for i in range(height-1,-1,-1):
        for li in gap_space:
            if len(li) > i:
                print(format_fn(li[i])," ", end="")
        print()

def map_gap_space(gap_space, map_fn):
    mapped = []
    for m,ll in enumerate(gap_space):
        column = []
        for n,x in enumerate(ll):
            column.append(map_fn(m,n,x))
        mapped.append(column)
    return mapped
        
def memory_cost_linked_plow(gap_space):
    cost = 1
    for li in gap_space:
        cost += sum(li)
    return cost

def transform_to_sequence_elements_in_memory(gap_space, N):
    elements_in_memory = []
    for li in gap_space:
        elements_in_memory.append([ N/element for element in li])
    return elements_in_memory

def calculate_rectangular_plow_footprint(dm, dn):
    return int( (3**(dm)-1)/2*(2**(dn)-1) )

def calculate_needed_section_size(footprint):
    return math.ceil(footprint/32)*32+1

if __name__ == "__main__":
    pass
