import calcgap_space as cs
import math


if __name__ == "__main__":
    N = 20_000_000
    gs20m = cs.generate_gap_space(N)
    rom = cs.map_gap_space(gs20m, lambda x,y,z:(x,y,z))
    cs.format_gap_space(rom, lambda x: f"({x[0]},{x[1]},{math.ceil(N/x[2])})")
