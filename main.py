"""Minimum vertex cover size for a batch of small graphs.

Reads the only file in the input directory: T graphs, each "N M" then M
edge lines "u v" (edges may repeat, either order).  Writes one integer per
graph: the size of a minimum vertex cover.

Method: answer = N - (size of a maximum independent set).  The independent
set is found exactly with bitmasks (N <= 40, so one Python int per vertex
neighbourhood):

  * kernel: a vertex with at most one neighbour left belongs to some
    maximum independent set, so take it and delete it and its neighbour;
  * split the remaining graph into connected components and solve each;
  * each component is solved as a maximum clique of the complement graph
    with a Tomita-style branch and bound: candidates are greedily coloured
    (a colour class is an independent set of the complement, i.e. a clique
    of the original), and a branch is pruned when its colour number cannot
    beat the best clique found so far.
"""

import os


def max_clique(adj, verts):
    """Size of a maximum clique in the graph given by bitmask adjacency
    `adj` (indexed by original vertex), restricted to the vertex list
    `verts`.  No self loops in adj."""
    # Renumber the component to 0..k-1 for compact masks.
    k = len(verts)
    pos = {v: i for i, v in enumerate(verts)}
    nbr = [0] * k
    for i, v in enumerate(verts):
        m = adj[v]
        r = 0
        while m:
            b = m & -m
            u = b.bit_length() - 1
            m ^= b
            j = pos.get(u)
            if j is not None:
                r |= 1 << j
        nbr[i] = r

    best = [0]

    def colour_sort(cand):
        """Greedy colouring of the candidate mask.  Returns (order, colours)
        with colours non-decreasing along order, so colours[i] bounds any
        clique inside order[:i+1]."""
        order = []
        colours = []
        colour = 0
        rest = cand
        while rest:
            colour += 1
            avail = rest
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order.append(v)
                colours.append(colour)
                rest ^= b
                avail &= ~b & ~nbr[v]
        return order, colours

    def expand(cand, depth):
        order, colours = colour_sort(cand)
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best[0]:
                return
            v = order[i]
            new_cand = cand & nbr[v]
            if new_cand:
                expand(new_cand, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            cand &= ~(1 << v)

    full = (1 << k) - 1
    # Greedy clique first, so pruning starts from a decent bound.
    cand = full
    greedy = 0
    while cand:
        # Take the candidate with most neighbours inside cand.
        m = cand
        pick = -1
        pick_deg = -1
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            d = (nbr[v] & cand).bit_count()
            if d > pick_deg:
                pick_deg = d
                pick = v
        greedy += 1
        cand &= nbr[pick]
    best[0] = greedy
    if greedy < k:
        expand(full, 0)
    return best[0]


def alpha(n, adj):
    """Size of a maximum independent set of the graph (n, adj)."""
    mask = (1 << n) - 1
    taken = 0
    # Kernel: repeatedly take a vertex of degree <= 1.
    while mask:
        low = -1
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            if (adj[v] & mask).bit_count() <= 1:
                low = v
                break
        if low < 0:
            break
        taken += 1
        mask &= ~(adj[low] | (1 << low))
    if not mask:
        return taken
    # Complement adjacency, for the clique search on each component.
    full = (1 << n) - 1
    cadj = [full ^ (1 << v) ^ adj[v] for v in range(n)]
    # Connected components of what is left.
    rest = mask
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            nb = 0
            f = frontier
            while f:
                b = f & -f
                v = b.bit_length() - 1
                f ^= b
                nb |= adj[v]
            frontier = nb & rest & ~comp
            comp |= frontier
        rest &= ~comp
        verts = []
        m = comp
        while m:
            b = m & -m
            verts.append(b.bit_length() - 1)
            m ^= b
        if len(verts) == 1:
            taken += 1
        else:
            # Highest complement degree first: the greedy colouring then
            # packs the hard vertices into early colour classes, which
            # tightens the bound the branch and bound prunes with.
            verts.sort(key=lambda v: -(cadj[v] & comp).bit_count())
            taken += max_clique(cadj, verts)
    return taken


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    answers = []
    append = answers.append
    solve = alpha
    i = 1  # nums[0] is T; the graphs follow back to back.
    for _ in range(nums[0] if nums else 0):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        append(str(n - solve(n, adj)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers))
        if answers:
            fh.write("\n")


if __name__ == "__main__":
    main()
