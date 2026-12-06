#!/usr/bin/env python3
"""Exact consensus bridge audit: independent predicates, non-vacuous coverage, full header recovery.
All timings are CPU reference measurements. Native branch coverage is not Bitcoin hash rate.
"""
import hashlib, itertools, json, struct, time, math
from pathlib import Path
import numpy as np
import mycelial_m1_m5_study as m

ROOT = Path(__file__).resolve().parent.parent
def sha256d_le(h):
    return int.from_bytes(hashlib.sha256(hashlib.sha256(h).digest()).digest(), 'little')

def main():
    base = bytes.fromhex(m.BLOCK1_HEADER_HEX)
    expected = '00000000839a8e6886ab5951d76f411475428afc90947ee320161bbf18eb6048'
    assert f'{sha256d_le(base):064x}' == expected
    shape = (18,18,18,12)
    h76 = base[:76]
    p = m.mct21_extract_target_slices(h76+b'\0'*4)
    ds = [[bin(m.mct21_branch_word(h76[36:76],b,u)^p[b]).count('1')
           for u in range(m.BRANCH_RADICES_7B[b])] for b in range(7)]
    active = (0,1,2,6)
    fixed = sum(ds[b][0] for b in (3,4,5))
    tuples = list(itertools.product(*(range(v) for v in shape)))
    def header(u):
        return h76 + struct.pack('<I',m.mixed_radix_encode((u[0],u[1],u[2],0,0,0,u[3]),m.BRANCH_RADICES_7B))
    t0 = time.perf_counter()
    values = [sha256d_le(header(u)) for u in tuples]
    elapsed = time.perf_counter()-t0
    scores = [fixed+sum(ds[b][v] for b,v in zip(active,u)) for u in tuples]
    threshold = sorted(scores)[len(scores)//16]
    brute_native = {i for i,s in enumerate(scores) if s<=threshold}
    minima = [min(ds[b]) for b in active]
    suffix = [sum(minima[i:]) for i in range(len(minima)+1)]
    pruned = set()
    visits = 0
    def dfs(i, acc, flat):
        nonlocal visits
        visits += 1
        if acc+suffix[i]>threshold: return
        if i==len(active):
            pruned.add(flat);return
        b = active[i]
        for u in range(shape[i]):
            dfs(i+1,acc+ds[b][u],flat*shape[i]+u)
    dfs(0,fixed,0)
    assert pruned==brute_native and 0<len(pruned)<len(tuples)
    rows=[]
    for bits in (4,6,8,10):
        target = (1<<(256-bits))-1
        truth = {i for i,v in enumerate(values) if v<=target}
        overlap=truth&pruned
        rows.append(dict(target_bits=bits,bitcoin_hits=len(truth),native_hits=len(pruned),intersection=len(overlap),
                         false_negatives=len(truth-pruned),false_positives=len(pruned-truth),
                         recall=len(overlap)/max(1,len(truth))))
    # A branch-additive scalar has zero mixed second differences. Audit exact integer scores.
    v = np.asarray(values,dtype=object).reshape(shape)
    residual=v[1:,1:,0,0]-v[1:,:1,0,0]-v[:1,1:,0,0]+v[0,0,0,0]
    collisions=len(tuples)-len(set(header(u) for u in tuples))
    receipt=dict(schema='mct21.consensus-bridge.v1',fixture_block1_sha256d=expected,
        exact_header_domain=len(tuples),duplicate_headers=collisions,native_threshold=threshold,
        native_positive_witnesses=len(pruned),native_exact_coverage=pruned==brute_native,
        native_dfs_nodes=visits,branch_projections=sum(shape),
        sha256d_wall_s=elapsed,sha256d_reference_headers_per_s=len(tuples)/elapsed,
        mixed_second_difference_nonzero=int(np.count_nonzero(residual)),
        mixed_second_difference_total=int(residual.size),
        target_comparison=rows,consensus_equivalence=all(r['false_negatives']==0 and r['false_positives']==0 for r in rows),
        notes='Native additive predicate tested independently. Exact Bitcoin target uses little-endian digest integer. Synthetic targets are diagnostic, not mainnet blocks. No projected coverage counted as hash rate.')
    out=ROOT/'receipts'/'MCT21-CONSENSUS-BRIDGE.json'
    out.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
