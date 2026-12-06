#!/usr/bin/env python3
"""Exact collective Boolean phase-plane SHA256d observer, CPU reference.
Mixed-radix geometry supplies injective header indices; the translation evaluates
coupled Boolean operators across all lanes. No heuristic predicate substitution.
"""
import hashlib, itertools, json, struct, time
from pathlib import Path
import numpy as np
import mycelial_m1_m5_study as m

ROOT=Path(__file__).resolve().parent.parent

class Observer:
    def __init__(self,n):
        self.n=n
        self.mask=(1<<n)-1
    def const(self,x):
        return tuple(self.mask if x>>j&1 else 0 for j in range(32))
    def rotr(self,a,r): return a[r:]+a[:r]
    def shr(self,a,r): return a[r:]+(0,)*r
    def xor(self,*w):
        a=w[0]
        for b in w[1:]: a=tuple(x^y for x,y in zip(a,b))
        return a
    def add(self,a,b):
        c=0;out=[]
        for x,y in zip(a,b):
            p=x^y
            out.append(p^c)
            c=(x&y)|(p&c)
        return tuple(out)
    def adds(self,*w):
        a=w[0]
        for b in w[1:]: a=self.add(a,b)
        return a
    def compress(self,state,words):
        W=list(words)
        for j in range(16,64):
            a,b=W[j-15],W[j-2]
            s0=self.xor(self.rotr(a,7),self.rotr(a,18),self.shr(a,3))
            s1=self.xor(self.rotr(b,17),self.rotr(b,19),self.shr(b,10))
            W.append(self.adds(W[j-16],s0,W[j-7],s1))
        a,b,c,d,e,f,g,h=state
        for j,k in enumerate(m.K_SHA256):
            s1=self.xor(self.rotr(e,6),self.rotr(e,11),self.rotr(e,25))
            ch=tuple(z^(x&(y^z)) for x,y,z in zip(e,f,g))
            t1=self.adds(h,s1,ch,self.const(k),W[j])
            s0=self.xor(self.rotr(a,2),self.rotr(a,13),self.rotr(a,22))
            maj=tuple((x&y)|(z&(x^y)) for x,y,z in zip(a,b,c))
            t2=self.add(s0,maj)
            a,b,c,d,e,f,g,h=self.add(t1,t2),a,b,c,self.add(d,t1),e,f,g
        return [self.add(x,y) for x,y in zip(state,(a,b,c,d,e,f,g,h))]
    def digest(self,base,nonces):
        mid=m.sha256_compress_phase_basis(m.IV_SHA256,base[:64])
        block=base[64:76]+b'\0'*4+b'\x80'+b'\0'*39+struct.pack('>Q',640)
        assert len(block)==64
        words=[self.const(w) for w in struct.unpack('>16I',block)]
        # Nonce is a little-endian field; SHA message word is big-endian.
        v=np.asarray(nonces,dtype='<u4').byteswap()
        words[3]=tuple(int.from_bytes(np.packbits(((v>>j)&1).astype(np.uint8),bitorder='little').tobytes(),'little') for j in range(32))
        inner=self.compress([self.const(w) for w in mid],words)
        outer=inner+[self.const(0x80000000)]+[self.const(0)]*6+[self.const(256)]
        return self.compress([self.const(w) for w in m.IV_SHA256],outer)
    def little_endian_planes(self,words):
        # Within each big-endian digest word, the first byte is the least significant digest byte.
        return [w[(3-byte)*8+b] for w in words for byte in range(4) for b in range(8)]
    def target(self,planes,T):
        eq=self.mask;lt=0
        for j in range(255,-1,-1):
            p=planes[j]
            if T>>j&1:
                lt |= eq & (self.mask^p)
                eq &= p
            else: eq &= self.mask^p
        return lt|eq

def main():
    base=bytes.fromhex(m.BLOCK1_HEADER_HEX)
    nonces=[m.mixed_radix_encode((u0,u1,u2,0,0,0,u6),m.BRANCH_RADICES_7B)
            for u0,u1,u2,u6 in itertools.product(range(18),range(18),range(18),range(12))]
    assert len(set(nonces))==len(nonces)
    n=len(nonces);o=Observer(n)
    t=time.perf_counter()
    dig=o.digest(base,nonces);planes=o.little_endian_planes(dig)
    translation=time.perf_counter()-t
    t=time.perf_counter()
    ref=[int.from_bytes(hashlib.sha256(hashlib.sha256(base[:76]+struct.pack('<I',nc)).digest()).digest(),'little') for nc in nonces]
    reference=time.perf_counter()-t
    # Compare every digest bit, every lane, against independent hashlib.
    for j,plane in enumerate(planes):
        expected=int.from_bytes(np.packbits(np.array([(x>>j)&1 for x in ref],dtype=np.uint8),bitorder='little').tobytes(),'little')
        assert plane==expected, f'digest plane mismatch {j}'
    results=[]
    for bits in (4,6,8,10,16,32):
        T=(1<<(256-bits))-1
        t=time.perf_counter()
        hits=o.target(planes,T)
        observer_s=time.perf_counter()-t
        ids=[i for i,v in enumerate(ref) if v<=T]
        expected=sum(1<<i for i in ids)
        assert hits==expected
        results.append(dict(target_zero_bits=bits,hits=len(ids),observer_s=observer_s,
                            sample_header_hex=(base[:76]+struct.pack('<I',nonces[ids[0]])).hex() if ids else None))
    # Canonical historical positive control uses the real block nonce.
    n1=struct.unpack('<I',base[76:])[0]
    one=Observer(1);p1=one.little_endian_planes(one.digest(base,[n1]))
    T1=0xffff<<(8*(0x1d-3))
    assert one.target(p1,T1)==1
    receipt=dict(schema='mct21.exact-collective-phase-planes.v1',header_count=n,
        compared_digest_bits=n*256,bit_errors=0,duplicate_headers=0,
        bitcoin_block1_target_positive=True,translation_s=translation,reference_s=reference,
        exact_translation_headers_per_s=n/translation,reference_headers_per_s=n/reference,
        translation_speedup_vs_hashlib=reference/translation,
        targets=results,
        notes='Exact collective bit-plane evaluation across distinct mixed-radix header indices; all Boolean interactions retained. No claimed exponential compression. CPU reference, no GPU or energy measurement.')
    (ROOT/'receipts'/'MCT21-EXACT-COLLECTIVE.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
