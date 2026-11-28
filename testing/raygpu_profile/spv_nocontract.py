"""Decorate every float add, sub, mul and dot result in a SPIR-V module NoContraction (no FMA
fusion), for testing. usage: python spv_nocontract.py in.spv out.spv"""
import struct, sys
src, dst = sys.argv[1:3]
w = list(struct.unpack('<%dI' % (len(open(src,'rb').read())//4), open(src,'rb').read()))
OPS = {129, 131, 133, 142, 143, 144, 145, 146, 148}  # FAdd FSub FMul VxS MxS VxM MxV MxM Dot
i = 5; ids = []; last_dec_end = None; insts = []
while i < len(w):
    n = w[i] >> 16; op = w[i] & 0xFFFF
    if op in (71, 72): last_dec_end = i + n
    if op in OPS: ids.append(w[i+2])
    i += n
have = set()
i = 5
while i < len(w):
    n = w[i] >> 16; op = w[i] & 0xFFFF
    if op == 71 and w[i+2] == 42: have.add(w[i+1])
    i += n
dec = []
for r in ids:
    if r not in have:
        dec += [(3 << 16) | 71, r, 42]
out = w[:last_dec_end] + dec + w[last_dec_end:]
open(dst,'wb').write(struct.pack('<%dI' % len(out), *out))
print(len(ids), "ops decorated")
