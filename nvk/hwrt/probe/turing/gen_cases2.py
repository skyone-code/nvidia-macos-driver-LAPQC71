import struct, json, itertools, sys
out=sys.argv[1]; metaout=sys.argv[2]
def pack_fields(vals, bits):
    w=0
    for i,v in enumerate(vals): w |= (v&((1<<bits)-1))<<(bits*i)
    return w
modes=[0,1,2,3,4,5,0xc,0xd,0xf]
refs=[0x3FFFFFF0,0x7FFFFFF0]
origin=(-1,-1,-1); size=(4,4,16)
lines=[]; meta=[]
def mkroot(mode,H,bw,ref,rec):
    b=bytearray(128)
    struct.pack_into('<I',b,0,mode)
    if H=='H1':
        struct.pack_into('<3f',b,4,*origin); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*size)
    else:
        struct.pack_into('<3f',b,4,*size); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*origin)
    recb = struct.pack('<II', bw, ref) if rec=='boxref' else struct.pack('<II', ref, bw)
    for i in range(12): b[32+8*i:40+8*i]=recb
    return b
for bits in [5,4]:
  maxv=(1<<bits)-1
  pats=[]
  for pat in range(64):
    vals=[maxv if (pat>>i)&1 else 0 for i in range(6)]
    pats.append((pat,pack_fields(vals,bits)))
  for H in ['H1','H2']:
   for rec in ['boxref','refbox']:
    for pat,bw0 in pats:
     for top2 in range(4):
      bw = bw0 | (top2<<30) if bits==5 else (bw0 | (top2<<30))
      for ref in refs:
       for mode in modes:
        lines.append(mkroot(mode,H,bw,ref,rec).hex())
        meta.append(dict(bits=bits,H=H,rec=rec,pat=pat,top2=top2,ref=hex(ref),mode=hex(mode)))
open(out,'w').write('\n'.join(lines)+'\n'); json.dump(meta,open(metaout,'w'))
print(len(lines))
