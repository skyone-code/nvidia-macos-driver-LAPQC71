import struct, json, itertools, sys
out=sys.argv[1]; metaout=sys.argv[2]
def packbits(vals, bits):
    w=0
    for i,v in enumerate(vals): w |= (v&((1<<bits)-1))<<(bits*i)
    return w
def boxword(enc, top2=0, low2=0):
    if enc.startswith('5'):
        qmin,qmax,bits=0,31,5
    else:
        qmin,qmax,bits=0,15,4
    if enc.endswith('lo3hi3'):
        vals=[qmin,qmin,qmin,qmax,qmax,qmax]
    else:
        vals=[qmin,qmax,qmin,qmax,qmin,qmax]
    w=packbits(vals,bits)
    if enc.startswith('5'):
        w = (w & ~0xC0000000) | (top2<<30)
    else:
        # for 4-bit, leave bits24..29 available? use top2 at 30
        pass
    w = (w & ~3) | low2
    return w
def mkroot(mode, H, origin, size, bw, ref, rec):
    b=bytearray(128)
    struct.pack_into('<I',b,0,mode)
    if H=='H1':
        struct.pack_into('<3f',b,4,*origin); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*size)
    else:
        struct.pack_into('<3f',b,4,*size); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*origin)
    recb = struct.pack('<II', bw, ref) if rec=='boxref' else struct.pack('<II', ref, bw)
    for i in range(12): b[32+8*i:40+8*i]=recb
    return b
modes=[0,1,2,3,4,5,6,8,0xc,0xd,0xf]
refs=[0x3FFFFFF0,0x7FFFFFF0,0xBFFFFFF0,0xFFFFFFF0,0x3FFFFFF2]
origin=(-1,-1,-1); size=(4,4,16)
lines=[]; meta=[]
for H in ['H1','H2']:
 for bo in ['5lo3hi3','5pairs','4lo3hi3','4pairs']:
  for top2 in range(4):
   for low2 in range(4):
    bw=boxword(bo,top2,low2)
    for rec in ['boxref','refbox']:
     for ref in refs:
      for mode in modes:
       lines.append(mkroot(mode,H,origin,size,bw,ref,rec).hex())
       meta.append(dict(H=H,bo=bo,top2=top2,low2=low2,rec=rec,ref=hex(ref),mode=hex(mode)))
open(out,'w').write('\n'.join(lines)+'\n')
json.dump(meta,open(metaout,'w'))
print(len(lines))
