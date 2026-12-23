import struct,sys
sys.path.insert(0,'/tmp/hwrt_probe')
import mkpack
def build(H,rec,origin,size,mode=0):
 b=bytearray(128); struct.pack_into('<I',b,0,mode)
 if H=='H1': struct.pack_into('<3f',b,4,*origin); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*size)
 else: struct.pack_into('<3f',b,4,*size); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*origin)
 for i in range(12):
  bw=mkpack.pack_box(mkpack.kinds[i]); ref=mkpack.refs[i]
  recb=struct.pack('<II',bw,ref) if rec=='boxref' else struct.pack('<II',ref,bw)
  b[32+8*i:40+8*i]=recb
 return b.hex()
frames=[
 ('base',(-1,-1,-1),(4,4,16)),
 ('recip',(-1,-1,-1),(0.25,0.25,0.0625)),
 ('centerhalf',(0.25,0.25,5),(10,10,10)),
 ('oorigin',(0,0,0),(10,10,10)),
 ('big',(-10,-10,-10),(20,20,40)),
 ('atray',(0.25,0.25,5),(1,1,1)),
 ('atrayz0',(0.25,0.25,0),(1,1,10)),
 ('negrecip',(1,1,1),(0.25,0.25,0.0625)),
 ('log2',(-1,-1,-1),(2,2,4)),
]
for name,o,s in frames:
 for H in ['H1','H2']:
  open(f'/tmp/hwrt_probe/frame_{name}_{H}.hex','w').write(build(H,'boxref',o,s))
