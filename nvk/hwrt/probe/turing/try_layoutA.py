import os, struct, subprocess, itertools, time
BASE='/tmp/hwrt_probe'
env0=dict(os.environ)
env0.update(dict(MESA_SHADER_CACHE_DISABLE='true', VK_DRIVER_FILES='/tmp/nvk_test/nvk_icd.json', NVK_HWRT_QUERY='1', NVK_HWRT_TTU_SM75_FULL='1'))
cmd=[BASE+'/poke_probe','/Library/GPUBundles/nvmtl/libvulkan.1.dylib',BASE+'/hwrt_probe.spv','A']
def u32(b,o): return struct.unpack_from('<I',b,o)[0]
def f32(b,o): return struct.unpack_from('<f',b,o)[0]
def pack5(order, qmin=0, qmax=31):
    # 6 fields 5 bits each, 30 bits
    if order=='lo3hi3': vals=[qmin,qmin,qmin,qmax,qmax,qmax]
    else: vals=[qmin,qmax,qmin,qmax,qmin,qmax]  # pairs x,y,z
    w=0
    for i,v in enumerate(vals): w |= (v&31)<<(5*i)
    return w
def mkroot(mode, origin, size, boxword, ref, order='boxref', extra_hi=0):
    b=bytearray(128)
    struct.pack_into('<I',b,0,mode)
    struct.pack_into('<3f',b,4,*origin)
    struct.pack_into('<I',b,16,0)
    struct.pack_into('<3f',b,20,*size)
    rec=struct.pack('<II', boxword, ref) if order=='boxref' else struct.pack('<II', ref, boxword)
    for i in range(12): b[32+8*i:40+8*i]=rec
    return bytes(b)
modes=[0,1,2,3,4,5,6,7,8,0xa,0xc,0xd,0xf,0x10,0x20,0x40,0x80,0xff,0x100,0x1000,0x10000,0x01000000,0x10000000,0x0d000000,0x000d0000,0xffffffff]
origins=[(0,0,0),(-1,-1,-1),(0,0,-1)]
sizes=[(1,1,1),(2,2,2),(3,3,12),(100,100,100)]
st=time.time(); n=0; found=[]
for bo in ['lo3hi3','pairs']:
  for ro in ['boxref','refbox']:
    for mode in modes:
      for origin,size in zip(origins,sizes):
        bw=pack5(bo,0,31)
        root=mkroot(mode,origin,size,bw,0x40000000,ro)
        e=dict(env0); e['POKE_HEX']=root.hex(); e['POKE_OFF']='0'
        try:
          p=subprocess.run(cmd,env=e,capture_output=True,text=True,timeout=10)
          out=p.stdout+p.stderr; n+=1
          if 'MMU fault' in out or 'HIT' in out or 't_bits=0x' in out and 't_bits=0xffffffff' not in out:
            print('CAND',bo,ro,hex(mode),origin,size, 'rc',p.returncode)
            print('\n'.join([l for l in out.splitlines() if 'fault' in l.lower() or 'out:' in l or 'root_map' in l]))
            found.append((bo,ro,mode,origin,size,out)); raise SystemExit
        except subprocess.TimeoutExpired:
          print('TIMEOUT',bo,ro,hex(mode),origin,size)
print('done',n,'in',time.time()-st,'found',len(found))
