import struct,sys
def pack_fields(vals,bits):
    w=0
    for i,v in enumerate(vals): w|=(v&((1<<bits)-1))<<(bits*i)
    return w
def pack_box(kind):
    if kind=='u_full_lo3hi3': vals=[0,0,0,31,31,31]; return pack_fields(vals,5)
    if kind=='u_full_pairs': vals=[0,31,0,31,0,31]; return pack_fields(vals,5)
    if kind=='s_full_lo3hi3': vals=[16,16,16,15,15,15]; return pack_fields(vals,5)
    if kind=='s_full_pairs': vals=[16,15,16,15,16,15]; return pack_fields(vals,5)
    if kind=='s_small_lo3hi3': vals=[31,31,31,0,0,0]; return pack_fields(vals,5)
    if kind=='s_small_pairs': vals=[31,0,31,0,31,0]; return pack_fields(vals,5)
    if kind=='u_half_lo3hi3': vals=[0,0,0,15,15,15]; return pack_fields(vals,5)
    if kind=='s_neg_lo3hi3': vals=[16,16,16,0,0,0]; return pack_fields(vals,5)
    if kind=='u_full_lo3hi3_t1': return pack_fields([0,0,0,31,31,31],5)|(1<<30)
    if kind=='u_full_lo3hi3_t2': return pack_fields([0,0,0,31,31,31],5)|(2<<30)
    if kind=='u_full_lo3hi3_t3': return pack_fields([0,0,0,31,31,31],5)|(3<<30)
    if kind=='u_full4_lo3hi3': return pack_fields([0,0,0,15,15,15],4)
kinds=['u_full_lo3hi3','u_full_pairs','s_full_lo3hi3','s_full_pairs','s_small_lo3hi3','s_small_pairs','u_half_lo3hi3','s_neg_lo3hi3','u_full_lo3hi3_t1','u_full_lo3hi3_t2','u_full_lo3hi3_t3','u_full4_lo3hi3']
refs=[0x3FFFFFF0,0x3FFFFFF1,0x3FFFFFF2,0x3FFFFFF3,0x7FFFFFF0,0x7FFFFFF1,0x7FFFFFF2,0x7FFFFFF3,0xBFFFFFF0,0xFFFFFFF0,0xFFFFFFF2,0x1FFFFFF0]
origin=(-1,-1,-1); size=(4,4,16)
def mk(mode,H,rec,order=0):
    b=bytearray(128); struct.pack_into('<I',b,0,mode)
    if H=='H1': struct.pack_into('<3f',b,4,*origin); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*size)
    else: struct.pack_into('<3f',b,4,*size); struct.pack_into('<I',b,16,0x3fffff00); struct.pack_into('<3f',b,20,*origin)
    for i in range(12):
        bw=pack_box(kinds[i]); ref=refs[i]
        recb=struct.pack('<II',bw,ref) if rec=='boxref' else struct.pack('<II',ref,bw)
        b[32+8*i:40+8*i]=recb
    return b.hex()
if __name__=='__main__':
    H=sys.argv[1]; rec=sys.argv[2]
    print(mk(0,H,rec))
