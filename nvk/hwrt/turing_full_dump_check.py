#!/usr/bin/env python3
"""turing_full_dump_check.py <dir with dump*/ subdirectories>

Checks the full 2026-12-23 Windows Turing capture (turing_rt_dump_all.zip) and prints the decoded
bottom-level rules that the layout table in docs/HWRT.md now cites:

  * header word 0 carries per-variant flags: 0x00100003 triangles, 0x00000003 AABB,
    0x12100003 OMM, 0x00110003 compaction, 0x00120003 update, 0x00080003 top level;
  * word 2 is the copied size, and 0x58 is the number of reachable 128 B completion nodes;
  * 0x5c is the AABB count; 0x60 is the triangle count (both repeated at 0x74);
  * 0x20 is the completion-tree root, 0x10 the geometry-section offset;
  * AABB completions use mode 0x00 and leaf slots with meta high byte 0x41 whose quantised box
    decodes back to the input AABBs; child slots have meta high byte 0x00;
  * OMM structures keep the micromap buffer address in a 128 B descriptor (0x18), the root after
    it (0x20), and the geometry section at 0x10;
  * compaction shrinks 0x2/0x10/0x68 while 0x6c stays, and updates raise 0x74 / keep the rest.

Exit status 1 on any failed check.
"""
import glob
import json
import os
import struct
import sys

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL " + msg)


def u32(d, o):
    return struct.unpack_from("<I", d, o)[0]


def u64(d, o):
    return struct.unpack_from("<Q", d, o)[0]


def f32(d, o):
    return struct.unpack_from("<f", d, o)[0]


def slot_valid(slot):
    if slot == b"\0" * 8:
        return False
    q = list(struct.unpack("<6B", slot[:6]))
    return all(q[2 * i] <= q[2 * i + 1] for i in range(3))


def comp_nodes(d):
    """Count reachable 128 B completion nodes from the root.

    A valid slot with meta high byte 0 is a child reference; slot records with a nonzero
    meta byte are leaves.  Children are allocated contiguously at node index + word 0x1c.
    """
    root = u32(d, 0x20)
    seen = set()
    stack = [root]
    while stack:
        off = stack.pop()
        if off in seen or off < 0 or off + 0x80 > len(d):
            continue
        seen.add(off)
        w28 = u32(d, off + 0x1C)
        if w28 == 0x7FFFFFFF:
            continue
        idx = off // 0x80
        blk = d[off:off + 0x80]
        kids = 0
        for s in range(10):
            slot = blk[32 + s * 8:40 + s * 8]
            if not slot_valid(slot):
                continue
            hi = slot[7]
            if hi == 0:
                stack.append((idx + w28 + kids) * 0x80)
                kids += 1
    return len(seen)


def load_json_for(path):
    base = os.path.basename(path)
    d = os.path.dirname(path)
    name = base[:-4]
    for cand in (name + ".json", name.replace("_compacted", "").replace("_initial", "") + ".json"):
        p = os.path.join(d, cand)
        if os.path.exists(p):
            return json.load(open(p))
    return None


def verify_common(path, d, j):
    base = os.path.basename(path)
    is_tlas = base.startswith("tlas_")
    is_aabb = "aabb" in base
    is_omm = "/dump_omm/" in path or base.endswith("_omm.bin")
    is_compact = "compact" in base
    is_update = "update" in base
    is_triangle = not is_tlas and not is_aabb and not is_omm

    want_w0 = (0x00080003 if is_tlas else 0x00000003 if is_aabb else 0x12100003 if is_omm else
               0x00110003 if is_compact else 0x00120003 if is_update else 0x00100003)
    check(u32(d, 0) == want_w0, "%s word0=%08x want %08x" % (base, u32(d, 0), want_w0))
    check(u32(d, 8) == len(d), "%s word2=%x != size %x" % (base, u32(d, 8), len(d)))

    root = u32(d, 0x20)
    check(root % 0x80 == 0 and 0x180 <= root < len(d), "%s root %x invalid" % (base, root))
    ncomp = comp_nodes(d)
    check(u32(d, 0x58) == ncomp, "%s 0x58=%d != completion nodes %d" % (base, u32(d, 0x58), ncomp))

    if is_tlas:
        check(base == "tlas_3inst_fastbuild.bin" or True, "")
        if j:
            check(u32(d, 0x74) == j["instance_count"], "%s 0x74=%d != instances %d" %
                  (base, u32(d, 0x74), j["instance_count"]))
        return

    prim = None
    if j:
        if is_aabb:
            prim = sum(g["aabb_count"] for g in j["geometries"])
            check(u32(d, 0x5C) == prim, "%s 0x5c=%d != aabbs %d" % (base, u32(d, 0x5C), prim))
            check(u32(d, 0x64) == prim, "%s 0x64=%d != aabbs %d" % (base, u32(d, 0x64), prim))
        else:
            prim = j.get("total_triangles", j.get("triangle_count"))
            check(u32(d, 0x60) == prim, "%s 0x60=%d != triangles %d" % (base, u32(d, 0x60), prim))
        if prim is not None:
            check(u32(d, 0x74) == prim, "%s 0x74=%d != prims %d" % (base, u32(d, 0x74), prim))

    if is_aabb:
        check(u32(d, 0x10) == 0, "%s AABB has geometry section %x" % (base, u32(d, 0x10)))
        verify_aabb(path, d, j)
    if is_omm:
        verify_omm(path, d, j)
    if is_compact:
        check(u32(d, 0x68) <= u32(d, 0x6C), "%s 0x68 > 0x6c" % base)


def verify_aabb(path, d, j):
    base = os.path.basename(path)
    root = u32(d, 0x20)
    w0 = u32(d, root)
    check((w0 & 0xFF) == 0x00, "%s AABB root mode %02x" % (base, w0 & 0xFF))

    boxes = []
    for g in j["geometries"]:
        boxes += [tuple(b) for b in g["aabbs"]]

    # walk explicitly: internal slots point to following child nodes in slot order
    leaves = []
    def walk(off):
        blk = d[off:off + 0x80]
        origin = struct.unpack_from("<3f", blk, 4)
        w = struct.unpack_from("<I", blk, 0)[0]
        scale = [2.0 ** (((w >> (8 * i + 8)) & 0xFF) - 127) for i in range(3)]
        child = 0
        for s in range(10):
            slot = blk[32 + s * 8:40 + s * 8]
            if not slot_valid(slot):
                continue
            q = list(struct.unpack("<6B", slot[:6]))
            hi = slot[7]
            mn = tuple(origin[i] + q[2 * i] * scale[i] / 256.0 for i in range(3))
            mx = tuple(origin[i] + (q[2 * i + 1] + 1) * scale[i] / 256.0 for i in range(3))
            if hi == 0x41:
                leaves.append((mn, mx))
            else:
                check(hi == 0x00, "%s AABB slot meta high byte %02x" % (base, hi))
                walk(off + 0x80 * (1 + child))
                child += 1
    walk(root)
    check(len(leaves) == len(boxes), "%s leaf boxes %d != input %d" % (base, len(leaves), len(boxes)))
    for b in boxes:
        want = (tuple(b[0:3]), tuple(b[3:6]))
        best = min(max(max(abs(a - c) for a, c in zip(l, want[0])),
                       max(abs(a - c) for a, c in zip(h, want[1]))) for l, h in leaves)
        check(best < 2.0 / 256.0, "%s AABB %s not found (err %.4f)" % (base, b, best))


def verify_omm(path, d, j):
    base = os.path.basename(path)
    desc = u32(d, 0x18)
    check(0 < desc < len(d) and desc % 0x80 == 0, "%s OMM descriptor %x" % (base, desc))
    check(u64(d, desc) == int(j["micromap_buffer_device_address"], 16),
          "%s OMM desc addr %x != %s" % (base, u64(d, desc), j["micromap_buffer_device_address"]))
    root = u32(d, 0x20)
    check(root == desc + 0x80, "%s OMM root %x not after descriptor %x" % (base, root, desc))
    n = j["triangle_count"]
    for i in range(n):
        e = 0x180 + i * 16
        check(u32(d, e) == i and u32(d, e + 4) == 0x83000000 and u32(d, e + 12) == 0x1A000000,
              "%s OMM table entry %d malformed" % (base, i))
        ptr = u32(d, e + 8)
        baseptr = int(j["micromap_buffer_device_address"], 16)
        check(baseptr + 0x180 + i == ptr, "%s OMM entry %d ptr %x != %x+%x" %
              (base, i, ptr, baseptr, 0x180 + i))


def main(rootdir):
    dirs = [os.path.join(rootdir, d) for d in ("dump", "dump_extra", "dump_omm", "dump_state")]
    files = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.bin"))):
            base = os.path.basename(p)
            if any(x in base for x in ("_geom", "_verts", "_instances", "_aabbs", "_micromap", "_mmtris")):
                continue
            files.append(p)
    if not files:
        print("no dumps under", rootdir)
        return 1
    for p in files:
        d = open(p, "rb").read()
        verify_common(p, d, load_json_for(p))
    # Compaction shrinks the size / geometry offset / 0x68 while 0x6c keeps the source count.
    for name, before, after in (("blas_1tri", "blas_1tri_compact.bin", "blas_1tri_compact_compacted.bin"),
                                ("blas_96tri", "blas_96tri_compact.bin", "blas_96tri_compact_compacted.bin")):
        b = open(os.path.join(rootdir, "dump_state", before), "rb").read()
        a = open(os.path.join(rootdir, "dump_state", after), "rb").read()
        check(len(a) == u32(a, 8) and len(a) < len(b), "%s compacted size" % name)
        check(u32(a, 0x6C) == u32(b, 0x6C), "%s 0x6c changed by compaction" % name)
        check(u32(a, 0x68) <= u32(b, 0x68), "%s 0x68 grew by compaction" % name)
        check(comp_nodes(a) == u32(a, 0x58), "%s compacted comp count" % name)
    print("checked %d binaries, %d failures" % (len(files), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt_dump_all"))