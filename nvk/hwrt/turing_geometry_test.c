/* Turing hardware geometry split: the encoder in encode_ttu.comp turns one logical triangle geometry into
 * ceil(triangles / 4096) hardware sub-geometries because raw triangle block 0x78 holds a 12-bit primitive and a
 * dense 16-bit hardware geometry index. The lowering adds the table's primitive_base back and returns the
 * logical geometry from the table entry. This is the host model of both halves. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct leaf {
   uint32_t geom;
   uint32_t tid;
};

struct entry {
   uint32_t geometry_id_and_flags;
   uint32_t first_leaf;
   uint32_t primitive_base;
};

struct encoded {
   uint32_t entries;
   uint32_t capacity;
   uint32_t *raw;
   struct entry *table;
};

static struct encoded encode(const struct leaf *leaves, uint32_t nleaves, uint32_t geometry_count)
{
   struct encoded out = {0};
   /* nvk_hwrt_place: geometry_count + leaf_node_count / 4096 */
   out.capacity = geometry_count + nleaves / 4096u;
   out.raw = calloc(nleaves ? nleaves : 1u, sizeof(*out.raw));
   out.table = calloc(out.capacity ? out.capacity : 1u, sizeof(*out.table));
   if (!out.raw || !out.table) {
      fprintf(stderr, "out of memory\n");
      exit(1);
   }

   /* Pre-pass, same as encode_ttu.comp. */
   uint32_t cur_geom = 0xffffffffu, cur_count = 0u, cur_sub_base = 0u;
   for (uint32_t i = 0u; i < nleaves; i++) {
      uint32_t geom = leaves[i].geom;
      if (geom != cur_geom) {
         if (cur_geom != 0xffffffffu)
            cur_sub_base += (cur_count + 4095u) / 4096u;
         cur_geom = geom;
         cur_count = 0u;
      }
      uint32_t count = leaves[i].tid + 1u;
      if (count > cur_count)
         cur_count = count;
   }
   if (cur_geom != 0xffffffffu)
      out.entries = cur_sub_base + (cur_count + 4095u) / 4096u;
   if (out.entries > out.capacity || out.entries > 0x10000u) {
      fprintf(stderr, "geometry table overflow: %u entries for capacity %u\n", out.entries, out.capacity);
      exit(1);
   }

   /* Raw blocks and table entries, same mapping as encode_ttu.comp. */
   cur_geom = 0xffffffffu; cur_count = 0u; cur_sub_base = 0u;
   for (uint32_t i = 0u; i < nleaves; i++) {
      uint32_t geom = leaves[i].geom;
      uint32_t tid = leaves[i].tid;
      if (geom != cur_geom) {
         if (cur_geom != 0xffffffffu)
            cur_sub_base += (cur_count + 4095u) / 4096u;
         cur_geom = geom;
         cur_count = 0u;
      }
      uint32_t count = tid + 1u;
      if (count > cur_count)
         cur_count = count;
      uint32_t sub = tid >> 12u;
      uint32_t hw_geom = cur_sub_base + sub;
      out.raw[i] = 0x80000000u | ((hw_geom & 0xffffu) << 12u) | (tid & 0xfffu);
      if ((tid & 0xfffu) == 0u) {
         uint32_t flags = leaves[i].geom & 1u ? 0x80000000u : 0u;
         out.table[hw_geom].geometry_id_and_flags = flags | (geom & 0xffffffu);
         out.table[hw_geom].first_leaf = i;
         out.table[hw_geom].primitive_base = sub * 4096u;
      }
   }
   return out;
}

/* The Turing lowering: parse w12, look up the hardware geometry, add primitive_base and return the logical geometry. */
static void lower(uint32_t w12, const struct entry *table,
                  uint32_t *primitive_id, uint32_t *logical_geom, uint32_t *leaf_index)
{
   uint32_t kind = w12 >> 29u;
   uint32_t pbits = 28u - (kind << 2u);
   uint32_t prim = w12 & ((1u << pbits) - 1u);
   uint32_t hw_geom = (w12 & 0x0fffffffu) >> pbits;
   const struct entry *e = &table[hw_geom];
   *primitive_id = prim + e->primitive_base;
   *logical_geom = e->geometry_id_and_flags & 0xffffffu;
   *leaf_index = e->first_leaf + prim;
}

/* Same recursion as nvk_turing_blas_complet_count / encode_ttu.comp's mode 0x40 tree. */
static uint32_t blas_complet_count(uint32_t leaves)
{
   if (leaves <= 70u)
      return 1u;
   uint32_t base = leaves / 10u, rem = leaves % 10u, n = 1u;
   for (uint32_t k = 0u; k < 10u; k++)
      n += blas_complet_count(base + (k < rem ? 1u : 0u));
   return n;
}

static void check(int cond, const char *what, const char *label, uint32_t index)
{
   if (!cond) {
      fprintf(stderr, "FAIL [%s] %s (index %u)\n", label, what, index);
      exit(1);
   }
}

static void run_case(const char *label, const uint32_t *counts, uint32_t ng)
{
   uint32_t total = 0u, expected = 0u;
   for (uint32_t g = 0u; g < ng; g++) {
      total += counts[g];
      expected += (counts[g] + 4095u) / 4096u;
   }
   struct leaf *leaves = calloc(total ? total : 1u, sizeof(*leaves));
   if (!leaves) exit(1);
   uint32_t pos = 0u;
   for (uint32_t g = 0u; g < ng; g++)
      for (uint32_t t = 0u; t < counts[g]; t++) {
         leaves[pos].geom = g;
         leaves[pos].tid = t;
         pos++;
      }
   struct encoded e = encode(leaves, total, ng);
   check(e.entries == expected, "hardware geometry count", label, e.entries);
   for (uint32_t i = 0u; i < total; i++) {
      uint32_t prim, geom, leaf;
      lower(e.raw[i], e.table, &prim, &geom, &leaf);
      check(prim == leaves[i].tid, "logical primitive", label, i);
      check(geom == leaves[i].geom, "logical geometry", label, i);
      check(leaf == i, "software leaf", label, i);
   }
   free(e.table);
   free(e.raw);
   free(leaves);
   printf("PASS %-22s triangles %5u  geometries %2u  hw geometries %2u  capacity %2u\n",
          label, total, ng, e.entries, e.capacity);
}

int main(void)
{
   const uint32_t one_1[] = {1};
   const uint32_t one_4095[] = {4095};
   const uint32_t one_4096[] = {4096};
   const uint32_t one_4097[] = {4097};
   const uint32_t one_8192[] = {8192};
   const uint32_t one_8193[] = {8193};
   const uint32_t mixed[] = {4100, 0, 3, 4097, 0, 4096};
   const uint32_t many[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
   const uint32_t exact_capacity[] = {4096, 1};
   run_case("one triangle", one_1, 1);
   run_case("4095 triangles", one_4095, 1);
   run_case("4096 triangles", one_4096, 1);
   run_case("4097 triangles", one_4097, 1);
   run_case("8192 triangles", one_8192, 1);
   run_case("8193 triangles", one_8193, 1);
   run_case("mixed with gaps", mixed, sizeof(mixed) / sizeof(mixed[0]));
   run_case("many small", many, sizeof(many) / sizeof(many[0]));
   run_case("capacity bound", exact_capacity, 2u);
   /* 8192 leaves need root + 10 + 100 + 1000 = 1111 completion nodes; the encoder's arrays hold 2048. */
   check(blas_complet_count(7000u) == 111u, "completion nodes at 7000 leaves", "tree", 7000u);
   check(blas_complet_count(8192u) == 1111u, "completion nodes at 8192 leaves", "tree", 8192u);
   check(blas_complet_count(8192u) <= 2048u, "completion tree fits encoder arrays", "tree", 8192u);
   printf("PASS completion tree    leaves  8192  nodes 1111 <= 2048\n");
   return 0;
}