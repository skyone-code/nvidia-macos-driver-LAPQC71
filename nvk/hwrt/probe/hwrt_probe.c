/* hwrt_probe: builds a bottom and top level structure through the driver under test, queries a ray set through a compute
 * shader, and compares every ray with a CPU reference. Run it twice on the same scene, once with NVK_HWRT_QUERY=1 and once
 * without, through the bounded GPU runner; the two runs must give the same answers (docs/HWRT.md, P4). With --dump <dir> it also
 * writes the bottom-level structure's bytes as blas_<case>.bin for hwrt_layout_check.py.
 *
 *   glslangValidator -V --target-env vulkan1.2 hwrt_probe.comp -o hwrt_probe.spv
 *   cc -O1 -o hwrt_probe hwrt_probe.c -lm            (x86_64 on the target)
 *   NVK_HWRT_QUERY=1 ./hwrt_probe <vulkan loader dylib> hwrt_probe.spv <case> [--dump <dir>] [--geom-opaque <mask>]
 *       [--inst-flags <vk flags>] [--confirm <0|1>] [--flags <hex,hex,...>]
 *       [--tmin <f>] [--tmax <f>] [--mirror <0|1>] [--copy-blas <0|1>] [--build-flags <hex>]
 *       [--compact-query <0|1>] [--update <0|1>] [--serialize <0|1>] [--indirect <0|1>] [--host <0|1>]
 *
 * <case>: A (one triangle), nNN (NN triangles in a strip, up to 8192), big (one triangle 100 times the others plus seven
 * small), gbig (two geometries: 4097 triangles in geometry 0, eight wide triangles in geometry 1 above them), layers (two
 * overlapping layers at z=1 and z=0 for candidate/any-hit and opaque/instance flag parity), ties (two geometries with
 * identical triangles at the same distance, for non-opaque tie enumeration), mixed (triangles in geometry 0 and AABBs in
 * geometry 1 for the mixed AABB/triangle probe).
 * Exit 0 only when every ray matches. Written to compile against the Vulkan headers. */
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "FAIL %s = %d (line %d)\n", #x, r_, __LINE__); exit(2); } } while (0)

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;
static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev; static VkQueue queue; static uint32_t qfam;
static VkPhysicalDeviceMemoryProperties memprops;
#define I(n) PFN_##n n = (PFN_##n)gipa(inst, #n)
#define D(n) PFN_##n n = (PFN_##n)gdpa(dev, #n)

struct buf { VkBuffer b; VkDeviceMemory m; VkDeviceAddress addr; void *map; VkDeviceSize size; };

static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want) return i;
   fprintf(stderr, "FAIL no memory type\n"); exit(2);
}

static struct buf mkbuf(VkDeviceSize size, VkBufferUsageFlags usage)
{
   D(vkCreateBuffer); D(vkGetBufferMemoryRequirements); D(vkAllocateMemory); D(vkBindBufferMemory); D(vkMapMemory); D(vkGetBufferDeviceAddress);
   struct buf r = { .size = size };
   VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE };
   CK(vkCreateBuffer(dev, &bi, NULL, &r.b));
   VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
   VkMemoryAllocateFlagsInfo fi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
   VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi, mr.size,
                               memtype(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
   CK(vkAllocateMemory(dev, &ai, NULL, &r.m)); CK(vkBindBufferMemory(dev, r.b, r.m, 0));
   CK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
   VkBufferDeviceAddressInfo da = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, r.b };
   r.addr = vkGetBufferDeviceAddress(dev, &da);
   return r;
}

/* ---- the scene and the CPU reference ------------------------------------------------------------------------------- */
#define MAX_GEOMS 65540
static float *tris[MAX_GEOMS];
static int ntri[MAX_GEOMS];
static float *aabbs[MAX_GEOMS];
static int naabb[MAX_GEOMS];
static int geom_is_aabb[MAX_GEOMS];
static int ngeom;

static float *alloc_geom(int g, int n)
{
   tris[g] = calloc((size_t)n * 9, sizeof(float));
   if (!tris[g]) { fprintf(stderr, "out of memory\n"); exit(2); }
   ntri[g] = n;
   geom_is_aabb[g] = 0;
   return tris[g];
}

static float *alloc_aabb(int g, int n)
{
   aabbs[g] = calloc((size_t)n * 6, sizeof(float));
   if (!aabbs[g]) { fprintf(stderr, "out of memory\n"); exit(2); }
   naabb[g] = n;
   geom_is_aabb[g] = 1;
   return aabbs[g];
}

static void scene(const char *c)
{
   if (!strcmp(c, "A")) { float *t = alloc_geom(0, 1); float v[9] = { 0, 0, 0, 1, 0, 0, 0, 1, 0 }; memcpy(t, v, sizeof v); ngeom = 1; }
   else if (!strcmp(c, "big")) {
      float *t = alloc_geom(0, 8); ngeom = 1;
      for (int i = 0; i < 8; i++) { float s = i == 0 ? 100.f : 1.f, x = i * 3.f; float v[9] = { x, 0, 0, x + s, 0, 0, x, s, 0 }; memcpy(t + 9 * i, v, sizeof v); }
   } else if (!strcmp(c, "gbig")) {
      ngeom = 2;
      float *a = alloc_geom(0, 4097);
      for (int i = 0; i < ntri[0]; i++) { float x = 2.f * i; float v[9] = { x, 0, 0, x + 1, 0, 0, x, 1, 0 }; memcpy(a + 9 * i, v, sizeof v); }
      float *b = alloc_geom(1, 8);
      for (int i = 0; i < ntri[1]; i++) {
         float x0 = 1025.f * i, x1 = x0 + 1025.f;
         float v[9] = { x0, 1.2f, 0, x1, 1.2f, 0, x0, 2.2f, 0 };
         memcpy(b + 9 * i, v, sizeof v);
      }
   } else if (!strcmp(c, "layers")) {
      ngeom = 2;
      float *a = alloc_geom(0, 1); float v0[9] = { 0, 0, 1, 1, 0, 1, 0, 1, 1 }; memcpy(a, v0, sizeof v0);
      float *b = alloc_geom(1, 1); float v1[9] = { 0, 0, 0, 1, 0, 0, 0, 1, 0 }; memcpy(b, v1, sizeof v1);
   } else if (!strcmp(c, "ties")) {
      ngeom = 2;
      float v[9] = { 0, 0, 0, 1, 0, 0, 0, 1, 0 };
      memcpy(alloc_geom(0, 1), v, sizeof v);
      memcpy(alloc_geom(1, 1), v, sizeof v);
   } else if (!strcmp(c, "mixed")) {
      ngeom = 2;
      float *t = alloc_geom(0, 2);
      float v[18] = { 0, 0, 0, 1, 0, 0, 0, 1, 0,
                      2, 0, 0, 3, 0, 0, 2, 1, 0 };
      memcpy(t, v, sizeof v);
      float *b = alloc_aabb(1, 4);
      float boxes[24] = { 0.2f, 0.2f, -1.0f, 0.8f, 0.8f, 1.0f,
                          2.2f, 0.2f, 0.1f, 2.8f, 0.8f, 0.5f,
                          5.0f, 0.0f, -1.0f, 5.5f, 1.0f, 2.0f,
                          0.3f, 0.3f, 1.0f, 0.7f, 0.7f, 2.0f };
      memcpy(b, boxes, sizeof boxes);
   } else if (c[0] == 'n') {
      int n = atoi(c + 1); if (n < 1 || n > 8192) { fprintf(stderr, "case n1..n8192\n"); exit(2); }
      float *t = alloc_geom(0, n); ngeom = 1;
      for (int i = 0; i < n; i++) { float x = 2.f * i; float v[9] = { x, 0, 0, x + 1, 0, 0, x, 1, 0 }; memcpy(t + 9 * i, v, sizeof v); }
   } else if (!strncmp(c, "many", 4)) {
      int n = atoi(c + 4); if (n < 1 || n > 65539) { fprintf(stderr, "case many1..many65539\n"); exit(2); }
      float *t = alloc_geom(0, 1); float v[9] = { 0, 0, 0, 1, 0, 0, 0, 1, 0 }; memcpy(t, v, sizeof v);
      ngeom = n;
   } else { fprintf(stderr, "unknown case %s\n", c); exit(2); }
}

/* Moller-Trumbore over every geometry, sorted near to far, then the NVK hybrid ray-query rules: flag culling, effective
 * opacity (geometry opaque, instance force flags, ray force flags), CullOpaque/CullNoOpaque, and candidate counting. With
 * confirm=1 the nearest non-opaque candidate is confirmed; with confirm=0 every non-opaque candidate is rejected. An
 * opaque hit is committed immediately and ends traversal. Flags: opaque 0x01, no-opaque 0x02, terminate 0x04, cull back
 * 0x10, cull front 0x20, cull opaque 0x40, cull no-opaque 0x80, skip triangles 0x100; instance flags match Vulkan. */
#define MAX_REF_HITS 16384
struct ref_isect { float t; uint32_t prim, geom; int front; uint32_t type; };
struct ref_result { int hit; float t; uint32_t prim, geom, candidates, type; int front; };
static struct ref_isect ref_hits[MAX_REF_HITS];
/* Hits at the nearest distance; a BVH may return any of them when several primitives tie on t. */
static struct ref_isect ref_alt[64];
static int ref_nalt;

static int ref_isect_cmp(const void *a, const void *b)
{
   const struct ref_isect *x = a, *y = b;
   if (x->t < y->t) return -1;
   if (x->t > y->t) return 1;
   if (x->geom != y->geom) return x->geom < y->geom ? -1 : 1;
   if (x->prim != y->prim) return x->prim < y->prim ? -1 : 1;
   return 0;
}

static struct ref_result ref_hit(const float *o, const float *d, float tmin, float tmax, uint32_t flags,
                                uint32_t geom_opaque_mask, uint32_t inst_flags, uint32_t confirm, int mirror)
{
   struct ref_result r = {0};
   if (flags & 0x100u) return r;
   int nh = 0;
   for (int g = 0; g < ngeom; g++) {
      float oo[3] = { o[0], o[1], o[2] }, dd[3] = { d[0], d[1], d[2] };
      if (mirror) { oo[0] = -oo[0]; dd[0] = -dd[0]; }
      if (geom_is_aabb[g]) {
         for (int i = 0; i < naabb[g]; i++) {
            const float *b = aabbs[g] + 6 * i;
            float t0 = -INFINITY, t1 = INFINITY;
            int ok = 1;
            for (int k = 0; k < 3; k++) {
               if (dd[k] == 0.f) { if (oo[k] < b[k] || oo[k] > b[3 + k]) { ok = 0; break; } }
               else {
                  float ta = (b[k] - oo[k]) / dd[k], tb = (b[3 + k] - oo[k]) / dd[k];
                  if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; }
                  if (ta > t0) t0 = ta;
                  if (tb < t1) t1 = tb;
                  if (t0 > t1) { ok = 0; break; }
               }
            }
            if (!ok || t1 < tmin || t0 > tmax) continue;
            float t = fmaxf(t0, tmin);
            if (nh < MAX_REF_HITS) ref_hits[nh++] = (struct ref_isect){ t, (uint32_t)i, (uint32_t)g, 0, 2 };
         }
         continue;
      }
      for (int i = 0; i < ntri[g]; i++) {
         const float *v = tris[g] + 9 * i;
         /* Vulkan determines facing in object space: transform the ray into object space (the mirror transform is its
          * own inverse), leaving the triangle winding untouched. */
         float e1[3], e2[3], p[3], s[3], q[3];
         for (int k = 0; k < 3; k++) { e1[k] = v[3 + k] - v[k]; e2[k] = v[6 + k] - v[k]; s[k] = oo[k] - v[k]; }
         p[0] = dd[1] * e2[2] - dd[2] * e2[1]; p[1] = dd[2] * e2[0] - dd[0] * e2[2]; p[2] = dd[0] * e2[1] - dd[1] * e2[0];
         float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
         if (det == 0.f) continue;
         float inv = 1.f / det, u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
         if (u < 0 || u > 1) continue;
         q[0] = s[1] * e1[2] - s[2] * e1[1]; q[1] = s[2] * e1[0] - s[0] * e1[2]; q[2] = s[0] * e1[1] - s[1] * e1[0];
         float w = (dd[0] * q[0] + dd[1] * q[1] + dd[2] * q[2]) * inv;
         if (w < 0 || u + w > 1) continue;
         float t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
         if (t < tmin || t > tmax) continue;
         if (nh < MAX_REF_HITS) ref_hits[nh++] = (struct ref_isect){ t, (uint32_t)i, (uint32_t)g, det > 0.f, 1 };
      }
   }
   if (nh > 1) qsort(ref_hits, (size_t)nh, sizeof ref_hits[0], ref_isect_cmp);
   ref_nalt = 0;
   for (int k = 0; k < nh; k++) {
      struct ref_isect h = ref_hits[k];
      int front = h.type == 1 ? h.front : 0;
      if (h.type == 1 && (inst_flags & 0x2u)) front = !front; /* VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR */
      if (h.type == 1 && !(inst_flags & 0x1u)) { /* VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR */
         if (front && (flags & 0x20u)) continue;
         if (!front && (flags & 0x10u)) continue;
      }
      int opaque = ((geom_opaque_mask >> h.geom) & 1u) != 0;
      if (inst_flags & 0x8u) opaque = 0; /* FORCE_NO_OPAQUE */
      if (inst_flags & 0x4u) opaque = 1; /* FORCE_OPAQUE */
      if (flags & 0x01u) opaque = 1;
      if (flags & 0x02u) opaque = 0;     /* NoOpaque overrides Opaque, as in nvk_build_hit_is_opaque */
      if (opaque && (flags & 0x40u)) continue;
      if (!opaque && (flags & 0x80u)) continue;
      if (!opaque) r.candidates++;
      if (opaque || confirm) {
         r.hit = 1; r.t = h.t; r.prim = h.prim; r.geom = h.geom; r.type = h.type; r.front = front;
         ref_nalt = 0;
         for (int k2 = k; k2 < nh && ref_nalt < 64; k2++) {
            if (ref_hits[k2].t != h.t) break;
            ref_alt[ref_nalt++] = ref_hits[k2];
         }
         return r;
      }
   }
   return r;
}

int main(int argc, char **argv)
{
   if (argc < 4) {
      fprintf(stderr, "usage: hwrt_probe <vulkan loader> <spv> <case> [--dump <dir>] [--geom-opaque <mask>] [--inst-flags <vk flags>] [--confirm <0|1>] [--flags <hex,hex,...>] [--tmin <f>] [--tmax <f>] [--mirror <0|1>] [--copy-blas <0|1>]\n");
      return 2;
   }
   const char *dumpdir = NULL;
   uint32_t geom_opaque_mask = ~0u, inst_flags = 0, confirm = 1;
   float tmin = 0.f, tmax = 100.f;
   int mirror = 0, copy_blas = 0, compact_query = 0, update = 0, serialize = 0, indirect = 0, host = 0;
   uint32_t build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
   uint32_t flagsets[16] = { 0x01, 0x01 | 0x10, 0x01 | 0x20, 0x02 };
   int nflag_sets = 4;
   for (int i = 4; i < argc; i++) {
      if (!strcmp(argv[i], "--dump") && i + 1 < argc) dumpdir = argv[++i];
      else if (!strcmp(argv[i], "--geom-opaque") && i + 1 < argc) geom_opaque_mask = (uint32_t)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--inst-flags") && i + 1 < argc) inst_flags = (uint32_t)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--confirm") && i + 1 < argc) confirm = (uint32_t)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--tmin") && i + 1 < argc) tmin = strtof(argv[++i], NULL);
      else if (!strcmp(argv[i], "--tmax") && i + 1 < argc) tmax = strtof(argv[++i], NULL);
      else if (!strcmp(argv[i], "--mirror") && i + 1 < argc) mirror = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--copy-blas") && i + 1 < argc) copy_blas = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--build-flags") && i + 1 < argc) build_flags = (uint32_t)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--compact-query") && i + 1 < argc) compact_query = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--update") && i + 1 < argc) update = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--serialize") && i + 1 < argc) serialize = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--indirect") && i + 1 < argc) indirect = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--flags") && i + 1 < argc) {
         char *arg = argv[++i]; nflag_sets = 0;
         for (char *tok = strtok(arg, ","); tok && nflag_sets < 16; tok = strtok(NULL, ","))
            flagsets[nflag_sets++] = (uint32_t)strtoul(tok, NULL, 0);
         if (!nflag_sets) { fprintf(stderr, "empty --flags\n"); return 2; }
      } else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
   }
   scene(argv[3]);
   int total = 0, total_aabb = 0; for (int g = 0; g < ngeom; g++) { total += ntri[g]; total_aabb += naabb[g]; }
   if (total + total_aabb > MAX_REF_HITS) { fprintf(stderr, "scene too large for reference\n"); return 2; }
   void *h = dlopen(argv[1], RTLD_NOW); if (!h) { fprintf(stderr, "FAIL dlopen %s: %s\n", argv[1], dlerror()); return 2; }
   gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
   PFN_vkCreateInstance cre = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
   VkApplicationInfo ap = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "hwrt_probe", 1, "none", 0, VK_API_VERSION_1_3 };
   VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &ap };
   CK(cre(&ici, NULL, &inst));
   I(vkEnumeratePhysicalDevices); I(vkGetPhysicalDeviceMemoryProperties); I(vkGetPhysicalDeviceQueueFamilyProperties); I(vkCreateDevice);
   uint32_t n = 1; VkResult er = vkEnumeratePhysicalDevices(inst, &n, &pd);
   if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || n == 0) { fprintf(stderr, "FAIL no physical device (%d)\n", er); return 2; }
   vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
   uint32_t nq = 8; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
   for (qfam = 0; qfam < nq && !(qp[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT); qfam++) {}
   float prio = 1.f;
   VkDeviceQueueCreateInfo qi = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfam, 1, &prio };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, NULL, VK_TRUE };
   asf.accelerationStructureIndirectBuild = VK_TRUE;
   asf.accelerationStructureHostCommands = VK_TRUE;
   VkPhysicalDeviceRayQueryFeaturesKHR rqf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &asf, VK_TRUE };
   VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &rqf };
   f12.bufferDeviceAddress = VK_TRUE;
   const char *ext[] = { "VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations" };
   VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12, 0, 1, &qi, 0, NULL, 3, ext };
   CK(vkCreateDevice(pd, &dci, NULL, &dev));
   gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
   D(vkGetDeviceQueue); D(vkCreateCommandPool); D(vkAllocateCommandBuffers); D(vkBeginCommandBuffer); D(vkEndCommandBuffer); D(vkQueueSubmit);
   D(vkQueueWaitIdle); D(vkCreateAccelerationStructureKHR); D(vkGetAccelerationStructureBuildSizesKHR); D(vkCmdBuildAccelerationStructuresKHR);
   D(vkGetAccelerationStructureDeviceAddressKHR); D(vkCreateShaderModule); D(vkCreateDescriptorSetLayout); D(vkCreatePipelineLayout);
   D(vkCreateComputePipelines); D(vkCreateDescriptorPool); D(vkAllocateDescriptorSets); D(vkUpdateDescriptorSets); D(vkCmdBindPipeline);
   D(vkCmdBindDescriptorSets); D(vkCmdPushConstants); D(vkCmdDispatch); D(vkCreateQueryPool); D(vkGetQueryPoolResults);
   D(vkCmdWriteAccelerationStructuresPropertiesKHR); D(vkCmdCopyAccelerationStructureKHR);
   D(vkCmdCopyAccelerationStructureToMemoryKHR); D(vkCmdCopyMemoryToAccelerationStructureKHR);
   D(vkCmdBuildAccelerationStructuresIndirectKHR); D(vkBuildAccelerationStructuresKHR);
   D(vkWriteAccelerationStructuresPropertiesKHR); D(vkCopyAccelerationStructureKHR);
   D(vkCopyAccelerationStructureToMemoryKHR); D(vkCopyMemoryToAccelerationStructureKHR);
   vkGetDeviceQueue(dev, qfam, 0, &queue);
   VkCommandPool pool; VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam };
   CK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   VkCommandBuffer cb; VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
   CK(vkAllocateCommandBuffers(dev, &cai, &cb));

#define SUBMIT(body) do { VkCommandBufferBeginInfo bi_ = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }; \
   CK(vkBeginCommandBuffer(cb, &bi_)); body; CK(vkEndCommandBuffer(cb)); \
   VkSubmitInfo si_ = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb }; CK(vkQueueSubmit(queue, 1, &si_, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(queue)); } while (0)

   /* bottom level: one vertex buffer holds all triangle geometries concatenated, plus one AABB buffer. */
   struct buf vb = mkbuf(sizeof(float) * 9 * (total > 0 ? total : 1), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   float *vmap = vb.map; uint32_t voff = 0;
   struct buf ab = { .size = 0 };
   float *amap = NULL; uint32_t aoff = 0;
   if (total_aabb > 0) {
      ab = mkbuf(24 * (VkDeviceSize)total_aabb, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
      amap = ab.map;
   }
   static VkAccelerationStructureGeometryKHR gs[MAX_GEOMS];
   static uint32_t cnt[MAX_GEOMS];
   for (int g = 0; g < ngeom; g++) {
      memset(&gs[g], 0, sizeof gs[g]);
      gs[g].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      gs[g].flags = ((geom_opaque_mask >> g) & 1u) ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
      if (geom_is_aabb[g]) {
         memcpy(amap + (size_t)aoff * 6, aabbs[g], sizeof(float) * 6 * naabb[g]);
         gs[g].geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
         gs[g].geometry.aabbs = (VkAccelerationStructureGeometryAabbsDataKHR){
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR, NULL,
            { ab.addr + (VkDeviceAddress)aoff * 24 }, 24 };
         cnt[g] = (uint32_t)naabb[g];
         aoff += (uint32_t)naabb[g];
      } else if (ntri[g] > 0) {
         memcpy(vmap + (size_t)voff * 3, tris[g], sizeof(float) * 9 * ntri[g]);
         gs[g].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
         gs[g].geometry.triangles = (VkAccelerationStructureGeometryTrianglesDataKHR){
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR, NULL,
            VK_FORMAT_R32G32B32_SFLOAT, { vb.addr + (VkDeviceAddress)voff * 12 }, 12,
            (uint32_t)(3 * ntri[g] - 1), VK_INDEX_TYPE_NONE_KHR };
         cnt[g] = (uint32_t)ntri[g];
         voff += (uint32_t)(3 * ntri[g]);
      } else {
         gs[g].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
         gs[g].geometry.triangles = (VkAccelerationStructureGeometryTrianglesDataKHR){
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR, NULL,
            VK_FORMAT_R32G32B32_SFLOAT, { vb.addr + (VkDeviceAddress)voff * 12 }, 12,
            0, VK_INDEX_TYPE_NONE_KHR };
         cnt[g] = 0;
      }
   }
   if (compact_query)
      build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
   if (update)
      build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   int mixed_scene = !strcmp(argv[3], "mixed");
   /* The runtime generates one leaf node size per BLAS, so a single BLAS cannot mix triangles and AABBs: the mixed
    * scene instances a triangle BLAS (geometry 0) and an AABB BLAS (geometry 1) in one top level. */
   uint32_t bgi_geoms = mixed_scene ? 1 : (uint32_t)ngeom;
   VkAccelerationStructureBuildGeometryInfoKHR bgi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, NULL,
      VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, (VkBuildAccelerationStructureFlagsKHR)build_flags,
      VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, VK_NULL_HANDLE, VK_NULL_HANDLE, bgi_geoms, gs };
   VkAccelerationStructureBuildSizesInfoKHR sz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
   vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, cnt, &sz);
   struct buf bstore = mkbuf(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   struct buf bscratch = mkbuf(sz.buildScratchSize + 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkAccelerationStructureKHR blas, tlas;
   VkAccelerationStructureCreateInfoKHR ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0, bstore.b, 0, sz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
   CK(vkCreateAccelerationStructureKHR(dev, &ci, NULL, &blas));
   bgi.dstAccelerationStructure = blas; bgi.scratchData.deviceAddress = (bscratch.addr + 255) & ~255ull;
   static VkAccelerationStructureBuildRangeInfoKHR ranges[MAX_GEOMS];
   static const VkAccelerationStructureBuildRangeInfoKHR *pr[MAX_GEOMS];
   for (int g = 0; g < ngeom; g++) { ranges[g] = (VkAccelerationStructureBuildRangeInfoKHR){ cnt[g], 0, 0, 0 }; pr[g] = &ranges[g]; }
   if (indirect) {
      struct buf ir = mkbuf((VkDeviceSize)ngeom * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
      memset(ir.map, 0, (size_t)ngeom * 32);
      for (int g = 0; g < ngeom; g++) memcpy((char *)ir.map + (size_t)g * 32, &ranges[g], sizeof(ranges[g]));
      VkDeviceAddress iaddr = ir.addr;
      uint32_t istride = 32;
      const uint32_t *maxp[1] = { cnt };
      SUBMIT(vkCmdBuildAccelerationStructuresIndirectKHR(cb, 1, &bgi, &iaddr, &istride, maxp));
      printf("indirect BLAS build (stride %u)\n", istride);
   } else if (host) {
      CK(vkBuildAccelerationStructuresKHR(dev, VK_NULL_HANDLE, 1, &bgi, pr));
      struct buf hstore = mkbuf(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
      VkAccelerationStructureCreateInfoKHR hci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0,
         hstore.b, 0, sz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
      VkAccelerationStructureKHR hblas; CK(vkCreateAccelerationStructureKHR(dev, &hci, NULL, &hblas));
      VkCopyAccelerationStructureInfoKHR hcopy = { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR, NULL,
         blas, hblas, VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR };
      CK(vkCopyAccelerationStructureKHR(dev, VK_NULL_HANDLE, &hcopy));
      uint64_t hprop = 0;
      CK(vkWriteAccelerationStructuresPropertiesKHR(dev, 1, &hblas,
             VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, sizeof hprop, &hprop, sizeof hprop));
      printf("host build/copy/write-properties: clone %llu, compacted %llu\n",
             (unsigned long long)sz.accelerationStructureSize, (unsigned long long)hprop);
      blas = hblas;
      bstore = hstore;
   } else {
      SUBMIT(vkCmdBuildAccelerationStructuresKHR(cb, 1, &bgi, pr));
   }
   if (update) {
      /* Move one vertex, update the CPU reference and the device vertex buffer together, then run MODE_UPDATE in place. */
      tris[0][2] += 0.25f;
      vmap[2] += 0.25f;
      bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
      bgi.srcAccelerationStructure = blas;
      bgi.dstAccelerationStructure = blas;
      if (host)
         CK(vkBuildAccelerationStructuresKHR(dev, VK_NULL_HANDLE, 1, &bgi, pr));
      else
         SUBMIT(vkCmdBuildAccelerationStructuresKHR(cb, 1, &bgi, pr));
      printf("updated BLAS in place (vertex z shifted +0.25)\n");
   }
   if (compact_query) {
      VkQueryPoolCreateInfo qci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0,
         VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, 1, 0 };
      VkQueryPool qp; CK(vkCreateQueryPool(dev, &qci, NULL, &qp));
      VkAccelerationStructureKHR as_one = blas;
      SUBMIT(vkCmdWriteAccelerationStructuresPropertiesKHR(cb, 1, &as_one,
             VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qp, 0));
      uint64_t compact_size = 0;
      CK(vkGetQueryPoolResults(dev, qp, 0, 1, sizeof compact_size, &compact_size, sizeof compact_size,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      printf("compacted size query: %llu (source %llu)\n", (unsigned long long)compact_size,
             (unsigned long long)sz.accelerationStructureSize);
      if (compact_size == 0 || compact_size > sz.accelerationStructureSize) {
         fprintf(stderr, "FAIL compacted size %llu invalid\n", (unsigned long long)compact_size);
         return 1;
      }
      struct buf cstore = mkbuf(compact_size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
      VkAccelerationStructureCreateInfoKHR cci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0,
         cstore.b, 0, compact_size, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
      VkAccelerationStructureKHR cblas; CK(vkCreateAccelerationStructureKHR(dev, &cci, NULL, &cblas));
      VkCopyAccelerationStructureInfoKHR copy = { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR, NULL,
         blas, cblas, VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR };
      SUBMIT(vkCmdCopyAccelerationStructureKHR(cb, &copy));
      blas = cblas;
      bstore = cstore;
      sz.accelerationStructureSize = compact_size;
   }
   if (serialize) {
      struct ser_hdr { uint8_t uuid[16], compat[16]; uint64_t serialization_size, deserialization_size, instance_count; };
      VkQueryPoolCreateInfo qci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0,
         VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, 1, 0 };
      VkQueryPool qp; CK(vkCreateQueryPool(dev, &qci, NULL, &qp));
      VkAccelerationStructureKHR as_one = blas;
      SUBMIT(vkCmdWriteAccelerationStructuresPropertiesKHR(cb, 1, &as_one,
             VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, qp, 0));
      uint64_t ser_size = 0;
      CK(vkGetQueryPoolResults(dev, qp, 0, 1, sizeof ser_size, &ser_size, sizeof ser_size,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (ser_size < sizeof(struct ser_hdr)) {
         fprintf(stderr, "FAIL serialization size %llu invalid\n", (unsigned long long)ser_size);
         return 1;
      }
      struct buf sbuf = mkbuf(ser_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
      VkCopyAccelerationStructureToMemoryInfoKHR s2m = { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR, NULL,
         blas, { sbuf.addr }, VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR };
      SUBMIT(vkCmdCopyAccelerationStructureToMemoryKHR(cb, &s2m));
      struct ser_hdr *hdr = (struct ser_hdr *)sbuf.map;
      printf("serialization size query: %llu (header says %llu/%llu)\n",
             (unsigned long long)ser_size, (unsigned long long)hdr->serialization_size,
             (unsigned long long)hdr->deserialization_size);
      if (hdr->serialization_size != ser_size || hdr->deserialization_size == 0 ||
          hdr->deserialization_size + sizeof(struct ser_hdr) != ser_size) {
         fprintf(stderr, "FAIL serialization header sizes\n");
         return 1;
      }
      struct buf dstore = mkbuf(hdr->deserialization_size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
      VkAccelerationStructureCreateInfoKHR dci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0,
         dstore.b, 0, hdr->deserialization_size, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
      VkAccelerationStructureKHR dblas; CK(vkCreateAccelerationStructureKHR(dev, &dci, NULL, &dblas));
      VkCopyMemoryToAccelerationStructureInfoKHR m2a = { VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR, NULL,
         { sbuf.addr }, dblas, VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR };
      SUBMIT(vkCmdCopyMemoryToAccelerationStructureKHR(cb, &m2a));
      blas = dblas;
      bstore = dstore;
      sz.accelerationStructureSize = hdr->deserialization_size;
      printf("serialized BLAS round-trip: %llu -> %llu bytes\n", (unsigned long long)ser_size,
             (unsigned long long)sz.accelerationStructureSize);
   }
   VkAccelerationStructureKHR blas2 = VK_NULL_HANDLE;
   VkDeviceAddress blas2_addr = 0;
   if (mixed_scene) {
      VkAccelerationStructureBuildGeometryInfoKHR b2 = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, NULL,
         VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, (VkBuildAccelerationStructureFlagsKHR)build_flags,
         VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &gs[1] };
      uint32_t c2[1] = { cnt[1] };
      VkAccelerationStructureBuildSizesInfoKHR s2 = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
      vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b2, c2, &s2);
      struct buf st2 = mkbuf(s2.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
      struct buf sc2 = mkbuf(s2.buildScratchSize + 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
      VkAccelerationStructureCreateInfoKHR c2ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0, st2.b, 0, s2.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
      CK(vkCreateAccelerationStructureKHR(dev, &c2ci, NULL, &blas2));
      VkAccelerationStructureBuildRangeInfoKHR r2 = { cnt[1], 0, 0, 0 }; const VkAccelerationStructureBuildRangeInfoKHR *pr2 = &r2;
      b2.dstAccelerationStructure = blas2; b2.scratchData.deviceAddress = (sc2.addr + 255) & ~255ull;
      SUBMIT(vkCmdBuildAccelerationStructuresKHR(cb, 1, &b2, &pr2));
      VkAccelerationStructureDeviceAddressInfoKHR d2 = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, NULL, blas2 };
      blas2_addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &d2);
   }
   VkAccelerationStructureDeviceAddressInfoKHR dai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, NULL, blas };
   VkDeviceAddress blas_addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
   if (dumpdir) {
      char path[1024]; snprintf(path, sizeof path, "%s/blas_%s.bin", dumpdir, argv[3]);
      FILE *f = fopen(path, "wb"); if (f) { fwrite(bstore.map, 1, sz.accelerationStructureSize, f); fclose(f); printf("dumped %llu bytes to %s\n", (unsigned long long)sz.accelerationStructureSize, path); }
   }
   if (copy_blas) {
      struct buf bcopy = mkbuf(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
      memcpy(bcopy.map, bstore.map, sz.accelerationStructureSize);
      memset(bstore.map, 0, sz.accelerationStructureSize); /* stale source must not be touched if the copy is self-contained */
      VkAccelerationStructureCreateInfoKHR ci2 = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0, bcopy.b, 0, sz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
      VkAccelerationStructureKHR blas2; CK(vkCreateAccelerationStructureKHR(dev, &ci2, NULL, &blas2));
      VkAccelerationStructureDeviceAddressInfoKHR dai2 = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, NULL, blas2 };
      blas_addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai2);
      printf("copied BLAS to new address %llx (old bytes cleared)\n", (unsigned long long)blas_addr);
   }

   /* top level: one identity instance, plus a second one over the AABB BLAS for the mixed scene */
   struct buf ib = mkbuf(sizeof(VkAccelerationStructureInstanceKHR) * 2, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   VkAccelerationStructureInstanceKHR in = { .transform = { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } } }, .instanceCustomIndex = 0, .mask = 0xff,
                                             .instanceShaderBindingTableRecordOffset = 0, .flags = (VkGeometryInstanceFlagsKHR)inst_flags, .accelerationStructureReference = blas_addr };
   if (mirror) in.transform.matrix[0][0] = -1.f;
   memcpy(ib.map, &in, sizeof in);
   const uint32_t ninst = mixed_scene ? 2 : 1;
   if (mixed_scene) {
      VkAccelerationStructureInstanceKHR in2 = in;
      in2.accelerationStructureReference = blas2_addr;
      memcpy((char *)ib.map + sizeof in, &in2, sizeof in2);
   }
   VkAccelerationStructureGeometryKHR tg = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
   tg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
   tg.geometry.instances = (VkAccelerationStructureGeometryInstancesDataKHR){ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR, NULL, VK_FALSE, { ib.addr } };
   VkAccelerationStructureBuildGeometryInfoKHR tbi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, NULL,
      VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, (VkBuildAccelerationStructureFlagsKHR)build_flags, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &tg };
   uint32_t one = ninst; VkAccelerationStructureBuildSizesInfoKHR tsz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
   vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbi, &one, &tsz);
   struct buf tstore = mkbuf(tsz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   struct buf tscratch = mkbuf(tsz.buildScratchSize + 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkAccelerationStructureCreateInfoKHR tci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0, tstore.b, 0, tsz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR };
   CK(vkCreateAccelerationStructureKHR(dev, &tci, NULL, &tlas));
   tbi.dstAccelerationStructure = tlas; tbi.scratchData.deviceAddress = (tscratch.addr + 255) & ~255ull;
   VkAccelerationStructureBuildRangeInfoKHR trange = { ninst, 0, 0, 0 }; const VkAccelerationStructureBuildRangeInfoKHR *tpr = &trange;
   SUBMIT(vkCmdBuildAccelerationStructuresKHR(cb, 1, &tbi, &tpr));

   /* rays: a grid straight down onto the strip, plus oblique rays; each ray set is run under four flag settings */
   enum { NR = 256 };
   struct buf rb = mkbuf(NR * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), ob = mkbuf(NR * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   float (*rays)[8] = rb.map; uint32_t seed = 7;
   for (int i = 0; i < NR; i++) {
      seed = seed * 1664525u + 1013904223u; float fx = (seed >> 8 & 0xffff) / 65535.f;
      seed = seed * 1664525u + 1013904223u; float fy = (seed >> 8 & 0xffff) / 65535.f;
      int layers = !strcmp(argv[3], "layers");
      int mixed = !strcmp(argv[3], "mixed");
      float xspan = layers ? 1.5f : mixed ? 6.0f : 2.f * ntri[0] + 1.f;
      float yspan = layers ? 1.5f : mixed ? 2.5f : ngeom > 1 ? 2.8f : 1.4f;
      float x = fx * xspan - 0.5f, y = fy * yspan - 0.2f;
      /* deterministic rays at the split boundary and the second geometry, independent of the random grid.
       * y=0.25 keeps x=2*idx+0.5 strictly inside the triangle (y=0.5 was exactly on its diagonal edge, where
       * watertight edge rules may reject one side of a shared edge). */
      if (i < 8 && ntri[0] > 4096) {
         int idx = i == 0 ? 0 : i == 1 ? 4095 : i == 2 ? 4096 : i == 3 ? 4097 : ntri[0] - 1;
         x = 2.f * idx + 0.5f; y = 0.25f;
      } else if (i >= 8 && i < 12 && !strcmp(argv[3], "gbig")) {
         x = (float)(i - 8) * 1025.f + 400.f; y = 1.7f;
      }
      float side = (i & 1) ? -1.f : 1.f;                         /* from above and from below: both faces */
      float ox = x + (i % 4 == 3 ? 0.3f : 0.f);
      float org[3] = { ox, y, 5.f * side }, dir[3] = { x - ox, 0.f, -5.f * side };
      for (int k = 0; k < 3; k++) { rays[i][k] = org[k]; rays[i][4 + k] = dir[k]; }
      rays[i][3] = tmin; rays[i][7] = tmax;
   }
   FILE *sf = fopen(argv[2], "rb"); if (!sf) { fprintf(stderr, "FAIL open %s\n", argv[2]); return 2; }
   fseek(sf, 0, SEEK_END); long sl = ftell(sf); fseek(sf, 0, SEEK_SET); uint32_t *code = malloc((size_t)sl); if (fread(code, 1, (size_t)sl, sf) != (size_t)sl) return 2; fclose(sf);
   VkShaderModule sm; VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)sl, code };
   CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
   VkDescriptorSetLayoutBinding bind[3] = {
      { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT },
      { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT } };
   VkDescriptorSetLayout dsl; VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, bind };
   CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
   VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
   VkPipelineLayout pl; VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr };
   CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
   VkPipeline pipe; VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
      { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main" }, pl };
   CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe));
   VkDescriptorPoolSize ps[3] = { { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 } };
   VkDescriptorPool dp; VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 2, ps };
   CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
   VkDescriptorSet ds; VkDescriptorSetAllocateInfo dsi = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dsl };
   CK(vkAllocateDescriptorSets(dev, &dsi, &ds));
   VkWriteDescriptorSetAccelerationStructureKHR wa = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, NULL, 1, &tlas };
   VkDescriptorBufferInfo rbi = { rb.b, 0, VK_WHOLE_SIZE }, obi = { ob.b, 0, VK_WHOLE_SIZE };
   VkWriteDescriptorSet w[3] = {
      { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &wa, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
      { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &rbi },
      { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &obi } };
   vkUpdateDescriptorSets(dev, 3, w, 0, NULL);

   int bad = 0, hits = 0;
   for (int fs = 0; fs < nflag_sets; fs++) {
      uint32_t pc[4] = { flagsets[fs], 0xff, NR, confirm };
      memset(ob.map, 0, NR * 16);
      SUBMIT(vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
             vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc); vkCmdDispatch(cb, NR / 64, 1, 1));
      uint32_t (*o)[4] = ob.map; int badf = 0;
      for (int i = 0; i < NR; i++) {
         struct ref_result rr = ref_hit(rays[i], rays[i] + 4, tmin, tmax, flagsets[fs], geom_opaque_mask, inst_flags, confirm, mirror);
         int gh = o[i][0] != 0xffffffffu; float gt; memcpy(&gt, &o[i][0], 4);
         uint32_t gprim = o[i][1] & 0xffffu, gcand = o[i][1] >> 16;
         uint32_t gtype = o[i][3] & 0xffu;
         /* Each instance references its own BLAS, so geometry indices are BLAS-local (0 for both mixed BLASes). */
         uint32_t dev_geom = o[i][3] >> 16;
         uint32_t exp_geom = mixed_scene ? 0 : rr.geom;
         uint32_t exp_inst = mixed_scene && rr.geom == 1 ? 1 : 0;
         int prim_ok = gprim == rr.prim && (mixed_scene || dev_geom == rr.geom);
         for (int k2 = 0; !prim_ok && k2 < ref_nalt; k2++)
            if (ref_alt[k2].prim == gprim && ref_alt[k2].type == rr.type &&
                (mixed_scene || dev_geom == ref_alt[k2].geom)) {
               prim_ok = 1;
               if (!mixed_scene) exp_geom = ref_alt[k2].geom;
            }
         /* A confirmed hit at a distance shared by several primitives may confirm any of them, so the candidate count
          * is allowed to include the other tied primitives walked before it. */
         int cand_ok = rr.candidates == gcand || (rr.hit && confirm && ref_nalt > 1 &&
              gcand >= rr.candidates && gcand <= rr.candidates + ref_nalt - 1);
         int ok = rr.hit == gh && cand_ok && (!rr.hit ||
                  (fabsf(gt - rr.t) <= 4e-6f * fmaxf(1.f, fabsf(rr.t)) && prim_ok &&
                   (o[i][3] >> 16) == exp_geom && o[i][2] == exp_inst && gtype == rr.type &&
                   (rr.type != 1 || (int)((o[i][3] >> 8) & 1) == rr.front)));
         hits += rr.hit; badf += !ok;
         if (!ok && badf <= 3) printf("  ray %d: reference %s t=%g prim=%u geom=%u type=%u front=%d cand=%u, device %s t=%g prim=%u geom=%u type=%u front=%u cand=%u\n",
                                      i, rr.hit ? "hit" : "miss", rr.t, rr.prim, rr.geom, rr.type, rr.front, rr.candidates,
                                      gh ? "hit" : "miss", gt, gprim, o[i][3] >> 16, gtype, (o[i][3] >> 8) & 1, gcand);
      }
      printf("%s flags=0x%03x: %d of %d rays differ\n", badf ? "FAIL" : "ok  ", flagsets[fs], badf, NR);
      bad += badf;
   }
   printf("%s case %s (%d geometries, %d triangles, %d AABBs), geom-opaque=0x%x inst-flags=0x%x confirm=%u tmin=%g tmax=%g mirror=%d copy-blas=%d compact-query=%d update=%d serialize=%d indirect=%d host=%d build-flags=0x%x, NVK_HWRT_QUERY=%s, %d reference hits over %d flag sets\n",
          bad ? "FAIL" : "PASS", argv[3], ngeom, total, total_aabb, geom_opaque_mask, inst_flags, confirm, tmin, tmax, mirror, copy_blas, compact_query, update, serialize, indirect, host, build_flags,
          getenv("NVK_HWRT_QUERY") ? getenv("NVK_HWRT_QUERY") : "unset", hits, nflag_sets);
   return bad != 0;
}
