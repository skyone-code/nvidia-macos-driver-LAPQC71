/* fake_aabb_probe: copies a Windows vendor AABB BLAS dump into an NVK acceleration-structure
 * buffer (no encoder), builds a one-instance TLAS over it, and prints the candidate fields the
 * SM75 TTU query path returns for a few fixed rays. Used to measure the AABB result protocol.
 *
 *   cc -O1 -arch x86_64 -mmacosx-version-min=15.0 -I<repo>/deps/Vulkan-Headers-main/include -o fake_aabb_probe fake_aabb_probe.c
 *   NVK_HWRT_QUERY=1 ./fake_aabb_probe <loader> fake_aabb_probe.spv <vendor_blas.bin>
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "FAIL %s = %d (line %d)\n", #x, r_, __LINE__); exit(2); } } while (0)

static PFN_vkGetInstanceProcAddr gipa; static PFN_vkGetDeviceProcAddr gdpa;
static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev; static VkQueue queue; static uint32_t qfam;
static VkPhysicalDeviceMemoryProperties memprops;
#define I(n) PFN_##n n = (PFN_##n)gipa(inst, #n)
#define D(n) PFN_##n n = (PFN_##n)gdpa(dev, #n)
struct buf { VkBuffer b; VkDeviceMemory m; VkDeviceAddress addr; void *map; VkDeviceSize size; };
static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
   for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want) return i;
   fprintf(stderr, "FAIL no memory type\n"); exit(2);
}
static struct buf mkbuf(VkDeviceSize size, VkBufferUsageFlags usage) {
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

int main(int argc, char **argv) {
   if (argc < 4) { fprintf(stderr, "usage: fake_aabb_probe <loader> <spv> <vendor_aabb_blas.bin> [ray_count]\n"); return 2; }
   FILE *vf = fopen(argv[3], "rb"); if (!vf) { fprintf(stderr, "open %s\n", argv[3]); return 2; }
   fseek(vf, 0, SEEK_END); long vsize = ftell(vf); fseek(vf, 0, SEEK_SET);
   unsigned char *vblas = calloc(1, (size_t)vsize); if (fread(vblas, 1, (size_t)vsize, vf) != (size_t)vsize) return 2; fclose(vf);

   void *h = dlopen(argv[1], RTLD_NOW); if (!h) { fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror()); return 2; }
   gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
   PFN_vkCreateInstance cre = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
   VkApplicationInfo ap = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "fake_aabb_probe", 1, "none", 0, VK_API_VERSION_1_3 };
   VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &ap };
   CK(cre(&ici, NULL, &inst));
   I(vkEnumeratePhysicalDevices); I(vkGetPhysicalDeviceMemoryProperties); I(vkGetPhysicalDeviceQueueFamilyProperties); I(vkCreateDevice);
   uint32_t n = 1; CK(vkEnumeratePhysicalDevices(inst, &n, &pd));
   vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
   uint32_t nq = 8; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
   for (qfam = 0; qfam < nq && !(qp[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT); qfam++) {}
   float prio = 1.f;
   VkDeviceQueueCreateInfo qi = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfam, 1, &prio };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, NULL, VK_TRUE };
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
   D(vkCmdBindDescriptorSets); D(vkCmdPushConstants); D(vkCmdDispatch);
   vkGetDeviceQueue(dev, qfam, 0, &queue);
   VkCommandPool pool; VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam };
   CK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   VkCommandBuffer cb; VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
   CK(vkAllocateCommandBuffers(dev, &cai, &cb));
#define SUBMIT(body) do { VkCommandBufferBeginInfo bi_ = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }; \
   CK(vkBeginCommandBuffer(cb, &bi_)); body; CK(vkEndCommandBuffer(cb)); \
   VkSubmitInfo si_ = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb }; CK(vkQueueSubmit(queue, 1, &si_, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(queue)); } while (0)

   /* Ask the driver for a large AABB BLAS so the backed buffer is comfortably larger than our fake payload. */
   VkAccelerationStructureGeometryKHR dummy = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
   dummy.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
   dummy.geometry.aabbs = (VkAccelerationStructureGeometryAabbsDataKHR){
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR, NULL, { 0 }, 24 };
   uint32_t bigcnt = 1024;
   VkAccelerationStructureBuildGeometryInfoKHR dbgi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, NULL,
      VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &dummy };
   VkAccelerationStructureBuildSizesInfoKHR sz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
   vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &dbgi, &bigcnt, &sz);
   printf("driver AABB BLAS size for 1024 prims: %llu bytes\n", (unsigned long long)sz.accelerationStructureSize);
   VkDeviceSize store_size = sz.accelerationStructureSize > (16u << 20) ? sz.accelerationStructureSize : (16u << 20);
   struct buf bstore = mkbuf(store_size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   VkAccelerationStructureCreateInfoKHR bci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0, bstore.b, 0,
      sz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR };
   VkAccelerationStructureKHR blas; CK(vkCreateAccelerationStructureKHR(dev, &bci, NULL, &blas));
   VkAccelerationStructureDeviceAddressInfoKHR dai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, NULL, blas };
   VkDeviceAddress blas_addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
   printf("fake BLAS VA=%llx size=%llu\n", (unsigned long long)blas_addr, (unsigned long long)sz.accelerationStructureSize);

   const uint32_t hw_off = 0x1000, hw_struct = hw_off + 0x100u;
   const uint32_t table_rel = 0x100u + (uint32_t)vsize; /* relative to appendix, 16-aligned below */
   uint32_t table_rel_a = (table_rel + 15u) & ~15u;
   unsigned char *base = bstore.map;
   memset(base + hw_off, 0, 64);
   uint32_t *app = (uint32_t *)(base + hw_off);
   app[0] = 0x54525748u; app[1] = 1u; app[2] = (uint32_t)vsize;
   app[3] = table_rel_a; app[4] = 4096u; app[5] = 0u; app[6] = 0u; app[7] = 0u;
   memcpy(base + hw_struct, vblas, (size_t)vsize);
   /* leave the 4096-entry geometry table zero: one non-opaque geometry 0 for every lookup */
   float *hdr_f = (float *)base;
   uint32_t *hdr_sw = (uint32_t *)base;
   memset(base, 0, 64);
   /* software root bounds are what the TLAS build reads to size the instance box */
   hdr_f[0] = -1.f; hdr_f[1] = -1.f; hdr_f[2] = -1.f;
   hdr_f[3] = 9.f;  hdr_f[4] = 9.f;  hdr_f[5] = 2.f;
   hdr_sw[11] = hw_off; /* struct nvk_bvh_header.hw_offset at byte 44 */
   printf("fake payload: vendor %ld bytes at rel 0x%x, table rel 0x%x\n", vsize, hw_struct, hw_off + table_rel_a);

   /* one-instance TLAS over the fake BLAS */
   uint32_t extra_flag = argc > 4 ? (uint32_t)strtoul(argv[4], NULL, 16) : 0u;
   uint32_t extra_flag3 = argc > 5 ? (uint32_t)strtoul(argv[5], NULL, 16) : 0u;
   struct buf ib = mkbuf(sizeof(VkAccelerationStructureInstanceKHR), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   VkAccelerationStructureInstanceKHR in = { .transform = { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } } }, .instanceCustomIndex = 0, .mask = 0xff,
                                             .instanceShaderBindingTableRecordOffset = 0, .flags = 0, .accelerationStructureReference = blas_addr };
   memcpy(ib.map, &in, sizeof in);
   VkAccelerationStructureGeometryKHR tg = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
   tg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
   tg.geometry.instances = (VkAccelerationStructureGeometryInstancesDataKHR){ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR, NULL, VK_FALSE, { ib.addr } };
   VkAccelerationStructureBuildGeometryInfoKHR tbi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, NULL,
      VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &tg };
   uint32_t one = 1; VkAccelerationStructureBuildSizesInfoKHR tsz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
   vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbi, &one, &tsz);
   struct buf tstore = mkbuf(tsz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   struct buf tscratch = mkbuf(tsz.buildScratchSize + 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkAccelerationStructureCreateInfoKHR tci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, NULL, 0, tstore.b, 0, tsz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR };
   VkAccelerationStructureKHR tlas; CK(vkCreateAccelerationStructureKHR(dev, &tci, NULL, &tlas));
   tbi.dstAccelerationStructure = tlas; tbi.scratchData.deviceAddress = (tscratch.addr + 255) & ~255ull;
   VkAccelerationStructureBuildRangeInfoKHR trange = { 1, 0, 0, 0 }; const VkAccelerationStructureBuildRangeInfoKHR *tpr = &trange;
   SUBMIT(vkCmdBuildAccelerationStructuresKHR(cb, 1, &tbi, &tpr));
   if (extra_flag || extra_flag3) {
      uint32_t thw = *(uint32_t *)((char *)tstore.map + 44);
      uint32_t *ileaf = (uint32_t *)((char *)tstore.map + thw + 0x100 + 0x80);
      ileaf[0] |= extra_flag;
      ileaf[3] |= extra_flag3;
      printf("patched tlas instance leaf flags: %08x %08x root=%08x,%08x\n", ileaf[0], ileaf[1], ileaf[2], ileaf[3]);
   }
   { FILE *df = fopen("/tmp/tlas_fake.bin", "wb"); if (df) { fwrite(tstore.map, 1, tstore.size, df); fclose(df); } }
   {
      uint32_t *tw = (uint32_t *)tstore.map;
      printf("tlas bytes=%llu first16=%08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
             (unsigned long long)tstore.size, tw[0],tw[1],tw[2],tw[3],tw[4],tw[5],tw[6],tw[7],tw[8],tw[9],tw[10],tw[11],tw[12],tw[13],tw[14],tw[15]);
      for (VkDeviceSize off = 0; off + 8 <= tstore.size; off += 4) {
         uint32_t v = *(uint32_t *)((char *)tstore.map + off);
         if (v == 0x10001500u || v == 0x1500u) printf("found root-like %08x at tlas+0x%llx\n", v, (unsigned long long)off);
      }
   }

   enum { NR = 13 };
   struct buf rb = mkbuf(NR * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), ob = mkbuf(NR * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   float (*rays)[8] = rb.map;
   struct { float o[3], d[3]; } rs[NR] = {
      { {-1.f, 0.5f, 0.5f}, {1.f, 0.f, 0.f} },      /* hits box0 at x=0..1 */
      { {-1.f, 2.5f, 0.5f}, {1.f, 0.f, 0.f} },      /* hits box4 */
      { {-1.f, 4.5f, 0.5f}, {1.f, 0.f, 0.f} },      /* hits box8 */
      { {-1.f, 6.5f, 0.5f}, {1.f, 0.f, 0.f} },      /* hits box12 */
      { {0.5f, 10.f, 0.5f}, {1.f, 0.f, 0.f} },      /* misses everything */
      { {-1.f, 1.5f, 0.5f}, {1.f, 0.f, 0.f} },      /* between rows, misses */
      { {-1.f, 0.5f, 2.f}, {1.f, 0.f, 0.f} },       /* above boxes (z=2), misses */
      { {5.f, 0.5f, 0.5f}, {0.f, 1.f, 0.f} },       /* hits box2 (x4..5,y0..1) from below */
      { {0.5f, 0.5f, 0.5f}, {1.f, 0.f, 0.f} },      /* starts inside box */
      { {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f} },         /* starts at box corner / node origin */
      { {0.5f, 0.5f, -2.f}, {0.f, 0.f, 1.f} },      /* approaches along +z */
      { {-1.f, -1.f, 0.5f}, {1.f, 1.f, 0.f} },      /* diagonal through box */
      { {0.2f, 0.2f, -1.f}, {0.f, 0.f, 1.f} },      /* hits z=0 triangle */
   };
   for (int i = 0; i < NR; i++) {
      memcpy(rays[i], rs[i].o, 12); rays[i][3] = 0.f;
      memcpy(rays[i] + 4, rs[i].d, 12); rays[i][7] = 100.f;
   }
   if (argc > 6 && !strcmp(argv[6], "direct")) {
      char lo[32], hi[32];
      snprintf(lo, sizeof lo, "0x%llx", (unsigned long long)(blas_addr + hw_struct + 0x400u));
      snprintf(hi, sizeof hi, "0x%x", (uint32_t)((blas_addr + hw_struct + 0x400u) >> 32) | 0x14000000u);
      setenv("NVK_HWRT_DIRECT_ROOT_LO", lo, 1);
      if (!getenv("NVK_HWRT_DIRECT_ROOT_HI")) setenv("NVK_HWRT_DIRECT_ROOT_HI", hi, 1);
      snprintf(hi, sizeof hi, "%s", getenv("NVK_HWRT_DIRECT_ROOT_HI"));
      printf("direct BLAS root query: lo=%s hi=%s\n", lo, hi);
   }
   FILE *sf = fopen(argv[2], "rb"); if (!sf) { fprintf(stderr, "open %s\n", argv[2]); return 2; }
   fseek(sf, 0, SEEK_END); long sl = ftell(sf); fseek(sf, 0, SEEK_SET); uint32_t *code = malloc((size_t)sl);
   if (fread(code, 1, (size_t)sl, sf) != (size_t)sl) return 2; fclose(sf);
   VkShaderModule sm; VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)sl, code };
   CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
   VkDescriptorSetLayoutBinding bind[3] = {
      { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT },
      { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT } };
   VkDescriptorSetLayout dsl; VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, bind };
   CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
   VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 };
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

   uint32_t pc = NR;
   memset(ob.map, 0, NR * 32);
   SUBMIT(vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
          vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pc); vkCmdDispatch(cb, 1, 1, 1));
   uint32_t (*o)[4] = ob.map;
   for (int i = 0; i < NR; i++) {
      printf("ray %d: type=%u tbits=%08x prim=%u geom=%u bary=%08x,%08x inst=%u cand=%u front=%u comm=%u\n",
             i, o[2*i][0], o[2*i][1], o[2*i][2], o[2*i][3], o[2*i+1][0], o[2*i+1][1],
             o[2*i+1][2] & 0xffffu, o[2*i+1][3] >> 24, o[2*i+1][3] & 1u, (o[2*i+1][3] >> 8) & 0xffu);
   }
   return 0;
}
