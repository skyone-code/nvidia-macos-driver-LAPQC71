; ModuleID = '/Users/skyone/nvidia-macos/driver-repo/tools-sm75/libprobe/cutlass_probe.cu'
source_filename = "/Users/skyone/nvidia-macos/driver-repo/tools-sm75/libprobe/cutlass_probe.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: readwrite)
define dso_local void @_Z20cutlass_device_probePKfPfi(ptr nocapture noundef readonly %0, ptr nocapture noundef writeonly %1, i32 noundef %2) local_unnamed_addr #0 {
  %4 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %5 = shl nuw nsw i32 %4, 2
  %6 = zext nneg i32 %5 to i64
  %7 = getelementptr inbounds float, ptr %0, i64 %6
  %8 = load i32, ptr %7, align 4, !tbaa !8
  %9 = or disjoint i32 %5, 1
  %10 = zext nneg i32 %9 to i64
  %11 = getelementptr inbounds float, ptr %0, i64 %10
  %12 = load i32, ptr %11, align 4, !tbaa !8
  %13 = or disjoint i32 %5, 2
  %14 = zext nneg i32 %13 to i64
  %15 = getelementptr inbounds float, ptr %0, i64 %14
  %16 = load i32, ptr %15, align 4, !tbaa !8
  %17 = or disjoint i32 %5, 3
  %18 = zext nneg i32 %17 to i64
  %19 = getelementptr inbounds float, ptr %0, i64 %18
  %20 = load i32, ptr %19, align 4, !tbaa !8
  %21 = lshr i32 %8, 16
  %22 = and i32 %21, 32768
  %23 = lshr i32 %8, 23
  %24 = and i32 %23, 255
  %25 = and i32 %8, 8388607
  %26 = icmp eq i32 %24, 255
  br i1 %26, label %27, label %32

27:                                               ; preds = %3
  %28 = icmp eq i32 %25, 0
  %29 = select i1 %28, i32 0, i32 512
  %30 = or disjoint i32 %22, %29
  %31 = or disjoint i32 %30, 31744
  br label %82

32:                                               ; preds = %3
  %33 = add nsw i32 %24, -112
  %34 = icmp ult i32 %24, 113
  br i1 %34, label %35, label %57

35:                                               ; preds = %32
  %36 = icmp ult i32 %24, 102
  br i1 %36, label %82, label %37

37:                                               ; preds = %35
  %38 = or disjoint i32 %25, 8388608
  %39 = sub nuw nsw i32 126, %24
  %40 = lshr i32 %38, %39
  %41 = shl nsw i32 -1, %39
  %42 = xor i32 %41, -1
  %43 = and i32 %38, %42
  %44 = sub nuw nsw i32 125, %24
  %45 = shl nuw nsw i32 1, %44
  %46 = icmp ugt i32 %43, %45
  br i1 %46, label %52, label %47

47:                                               ; preds = %37
  %48 = icmp ne i32 %43, %45
  %49 = and i32 %40, 1
  %50 = icmp eq i32 %49, 0
  %51 = select i1 %48, i1 true, i1 %50
  br i1 %51, label %54, label %52

52:                                               ; preds = %47, %37
  %53 = add nuw nsw i32 %40, 1
  br label %54

54:                                               ; preds = %52, %47
  %55 = phi i32 [ %53, %52 ], [ %40, %47 ]
  %56 = or i32 %55, %22
  br label %82

57:                                               ; preds = %32
  %58 = icmp ugt i32 %24, 142
  br i1 %58, label %59, label %61

59:                                               ; preds = %57
  %60 = or disjoint i32 %22, 31744
  br label %82

61:                                               ; preds = %57
  %62 = shl nuw nsw i32 %33, 10
  %63 = lshr i32 %25, 13
  %64 = and i32 %8, 8191
  %65 = icmp ugt i32 %64, 4096
  %66 = and i32 %8, 16383
  %67 = icmp eq i32 %66, 12288
  %68 = or i1 %65, %67
  br i1 %68, label %69, label %77

69:                                               ; preds = %61
  %70 = add nuw nsw i32 %63, 1
  %71 = icmp eq i32 %70, 1024
  br i1 %71, label %72, label %77

72:                                               ; preds = %69
  %73 = add nuw nsw i32 %62, 1024
  %74 = icmp ugt i32 %33, 29
  br i1 %74, label %75, label %77

75:                                               ; preds = %72
  %76 = or disjoint i32 %22, 31744
  br label %82

77:                                               ; preds = %61, %72, %69
  %78 = phi i32 [ %73, %72 ], [ %62, %69 ], [ %62, %61 ]
  %79 = phi i32 [ 0, %72 ], [ %70, %69 ], [ %63, %61 ]
  %80 = or i32 %78, %79
  %81 = or i32 %80, %22
  br label %82

82:                                               ; preds = %35, %27, %54, %59, %75, %77
  %83 = phi i32 [ %31, %27 ], [ %56, %54 ], [ %60, %59 ], [ %76, %75 ], [ %81, %77 ], [ %22, %35 ]
  %84 = lshr i32 %12, 16
  %85 = and i32 %84, 32768
  %86 = lshr i32 %12, 23
  %87 = and i32 %86, 255
  %88 = and i32 %12, 8388607
  %89 = icmp eq i32 %87, 255
  br i1 %89, label %90, label %95

90:                                               ; preds = %82
  %91 = icmp eq i32 %88, 0
  %92 = select i1 %91, i32 0, i32 512
  %93 = or disjoint i32 %85, %92
  %94 = or disjoint i32 %93, 31744
  br label %145

95:                                               ; preds = %82
  %96 = add nsw i32 %87, -112
  %97 = icmp ult i32 %87, 113
  br i1 %97, label %98, label %120

98:                                               ; preds = %95
  %99 = icmp ult i32 %87, 102
  br i1 %99, label %145, label %100

100:                                              ; preds = %98
  %101 = or disjoint i32 %88, 8388608
  %102 = sub nuw nsw i32 126, %87
  %103 = lshr i32 %101, %102
  %104 = shl nsw i32 -1, %102
  %105 = xor i32 %104, -1
  %106 = and i32 %101, %105
  %107 = sub nuw nsw i32 125, %87
  %108 = shl nuw nsw i32 1, %107
  %109 = icmp ugt i32 %106, %108
  br i1 %109, label %115, label %110

110:                                              ; preds = %100
  %111 = icmp ne i32 %106, %108
  %112 = and i32 %103, 1
  %113 = icmp eq i32 %112, 0
  %114 = select i1 %111, i1 true, i1 %113
  br i1 %114, label %117, label %115

115:                                              ; preds = %110, %100
  %116 = add nuw nsw i32 %103, 1
  br label %117

117:                                              ; preds = %115, %110
  %118 = phi i32 [ %116, %115 ], [ %103, %110 ]
  %119 = or i32 %118, %85
  br label %145

120:                                              ; preds = %95
  %121 = icmp ugt i32 %87, 142
  br i1 %121, label %122, label %124

122:                                              ; preds = %120
  %123 = or disjoint i32 %85, 31744
  br label %145

124:                                              ; preds = %120
  %125 = shl nuw nsw i32 %96, 10
  %126 = lshr i32 %88, 13
  %127 = and i32 %12, 8191
  %128 = icmp ugt i32 %127, 4096
  %129 = and i32 %12, 16383
  %130 = icmp eq i32 %129, 12288
  %131 = or i1 %128, %130
  br i1 %131, label %132, label %140

132:                                              ; preds = %124
  %133 = add nuw nsw i32 %126, 1
  %134 = icmp eq i32 %133, 1024
  br i1 %134, label %135, label %140

135:                                              ; preds = %132
  %136 = add nuw nsw i32 %125, 1024
  %137 = icmp ugt i32 %96, 29
  br i1 %137, label %138, label %140

138:                                              ; preds = %135
  %139 = or disjoint i32 %85, 31744
  br label %145

140:                                              ; preds = %124, %135, %132
  %141 = phi i32 [ %136, %135 ], [ %125, %132 ], [ %125, %124 ]
  %142 = phi i32 [ 0, %135 ], [ %133, %132 ], [ %126, %124 ]
  %143 = or i32 %141, %142
  %144 = or i32 %143, %85
  br label %145

145:                                              ; preds = %98, %90, %117, %122, %138, %140
  %146 = phi i32 [ %94, %90 ], [ %119, %117 ], [ %123, %122 ], [ %139, %138 ], [ %144, %140 ], [ %85, %98 ]
  %147 = shl nuw i32 %146, 16
  %148 = lshr i32 %16, 16
  %149 = and i32 %148, 32768
  %150 = lshr i32 %16, 23
  %151 = and i32 %150, 255
  %152 = and i32 %16, 8388607
  %153 = icmp eq i32 %151, 255
  br i1 %153, label %204, label %154

154:                                              ; preds = %145
  %155 = add nsw i32 %151, -112
  %156 = icmp ult i32 %151, 113
  br i1 %156, label %182, label %157

157:                                              ; preds = %154
  %158 = icmp ugt i32 %151, 142
  br i1 %158, label %180, label %159

159:                                              ; preds = %157
  %160 = shl nuw nsw i32 %155, 10
  %161 = lshr i32 %152, 13
  %162 = and i32 %16, 8191
  %163 = icmp ugt i32 %162, 4096
  %164 = and i32 %16, 16383
  %165 = icmp eq i32 %164, 12288
  %166 = or i1 %163, %165
  br i1 %166, label %167, label %173

167:                                              ; preds = %159
  %168 = add nuw nsw i32 %161, 1
  %169 = icmp eq i32 %168, 1024
  br i1 %169, label %170, label %173

170:                                              ; preds = %167
  %171 = add nuw nsw i32 %160, 1024
  %172 = icmp ugt i32 %155, 29
  br i1 %172, label %178, label %173

173:                                              ; preds = %170, %167, %159
  %174 = phi i32 [ %171, %170 ], [ %160, %167 ], [ %160, %159 ]
  %175 = phi i32 [ 0, %170 ], [ %168, %167 ], [ %161, %159 ]
  %176 = or i32 %174, %175
  %177 = or i32 %176, %149
  br label %209

178:                                              ; preds = %170
  %179 = or disjoint i32 %149, 31744
  br label %209

180:                                              ; preds = %157
  %181 = or disjoint i32 %149, 31744
  br label %209

182:                                              ; preds = %154
  %183 = icmp ult i32 %151, 102
  br i1 %183, label %209, label %184

184:                                              ; preds = %182
  %185 = or disjoint i32 %152, 8388608
  %186 = sub nuw nsw i32 126, %151
  %187 = lshr i32 %185, %186
  %188 = shl nsw i32 -1, %186
  %189 = xor i32 %188, -1
  %190 = and i32 %185, %189
  %191 = sub nuw nsw i32 125, %151
  %192 = shl nuw nsw i32 1, %191
  %193 = icmp ugt i32 %190, %192
  br i1 %193, label %199, label %194

194:                                              ; preds = %184
  %195 = icmp ne i32 %190, %192
  %196 = and i32 %187, 1
  %197 = icmp eq i32 %196, 0
  %198 = select i1 %195, i1 true, i1 %197
  br i1 %198, label %201, label %199

199:                                              ; preds = %194, %184
  %200 = add nuw nsw i32 %187, 1
  br label %201

201:                                              ; preds = %199, %194
  %202 = phi i32 [ %200, %199 ], [ %187, %194 ]
  %203 = or i32 %202, %149
  br label %209

204:                                              ; preds = %145
  %205 = icmp eq i32 %152, 0
  %206 = select i1 %205, i32 0, i32 512
  %207 = or disjoint i32 %149, %206
  %208 = or disjoint i32 %207, 31744
  br label %209

209:                                              ; preds = %204, %201, %182, %180, %178, %173
  %210 = phi i32 [ %208, %204 ], [ %203, %201 ], [ %181, %180 ], [ %179, %178 ], [ %177, %173 ], [ %149, %182 ]
  %211 = lshr i32 %20, 16
  %212 = and i32 %211, 32768
  %213 = lshr i32 %20, 23
  %214 = and i32 %213, 255
  %215 = and i32 %20, 8388607
  %216 = icmp eq i32 %214, 255
  br i1 %216, label %267, label %217

217:                                              ; preds = %209
  %218 = add nsw i32 %214, -112
  %219 = icmp ult i32 %214, 113
  br i1 %219, label %245, label %220

220:                                              ; preds = %217
  %221 = icmp ugt i32 %214, 142
  br i1 %221, label %243, label %222

222:                                              ; preds = %220
  %223 = shl nuw nsw i32 %218, 10
  %224 = lshr i32 %215, 13
  %225 = and i32 %20, 8191
  %226 = icmp ugt i32 %225, 4096
  %227 = and i32 %20, 16383
  %228 = icmp eq i32 %227, 12288
  %229 = or i1 %226, %228
  br i1 %229, label %230, label %236

230:                                              ; preds = %222
  %231 = add nuw nsw i32 %224, 1
  %232 = icmp eq i32 %231, 1024
  br i1 %232, label %233, label %236

233:                                              ; preds = %230
  %234 = add nuw nsw i32 %223, 1024
  %235 = icmp ugt i32 %218, 29
  br i1 %235, label %241, label %236

236:                                              ; preds = %233, %230, %222
  %237 = phi i32 [ %234, %233 ], [ %223, %230 ], [ %223, %222 ]
  %238 = phi i32 [ 0, %233 ], [ %231, %230 ], [ %224, %222 ]
  %239 = or i32 %237, %238
  %240 = or i32 %239, %212
  br label %272

241:                                              ; preds = %233
  %242 = or disjoint i32 %212, 31744
  br label %272

243:                                              ; preds = %220
  %244 = or disjoint i32 %212, 31744
  br label %272

245:                                              ; preds = %217
  %246 = icmp ult i32 %214, 102
  br i1 %246, label %272, label %247

247:                                              ; preds = %245
  %248 = or disjoint i32 %215, 8388608
  %249 = sub nuw nsw i32 126, %214
  %250 = lshr i32 %248, %249
  %251 = shl nsw i32 -1, %249
  %252 = xor i32 %251, -1
  %253 = and i32 %248, %252
  %254 = sub nuw nsw i32 125, %214
  %255 = shl nuw nsw i32 1, %254
  %256 = icmp ugt i32 %253, %255
  br i1 %256, label %262, label %257

257:                                              ; preds = %247
  %258 = icmp ne i32 %253, %255
  %259 = and i32 %250, 1
  %260 = icmp eq i32 %259, 0
  %261 = select i1 %258, i1 true, i1 %260
  br i1 %261, label %264, label %262

262:                                              ; preds = %257, %247
  %263 = add nuw nsw i32 %250, 1
  br label %264

264:                                              ; preds = %262, %257
  %265 = phi i32 [ %263, %262 ], [ %250, %257 ]
  %266 = or i32 %265, %212
  br label %272

267:                                              ; preds = %209
  %268 = icmp eq i32 %215, 0
  %269 = select i1 %268, i32 0, i32 512
  %270 = or disjoint i32 %212, %269
  %271 = or disjoint i32 %270, 31744
  br label %272

272:                                              ; preds = %267, %264, %245, %243, %241, %236
  %273 = phi i32 [ %271, %267 ], [ %266, %264 ], [ %244, %243 ], [ %242, %241 ], [ %240, %236 ], [ %212, %245 ]
  %274 = shl nuw i32 %273, 16
  %275 = shl nuw i32 %83, 16
  %276 = and i32 %275, -2147483648
  %277 = lshr i32 %83, 10
  %278 = and i32 %277, 31
  %279 = and i32 %83, 1023
  switch i32 %278, label %297 [
    i32 0, label %280
    i32 31, label %293
  ]

280:                                              ; preds = %272
  %281 = icmp eq i32 %279, 0
  br i1 %281, label %303, label %282

282:                                              ; preds = %280
  %283 = tail call range(i32 22, 33) i32 @llvm.ctlz.i32(i32 %279, i1 true)
  %284 = xor i32 %283, 31
  %285 = sub nuw nsw i32 9, %284
  %286 = shl nuw nsw i32 %83, %285
  %287 = shl nuw nsw i32 %283, 23
  %288 = sub nuw nsw i32 1124073472, %287
  %289 = shl i32 %286, 14
  %290 = and i32 %289, 8372224
  %291 = or disjoint i32 %288, %290
  %292 = or disjoint i32 %291, %276
  br label %303

293:                                              ; preds = %272
  %294 = shl nuw nsw i32 %83, 13
  %295 = or disjoint i32 %294, %276
  %296 = or i32 %295, 2139095040
  br label %303

297:                                              ; preds = %272
  %298 = shl nuw nsw i32 %278, 23
  %299 = add nuw nsw i32 %298, 939524096
  %300 = shl nuw nsw i32 %279, 13
  %301 = or disjoint i32 %299, %300
  %302 = or disjoint i32 %301, %276
  br label %303

303:                                              ; preds = %280, %282, %293, %297
  %304 = phi i32 [ %292, %282 ], [ %296, %293 ], [ %302, %297 ], [ %276, %280 ]
  %305 = and i32 %147, -2147483648
  %306 = lshr i32 %146, 10
  %307 = and i32 %306, 31
  %308 = and i32 %146, 1023
  switch i32 %307, label %326 [
    i32 0, label %309
    i32 31, label %322
  ]

309:                                              ; preds = %303
  %310 = icmp eq i32 %308, 0
  br i1 %310, label %332, label %311

311:                                              ; preds = %309
  %312 = tail call range(i32 22, 33) i32 @llvm.ctlz.i32(i32 %308, i1 true)
  %313 = xor i32 %312, 31
  %314 = sub nuw nsw i32 9, %313
  %315 = shl nuw nsw i32 %146, %314
  %316 = shl nuw nsw i32 %312, 23
  %317 = sub nuw nsw i32 1124073472, %316
  %318 = shl i32 %315, 14
  %319 = and i32 %318, 8372224
  %320 = or disjoint i32 %317, %319
  %321 = or disjoint i32 %320, %305
  br label %332

322:                                              ; preds = %303
  %323 = shl nuw nsw i32 %146, 13
  %324 = or disjoint i32 %323, %305
  %325 = or i32 %324, 2139095040
  br label %332

326:                                              ; preds = %303
  %327 = shl nuw nsw i32 %307, 23
  %328 = add nuw nsw i32 %327, 939524096
  %329 = shl nuw nsw i32 %308, 13
  %330 = or disjoint i32 %328, %329
  %331 = or disjoint i32 %330, %305
  br label %332

332:                                              ; preds = %309, %311, %322, %326
  %333 = phi i32 [ %321, %311 ], [ %325, %322 ], [ %331, %326 ], [ %305, %309 ]
  %334 = shl nuw i32 %210, 16
  %335 = and i32 %334, -2147483648
  %336 = lshr i32 %210, 10
  %337 = and i32 %336, 31
  %338 = and i32 %210, 1023
  switch i32 %337, label %356 [
    i32 0, label %343
    i32 31, label %339
  ]

339:                                              ; preds = %332
  %340 = shl nuw nsw i32 %210, 13
  %341 = or disjoint i32 %340, %335
  %342 = or i32 %341, 2139095040
  br label %362

343:                                              ; preds = %332
  %344 = icmp eq i32 %338, 0
  br i1 %344, label %362, label %345

345:                                              ; preds = %343
  %346 = tail call range(i32 22, 33) i32 @llvm.ctlz.i32(i32 %338, i1 true)
  %347 = xor i32 %346, 31
  %348 = sub nuw nsw i32 9, %347
  %349 = shl nuw nsw i32 %210, %348
  %350 = shl nuw nsw i32 %346, 23
  %351 = sub nuw nsw i32 1124073472, %350
  %352 = shl i32 %349, 14
  %353 = and i32 %352, 8372224
  %354 = or disjoint i32 %351, %353
  %355 = or disjoint i32 %354, %335
  br label %362

356:                                              ; preds = %332
  %357 = shl nuw nsw i32 %337, 23
  %358 = add nuw nsw i32 %357, 939524096
  %359 = shl nuw nsw i32 %338, 13
  %360 = or disjoint i32 %358, %359
  %361 = or disjoint i32 %360, %335
  br label %362

362:                                              ; preds = %356, %345, %343, %339
  %363 = phi i32 [ %355, %345 ], [ %342, %339 ], [ %361, %356 ], [ %335, %343 ]
  %364 = and i32 %274, -2147483648
  %365 = lshr i32 %273, 10
  %366 = and i32 %365, 31
  %367 = and i32 %273, 1023
  switch i32 %366, label %385 [
    i32 0, label %372
    i32 31, label %368
  ]

368:                                              ; preds = %362
  %369 = shl nuw nsw i32 %273, 13
  %370 = or disjoint i32 %369, %364
  %371 = or i32 %370, 2139095040
  br label %391

372:                                              ; preds = %362
  %373 = icmp eq i32 %367, 0
  br i1 %373, label %391, label %374

374:                                              ; preds = %372
  %375 = tail call range(i32 22, 33) i32 @llvm.ctlz.i32(i32 %367, i1 true)
  %376 = xor i32 %375, 31
  %377 = sub nuw nsw i32 9, %376
  %378 = shl nuw nsw i32 %273, %377
  %379 = shl nuw nsw i32 %375, 23
  %380 = sub nuw nsw i32 1124073472, %379
  %381 = shl i32 %378, 14
  %382 = and i32 %381, 8372224
  %383 = or disjoint i32 %380, %382
  %384 = or disjoint i32 %383, %364
  br label %391

385:                                              ; preds = %362
  %386 = shl nuw nsw i32 %366, 23
  %387 = add nuw nsw i32 %386, 939524096
  %388 = shl nuw nsw i32 %367, 13
  %389 = or disjoint i32 %387, %388
  %390 = or disjoint i32 %389, %364
  br label %391

391:                                              ; preds = %385, %374, %372, %368
  %392 = phi i32 [ %384, %374 ], [ %371, %368 ], [ %390, %385 ], [ %364, %372 ]
  %393 = bitcast i32 %333 to float
  %394 = bitcast i32 %304 to float
  %395 = bitcast i32 %363 to float
  %396 = bitcast i32 %392 to float
  %397 = fadd float %394, 0.000000e+00
  %398 = fadd float %397, %393
  %399 = fadd float %398, %395
  %400 = fadd float %399, %396
  %401 = sitofp i32 %2 to float
  %402 = fmul float %400, %401
  %403 = zext nneg i32 %4 to i64
  %404 = getelementptr inbounds float, ptr %1, i64 %403
  store float %402, ptr %404, align 4, !tbaa !8
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.ctlz.i32(i32, i1 immarg) #2

attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: readwrite) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx60,+ptx85,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3}
!nvvm.annotations = !{!4}
!llvm.ident = !{!5, !6}
!nvvmir.version = !{!7}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 12, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!3 = !{i32 7, !"frame-pointer", i32 2}
!4 = !{ptr @_Z20cutlass_device_probePKfPfi, !"kernel", i32 1}
!5 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!6 = !{!"clang version 3.8.0 (tags/RELEASE_380/final)"}
!7 = !{i32 2, i32 0}
!8 = !{!9, !9, i64 0}
!9 = !{!"float", !10, i64 0}
!10 = !{!"omnipotent char", !11, i64 0}
!11 = !{!"Simple C++ TBAA"}
