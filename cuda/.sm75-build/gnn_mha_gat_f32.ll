; ModuleID = 'gnn_mha_gat_f32.cu'
source_filename = "gnn_mha_gat_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_gnn_mha_gat_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, i32, float }

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_gnn_mha_gat_scores_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 88
  %3 = load i64, ptr %2, align 8, !tbaa !6
  %4 = getelementptr inbounds i8, ptr %0, i64 112
  %5 = load i32, ptr %4, align 8, !tbaa !13
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 96
  %14 = load i64, ptr %13, align 8, !tbaa !14
  %15 = getelementptr inbounds i8, ptr %0, i64 72
  %16 = load i64, ptr %15, align 8, !tbaa !15
  %17 = inttoptr i64 %16 to ptr
  %18 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = mul nuw nsw i64 %19, %11
  %21 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %22 = zext nneg i32 %21 to i64
  %23 = add nuw nsw i64 %20, %22
  %24 = icmp ult i64 %23, %7
  br i1 %24, label %25, label %169

25:                                               ; preds = %1
  %26 = getelementptr inbounds i8, ptr %0, i64 120
  %27 = getelementptr inbounds i8, ptr %0, i64 8
  %28 = getelementptr inbounds i8, ptr %0, i64 16
  %29 = getelementptr inbounds i8, ptr %0, i64 80
  %30 = getelementptr inbounds i8, ptr %0, i64 116
  %31 = getelementptr inbounds i8, ptr %0, i64 108
  %32 = getelementptr inbounds i8, ptr %0, i64 24
  %33 = getelementptr inbounds i8, ptr %0, i64 32
  %34 = getelementptr inbounds i8, ptr %0, i64 40
  %35 = getelementptr inbounds i8, ptr %0, i64 48
  %36 = getelementptr inbounds i8, ptr %0, i64 104
  %37 = getelementptr inbounds i8, ptr %0, i64 124
  %38 = getelementptr inbounds i8, ptr %0, i64 132
  %39 = load i32, ptr %4, align 8, !tbaa !13
  %40 = zext i32 %39 to i64
  %41 = load i64, ptr %0, align 8, !tbaa !16
  %42 = load i32, ptr %26, align 8, !tbaa !17
  %43 = icmp eq i32 %42, 4
  %44 = inttoptr i64 %41 to ptr
  %45 = inttoptr i64 %41 to ptr
  %46 = inttoptr i64 %41 to ptr
  %47 = inttoptr i64 %41 to ptr
  %48 = load i64, ptr %27, align 8
  %49 = load i32, ptr %26, align 8
  %50 = icmp eq i32 %49, 4
  %51 = inttoptr i64 %48 to ptr
  %52 = inttoptr i64 %48 to ptr
  %53 = load i64, ptr %28, align 8
  %54 = icmp eq i64 %53, 0
  %55 = inttoptr i64 %53 to ptr
  %56 = inttoptr i64 %53 to ptr
  %57 = load i64, ptr %29, align 8
  %58 = load i64, ptr %13, align 8
  %59 = load i32, ptr %30, align 4
  %60 = load i32, ptr %4, align 8
  %61 = icmp eq i32 %60, 0
  %62 = load i32, ptr %31, align 4
  %63 = load i64, ptr %34, align 8
  %64 = inttoptr i64 %63 to ptr
  %65 = load i64, ptr %35, align 8
  %66 = inttoptr i64 %65 to ptr
  %67 = icmp eq i32 %59, 0
  %68 = load i64, ptr %33, align 8
  %69 = inttoptr i64 %68 to ptr
  %70 = load i64, ptr %32, align 8
  %71 = inttoptr i64 %70 to ptr
  %72 = load i32, ptr %36, align 8
  %73 = zext i32 %72 to i64
  %74 = load i32, ptr %31, align 4
  %75 = icmp eq i32 %74, 0
  %76 = zext i32 %72 to i64
  %77 = zext i32 %74 to i64
  %78 = shl nuw nsw i64 %76, 3
  %79 = getelementptr i8, ptr %66, i64 %78
  %80 = load i32, ptr %37, align 4
  %81 = load float, ptr %38, align 4
  %82 = load i64, ptr %27, align 8
  %83 = load i32, ptr %26, align 8
  %84 = icmp eq i32 %83, 4
  %85 = inttoptr i64 %82 to ptr
  %86 = inttoptr i64 %82 to ptr
  %87 = load i64, ptr %28, align 8
  %88 = icmp eq i64 %87, 0
  %89 = inttoptr i64 %87 to ptr
  %90 = inttoptr i64 %87 to ptr
  %91 = load i64, ptr %29, align 8
  %92 = load i64, ptr %13, align 8
  %93 = load i32, ptr %30, align 4
  %94 = load i32, ptr %4, align 8
  %95 = icmp eq i32 %94, 0
  %96 = load i32, ptr %31, align 4
  %97 = load i64, ptr %34, align 8
  %98 = inttoptr i64 %97 to ptr
  %99 = load i64, ptr %35, align 8
  %100 = inttoptr i64 %99 to ptr
  %101 = icmp eq i32 %93, 0
  %102 = load i64, ptr %33, align 8
  %103 = inttoptr i64 %102 to ptr
  %104 = load i64, ptr %32, align 8
  %105 = inttoptr i64 %104 to ptr
  %106 = load i32, ptr %36, align 8
  %107 = zext i32 %106 to i64
  %108 = load i32, ptr %31, align 4
  %109 = icmp eq i32 %108, 0
  %110 = zext i32 %106 to i64
  %111 = zext i32 %108 to i64
  %112 = shl nuw nsw i64 %110, 3
  %113 = getelementptr i8, ptr %100, i64 %112
  %114 = load i32, ptr %37, align 4
  %115 = load float, ptr %38, align 4
  %116 = load i64, ptr %28, align 8
  %117 = icmp eq i64 %116, 0
  %118 = load i32, ptr %26, align 8
  %119 = icmp eq i32 %118, 4
  %120 = inttoptr i64 %116 to ptr
  %121 = inttoptr i64 %116 to ptr
  %122 = load i64, ptr %27, align 8
  %123 = icmp eq i32 %118, 4
  %124 = inttoptr i64 %122 to ptr
  %125 = inttoptr i64 %122 to ptr
  %126 = inttoptr i64 %116 to ptr
  %127 = inttoptr i64 %116 to ptr
  %128 = load i64, ptr %29, align 8
  %129 = load i64, ptr %13, align 8
  %130 = load i32, ptr %30, align 4
  %131 = load i32, ptr %4, align 8
  %132 = icmp eq i32 %131, 0
  %133 = load i32, ptr %31, align 4
  %134 = load i64, ptr %34, align 8
  %135 = inttoptr i64 %134 to ptr
  %136 = load i64, ptr %35, align 8
  %137 = inttoptr i64 %136 to ptr
  %138 = icmp eq i32 %130, 0
  %139 = load i64, ptr %33, align 8
  %140 = inttoptr i64 %139 to ptr
  %141 = load i64, ptr %32, align 8
  %142 = inttoptr i64 %141 to ptr
  %143 = load i32, ptr %36, align 8
  %144 = zext i32 %143 to i64
  %145 = load i32, ptr %31, align 4
  %146 = icmp eq i32 %145, 0
  %147 = zext i32 %143 to i64
  %148 = zext i32 %145 to i64
  %149 = shl nuw nsw i64 %147, 3
  %150 = getelementptr i8, ptr %137, i64 %149
  %151 = load i32, ptr %37, align 4
  %152 = load float, ptr %38, align 4
  %153 = load i32, ptr %4, align 8
  %154 = zext i32 %153 to i64
  %155 = mul i64 %14, %154
  %156 = getelementptr float, ptr %17, i64 %155
  %157 = and i32 %59, 1
  %158 = icmp eq i32 %59, 1
  %159 = and i32 %59, -2
  %160 = icmp eq i32 %157, 0
  %161 = and i32 %93, 1
  %162 = icmp eq i32 %93, 1
  %163 = and i32 %93, -2
  %164 = icmp eq i32 %161, 0
  %165 = and i32 %130, 1
  %166 = icmp eq i32 %130, 1
  %167 = and i32 %130, -2
  %168 = icmp eq i32 %165, 0
  br label %170

169:                                              ; preds = %870, %1
  ret void

170:                                              ; preds = %25, %870
  %171 = phi i64 [ %23, %25 ], [ %871, %870 ]
  %172 = freeze i64 %171
  %173 = freeze i64 %40
  %174 = udiv i64 %172, %173
  %175 = mul i64 %174, %173
  %176 = sub i64 %172, %175
  %177 = trunc nuw i64 %176 to i32
  br i1 %43, label %178, label %182

178:                                              ; preds = %170
  %179 = getelementptr inbounds i32, ptr %45, i64 %174
  %180 = load i32, ptr %179, align 4, !tbaa !18
  %181 = sext i32 %180 to i64
  br label %185

182:                                              ; preds = %170
  %183 = getelementptr inbounds i64, ptr %44, i64 %174
  %184 = load i64, ptr %183, align 8, !tbaa !19
  br label %185

185:                                              ; preds = %178, %182
  %186 = phi i64 [ %181, %178 ], [ %184, %182 ]
  %187 = add nuw i64 %174, 1
  br i1 %43, label %188, label %192

188:                                              ; preds = %185
  %189 = getelementptr inbounds i32, ptr %47, i64 %187
  %190 = load i32, ptr %189, align 4, !tbaa !18
  %191 = sext i32 %190 to i64
  br label %195

192:                                              ; preds = %185
  %193 = getelementptr inbounds i64, ptr %46, i64 %187
  %194 = load i64, ptr %193, align 8, !tbaa !19
  br label %195

195:                                              ; preds = %188, %192
  %196 = phi i64 [ %191, %188 ], [ %194, %192 ]
  %197 = icmp slt i64 %186, 0
  %198 = icmp slt i64 %196, %186
  %199 = or i1 %197, %198
  %200 = icmp ugt i64 %196, %14
  %201 = select i1 %199, i1 true, i1 %200
  %202 = icmp eq i64 %186, %196
  %203 = or i1 %202, %201
  br i1 %203, label %870, label %204

204:                                              ; preds = %195
  %205 = icmp slt i64 %186, %196
  br i1 %205, label %206, label %210

206:                                              ; preds = %204
  %207 = mul i32 %59, %177
  %208 = mul i64 %174, %73
  %209 = getelementptr float, ptr %69, i64 %208
  br label %218

210:                                              ; preds = %425, %204
  %211 = phi i1 [ false, %204 ], [ %426, %425 ]
  %212 = phi float [ 0xFFF0000000000000, %204 ], [ %427, %425 ]
  %213 = select i1 %211, float 0x7FF8000000000000, float %212
  br i1 %205, label %214, label %430

214:                                              ; preds = %210
  %215 = mul i32 %93, %177
  %216 = mul i64 %174, %107
  %217 = getelementptr float, ptr %103, i64 %216
  br label %437

218:                                              ; preds = %206, %425
  %219 = phi float [ %427, %425 ], [ 0xFFF0000000000000, %206 ]
  %220 = phi i1 [ %426, %425 ], [ false, %206 ]
  %221 = phi i64 [ %428, %425 ], [ %186, %206 ]
  br i1 %50, label %222, label %226

222:                                              ; preds = %218
  %223 = getelementptr inbounds i32, ptr %52, i64 %221
  %224 = load i32, ptr %223, align 4, !tbaa !18
  %225 = sext i32 %224 to i64
  br label %229

226:                                              ; preds = %218
  %227 = getelementptr inbounds i64, ptr %51, i64 %221
  %228 = load i64, ptr %227, align 8, !tbaa !19
  br label %229

229:                                              ; preds = %226, %222
  %230 = phi i64 [ %225, %222 ], [ %228, %226 ]
  br i1 %54, label %239, label %231

231:                                              ; preds = %229
  br i1 %50, label %232, label %236

232:                                              ; preds = %231
  %233 = getelementptr inbounds i32, ptr %56, i64 %221
  %234 = load i32, ptr %233, align 4, !tbaa !18
  %235 = sext i32 %234 to i64
  br label %239

236:                                              ; preds = %231
  %237 = getelementptr inbounds i64, ptr %55, i64 %221
  %238 = load i64, ptr %237, align 8, !tbaa !19
  br label %239

239:                                              ; preds = %232, %236, %229
  %240 = phi i64 [ %221, %229 ], [ %235, %232 ], [ %238, %236 ]
  %241 = icmp slt i64 %230, 0
  br i1 %241, label %419, label %242

242:                                              ; preds = %239
  %243 = icmp slt i64 %230, %57
  %244 = icmp sgt i64 %240, -1
  %245 = and i1 %244, %243
  %246 = icmp slt i64 %240, %58
  %247 = select i1 %245, i1 %246, i1 false
  br i1 %247, label %248, label %419

248:                                              ; preds = %242
  br i1 %61, label %251, label %249

249:                                              ; preds = %248
  %250 = udiv i32 %62, %60
  br label %251

251:                                              ; preds = %249, %248
  %252 = phi i32 [ %250, %249 ], [ 0, %248 ]
  br i1 %67, label %277, label %253

253:                                              ; preds = %251
  %254 = mul i64 %230, %73
  %255 = getelementptr float, ptr %71, i64 %254
  br i1 %158, label %256, label %281

256:                                              ; preds = %281, %253
  %257 = phi float [ poison, %253 ], [ %317, %281 ]
  %258 = phi i32 [ 0, %253 ], [ %318, %281 ]
  %259 = phi float [ 0.000000e+00, %253 ], [ %317, %281 ]
  br i1 %160, label %277, label %260

260:                                              ; preds = %256
  %261 = add i32 %258, %207
  %262 = zext i32 %261 to i64
  %263 = getelementptr float, ptr %255, i64 %262
  %264 = load float, ptr %263, align 4, !tbaa !20
  %265 = getelementptr inbounds float, ptr %66, i64 %262
  %266 = load float, ptr %265, align 4, !tbaa !20
  %267 = fmul float %264, %266
  %268 = fadd float %259, %267
  %269 = getelementptr float, ptr %209, i64 %262
  %270 = load float, ptr %269, align 4, !tbaa !20
  %271 = add i32 %72, %261
  %272 = zext i32 %271 to i64
  %273 = getelementptr inbounds float, ptr %66, i64 %272
  %274 = load float, ptr %273, align 4, !tbaa !20
  %275 = fmul float %270, %274
  %276 = fadd float %268, %275
  br label %277

277:                                              ; preds = %260, %256, %251
  %278 = phi float [ 0.000000e+00, %251 ], [ %257, %256 ], [ %276, %260 ]
  %279 = icmp eq i32 %252, 0
  %280 = select i1 %75, i1 true, i1 %279
  br i1 %280, label %390, label %321

281:                                              ; preds = %253, %281
  %282 = phi i32 [ %318, %281 ], [ 0, %253 ]
  %283 = phi float [ %317, %281 ], [ 0.000000e+00, %253 ]
  %284 = phi i32 [ %319, %281 ], [ 0, %253 ]
  %285 = add i32 %282, %207
  %286 = zext i32 %285 to i64
  %287 = getelementptr float, ptr %255, i64 %286
  %288 = load float, ptr %287, align 4, !tbaa !20
  %289 = getelementptr inbounds float, ptr %66, i64 %286
  %290 = load float, ptr %289, align 4, !tbaa !20
  %291 = fmul float %288, %290
  %292 = fadd float %283, %291
  %293 = getelementptr float, ptr %209, i64 %286
  %294 = load float, ptr %293, align 4, !tbaa !20
  %295 = add i32 %72, %285
  %296 = zext i32 %295 to i64
  %297 = getelementptr inbounds float, ptr %66, i64 %296
  %298 = load float, ptr %297, align 4, !tbaa !20
  %299 = fmul float %294, %298
  %300 = fadd float %292, %299
  %301 = or disjoint i32 %282, 1
  %302 = add i32 %301, %207
  %303 = zext i32 %302 to i64
  %304 = getelementptr float, ptr %255, i64 %303
  %305 = load float, ptr %304, align 4, !tbaa !20
  %306 = getelementptr inbounds float, ptr %66, i64 %303
  %307 = load float, ptr %306, align 4, !tbaa !20
  %308 = fmul float %305, %307
  %309 = fadd float %300, %308
  %310 = getelementptr float, ptr %209, i64 %303
  %311 = load float, ptr %310, align 4, !tbaa !20
  %312 = add i32 %72, %302
  %313 = zext i32 %312 to i64
  %314 = getelementptr inbounds float, ptr %66, i64 %313
  %315 = load float, ptr %314, align 4, !tbaa !20
  %316 = fmul float %311, %315
  %317 = fadd float %309, %316
  %318 = add nuw i32 %282, 2
  %319 = add i32 %284, 2
  %320 = icmp eq i32 %319, %159
  br i1 %320, label %256, label %281, !llvm.loop !21

321:                                              ; preds = %277
  %322 = zext i32 %252 to i64
  %323 = mul nuw i64 %176, %322
  %324 = getelementptr float, ptr %64, i64 %323
  %325 = mul i64 %240, %77
  %326 = getelementptr float, ptr %324, i64 %325
  %327 = getelementptr float, ptr %79, i64 %323
  %328 = add i32 %252, -1
  %329 = and i32 %252, 3
  %330 = icmp ult i32 %328, 3
  br i1 %330, label %371, label %331

331:                                              ; preds = %321
  %332 = and i32 %252, -4
  br label %333

333:                                              ; preds = %333, %331
  %334 = phi i32 [ 0, %331 ], [ %368, %333 ]
  %335 = phi float [ %278, %331 ], [ %367, %333 ]
  %336 = phi i32 [ 0, %331 ], [ %369, %333 ]
  %337 = zext i32 %334 to i64
  %338 = getelementptr float, ptr %326, i64 %337
  %339 = load float, ptr %338, align 4, !tbaa !20
  %340 = getelementptr float, ptr %327, i64 %337
  %341 = load float, ptr %340, align 4, !tbaa !20
  %342 = fmul float %339, %341
  %343 = fadd float %335, %342
  %344 = or disjoint i32 %334, 1
  %345 = zext i32 %344 to i64
  %346 = getelementptr float, ptr %326, i64 %345
  %347 = load float, ptr %346, align 4, !tbaa !20
  %348 = getelementptr float, ptr %327, i64 %345
  %349 = load float, ptr %348, align 4, !tbaa !20
  %350 = fmul float %347, %349
  %351 = fadd float %343, %350
  %352 = or disjoint i32 %334, 2
  %353 = zext i32 %352 to i64
  %354 = getelementptr float, ptr %326, i64 %353
  %355 = load float, ptr %354, align 4, !tbaa !20
  %356 = getelementptr float, ptr %327, i64 %353
  %357 = load float, ptr %356, align 4, !tbaa !20
  %358 = fmul float %355, %357
  %359 = fadd float %351, %358
  %360 = or disjoint i32 %334, 3
  %361 = zext i32 %360 to i64
  %362 = getelementptr float, ptr %326, i64 %361
  %363 = load float, ptr %362, align 4, !tbaa !20
  %364 = getelementptr float, ptr %327, i64 %361
  %365 = load float, ptr %364, align 4, !tbaa !20
  %366 = fmul float %363, %365
  %367 = fadd float %359, %366
  %368 = add nuw i32 %334, 4
  %369 = add i32 %336, 4
  %370 = icmp eq i32 %369, %332
  br i1 %370, label %371, label %333, !llvm.loop !23

371:                                              ; preds = %333, %321
  %372 = phi float [ poison, %321 ], [ %367, %333 ]
  %373 = phi i32 [ 0, %321 ], [ %368, %333 ]
  %374 = phi float [ %278, %321 ], [ %367, %333 ]
  %375 = icmp eq i32 %329, 0
  br i1 %375, label %390, label %376

376:                                              ; preds = %371, %376
  %377 = phi i32 [ %387, %376 ], [ %373, %371 ]
  %378 = phi float [ %386, %376 ], [ %374, %371 ]
  %379 = phi i32 [ %388, %376 ], [ 0, %371 ]
  %380 = zext i32 %377 to i64
  %381 = getelementptr float, ptr %326, i64 %380
  %382 = load float, ptr %381, align 4, !tbaa !20
  %383 = getelementptr float, ptr %327, i64 %380
  %384 = load float, ptr %383, align 4, !tbaa !20
  %385 = fmul float %382, %384
  %386 = fadd float %378, %385
  %387 = add nuw i32 %377, 1
  %388 = add i32 %379, 1
  %389 = icmp eq i32 %388, %329
  br i1 %389, label %390, label %376, !llvm.loop !24

390:                                              ; preds = %371, %376, %277
  %391 = phi float [ %278, %277 ], [ %372, %371 ], [ %386, %376 ]
  switch i32 %80, label %419 [
    i32 1, label %392
    i32 2, label %395
    i32 3, label %400
    i32 4, label %407
    i32 5, label %413
    i32 6, label %415
  ]

392:                                              ; preds = %390
  %393 = fcmp ogt float %391, 0.000000e+00
  %394 = select i1 %393, float %391, float 0.000000e+00
  br label %419

395:                                              ; preds = %390
  %396 = fmul float %391, 0xBFF7154760000000
  %397 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %396) #3, !srcloc !26
  %398 = fadd float %397, 1.000000e+00
  %399 = fdiv float 1.000000e+00, %398
  br label %419

400:                                              ; preds = %390
  %401 = fmul float %391, -2.000000e+00
  %402 = fmul float %401, 0x3FF7154760000000
  %403 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %402) #3, !srcloc !26
  %404 = fadd float %403, 1.000000e+00
  %405 = fdiv float 2.000000e+00, %404
  %406 = fadd float %405, -1.000000e+00
  br label %419

407:                                              ; preds = %390
  %408 = fcmp ult float %391, 0.000000e+00
  br i1 %408, label %409, label %419

409:                                              ; preds = %407
  %410 = fmul float %391, 0x3FF7154760000000
  %411 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %410) #3, !srcloc !26
  %412 = fadd float %411, -1.000000e+00
  br label %419

413:                                              ; preds = %390
  %414 = fmul float %391, %81
  br label %419

415:                                              ; preds = %390
  %416 = fcmp ult float %391, 0.000000e+00
  br i1 %416, label %417, label %419

417:                                              ; preds = %415
  %418 = fmul float %391, %81
  br label %419

419:                                              ; preds = %417, %415, %413, %409, %407, %400, %395, %392, %390, %239, %242
  %420 = phi float [ 0x7FF8000000000000, %242 ], [ 0x7FF8000000000000, %239 ], [ %414, %413 ], [ %406, %400 ], [ %399, %395 ], [ %394, %392 ], [ %412, %409 ], [ %391, %407 ], [ %418, %417 ], [ %391, %415 ], [ %391, %390 ]
  %421 = fcmp uno float %420, 0.000000e+00
  br i1 %421, label %425, label %422

422:                                              ; preds = %419
  %423 = fcmp ogt float %420, %219
  br i1 %423, label %424, label %425

424:                                              ; preds = %422
  br label %425

425:                                              ; preds = %419, %422, %424
  %426 = phi i1 [ %220, %424 ], [ %220, %422 ], [ true, %419 ]
  %427 = phi float [ %420, %424 ], [ %219, %422 ], [ %219, %419 ]
  %428 = add nuw nsw i64 %221, 1
  %429 = icmp slt i64 %428, %196
  br i1 %429, label %218, label %210, !llvm.loop !27

430:                                              ; preds = %637, %210
  %431 = phi float [ 0.000000e+00, %210 ], [ %642, %637 ]
  br i1 %205, label %432, label %870

432:                                              ; preds = %430
  %433 = mul i64 %176, %14
  %434 = mul i32 %130, %177
  %435 = mul i64 %174, %144
  %436 = getelementptr float, ptr %140, i64 %435
  br label %645

437:                                              ; preds = %214, %637
  %438 = phi i64 [ %643, %637 ], [ %186, %214 ]
  %439 = phi float [ %642, %637 ], [ 0.000000e+00, %214 ]
  br i1 %84, label %440, label %444

440:                                              ; preds = %437
  %441 = getelementptr inbounds i32, ptr %86, i64 %438
  %442 = load i32, ptr %441, align 4, !tbaa !18
  %443 = sext i32 %442 to i64
  br label %447

444:                                              ; preds = %437
  %445 = getelementptr inbounds i64, ptr %85, i64 %438
  %446 = load i64, ptr %445, align 8, !tbaa !19
  br label %447

447:                                              ; preds = %444, %440
  %448 = phi i64 [ %443, %440 ], [ %446, %444 ]
  br i1 %88, label %457, label %449

449:                                              ; preds = %447
  br i1 %84, label %450, label %454

450:                                              ; preds = %449
  %451 = getelementptr inbounds i32, ptr %90, i64 %438
  %452 = load i32, ptr %451, align 4, !tbaa !18
  %453 = sext i32 %452 to i64
  br label %457

454:                                              ; preds = %449
  %455 = getelementptr inbounds i64, ptr %89, i64 %438
  %456 = load i64, ptr %455, align 8, !tbaa !19
  br label %457

457:                                              ; preds = %450, %454, %447
  %458 = phi i64 [ %438, %447 ], [ %453, %450 ], [ %456, %454 ]
  %459 = icmp slt i64 %448, 0
  br i1 %459, label %637, label %460

460:                                              ; preds = %457
  %461 = icmp slt i64 %448, %91
  %462 = icmp sgt i64 %458, -1
  %463 = and i1 %462, %461
  %464 = icmp slt i64 %458, %92
  %465 = select i1 %463, i1 %464, i1 false
  br i1 %465, label %466, label %637

466:                                              ; preds = %460
  br i1 %95, label %469, label %467

467:                                              ; preds = %466
  %468 = udiv i32 %96, %94
  br label %469

469:                                              ; preds = %467, %466
  %470 = phi i32 [ %468, %467 ], [ 0, %466 ]
  br i1 %101, label %495, label %471

471:                                              ; preds = %469
  %472 = mul i64 %448, %107
  %473 = getelementptr float, ptr %105, i64 %472
  br i1 %162, label %474, label %499

474:                                              ; preds = %499, %471
  %475 = phi float [ poison, %471 ], [ %535, %499 ]
  %476 = phi i32 [ 0, %471 ], [ %536, %499 ]
  %477 = phi float [ 0.000000e+00, %471 ], [ %535, %499 ]
  br i1 %164, label %495, label %478

478:                                              ; preds = %474
  %479 = add i32 %476, %215
  %480 = zext i32 %479 to i64
  %481 = getelementptr float, ptr %473, i64 %480
  %482 = load float, ptr %481, align 4, !tbaa !20
  %483 = getelementptr inbounds float, ptr %100, i64 %480
  %484 = load float, ptr %483, align 4, !tbaa !20
  %485 = fmul float %482, %484
  %486 = fadd float %477, %485
  %487 = getelementptr float, ptr %217, i64 %480
  %488 = load float, ptr %487, align 4, !tbaa !20
  %489 = add i32 %106, %479
  %490 = zext i32 %489 to i64
  %491 = getelementptr inbounds float, ptr %100, i64 %490
  %492 = load float, ptr %491, align 4, !tbaa !20
  %493 = fmul float %488, %492
  %494 = fadd float %486, %493
  br label %495

495:                                              ; preds = %478, %474, %469
  %496 = phi float [ 0.000000e+00, %469 ], [ %475, %474 ], [ %494, %478 ]
  %497 = icmp eq i32 %470, 0
  %498 = select i1 %109, i1 true, i1 %497
  br i1 %498, label %608, label %539

499:                                              ; preds = %471, %499
  %500 = phi i32 [ %536, %499 ], [ 0, %471 ]
  %501 = phi float [ %535, %499 ], [ 0.000000e+00, %471 ]
  %502 = phi i32 [ %537, %499 ], [ 0, %471 ]
  %503 = add i32 %500, %215
  %504 = zext i32 %503 to i64
  %505 = getelementptr float, ptr %473, i64 %504
  %506 = load float, ptr %505, align 4, !tbaa !20
  %507 = getelementptr inbounds float, ptr %100, i64 %504
  %508 = load float, ptr %507, align 4, !tbaa !20
  %509 = fmul float %506, %508
  %510 = fadd float %501, %509
  %511 = getelementptr float, ptr %217, i64 %504
  %512 = load float, ptr %511, align 4, !tbaa !20
  %513 = add i32 %106, %503
  %514 = zext i32 %513 to i64
  %515 = getelementptr inbounds float, ptr %100, i64 %514
  %516 = load float, ptr %515, align 4, !tbaa !20
  %517 = fmul float %512, %516
  %518 = fadd float %510, %517
  %519 = or disjoint i32 %500, 1
  %520 = add i32 %519, %215
  %521 = zext i32 %520 to i64
  %522 = getelementptr float, ptr %473, i64 %521
  %523 = load float, ptr %522, align 4, !tbaa !20
  %524 = getelementptr inbounds float, ptr %100, i64 %521
  %525 = load float, ptr %524, align 4, !tbaa !20
  %526 = fmul float %523, %525
  %527 = fadd float %518, %526
  %528 = getelementptr float, ptr %217, i64 %521
  %529 = load float, ptr %528, align 4, !tbaa !20
  %530 = add i32 %106, %520
  %531 = zext i32 %530 to i64
  %532 = getelementptr inbounds float, ptr %100, i64 %531
  %533 = load float, ptr %532, align 4, !tbaa !20
  %534 = fmul float %529, %533
  %535 = fadd float %527, %534
  %536 = add nuw i32 %500, 2
  %537 = add i32 %502, 2
  %538 = icmp eq i32 %537, %163
  br i1 %538, label %474, label %499, !llvm.loop !21

539:                                              ; preds = %495
  %540 = zext i32 %470 to i64
  %541 = mul nuw i64 %176, %540
  %542 = getelementptr float, ptr %98, i64 %541
  %543 = mul i64 %458, %111
  %544 = getelementptr float, ptr %542, i64 %543
  %545 = getelementptr float, ptr %113, i64 %541
  %546 = add i32 %470, -1
  %547 = and i32 %470, 3
  %548 = icmp ult i32 %546, 3
  br i1 %548, label %589, label %549

549:                                              ; preds = %539
  %550 = and i32 %470, -4
  br label %551

551:                                              ; preds = %551, %549
  %552 = phi i32 [ 0, %549 ], [ %586, %551 ]
  %553 = phi float [ %496, %549 ], [ %585, %551 ]
  %554 = phi i32 [ 0, %549 ], [ %587, %551 ]
  %555 = zext i32 %552 to i64
  %556 = getelementptr float, ptr %544, i64 %555
  %557 = load float, ptr %556, align 4, !tbaa !20
  %558 = getelementptr float, ptr %545, i64 %555
  %559 = load float, ptr %558, align 4, !tbaa !20
  %560 = fmul float %557, %559
  %561 = fadd float %553, %560
  %562 = or disjoint i32 %552, 1
  %563 = zext i32 %562 to i64
  %564 = getelementptr float, ptr %544, i64 %563
  %565 = load float, ptr %564, align 4, !tbaa !20
  %566 = getelementptr float, ptr %545, i64 %563
  %567 = load float, ptr %566, align 4, !tbaa !20
  %568 = fmul float %565, %567
  %569 = fadd float %561, %568
  %570 = or disjoint i32 %552, 2
  %571 = zext i32 %570 to i64
  %572 = getelementptr float, ptr %544, i64 %571
  %573 = load float, ptr %572, align 4, !tbaa !20
  %574 = getelementptr float, ptr %545, i64 %571
  %575 = load float, ptr %574, align 4, !tbaa !20
  %576 = fmul float %573, %575
  %577 = fadd float %569, %576
  %578 = or disjoint i32 %552, 3
  %579 = zext i32 %578 to i64
  %580 = getelementptr float, ptr %544, i64 %579
  %581 = load float, ptr %580, align 4, !tbaa !20
  %582 = getelementptr float, ptr %545, i64 %579
  %583 = load float, ptr %582, align 4, !tbaa !20
  %584 = fmul float %581, %583
  %585 = fadd float %577, %584
  %586 = add nuw i32 %552, 4
  %587 = add i32 %554, 4
  %588 = icmp eq i32 %587, %550
  br i1 %588, label %589, label %551, !llvm.loop !23

589:                                              ; preds = %551, %539
  %590 = phi float [ poison, %539 ], [ %585, %551 ]
  %591 = phi i32 [ 0, %539 ], [ %586, %551 ]
  %592 = phi float [ %496, %539 ], [ %585, %551 ]
  %593 = icmp eq i32 %547, 0
  br i1 %593, label %608, label %594

594:                                              ; preds = %589, %594
  %595 = phi i32 [ %605, %594 ], [ %591, %589 ]
  %596 = phi float [ %604, %594 ], [ %592, %589 ]
  %597 = phi i32 [ %606, %594 ], [ 0, %589 ]
  %598 = zext i32 %595 to i64
  %599 = getelementptr float, ptr %544, i64 %598
  %600 = load float, ptr %599, align 4, !tbaa !20
  %601 = getelementptr float, ptr %545, i64 %598
  %602 = load float, ptr %601, align 4, !tbaa !20
  %603 = fmul float %600, %602
  %604 = fadd float %596, %603
  %605 = add nuw i32 %595, 1
  %606 = add i32 %597, 1
  %607 = icmp eq i32 %606, %547
  br i1 %607, label %608, label %594, !llvm.loop !28

608:                                              ; preds = %589, %594, %495
  %609 = phi float [ %496, %495 ], [ %590, %589 ], [ %604, %594 ]
  switch i32 %114, label %637 [
    i32 1, label %610
    i32 2, label %613
    i32 3, label %618
    i32 4, label %625
    i32 5, label %631
    i32 6, label %633
  ]

610:                                              ; preds = %608
  %611 = fcmp ogt float %609, 0.000000e+00
  %612 = select i1 %611, float %609, float 0.000000e+00
  br label %637

613:                                              ; preds = %608
  %614 = fmul float %609, 0xBFF7154760000000
  %615 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %614) #3, !srcloc !26
  %616 = fadd float %615, 1.000000e+00
  %617 = fdiv float 1.000000e+00, %616
  br label %637

618:                                              ; preds = %608
  %619 = fmul float %609, -2.000000e+00
  %620 = fmul float %619, 0x3FF7154760000000
  %621 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %620) #3, !srcloc !26
  %622 = fadd float %621, 1.000000e+00
  %623 = fdiv float 2.000000e+00, %622
  %624 = fadd float %623, -1.000000e+00
  br label %637

625:                                              ; preds = %608
  %626 = fcmp ult float %609, 0.000000e+00
  br i1 %626, label %627, label %637

627:                                              ; preds = %625
  %628 = fmul float %609, 0x3FF7154760000000
  %629 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %628) #3, !srcloc !26
  %630 = fadd float %629, -1.000000e+00
  br label %637

631:                                              ; preds = %608
  %632 = fmul float %609, %115
  br label %637

633:                                              ; preds = %608
  %634 = fcmp ult float %609, 0.000000e+00
  br i1 %634, label %635, label %637

635:                                              ; preds = %633
  %636 = fmul float %609, %115
  br label %637

637:                                              ; preds = %635, %633, %631, %627, %625, %618, %613, %610, %608, %457, %460
  %638 = phi float [ 0x7FF8000000000000, %460 ], [ 0x7FF8000000000000, %457 ], [ %632, %631 ], [ %624, %618 ], [ %617, %613 ], [ %612, %610 ], [ %630, %627 ], [ %609, %625 ], [ %636, %635 ], [ %609, %633 ], [ %609, %608 ]
  %639 = fsub float %638, %213
  %640 = fmul float %639, 0x3FF7154760000000
  %641 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %640) #3, !srcloc !26
  %642 = fadd float %439, %641
  %643 = add nuw nsw i64 %438, 1
  %644 = icmp slt i64 %643, %196
  br i1 %644, label %437, label %430, !llvm.loop !29

645:                                              ; preds = %432, %867
  %646 = phi i64 [ %186, %432 ], [ %868, %867 ]
  br i1 %117, label %655, label %647

647:                                              ; preds = %645
  br i1 %119, label %648, label %652

648:                                              ; preds = %647
  %649 = getelementptr inbounds i32, ptr %121, i64 %646
  %650 = load i32, ptr %649, align 4, !tbaa !18
  %651 = sext i32 %650 to i64
  br label %655

652:                                              ; preds = %647
  %653 = getelementptr inbounds i64, ptr %120, i64 %646
  %654 = load i64, ptr %653, align 8, !tbaa !19
  br label %655

655:                                              ; preds = %648, %652, %645
  %656 = phi i64 [ %646, %645 ], [ %651, %648 ], [ %654, %652 ]
  %657 = icmp sgt i64 %656, -1
  %658 = icmp ult i64 %656, %14
  %659 = select i1 %657, i1 %658, i1 false
  br i1 %659, label %660, label %867

660:                                              ; preds = %655
  %661 = add i64 %656, %433
  br i1 %123, label %662, label %666

662:                                              ; preds = %660
  %663 = getelementptr inbounds i32, ptr %125, i64 %646
  %664 = load i32, ptr %663, align 4, !tbaa !18
  %665 = sext i32 %664 to i64
  br label %669

666:                                              ; preds = %660
  %667 = getelementptr inbounds i64, ptr %124, i64 %646
  %668 = load i64, ptr %667, align 8, !tbaa !19
  br label %669

669:                                              ; preds = %666, %662
  %670 = phi i64 [ %665, %662 ], [ %668, %666 ]
  br i1 %117, label %679, label %671

671:                                              ; preds = %669
  br i1 %123, label %672, label %676

672:                                              ; preds = %671
  %673 = getelementptr inbounds i32, ptr %127, i64 %646
  %674 = load i32, ptr %673, align 4, !tbaa !18
  %675 = sext i32 %674 to i64
  br label %679

676:                                              ; preds = %671
  %677 = getelementptr inbounds i64, ptr %126, i64 %646
  %678 = load i64, ptr %677, align 8, !tbaa !19
  br label %679

679:                                              ; preds = %672, %676, %669
  %680 = phi i64 [ %646, %669 ], [ %675, %672 ], [ %678, %676 ]
  %681 = icmp slt i64 %670, 0
  br i1 %681, label %859, label %682

682:                                              ; preds = %679
  %683 = icmp slt i64 %670, %128
  %684 = icmp sgt i64 %680, -1
  %685 = and i1 %684, %683
  %686 = icmp slt i64 %680, %129
  %687 = select i1 %685, i1 %686, i1 false
  br i1 %687, label %688, label %859

688:                                              ; preds = %682
  br i1 %132, label %691, label %689

689:                                              ; preds = %688
  %690 = udiv i32 %133, %131
  br label %691

691:                                              ; preds = %689, %688
  %692 = phi i32 [ %690, %689 ], [ 0, %688 ]
  br i1 %138, label %717, label %693

693:                                              ; preds = %691
  %694 = mul i64 %670, %144
  %695 = getelementptr float, ptr %142, i64 %694
  br i1 %166, label %696, label %721

696:                                              ; preds = %721, %693
  %697 = phi float [ poison, %693 ], [ %757, %721 ]
  %698 = phi i32 [ 0, %693 ], [ %758, %721 ]
  %699 = phi float [ 0.000000e+00, %693 ], [ %757, %721 ]
  br i1 %168, label %717, label %700

700:                                              ; preds = %696
  %701 = add i32 %698, %434
  %702 = zext i32 %701 to i64
  %703 = getelementptr float, ptr %695, i64 %702
  %704 = load float, ptr %703, align 4, !tbaa !20
  %705 = getelementptr inbounds float, ptr %137, i64 %702
  %706 = load float, ptr %705, align 4, !tbaa !20
  %707 = fmul float %704, %706
  %708 = fadd float %699, %707
  %709 = getelementptr float, ptr %436, i64 %702
  %710 = load float, ptr %709, align 4, !tbaa !20
  %711 = add i32 %143, %701
  %712 = zext i32 %711 to i64
  %713 = getelementptr inbounds float, ptr %137, i64 %712
  %714 = load float, ptr %713, align 4, !tbaa !20
  %715 = fmul float %710, %714
  %716 = fadd float %708, %715
  br label %717

717:                                              ; preds = %700, %696, %691
  %718 = phi float [ 0.000000e+00, %691 ], [ %697, %696 ], [ %716, %700 ]
  %719 = icmp eq i32 %692, 0
  %720 = select i1 %146, i1 true, i1 %719
  br i1 %720, label %830, label %761

721:                                              ; preds = %693, %721
  %722 = phi i32 [ %758, %721 ], [ 0, %693 ]
  %723 = phi float [ %757, %721 ], [ 0.000000e+00, %693 ]
  %724 = phi i32 [ %759, %721 ], [ 0, %693 ]
  %725 = add i32 %722, %434
  %726 = zext i32 %725 to i64
  %727 = getelementptr float, ptr %695, i64 %726
  %728 = load float, ptr %727, align 4, !tbaa !20
  %729 = getelementptr inbounds float, ptr %137, i64 %726
  %730 = load float, ptr %729, align 4, !tbaa !20
  %731 = fmul float %728, %730
  %732 = fadd float %723, %731
  %733 = getelementptr float, ptr %436, i64 %726
  %734 = load float, ptr %733, align 4, !tbaa !20
  %735 = add i32 %143, %725
  %736 = zext i32 %735 to i64
  %737 = getelementptr inbounds float, ptr %137, i64 %736
  %738 = load float, ptr %737, align 4, !tbaa !20
  %739 = fmul float %734, %738
  %740 = fadd float %732, %739
  %741 = or disjoint i32 %722, 1
  %742 = add i32 %741, %434
  %743 = zext i32 %742 to i64
  %744 = getelementptr float, ptr %695, i64 %743
  %745 = load float, ptr %744, align 4, !tbaa !20
  %746 = getelementptr inbounds float, ptr %137, i64 %743
  %747 = load float, ptr %746, align 4, !tbaa !20
  %748 = fmul float %745, %747
  %749 = fadd float %740, %748
  %750 = getelementptr float, ptr %436, i64 %743
  %751 = load float, ptr %750, align 4, !tbaa !20
  %752 = add i32 %143, %742
  %753 = zext i32 %752 to i64
  %754 = getelementptr inbounds float, ptr %137, i64 %753
  %755 = load float, ptr %754, align 4, !tbaa !20
  %756 = fmul float %751, %755
  %757 = fadd float %749, %756
  %758 = add nuw i32 %722, 2
  %759 = add i32 %724, 2
  %760 = icmp eq i32 %759, %167
  br i1 %760, label %696, label %721, !llvm.loop !21

761:                                              ; preds = %717
  %762 = zext i32 %692 to i64
  %763 = mul nuw i64 %176, %762
  %764 = getelementptr float, ptr %135, i64 %763
  %765 = mul i64 %680, %148
  %766 = getelementptr float, ptr %764, i64 %765
  %767 = getelementptr float, ptr %150, i64 %763
  %768 = add i32 %692, -1
  %769 = and i32 %692, 3
  %770 = icmp ult i32 %768, 3
  br i1 %770, label %811, label %771

771:                                              ; preds = %761
  %772 = and i32 %692, -4
  br label %773

773:                                              ; preds = %773, %771
  %774 = phi i32 [ 0, %771 ], [ %808, %773 ]
  %775 = phi float [ %718, %771 ], [ %807, %773 ]
  %776 = phi i32 [ 0, %771 ], [ %809, %773 ]
  %777 = zext i32 %774 to i64
  %778 = getelementptr float, ptr %766, i64 %777
  %779 = load float, ptr %778, align 4, !tbaa !20
  %780 = getelementptr float, ptr %767, i64 %777
  %781 = load float, ptr %780, align 4, !tbaa !20
  %782 = fmul float %779, %781
  %783 = fadd float %775, %782
  %784 = or disjoint i32 %774, 1
  %785 = zext i32 %784 to i64
  %786 = getelementptr float, ptr %766, i64 %785
  %787 = load float, ptr %786, align 4, !tbaa !20
  %788 = getelementptr float, ptr %767, i64 %785
  %789 = load float, ptr %788, align 4, !tbaa !20
  %790 = fmul float %787, %789
  %791 = fadd float %783, %790
  %792 = or disjoint i32 %774, 2
  %793 = zext i32 %792 to i64
  %794 = getelementptr float, ptr %766, i64 %793
  %795 = load float, ptr %794, align 4, !tbaa !20
  %796 = getelementptr float, ptr %767, i64 %793
  %797 = load float, ptr %796, align 4, !tbaa !20
  %798 = fmul float %795, %797
  %799 = fadd float %791, %798
  %800 = or disjoint i32 %774, 3
  %801 = zext i32 %800 to i64
  %802 = getelementptr float, ptr %766, i64 %801
  %803 = load float, ptr %802, align 4, !tbaa !20
  %804 = getelementptr float, ptr %767, i64 %801
  %805 = load float, ptr %804, align 4, !tbaa !20
  %806 = fmul float %803, %805
  %807 = fadd float %799, %806
  %808 = add nuw i32 %774, 4
  %809 = add i32 %776, 4
  %810 = icmp eq i32 %809, %772
  br i1 %810, label %811, label %773, !llvm.loop !23

811:                                              ; preds = %773, %761
  %812 = phi float [ poison, %761 ], [ %807, %773 ]
  %813 = phi i32 [ 0, %761 ], [ %808, %773 ]
  %814 = phi float [ %718, %761 ], [ %807, %773 ]
  %815 = icmp eq i32 %769, 0
  br i1 %815, label %830, label %816

816:                                              ; preds = %811, %816
  %817 = phi i32 [ %827, %816 ], [ %813, %811 ]
  %818 = phi float [ %826, %816 ], [ %814, %811 ]
  %819 = phi i32 [ %828, %816 ], [ 0, %811 ]
  %820 = zext i32 %817 to i64
  %821 = getelementptr float, ptr %766, i64 %820
  %822 = load float, ptr %821, align 4, !tbaa !20
  %823 = getelementptr float, ptr %767, i64 %820
  %824 = load float, ptr %823, align 4, !tbaa !20
  %825 = fmul float %822, %824
  %826 = fadd float %818, %825
  %827 = add nuw i32 %817, 1
  %828 = add i32 %819, 1
  %829 = icmp eq i32 %828, %769
  br i1 %829, label %830, label %816, !llvm.loop !30

830:                                              ; preds = %811, %816, %717
  %831 = phi float [ %718, %717 ], [ %812, %811 ], [ %826, %816 ]
  switch i32 %151, label %859 [
    i32 1, label %832
    i32 2, label %835
    i32 3, label %840
    i32 4, label %847
    i32 5, label %853
    i32 6, label %855
  ]

832:                                              ; preds = %830
  %833 = fcmp ogt float %831, 0.000000e+00
  %834 = select i1 %833, float %831, float 0.000000e+00
  br label %859

835:                                              ; preds = %830
  %836 = fmul float %831, 0xBFF7154760000000
  %837 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %836) #3, !srcloc !26
  %838 = fadd float %837, 1.000000e+00
  %839 = fdiv float 1.000000e+00, %838
  br label %859

840:                                              ; preds = %830
  %841 = fmul float %831, -2.000000e+00
  %842 = fmul float %841, 0x3FF7154760000000
  %843 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %842) #3, !srcloc !26
  %844 = fadd float %843, 1.000000e+00
  %845 = fdiv float 2.000000e+00, %844
  %846 = fadd float %845, -1.000000e+00
  br label %859

847:                                              ; preds = %830
  %848 = fcmp ult float %831, 0.000000e+00
  br i1 %848, label %849, label %859

849:                                              ; preds = %847
  %850 = fmul float %831, 0x3FF7154760000000
  %851 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %850) #3, !srcloc !26
  %852 = fadd float %851, -1.000000e+00
  br label %859

853:                                              ; preds = %830
  %854 = fmul float %831, %152
  br label %859

855:                                              ; preds = %830
  %856 = fcmp ult float %831, 0.000000e+00
  br i1 %856, label %857, label %859

857:                                              ; preds = %855
  %858 = fmul float %831, %152
  br label %859

859:                                              ; preds = %857, %855, %853, %849, %847, %840, %835, %832, %830, %679, %682
  %860 = phi float [ 0x7FF8000000000000, %682 ], [ 0x7FF8000000000000, %679 ], [ %854, %853 ], [ %846, %840 ], [ %839, %835 ], [ %834, %832 ], [ %852, %849 ], [ %831, %847 ], [ %858, %857 ], [ %831, %855 ], [ %831, %830 ]
  %861 = getelementptr inbounds float, ptr %17, i64 %661
  store float %860, ptr %861, align 4, !tbaa !20
  %862 = fsub float %860, %213
  %863 = fmul float %862, 0x3FF7154760000000
  %864 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %863) #3, !srcloc !26
  %865 = fdiv float %864, %431
  %866 = getelementptr float, ptr %156, i64 %661
  store float %865, ptr %866, align 4, !tbaa !20
  br label %867

867:                                              ; preds = %655, %859
  %868 = add nuw nsw i64 %646, 1
  %869 = icmp slt i64 %868, %196
  br i1 %869, label %645, label %870, !llvm.loop !31

870:                                              ; preds = %867, %430, %195
  %871 = add i64 %171, %12
  %872 = icmp ult i64 %871, %7
  br i1 %872, label %170, label %169, !llvm.loop !32
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_output_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 128
  %3 = load i32, ptr %2, align 8, !tbaa !33
  %4 = icmp eq i32 %3, 0
  %5 = getelementptr inbounds i8, ptr %0, i64 104
  %6 = load i32, ptr %5, align 8
  %7 = getelementptr inbounds i8, ptr %0, i64 116
  %8 = load i32, ptr %7, align 4
  %9 = select i1 %4, i32 %8, i32 %6
  %10 = getelementptr inbounds i8, ptr %0, i64 88
  %11 = load i64, ptr %10, align 8, !tbaa !6
  %12 = zext i32 %9 to i64
  %13 = mul i64 %11, %12
  %14 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %15 = zext nneg i32 %14 to i64
  %16 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = mul nuw nsw i64 %15, %17
  %19 = getelementptr inbounds i8, ptr %0, i64 96
  %20 = load i64, ptr %19, align 8, !tbaa !14
  %21 = getelementptr inbounds i8, ptr %0, i64 56
  %22 = load i64, ptr %21, align 8, !tbaa !34
  %23 = inttoptr i64 %22 to ptr
  %24 = getelementptr inbounds i8, ptr %0, i64 24
  %25 = load i64, ptr %24, align 8, !tbaa !35
  %26 = inttoptr i64 %25 to ptr
  %27 = getelementptr inbounds i8, ptr %0, i64 64
  %28 = load i64, ptr %27, align 8, !tbaa !36
  %29 = inttoptr i64 %28 to ptr
  %30 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %31 = zext nneg i32 %30 to i64
  %32 = mul nuw nsw i64 %31, %17
  %33 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %34 = zext nneg i32 %33 to i64
  %35 = add nuw nsw i64 %32, %34
  %36 = icmp ult i64 %35, %13
  br i1 %36, label %37, label %64

37:                                               ; preds = %1
  %38 = getelementptr inbounds i8, ptr %0, i64 72
  %39 = load i64, ptr %38, align 8, !tbaa !15
  %40 = inttoptr i64 %39 to ptr
  %41 = load i64, ptr %0, align 8, !tbaa !16
  %42 = getelementptr inbounds i8, ptr %0, i64 120
  %43 = load i32, ptr %42, align 8, !tbaa !17
  %44 = icmp eq i32 %43, 4
  %45 = inttoptr i64 %41 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 112
  %47 = load i32, ptr %46, align 8
  %48 = getelementptr inbounds i8, ptr %0, i64 8
  %49 = load i64, ptr %48, align 8
  %50 = inttoptr i64 %49 to ptr
  %51 = getelementptr inbounds i8, ptr %0, i64 16
  %52 = load i64, ptr %51, align 8
  %53 = icmp eq i64 %52, 0
  %54 = inttoptr i64 %52 to ptr
  %55 = getelementptr inbounds i8, ptr %0, i64 80
  %56 = load i64, ptr %55, align 8
  %57 = zext i32 %47 to i64
  %58 = mul i64 %20, %57
  %59 = getelementptr float, ptr %40, i64 %58
  %60 = icmp eq i64 %22, 0
  %61 = zext i32 %6 to i64
  %62 = zext i32 %8 to i64
  %63 = uitofp i32 %47 to float
  br label %65

64:                                               ; preds = %175, %1
  ret void

65:                                               ; preds = %37, %175
  %66 = phi i64 [ %35, %37 ], [ %178, %175 ]
  %67 = freeze i64 %66
  %68 = freeze i64 %12
  %69 = udiv i64 %67, %68
  %70 = mul i64 %69, %68
  %71 = sub i64 %67, %70
  %72 = trunc nuw i64 %71 to i32
  br i1 %44, label %73, label %77

73:                                               ; preds = %65
  %74 = getelementptr inbounds i32, ptr %45, i64 %69
  %75 = load i32, ptr %74, align 4, !tbaa !18
  %76 = sext i32 %75 to i64
  br label %80

77:                                               ; preds = %65
  %78 = getelementptr inbounds i64, ptr %45, i64 %69
  %79 = load i64, ptr %78, align 8, !tbaa !19
  br label %80

80:                                               ; preds = %73, %77
  %81 = phi i64 [ %76, %73 ], [ %79, %77 ]
  %82 = add nuw i64 %69, 1
  br i1 %44, label %83, label %87

83:                                               ; preds = %80
  %84 = getelementptr inbounds i32, ptr %45, i64 %82
  %85 = load i32, ptr %84, align 4, !tbaa !18
  %86 = sext i32 %85 to i64
  br label %90

87:                                               ; preds = %80
  %88 = getelementptr inbounds i64, ptr %45, i64 %82
  %89 = load i64, ptr %88, align 8, !tbaa !19
  br label %90

90:                                               ; preds = %83, %87
  %91 = phi i64 [ %86, %83 ], [ %89, %87 ]
  %92 = icmp slt i64 %81, 0
  %93 = icmp slt i64 %91, %81
  %94 = or i1 %92, %93
  %95 = icmp ugt i64 %91, %20
  %96 = select i1 %94, i1 true, i1 %95
  br i1 %96, label %175, label %97

97:                                               ; preds = %90
  br i1 %4, label %100, label %98

98:                                               ; preds = %97
  %99 = udiv i32 %72, %8
  br label %100

100:                                              ; preds = %97, %98
  %101 = phi i32 [ %99, %98 ], [ 0, %97 ]
  %102 = add nuw i32 %101, 1
  %103 = select i1 %4, i32 %47, i32 %102
  %104 = icmp ult i32 %101, %103
  br i1 %104, label %105, label %118

105:                                              ; preds = %100
  %106 = urem i32 %72, %8
  %107 = icmp slt i64 %81, %91
  %108 = zext i32 %106 to i64
  %109 = getelementptr float, ptr %26, i64 %108
  br label %110

110:                                              ; preds = %105, %122
  %111 = phi float [ 0.000000e+00, %105 ], [ %124, %122 ]
  %112 = phi i32 [ %101, %105 ], [ %125, %122 ]
  br i1 %107, label %113, label %122

113:                                              ; preds = %110
  %114 = zext i32 %112 to i64
  %115 = mul i64 %20, %114
  %116 = mul nuw i64 %114, %62
  %117 = getelementptr float, ptr %109, i64 %116
  br label %127

118:                                              ; preds = %122, %100
  %119 = phi float [ 0.000000e+00, %100 ], [ %124, %122 ]
  %120 = fdiv float %119, %63
  %121 = select i1 %4, float %120, float %119
  br label %175

122:                                              ; preds = %171, %110
  %123 = phi float [ 0.000000e+00, %110 ], [ %172, %171 ]
  %124 = fadd float %111, %123
  %125 = add nuw i32 %112, 1
  %126 = icmp eq i32 %125, %103
  br i1 %126, label %118, label %110, !llvm.loop !37

127:                                              ; preds = %113, %171
  %128 = phi i64 [ %81, %113 ], [ %173, %171 ]
  %129 = phi float [ 0.000000e+00, %113 ], [ %172, %171 ]
  br i1 %44, label %130, label %134

130:                                              ; preds = %127
  %131 = getelementptr inbounds i32, ptr %50, i64 %128
  %132 = load i32, ptr %131, align 4, !tbaa !18
  %133 = sext i32 %132 to i64
  br label %137

134:                                              ; preds = %127
  %135 = getelementptr inbounds i64, ptr %50, i64 %128
  %136 = load i64, ptr %135, align 8, !tbaa !19
  br label %137

137:                                              ; preds = %130, %134
  %138 = phi i64 [ %133, %130 ], [ %136, %134 ]
  br i1 %53, label %147, label %139

139:                                              ; preds = %137
  br i1 %44, label %140, label %144

140:                                              ; preds = %139
  %141 = getelementptr inbounds i32, ptr %54, i64 %128
  %142 = load i32, ptr %141, align 4, !tbaa !18
  %143 = sext i32 %142 to i64
  br label %147

144:                                              ; preds = %139
  %145 = getelementptr inbounds i64, ptr %54, i64 %128
  %146 = load i64, ptr %145, align 8, !tbaa !19
  br label %147

147:                                              ; preds = %140, %144, %137
  %148 = phi i64 [ %128, %137 ], [ %143, %140 ], [ %146, %144 ]
  %149 = icmp slt i64 %138, 0
  br i1 %149, label %171, label %150

150:                                              ; preds = %147
  %151 = icmp slt i64 %138, %56
  %152 = icmp sgt i64 %148, -1
  %153 = and i1 %152, %151
  %154 = icmp ult i64 %148, %20
  %155 = select i1 %153, i1 %154, i1 false
  br i1 %155, label %156, label %171

156:                                              ; preds = %150
  %157 = add i64 %148, %115
  %158 = getelementptr float, ptr %59, i64 %157
  %159 = load float, ptr %158, align 4, !tbaa !20
  br i1 %60, label %164, label %160

160:                                              ; preds = %156
  %161 = getelementptr inbounds float, ptr %23, i64 %157
  %162 = load float, ptr %161, align 4, !tbaa !20
  %163 = fmul float %159, %162
  br label %164

164:                                              ; preds = %160, %156
  %165 = phi float [ %163, %160 ], [ %159, %156 ]
  %166 = mul i64 %138, %61
  %167 = getelementptr float, ptr %117, i64 %166
  %168 = load float, ptr %167, align 4, !tbaa !20
  %169 = fmul float %165, %168
  %170 = fadd float %129, %169
  br label %171

171:                                              ; preds = %147, %150, %164
  %172 = phi float [ %170, %164 ], [ %129, %150 ], [ %129, %147 ]
  %173 = add nuw nsw i64 %128, 1
  %174 = icmp slt i64 %173, %91
  br i1 %174, label %127, label %122, !llvm.loop !38

175:                                              ; preds = %90, %118
  %176 = phi float [ %121, %118 ], [ 0x7FF8000000000000, %90 ]
  %177 = getelementptr inbounds float, ptr %29, i64 %66
  store float %176, ptr %177, align 4, !tbaa !20
  %178 = add i64 %66, %18
  %179 = icmp ult i64 %178, %13
  br i1 %179, label %65, label %64, !llvm.loop !39
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { convergent nounwind }

!nvvm.annotations = !{!0, !1}
!llvm.module.flags = !{!2, !3, !4}
!llvm.ident = !{!5}

!0 = !{ptr @nvk_cudnn_gnn_mha_gat_scores_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_gnn_mha_gat_output_f32_v1, !"kernel", i32 1}
!2 = !{i32 1, !"wchar_size", i32 4}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!6 = !{!7, !8, i64 88}
!7 = !{!"_ZTS28nvk_cudnn_gnn_mha_gat_params", !8, i64 0, !8, i64 8, !8, i64 16, !8, i64 24, !8, i64 32, !8, i64 40, !8, i64 48, !8, i64 56, !8, i64 64, !8, i64 72, !8, i64 80, !8, i64 88, !8, i64 96, !11, i64 104, !11, i64 108, !11, i64 112, !11, i64 116, !11, i64 120, !11, i64 124, !11, i64 128, !12, i64 132}
!8 = !{!"long long", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!"int", !9, i64 0}
!12 = !{!"float", !9, i64 0}
!13 = !{!7, !11, i64 112}
!14 = !{!7, !8, i64 96}
!15 = !{!7, !8, i64 72}
!16 = !{!7, !8, i64 0}
!17 = !{!7, !11, i64 120}
!18 = !{!11, !11, i64 0}
!19 = !{!8, !8, i64 0}
!20 = !{!12, !12, i64 0}
!21 = distinct !{!21, !22}
!22 = !{!"llvm.loop.mustprogress"}
!23 = distinct !{!23, !22}
!24 = distinct !{!24, !25}
!25 = !{!"llvm.loop.unroll.disable"}
!26 = !{i64 512}
!27 = distinct !{!27, !22}
!28 = distinct !{!28, !25}
!29 = distinct !{!29, !22}
!30 = distinct !{!30, !25}
!31 = distinct !{!31, !22}
!32 = distinct !{!32, !22}
!33 = !{!7, !11, i64 128}
!34 = !{!7, !8, i64 56}
!35 = !{!7, !8, i64 24}
!36 = !{!7, !8, i64 64}
!37 = distinct !{!37, !22}
!38 = distinct !{!38, !22}
!39 = distinct !{!39, !22}
