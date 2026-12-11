; ModuleID = 'pooling_f32.cu'
source_filename = "pooling_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_resample_params = type { %struct.nvk_cudnn_pooling_params, i64, [4 x i32], i32, i32 }
%struct.nvk_cudnn_pooling_params = type { i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, [4 x i32], [4 x i32], [4 x i32], [4 x i32], i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, float, float }

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_resample_f32(ptr noundef readonly byval(%struct.nvk_cudnn_resample_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
  %3 = load i64, ptr %2, align 8, !tbaa !7
  %4 = getelementptr inbounds i8, ptr %0, i64 176
  %5 = getelementptr inbounds i8, ptr %0, i64 192
  %6 = load i32, ptr %5, align 8, !tbaa !15
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = zext nneg i32 %7 to i64
  %9 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %10 = zext nneg i32 %9 to i64
  %11 = mul nuw nsw i64 %8, %10
  %12 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %13 = zext nneg i32 %12 to i64
  %14 = add nuw nsw i64 %11, %13
  %15 = getelementptr inbounds i8, ptr %0, i64 148
  %16 = load i32, ptr %15, align 4, !tbaa !16
  %17 = icmp eq i32 %16, 0
  %18 = getelementptr inbounds i8, ptr %0, i64 48
  %19 = getelementptr inbounds i8, ptr %0, i64 40
  %20 = load i32, ptr %18, align 8
  %21 = load i32, ptr %19, align 8
  %22 = select i1 %17, i32 %20, i32 %21
  %23 = getelementptr inbounds i8, ptr %0, i64 52
  %24 = getelementptr inbounds i8, ptr %0, i64 44
  %25 = load i32, ptr %23, align 4
  %26 = load i32, ptr %24, align 4
  %27 = select i1 %17, i32 %25, i32 %26
  %28 = zext i32 %22 to i64
  %29 = zext i32 %27 to i64
  %30 = mul nuw i64 %29, %28
  %31 = getelementptr inbounds i8, ptr %0, i64 32
  %32 = load i32, ptr %31, align 8, !tbaa !17
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds i8, ptr %0, i64 36
  %35 = load i32, ptr %34, align 4, !tbaa !18
  %36 = zext i32 %35 to i64
  %37 = mul nuw i64 %36, %33
  %38 = mul i64 %37, %30
  %39 = icmp ult i64 %14, %38
  br i1 %39, label %40, label %617

40:                                               ; preds = %1
  %41 = udiv i64 %14, %30
  %42 = freeze i64 %41
  %43 = freeze i64 %36
  %44 = udiv i64 %42, %43
  %45 = mul i64 %44, %43
  %46 = sub i64 %42, %45
  %47 = freeze i64 %29
  %48 = udiv i64 %14, %47
  %49 = urem i64 %48, %28
  %50 = mul i64 %48, %47
  %51 = sub i64 %14, %50
  %52 = getelementptr inbounds i8, ptr %0, i64 144
  %53 = load i32, ptr %52, align 8, !tbaa !19
  %54 = icmp eq i32 %53, 1
  %55 = getelementptr inbounds i8, ptr %0, i64 120
  %56 = load i32, ptr %55, align 8, !tbaa !20
  %57 = zext i32 %56 to i64
  %58 = getelementptr inbounds i8, ptr %0, i64 124
  %59 = load i32, ptr %58, align 4, !tbaa !21
  %60 = zext i32 %59 to i64
  %61 = mul nuw i64 %60, %57
  br i1 %17, label %62, label %334

62:                                               ; preds = %40
  %63 = getelementptr inbounds i8, ptr %0, i64 136
  %64 = load i32, ptr %63, align 8, !tbaa !22
  %65 = sext i32 %64 to i64
  %66 = mul nsw i64 %49, %65
  %67 = getelementptr inbounds i8, ptr %0, i64 128
  %68 = load i32, ptr %67, align 8, !tbaa !23
  %69 = sext i32 %68 to i64
  %70 = sub nsw i64 %66, %69
  %71 = getelementptr inbounds i8, ptr %0, i64 140
  %72 = load i32, ptr %71, align 4, !tbaa !24
  %73 = sext i32 %72 to i64
  %74 = mul nsw i64 %51, %73
  %75 = getelementptr inbounds i8, ptr %0, i64 132
  %76 = load i32, ptr %75, align 4, !tbaa !25
  %77 = sext i32 %76 to i64
  %78 = sub i64 %74, %77
  %79 = getelementptr inbounds i8, ptr %0, i64 72
  %80 = and i64 %44, 4294967295
  %81 = load i32, ptr %79, align 8, !tbaa !26
  %82 = zext i32 %81 to i64
  %83 = mul nuw i64 %80, %82
  %84 = getelementptr inbounds i8, ptr %0, i64 76
  %85 = load i32, ptr %84, align 4, !tbaa !26
  %86 = zext i32 %85 to i64
  %87 = mul nuw i64 %46, %86
  %88 = add i64 %87, %83
  %89 = getelementptr inbounds i8, ptr %0, i64 80
  %90 = load i32, ptr %89, align 8, !tbaa !26
  %91 = zext i32 %90 to i64
  %92 = mul nuw i64 %49, %91
  %93 = add i64 %88, %92
  %94 = getelementptr inbounds i8, ptr %0, i64 84
  %95 = load i32, ptr %94, align 4, !tbaa !26
  %96 = zext i32 %95 to i64
  %97 = mul nuw i64 %51, %96
  %98 = add i64 %93, %97
  switch i32 %53, label %215 [
    i32 3, label %99
    i32 0, label %99
  ]

99:                                               ; preds = %62, %62
  %100 = sext i32 %56 to i64
  %101 = add nsw i64 %70, %100
  %102 = tail call i64 @llvm.smax.i64(i64 %70, i64 0)
  %103 = zext i32 %21 to i64
  %104 = tail call i64 @llvm.smin.i64(i64 %101, i64 %103)
  %105 = sext i32 %59 to i64
  %106 = add nsw i64 %78, %105
  %107 = tail call i64 @llvm.smax.i64(i64 %78, i64 0)
  %108 = zext i32 %26 to i64
  %109 = tail call i64 @llvm.smin.i64(i64 %106, i64 %108)
  %110 = icmp slt i64 %102, %104
  %111 = icmp slt i64 %107, %109
  %112 = getelementptr inbounds i8, ptr %0, i64 56
  %113 = load i32, ptr %112, align 8
  %114 = zext i32 %113 to i64
  %115 = mul nuw i64 %80, %114
  %116 = getelementptr inbounds i8, ptr %0, i64 60
  %117 = load i32, ptr %116, align 4
  %118 = zext i32 %117 to i64
  %119 = mul nuw i64 %46, %118
  %120 = getelementptr inbounds i8, ptr %0, i64 64
  %121 = load i32, ptr %120, align 8
  %122 = zext i32 %121 to i64
  %123 = getelementptr inbounds i8, ptr %0, i64 68
  %124 = load i32, ptr %123, align 4
  %125 = zext i32 %124 to i64
  %126 = load i64, ptr %0, align 8
  %127 = inttoptr i64 %126 to ptr
  %128 = getelementptr float, ptr %127, i64 %115
  %129 = getelementptr float, ptr %128, i64 %119
  %130 = getelementptr inbounds i8, ptr %0, i64 152
  %131 = load i32, ptr %130, align 8
  %132 = icmp eq i32 %131, 0
  br i1 %110, label %133, label %181

133:                                              ; preds = %99, %171
  %134 = phi float [ %175, %171 ], [ undef, %99 ]
  %135 = phi float [ %174, %171 ], [ 0xFFF0000000000000, %99 ]
  %136 = phi i64 [ %176, %171 ], [ %102, %99 ]
  %137 = phi i64 [ %173, %171 ], [ -1, %99 ]
  br i1 %111, label %138, label %171

138:                                              ; preds = %133
  %139 = mul i64 %136, %122
  %140 = getelementptr float, ptr %129, i64 %139
  %141 = sub nsw i64 %136, %70
  %142 = mul nsw i64 %141, %105
  %143 = sub i64 %142, %78
  br label %144

144:                                              ; preds = %138, %168
  %145 = phi float [ %134, %138 ], [ %167, %168 ]
  %146 = phi float [ %135, %138 ], [ %166, %168 ]
  %147 = phi i64 [ %107, %138 ], [ %169, %168 ]
  %148 = phi i64 [ %137, %138 ], [ %164, %168 ]
  %149 = mul i64 %147, %125
  %150 = getelementptr float, ptr %140, i64 %149
  %151 = load float, ptr %150, align 4, !tbaa !27
  %152 = fcmp uno float %151, 0.000000e+00
  br i1 %152, label %153, label %156

153:                                              ; preds = %144
  br i1 %132, label %163, label %154

154:                                              ; preds = %153
  %155 = add i64 %143, %147
  br label %163

156:                                              ; preds = %144
  %157 = icmp slt i64 %148, 0
  %158 = fcmp ogt float %151, %146
  %159 = select i1 %157, i1 true, i1 %158
  %160 = add i64 %143, %147
  %161 = select i1 %159, i64 %160, i64 %148
  %162 = select i1 %159, float %151, float %146
  br label %163

163:                                              ; preds = %156, %154, %153
  %164 = phi i64 [ %148, %153 ], [ %155, %154 ], [ %161, %156 ]
  %165 = phi i32 [ 10, %153 ], [ 1, %154 ], [ 0, %156 ]
  %166 = phi float [ %146, %153 ], [ %146, %154 ], [ %162, %156 ]
  %167 = phi float [ %145, %153 ], [ %151, %154 ], [ %145, %156 ]
  switch i32 %165, label %171 [
    i32 0, label %168
    i32 10, label %168
  ]

168:                                              ; preds = %163, %163
  %169 = add nuw nsw i64 %147, 1
  %170 = icmp slt i64 %169, %109
  br i1 %170, label %144, label %171, !llvm.loop !28

171:                                              ; preds = %168, %163, %133
  %172 = phi i1 [ false, %133 ], [ false, %168 ], [ true, %163 ]
  %173 = phi i64 [ %137, %133 ], [ %164, %163 ], [ %164, %168 ]
  %174 = phi float [ %135, %133 ], [ %166, %163 ], [ %166, %168 ]
  %175 = phi float [ %134, %133 ], [ %167, %163 ], [ %167, %168 ]
  %176 = add nuw nsw i64 %136, 1
  %177 = icmp sge i64 %176, %104
  %178 = select i1 %172, i1 true, i1 %177
  br i1 %178, label %179, label %133, !llvm.loop !30

179:                                              ; preds = %171
  %180 = select i1 %172, float %175, float %174
  br label %181

181:                                              ; preds = %179, %99
  %182 = phi float [ 0xFFF0000000000000, %99 ], [ %180, %179 ]
  %183 = phi i64 [ -1, %99 ], [ %173, %179 ]
  %184 = icmp eq i32 %6, 0
  br i1 %184, label %315, label %185

185:                                              ; preds = %181
  %186 = load i32, ptr %4, align 8, !tbaa !26
  %187 = zext i32 %186 to i64
  %188 = mul nuw i64 %80, %187
  %189 = getelementptr inbounds i8, ptr %0, i64 180
  %190 = load i32, ptr %189, align 4, !tbaa !26
  %191 = zext i32 %190 to i64
  %192 = mul nuw i64 %46, %191
  %193 = add i64 %192, %188
  %194 = getelementptr inbounds i8, ptr %0, i64 184
  %195 = load i32, ptr %194, align 8, !tbaa !26
  %196 = zext i32 %195 to i64
  %197 = mul nuw i64 %49, %196
  %198 = add i64 %193, %197
  %199 = getelementptr inbounds i8, ptr %0, i64 188
  %200 = load i32, ptr %199, align 4, !tbaa !26
  %201 = zext i32 %200 to i64
  %202 = mul nuw i64 %51, %201
  %203 = add i64 %198, %202
  switch i32 %6, label %212 [
    i32 1, label %204
    i32 4, label %208
  ]

204:                                              ; preds = %185
  %205 = trunc i64 %183 to i8
  %206 = inttoptr i64 %3 to ptr
  %207 = getelementptr inbounds i8, ptr %206, i64 %203
  store i8 %205, ptr %207, align 1, !tbaa !31
  br label %315

208:                                              ; preds = %185
  %209 = trunc i64 %183 to i32
  %210 = inttoptr i64 %3 to ptr
  %211 = getelementptr inbounds i32, ptr %210, i64 %203
  store i32 %209, ptr %211, align 4, !tbaa !26
  br label %315

212:                                              ; preds = %185
  %213 = inttoptr i64 %3 to ptr
  %214 = getelementptr inbounds i64, ptr %213, i64 %203
  store i64 %183, ptr %214, align 8, !tbaa !32
  br label %315

215:                                              ; preds = %62
  %216 = sext i32 %56 to i64
  %217 = add nsw i64 %70, %216
  %218 = tail call i64 @llvm.smax.i64(i64 %70, i64 0)
  %219 = zext i32 %21 to i64
  %220 = tail call i64 @llvm.smin.i64(i64 %217, i64 %219)
  %221 = sext i32 %59 to i64
  %222 = add i64 %78, %221
  %223 = tail call i64 @llvm.smax.i64(i64 %78, i64 0)
  %224 = zext i32 %26 to i64
  %225 = tail call i64 @llvm.smin.i64(i64 %222, i64 %224)
  br i1 %54, label %234, label %226

226:                                              ; preds = %215
  %227 = icmp sgt i64 %220, %218
  %228 = icmp sgt i64 %225, %223
  %229 = select i1 %227, i1 %228, i1 false
  %230 = sub nsw i64 %220, %218
  %231 = sub nsw i64 %225, %223
  %232 = mul i64 %231, %230
  %233 = select i1 %229, i64 %232, i64 0
  br label %234

234:                                              ; preds = %215, %226
  %235 = phi i64 [ %233, %226 ], [ %61, %215 ]
  %236 = icmp slt i64 %218, %220
  %237 = icmp slt i64 %223, %225
  %238 = getelementptr inbounds i8, ptr %0, i64 56
  %239 = load i32, ptr %238, align 8
  %240 = zext i32 %239 to i64
  %241 = mul nuw i64 %80, %240
  %242 = getelementptr inbounds i8, ptr %0, i64 60
  %243 = load i32, ptr %242, align 4
  %244 = zext i32 %243 to i64
  %245 = mul nuw i64 %46, %244
  %246 = getelementptr inbounds i8, ptr %0, i64 64
  %247 = load i32, ptr %246, align 8
  %248 = zext i32 %247 to i64
  %249 = getelementptr inbounds i8, ptr %0, i64 68
  %250 = load i32, ptr %249, align 4
  %251 = zext i32 %250 to i64
  %252 = load i64, ptr %0, align 8
  %253 = inttoptr i64 %252 to ptr
  %254 = getelementptr float, ptr %253, i64 %241
  %255 = getelementptr float, ptr %254, i64 %245
  br i1 %236, label %256, label %262

256:                                              ; preds = %234
  %257 = sub i64 %225, %223
  %258 = and i64 %257, 3
  %259 = icmp eq i64 %258, 0
  %260 = sub i64 %223, %225
  %261 = icmp ugt i64 %260, -4
  br label %266

262:                                              ; preds = %287, %234
  %263 = phi float [ 0.000000e+00, %234 ], [ %288, %287 ]
  %264 = uitofp i64 %235 to float
  %265 = fdiv float %263, %264
  br label %315

266:                                              ; preds = %256, %287
  %267 = phi float [ %288, %287 ], [ 0.000000e+00, %256 ]
  %268 = phi i64 [ %289, %287 ], [ %218, %256 ]
  br i1 %237, label %269, label %287

269:                                              ; preds = %266
  %270 = mul i64 %268, %248
  %271 = getelementptr float, ptr %255, i64 %270
  br i1 %259, label %283, label %272

272:                                              ; preds = %269, %272
  %273 = phi float [ %279, %272 ], [ %267, %269 ]
  %274 = phi i64 [ %280, %272 ], [ %223, %269 ]
  %275 = phi i64 [ %281, %272 ], [ 0, %269 ]
  %276 = mul i64 %274, %251
  %277 = getelementptr float, ptr %271, i64 %276
  %278 = load float, ptr %277, align 4, !tbaa !27
  %279 = fadd float %273, %278
  %280 = add nuw nsw i64 %274, 1
  %281 = add i64 %275, 1
  %282 = icmp eq i64 %281, %258
  br i1 %282, label %283, label %272, !llvm.loop !33

283:                                              ; preds = %272, %269
  %284 = phi float [ %267, %269 ], [ %279, %272 ]
  %285 = phi i64 [ %223, %269 ], [ %280, %272 ]
  %286 = phi float [ poison, %269 ], [ %279, %272 ]
  br i1 %261, label %287, label %291

287:                                              ; preds = %283, %291, %266
  %288 = phi float [ %267, %266 ], [ %286, %283 ], [ %312, %291 ]
  %289 = add nuw nsw i64 %268, 1
  %290 = icmp slt i64 %289, %220
  br i1 %290, label %266, label %262, !llvm.loop !35

291:                                              ; preds = %283, %291
  %292 = phi float [ %312, %291 ], [ %284, %283 ]
  %293 = phi i64 [ %313, %291 ], [ %285, %283 ]
  %294 = mul i64 %293, %251
  %295 = getelementptr float, ptr %271, i64 %294
  %296 = load float, ptr %295, align 4, !tbaa !27
  %297 = fadd float %292, %296
  %298 = add nuw nsw i64 %293, 1
  %299 = mul i64 %298, %251
  %300 = getelementptr float, ptr %271, i64 %299
  %301 = load float, ptr %300, align 4, !tbaa !27
  %302 = fadd float %297, %301
  %303 = add nuw nsw i64 %293, 2
  %304 = mul i64 %303, %251
  %305 = getelementptr float, ptr %271, i64 %304
  %306 = load float, ptr %305, align 4, !tbaa !27
  %307 = fadd float %302, %306
  %308 = add nuw nsw i64 %293, 3
  %309 = mul i64 %308, %251
  %310 = getelementptr float, ptr %271, i64 %309
  %311 = load float, ptr %310, align 4, !tbaa !27
  %312 = fadd float %307, %311
  %313 = add nuw nsw i64 %293, 4
  %314 = icmp slt i64 %313, %225
  br i1 %314, label %291, label %287, !llvm.loop !36

315:                                              ; preds = %181, %204, %208, %212, %262
  %316 = phi float [ %265, %262 ], [ %182, %212 ], [ %182, %208 ], [ %182, %204 ], [ %182, %181 ]
  %317 = getelementptr inbounds i8, ptr %0, i64 164
  %318 = load float, ptr %317, align 4, !tbaa !37
  %319 = fcmp oeq float %318, 0.000000e+00
  %320 = getelementptr inbounds i8, ptr %0, i64 8
  %321 = load i64, ptr %320, align 8, !tbaa !38
  %322 = inttoptr i64 %321 to ptr
  br i1 %319, label %327, label %323

323:                                              ; preds = %315
  %324 = getelementptr inbounds float, ptr %322, i64 %98
  %325 = load float, ptr %324, align 4, !tbaa !27
  %326 = fmul float %318, %325
  br label %327

327:                                              ; preds = %315, %323
  %328 = phi float [ %326, %323 ], [ 0.000000e+00, %315 ]
  %329 = getelementptr inbounds i8, ptr %0, i64 160
  %330 = load float, ptr %329, align 8, !tbaa !39
  %331 = fmul float %316, %330
  %332 = fadd float %328, %331
  %333 = getelementptr inbounds float, ptr %322, i64 %98
  store float %332, ptr %333, align 4, !tbaa !27
  br label %617

334:                                              ; preds = %40
  %335 = getelementptr inbounds i8, ptr %0, i64 128
  %336 = load i32, ptr %335, align 8, !tbaa !23
  %337 = getelementptr inbounds i8, ptr %0, i64 136
  %338 = load i32, ptr %337, align 8, !tbaa !22
  %339 = sext i32 %336 to i64
  %340 = add nsw i64 %49, %339
  %341 = sext i32 %56 to i64
  %342 = sub nsw i64 %340, %341
  %343 = sext i32 %338 to i64
  %344 = freeze i64 %342
  %345 = freeze i64 %343
  %346 = sdiv i64 %344, %345
  %347 = mul i64 %346, %345
  %348 = sub i64 %344, %347
  %349 = ashr i64 %348, 63
  %350 = add nsw i64 %349, %346
  %351 = freeze i64 %340
  %352 = freeze i64 %343
  %353 = sdiv i64 %351, %352
  %354 = mul i64 %353, %352
  %355 = sub i64 %351, %354
  %356 = ashr i64 %355, 63
  %357 = add nsw i64 %353, 1
  %358 = add nsw i64 %357, %356
  %359 = tail call i64 @llvm.smax.i64(i64 %350, i64 -1)
  %360 = zext i32 %20 to i64
  %361 = tail call i64 @llvm.smin.i64(i64 %358, i64 %360)
  %362 = getelementptr inbounds i8, ptr %0, i64 132
  %363 = load i32, ptr %362, align 4, !tbaa !25
  %364 = getelementptr inbounds i8, ptr %0, i64 140
  %365 = load i32, ptr %364, align 4, !tbaa !24
  %366 = sext i32 %363 to i64
  %367 = add nsw i64 %51, %366
  %368 = sext i32 %59 to i64
  %369 = sub nsw i64 %367, %368
  %370 = sext i32 %365 to i64
  %371 = freeze i64 %369
  %372 = freeze i64 %370
  %373 = sdiv i64 %371, %372
  %374 = mul i64 %373, %372
  %375 = sub i64 %371, %374
  %376 = ashr i64 %375, 63
  %377 = add nsw i64 %376, %373
  %378 = freeze i64 %367
  %379 = freeze i64 %370
  %380 = sdiv i64 %378, %379
  %381 = mul i64 %380, %379
  %382 = sub i64 %378, %381
  %383 = ashr i64 %382, 63
  %384 = add nsw i64 %380, 1
  %385 = add nsw i64 %384, %383
  %386 = tail call i64 @llvm.smax.i64(i64 %377, i64 -1)
  %387 = zext i32 %25 to i64
  %388 = tail call i64 @llvm.smin.i64(i64 %385, i64 %387)
  %389 = add nsw i64 %359, 1
  %390 = icmp slt i64 %389, %361
  %391 = add nsw i64 %386, 1
  %392 = icmp slt i64 %391, %388
  %393 = getelementptr inbounds i8, ptr %0, i64 88
  %394 = and i64 %44, 4294967295
  %395 = load i32, ptr %393, align 8
  %396 = zext i32 %395 to i64
  %397 = mul nuw i64 %394, %396
  %398 = getelementptr inbounds i8, ptr %0, i64 92
  %399 = load i32, ptr %398, align 4
  %400 = zext i32 %399 to i64
  %401 = mul nuw i64 %46, %400
  %402 = add i64 %401, %397
  %403 = getelementptr inbounds i8, ptr %0, i64 96
  %404 = load i32, ptr %403, align 8
  %405 = zext i32 %404 to i64
  %406 = getelementptr inbounds i8, ptr %0, i64 100
  %407 = load i32, ptr %406, align 4
  %408 = zext i32 %407 to i64
  %409 = icmp eq i32 %6, 0
  %410 = load i32, ptr %4, align 8
  %411 = zext i32 %410 to i64
  %412 = mul nuw i64 %394, %411
  %413 = getelementptr inbounds i8, ptr %0, i64 180
  %414 = load i32, ptr %413, align 4
  %415 = zext i32 %414 to i64
  %416 = mul nuw i64 %46, %415
  %417 = add i64 %416, %412
  %418 = getelementptr inbounds i8, ptr %0, i64 184
  %419 = load i32, ptr %418, align 8
  %420 = zext i32 %419 to i64
  %421 = getelementptr inbounds i8, ptr %0, i64 188
  %422 = load i32, ptr %421, align 4
  %423 = zext i32 %422 to i64
  %424 = inttoptr i64 %3 to ptr
  %425 = zext i32 %21 to i64
  %426 = zext i32 %26 to i64
  %427 = getelementptr inbounds i8, ptr %0, i64 56
  %428 = load i32, ptr %427, align 8
  %429 = zext i32 %428 to i64
  %430 = mul nuw i64 %394, %429
  %431 = getelementptr inbounds i8, ptr %0, i64 60
  %432 = load i32, ptr %431, align 4
  %433 = zext i32 %432 to i64
  %434 = mul nuw i64 %46, %433
  %435 = getelementptr inbounds i8, ptr %0, i64 64
  %436 = load i32, ptr %435, align 8
  %437 = zext i32 %436 to i64
  %438 = getelementptr inbounds i8, ptr %0, i64 68
  %439 = load i32, ptr %438, align 4
  %440 = zext i32 %439 to i64
  %441 = load i64, ptr %0, align 8
  %442 = inttoptr i64 %441 to ptr
  %443 = getelementptr float, ptr %442, i64 %430
  %444 = getelementptr float, ptr %443, i64 %434
  %445 = getelementptr inbounds i8, ptr %0, i64 152
  %446 = load i32, ptr %445, align 8
  %447 = icmp eq i32 %446, 0
  %448 = getelementptr inbounds i8, ptr %0, i64 16
  %449 = load i64, ptr %448, align 8
  %450 = inttoptr i64 %449 to ptr
  %451 = load i32, ptr %19, align 8
  %452 = zext i32 %451 to i64
  %453 = load i32, ptr %24, align 4
  %454 = zext i32 %453 to i64
  br i1 %390, label %455, label %457

455:                                              ; preds = %334
  %456 = select i1 %447, i32 10, i32 1
  br label %488

457:                                              ; preds = %484, %334
  %458 = phi float [ 0.000000e+00, %334 ], [ %485, %484 ]
  %459 = getelementptr inbounds i8, ptr %0, i64 104
  %460 = load i32, ptr %459, align 8, !tbaa !26
  %461 = zext i32 %460 to i64
  %462 = mul nuw i64 %394, %461
  %463 = getelementptr inbounds i8, ptr %0, i64 108
  %464 = load i32, ptr %463, align 4, !tbaa !26
  %465 = zext i32 %464 to i64
  %466 = mul nuw i64 %46, %465
  %467 = add i64 %466, %462
  %468 = getelementptr inbounds i8, ptr %0, i64 112
  %469 = load i32, ptr %468, align 8, !tbaa !26
  %470 = zext i32 %469 to i64
  %471 = mul nuw i64 %49, %470
  %472 = add i64 %467, %471
  %473 = getelementptr inbounds i8, ptr %0, i64 116
  %474 = load i32, ptr %473, align 4, !tbaa !26
  %475 = zext i32 %474 to i64
  %476 = mul nuw i64 %51, %475
  %477 = add i64 %472, %476
  %478 = getelementptr inbounds i8, ptr %0, i64 164
  %479 = load float, ptr %478, align 4, !tbaa !37
  %480 = fcmp oeq float %479, 0.000000e+00
  %481 = getelementptr inbounds i8, ptr %0, i64 24
  %482 = load i64, ptr %481, align 8, !tbaa !40
  %483 = inttoptr i64 %482 to ptr
  br i1 %480, label %610, label %606

484:                                              ; preds = %602, %488
  %485 = phi float [ %490, %488 ], [ %603, %602 ]
  %486 = add nsw i64 %489, 1
  %487 = icmp slt i64 %486, %361
  br i1 %487, label %488, label %457, !llvm.loop !41

488:                                              ; preds = %455, %484
  %489 = phi i64 [ %486, %484 ], [ %389, %455 ]
  %490 = phi float [ %485, %484 ], [ 0.000000e+00, %455 ]
  br i1 %392, label %491, label %484

491:                                              ; preds = %488
  %492 = mul nsw i64 %489, %343
  %493 = sub nsw i64 %492, %339
  %494 = mul i64 %489, %405
  %495 = add i64 %402, %494
  %496 = mul i64 %489, %420
  %497 = add i64 %417, %496
  %498 = add nsw i64 %493, %341
  %499 = tail call i64 @llvm.smax.i64(i64 %493, i64 0)
  %500 = tail call i64 @llvm.smin.i64(i64 %498, i64 %425)
  %501 = icmp slt i64 %499, %500
  %502 = sub nsw i64 %49, %493
  %503 = mul nsw i64 %502, %368
  %504 = add nsw i64 %503, %51
  %505 = tail call i64 @llvm.smin.i64(i64 %498, i64 %452)
  %506 = icmp sgt i64 %505, %499
  %507 = sub nsw i64 %505, %499
  br label %508

508:                                              ; preds = %491, %602
  %509 = phi i64 [ %391, %491 ], [ %604, %602 ]
  %510 = phi float [ %490, %491 ], [ %603, %602 ]
  %511 = mul nsw i64 %509, %370
  %512 = sub nsw i64 %511, %366
  %513 = mul i64 %509, %408
  %514 = add i64 %495, %513
  switch i32 %53, label %585 [
    i32 3, label %515
    i32 0, label %515
  ]

515:                                              ; preds = %508, %508
  br i1 %409, label %530, label %516

516:                                              ; preds = %515
  %517 = mul i64 %509, %423
  %518 = add i64 %497, %517
  switch i32 %6, label %527 [
    i32 1, label %519
    i32 4, label %523
  ]

519:                                              ; preds = %516
  %520 = getelementptr inbounds i8, ptr %424, i64 %518
  %521 = load i8, ptr %520, align 1, !tbaa !31
  %522 = sext i8 %521 to i64
  br label %577

523:                                              ; preds = %516
  %524 = getelementptr inbounds i32, ptr %424, i64 %518
  %525 = load i32, ptr %524, align 4, !tbaa !26
  %526 = sext i32 %525 to i64
  br label %577

527:                                              ; preds = %516
  %528 = getelementptr inbounds i64, ptr %424, i64 %518
  %529 = load i64, ptr %528, align 8, !tbaa !32
  br label %577

530:                                              ; preds = %515
  %531 = add nsw i64 %512, %368
  %532 = tail call i64 @llvm.smax.i64(i64 %512, i64 0)
  %533 = tail call i64 @llvm.smin.i64(i64 %531, i64 %426)
  %534 = icmp slt i64 %532, %533
  br i1 %501, label %535, label %577

535:                                              ; preds = %530, %570
  %536 = phi float [ %573, %570 ], [ 0xFFF0000000000000, %530 ]
  %537 = phi i64 [ %574, %570 ], [ %499, %530 ]
  %538 = phi i64 [ %572, %570 ], [ -1, %530 ]
  br i1 %534, label %539, label %570

539:                                              ; preds = %535
  %540 = mul i64 %537, %437
  %541 = getelementptr float, ptr %444, i64 %540
  %542 = sub nsw i64 %537, %493
  %543 = mul nsw i64 %542, %368
  %544 = sub i64 %543, %512
  br label %545

545:                                              ; preds = %539, %567
  %546 = phi float [ %536, %539 ], [ %566, %567 ]
  %547 = phi i64 [ %532, %539 ], [ %568, %567 ]
  %548 = phi i64 [ %538, %539 ], [ %564, %567 ]
  %549 = mul i64 %547, %440
  %550 = getelementptr float, ptr %541, i64 %549
  %551 = load float, ptr %550, align 4, !tbaa !27
  %552 = fcmp uno float %551, 0.000000e+00
  br i1 %552, label %553, label %556

553:                                              ; preds = %545
  %554 = add i64 %544, %547
  %555 = select i1 %447, i64 %548, i64 %554
  br label %563

556:                                              ; preds = %545
  %557 = icmp slt i64 %548, 0
  %558 = fcmp ogt float %551, %546
  %559 = select i1 %557, i1 true, i1 %558
  %560 = add i64 %544, %547
  %561 = select i1 %559, i64 %560, i64 %548
  %562 = select i1 %559, float %551, float %546
  br label %563

563:                                              ; preds = %553, %556
  %564 = phi i64 [ %561, %556 ], [ %555, %553 ]
  %565 = phi i32 [ 0, %556 ], [ %456, %553 ]
  %566 = phi float [ %562, %556 ], [ %546, %553 ]
  switch i32 %565, label %570 [
    i32 0, label %567
    i32 10, label %567
  ]

567:                                              ; preds = %563, %563
  %568 = add nuw nsw i64 %547, 1
  %569 = icmp slt i64 %568, %533
  br i1 %569, label %545, label %570, !llvm.loop !28

570:                                              ; preds = %567, %563, %535
  %571 = phi i1 [ true, %535 ], [ true, %567 ], [ false, %563 ]
  %572 = phi i64 [ %538, %535 ], [ %564, %563 ], [ %564, %567 ]
  %573 = phi float [ %536, %535 ], [ %566, %563 ], [ %566, %567 ]
  %574 = add nuw nsw i64 %537, 1
  %575 = icmp slt i64 %574, %500
  %576 = select i1 %571, i1 %575, i1 false
  br i1 %576, label %535, label %577, !llvm.loop !30

577:                                              ; preds = %570, %530, %527, %523, %519
  %578 = phi i64 [ %529, %527 ], [ %526, %523 ], [ %522, %519 ], [ -1, %530 ], [ %572, %570 ]
  %579 = sub i64 %504, %512
  %580 = icmp eq i64 %578, %579
  br i1 %580, label %581, label %602

581:                                              ; preds = %577
  %582 = getelementptr inbounds float, ptr %450, i64 %514
  %583 = load float, ptr %582, align 4, !tbaa !27
  %584 = fadd float %510, %583
  br label %602

585:                                              ; preds = %508
  br i1 %54, label %595, label %586

586:                                              ; preds = %585
  %587 = add nsw i64 %512, %368
  %588 = tail call i64 @llvm.smax.i64(i64 %512, i64 0)
  %589 = tail call i64 @llvm.smin.i64(i64 %587, i64 %454)
  %590 = icmp sgt i64 %589, %588
  %591 = select i1 %506, i1 %590, i1 false
  %592 = sub nsw i64 %589, %588
  %593 = mul i64 %592, %507
  %594 = select i1 %591, i64 %593, i64 0
  br label %595

595:                                              ; preds = %586, %585
  %596 = phi i64 [ %594, %586 ], [ %61, %585 ]
  %597 = getelementptr inbounds float, ptr %450, i64 %514
  %598 = load float, ptr %597, align 4, !tbaa !27
  %599 = uitofp i64 %596 to float
  %600 = fdiv float %598, %599
  %601 = fadd float %510, %600
  br label %602

602:                                              ; preds = %577, %581, %595
  %603 = phi float [ %601, %595 ], [ %584, %581 ], [ %510, %577 ]
  %604 = add nsw i64 %509, 1
  %605 = icmp slt i64 %604, %388
  br i1 %605, label %508, label %484, !llvm.loop !42

606:                                              ; preds = %457
  %607 = getelementptr inbounds float, ptr %483, i64 %477
  %608 = load float, ptr %607, align 4, !tbaa !27
  %609 = fmul float %479, %608
  br label %610

610:                                              ; preds = %457, %606
  %611 = phi float [ %609, %606 ], [ 0.000000e+00, %457 ]
  %612 = getelementptr inbounds i8, ptr %0, i64 160
  %613 = load float, ptr %612, align 8, !tbaa !39
  %614 = fmul float %458, %613
  %615 = fadd float %611, %614
  %616 = getelementptr inbounds float, ptr %483, i64 %477
  store float %615, ptr %616, align 4, !tbaa !27
  br label %617

617:                                              ; preds = %1, %327, %610
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_resample_f16(ptr noundef readonly byval(%struct.nvk_cudnn_resample_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
  %3 = load i64, ptr %2, align 8, !tbaa !7
  %4 = getelementptr inbounds i8, ptr %0, i64 176
  %5 = getelementptr inbounds i8, ptr %0, i64 192
  %6 = load i32, ptr %5, align 8, !tbaa !15
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = zext nneg i32 %7 to i64
  %9 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %10 = zext nneg i32 %9 to i64
  %11 = mul nuw nsw i64 %8, %10
  %12 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %13 = zext nneg i32 %12 to i64
  %14 = add nuw nsw i64 %11, %13
  %15 = getelementptr inbounds i8, ptr %0, i64 148
  %16 = load i32, ptr %15, align 4, !tbaa !16
  %17 = icmp eq i32 %16, 0
  %18 = getelementptr inbounds i8, ptr %0, i64 48
  %19 = getelementptr inbounds i8, ptr %0, i64 40
  %20 = load i32, ptr %18, align 8
  %21 = load i32, ptr %19, align 8
  %22 = select i1 %17, i32 %20, i32 %21
  %23 = getelementptr inbounds i8, ptr %0, i64 52
  %24 = getelementptr inbounds i8, ptr %0, i64 44
  %25 = load i32, ptr %23, align 4
  %26 = load i32, ptr %24, align 4
  %27 = select i1 %17, i32 %25, i32 %26
  %28 = zext i32 %22 to i64
  %29 = zext i32 %27 to i64
  %30 = mul nuw i64 %29, %28
  %31 = getelementptr inbounds i8, ptr %0, i64 32
  %32 = load i32, ptr %31, align 8, !tbaa !17
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds i8, ptr %0, i64 36
  %35 = load i32, ptr %34, align 4, !tbaa !18
  %36 = zext i32 %35 to i64
  %37 = mul nuw i64 %36, %33
  %38 = mul i64 %37, %30
  %39 = icmp ult i64 %14, %38
  br i1 %39, label %40, label %628

40:                                               ; preds = %1
  %41 = udiv i64 %14, %30
  %42 = freeze i64 %41
  %43 = freeze i64 %36
  %44 = udiv i64 %42, %43
  %45 = mul i64 %44, %43
  %46 = sub i64 %42, %45
  %47 = freeze i64 %29
  %48 = udiv i64 %14, %47
  %49 = urem i64 %48, %28
  %50 = mul i64 %48, %47
  %51 = sub i64 %14, %50
  %52 = getelementptr inbounds i8, ptr %0, i64 144
  %53 = load i32, ptr %52, align 8, !tbaa !19
  %54 = icmp eq i32 %53, 1
  %55 = getelementptr inbounds i8, ptr %0, i64 120
  %56 = load i32, ptr %55, align 8, !tbaa !20
  %57 = zext i32 %56 to i64
  %58 = getelementptr inbounds i8, ptr %0, i64 124
  %59 = load i32, ptr %58, align 4, !tbaa !21
  %60 = zext i32 %59 to i64
  %61 = mul nuw i64 %60, %57
  br i1 %17, label %62, label %307

62:                                               ; preds = %40
  %63 = getelementptr inbounds i8, ptr %0, i64 136
  %64 = load i32, ptr %63, align 8, !tbaa !22
  %65 = sext i32 %64 to i64
  %66 = mul nsw i64 %49, %65
  %67 = getelementptr inbounds i8, ptr %0, i64 128
  %68 = load i32, ptr %67, align 8, !tbaa !23
  %69 = sext i32 %68 to i64
  %70 = sub nsw i64 %66, %69
  %71 = getelementptr inbounds i8, ptr %0, i64 140
  %72 = load i32, ptr %71, align 4, !tbaa !24
  %73 = sext i32 %72 to i64
  %74 = mul nsw i64 %51, %73
  %75 = getelementptr inbounds i8, ptr %0, i64 132
  %76 = load i32, ptr %75, align 4, !tbaa !25
  %77 = sext i32 %76 to i64
  %78 = sub nsw i64 %74, %77
  %79 = getelementptr inbounds i8, ptr %0, i64 72
  %80 = and i64 %44, 4294967295
  %81 = load i32, ptr %79, align 8, !tbaa !26
  %82 = zext i32 %81 to i64
  %83 = mul nuw i64 %80, %82
  %84 = getelementptr inbounds i8, ptr %0, i64 76
  %85 = load i32, ptr %84, align 4, !tbaa !26
  %86 = zext i32 %85 to i64
  %87 = mul nuw i64 %46, %86
  %88 = add i64 %87, %83
  %89 = getelementptr inbounds i8, ptr %0, i64 80
  %90 = load i32, ptr %89, align 8, !tbaa !26
  %91 = zext i32 %90 to i64
  %92 = mul nuw i64 %49, %91
  %93 = add i64 %88, %92
  %94 = getelementptr inbounds i8, ptr %0, i64 84
  %95 = load i32, ptr %94, align 4, !tbaa !26
  %96 = zext i32 %95 to i64
  %97 = mul nuw i64 %51, %96
  %98 = add i64 %93, %97
  switch i32 %53, label %221 [
    i32 3, label %99
    i32 0, label %99
  ]

99:                                               ; preds = %62, %62
  %100 = sext i32 %56 to i64
  %101 = add nsw i64 %70, %100
  %102 = tail call i64 @llvm.smax.i64(i64 %70, i64 0)
  %103 = zext i32 %21 to i64
  %104 = tail call i64 @llvm.smin.i64(i64 %101, i64 %103)
  %105 = sext i32 %59 to i64
  %106 = add nsw i64 %78, %105
  %107 = tail call i64 @llvm.smax.i64(i64 %78, i64 0)
  %108 = zext i32 %26 to i64
  %109 = tail call i64 @llvm.smin.i64(i64 %106, i64 %108)
  %110 = icmp slt i64 %102, %104
  %111 = icmp slt i64 %107, %109
  %112 = getelementptr inbounds i8, ptr %0, i64 56
  %113 = getelementptr inbounds i8, ptr %0, i64 60
  %114 = getelementptr inbounds i8, ptr %0, i64 64
  %115 = getelementptr inbounds i8, ptr %0, i64 68
  %116 = getelementptr inbounds i8, ptr %0, i64 152
  br i1 %110, label %117, label %187

117:                                              ; preds = %99, %177
  %118 = phi float [ %181, %177 ], [ undef, %99 ]
  %119 = phi float [ %180, %177 ], [ 0xFFF0000000000000, %99 ]
  %120 = phi i64 [ %182, %177 ], [ %102, %99 ]
  %121 = phi i64 [ %179, %177 ], [ -1, %99 ]
  br i1 %111, label %122, label %177

122:                                              ; preds = %117
  %123 = sub nsw i64 %120, %70
  br label %124

124:                                              ; preds = %122, %174
  %125 = phi float [ %118, %122 ], [ %173, %174 ]
  %126 = phi float [ %119, %122 ], [ %172, %174 ]
  %127 = phi i64 [ %107, %122 ], [ %175, %174 ]
  %128 = phi i64 [ %121, %122 ], [ %170, %174 ]
  %129 = load i32, ptr %112, align 8, !tbaa !26
  %130 = zext i32 %129 to i64
  %131 = mul nuw i64 %80, %130
  %132 = load i32, ptr %113, align 4, !tbaa !26
  %133 = zext i32 %132 to i64
  %134 = mul nuw i64 %46, %133
  %135 = load i32, ptr %114, align 8, !tbaa !26
  %136 = zext i32 %135 to i64
  %137 = mul i64 %120, %136
  %138 = load i32, ptr %115, align 4, !tbaa !26
  %139 = zext i32 %138 to i64
  %140 = mul i64 %127, %139
  %141 = load i64, ptr %0, align 8, !tbaa !43
  %142 = inttoptr i64 %141 to ptr
  %143 = getelementptr i16, ptr %142, i64 %131
  %144 = getelementptr i16, ptr %143, i64 %134
  %145 = getelementptr i16, ptr %144, i64 %137
  %146 = getelementptr i16, ptr %145, i64 %140
  %147 = load i16, ptr %146, align 2, !tbaa !44
  %148 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %147) #4, !srcloc !46
  %149 = fcmp uno float %148, 0.000000e+00
  br i1 %149, label %150, label %159

150:                                              ; preds = %124
  %151 = load i32, ptr %116, align 8, !tbaa !47
  %152 = icmp eq i32 %151, 0
  br i1 %152, label %169, label %153

153:                                              ; preds = %150
  %154 = load i32, ptr %58, align 4, !tbaa !21
  %155 = sext i32 %154 to i64
  %156 = mul nsw i64 %123, %155
  %157 = sub i64 %127, %78
  %158 = add i64 %157, %156
  br label %169

159:                                              ; preds = %124
  %160 = icmp slt i64 %128, 0
  %161 = fcmp ogt float %148, %126
  %162 = select i1 %160, i1 true, i1 %161
  br i1 %162, label %163, label %169

163:                                              ; preds = %159
  %164 = load i32, ptr %58, align 4, !tbaa !21
  %165 = sext i32 %164 to i64
  %166 = mul nsw i64 %123, %165
  %167 = sub i64 %127, %78
  %168 = add i64 %167, %166
  br label %169

169:                                              ; preds = %163, %159, %153, %150
  %170 = phi i64 [ %128, %150 ], [ %158, %153 ], [ %168, %163 ], [ %128, %159 ]
  %171 = phi i32 [ 10, %150 ], [ 1, %153 ], [ 0, %163 ], [ 0, %159 ]
  %172 = phi float [ %126, %150 ], [ %126, %153 ], [ %148, %163 ], [ %126, %159 ]
  %173 = phi float [ %125, %150 ], [ %148, %153 ], [ %125, %163 ], [ %125, %159 ]
  switch i32 %171, label %177 [
    i32 0, label %174
    i32 10, label %174
  ]

174:                                              ; preds = %169, %169
  %175 = add nuw nsw i64 %127, 1
  %176 = icmp slt i64 %175, %109
  br i1 %176, label %124, label %177, !llvm.loop !28

177:                                              ; preds = %174, %169, %117
  %178 = phi i1 [ false, %117 ], [ false, %174 ], [ true, %169 ]
  %179 = phi i64 [ %121, %117 ], [ %170, %169 ], [ %170, %174 ]
  %180 = phi float [ %119, %117 ], [ %172, %169 ], [ %172, %174 ]
  %181 = phi float [ %118, %117 ], [ %173, %169 ], [ %173, %174 ]
  %182 = add nuw nsw i64 %120, 1
  %183 = icmp sge i64 %182, %104
  %184 = select i1 %178, i1 true, i1 %183
  br i1 %184, label %185, label %117, !llvm.loop !30

185:                                              ; preds = %177
  %186 = select i1 %178, float %181, float %180
  br label %187

187:                                              ; preds = %185, %99
  %188 = phi float [ 0xFFF0000000000000, %99 ], [ %186, %185 ]
  %189 = phi i64 [ -1, %99 ], [ %179, %185 ]
  %190 = icmp eq i32 %6, 0
  br i1 %190, label %285, label %191

191:                                              ; preds = %187
  %192 = load i32, ptr %4, align 8, !tbaa !26
  %193 = zext i32 %192 to i64
  %194 = mul nuw i64 %80, %193
  %195 = getelementptr inbounds i8, ptr %0, i64 180
  %196 = load i32, ptr %195, align 4, !tbaa !26
  %197 = zext i32 %196 to i64
  %198 = mul nuw i64 %46, %197
  %199 = add i64 %198, %194
  %200 = getelementptr inbounds i8, ptr %0, i64 184
  %201 = load i32, ptr %200, align 8, !tbaa !26
  %202 = zext i32 %201 to i64
  %203 = mul nuw i64 %49, %202
  %204 = add i64 %199, %203
  %205 = getelementptr inbounds i8, ptr %0, i64 188
  %206 = load i32, ptr %205, align 4, !tbaa !26
  %207 = zext i32 %206 to i64
  %208 = mul nuw i64 %51, %207
  %209 = add i64 %204, %208
  switch i32 %6, label %218 [
    i32 1, label %210
    i32 4, label %214
  ]

210:                                              ; preds = %191
  %211 = trunc i64 %189 to i8
  %212 = inttoptr i64 %3 to ptr
  %213 = getelementptr inbounds i8, ptr %212, i64 %209
  store i8 %211, ptr %213, align 1, !tbaa !31
  br label %285

214:                                              ; preds = %191
  %215 = trunc i64 %189 to i32
  %216 = inttoptr i64 %3 to ptr
  %217 = getelementptr inbounds i32, ptr %216, i64 %209
  store i32 %215, ptr %217, align 4, !tbaa !26
  br label %285

218:                                              ; preds = %191
  %219 = inttoptr i64 %3 to ptr
  %220 = getelementptr inbounds i64, ptr %219, i64 %209
  store i64 %189, ptr %220, align 8, !tbaa !32
  br label %285

221:                                              ; preds = %62
  %222 = sext i32 %56 to i64
  %223 = add nsw i64 %70, %222
  %224 = tail call i64 @llvm.smax.i64(i64 %70, i64 0)
  %225 = zext i32 %21 to i64
  %226 = tail call i64 @llvm.smin.i64(i64 %223, i64 %225)
  %227 = sext i32 %59 to i64
  %228 = add nsw i64 %78, %227
  %229 = tail call i64 @llvm.smax.i64(i64 %78, i64 0)
  %230 = zext i32 %26 to i64
  %231 = tail call i64 @llvm.smin.i64(i64 %228, i64 %230)
  br i1 %54, label %240, label %232

232:                                              ; preds = %221
  %233 = icmp sgt i64 %226, %224
  %234 = icmp sgt i64 %231, %229
  %235 = select i1 %233, i1 %234, i1 false
  %236 = sub nsw i64 %226, %224
  %237 = sub nsw i64 %231, %229
  %238 = mul i64 %237, %236
  %239 = select i1 %235, i64 %238, i64 0
  br label %240

240:                                              ; preds = %221, %232
  %241 = phi i64 [ %239, %232 ], [ %61, %221 ]
  %242 = icmp slt i64 %224, %226
  %243 = icmp slt i64 %229, %231
  %244 = getelementptr inbounds i8, ptr %0, i64 56
  %245 = getelementptr inbounds i8, ptr %0, i64 60
  %246 = getelementptr inbounds i8, ptr %0, i64 64
  %247 = getelementptr inbounds i8, ptr %0, i64 68
  br i1 %242, label %252, label %248

248:                                              ; preds = %255, %240
  %249 = phi float [ 0.000000e+00, %240 ], [ %256, %255 ]
  %250 = uitofp i64 %241 to float
  %251 = fdiv float %249, %250
  br label %285

252:                                              ; preds = %240, %255
  %253 = phi float [ %256, %255 ], [ 0.000000e+00, %240 ]
  %254 = phi i64 [ %257, %255 ], [ %224, %240 ]
  br i1 %243, label %259, label %255

255:                                              ; preds = %259, %252
  %256 = phi float [ %253, %252 ], [ %282, %259 ]
  %257 = add nuw nsw i64 %254, 1
  %258 = icmp slt i64 %257, %226
  br i1 %258, label %252, label %248, !llvm.loop !35

259:                                              ; preds = %252, %259
  %260 = phi float [ %282, %259 ], [ %253, %252 ]
  %261 = phi i64 [ %283, %259 ], [ %229, %252 ]
  %262 = load i32, ptr %244, align 8, !tbaa !26
  %263 = zext i32 %262 to i64
  %264 = mul nuw i64 %80, %263
  %265 = load i32, ptr %245, align 4, !tbaa !26
  %266 = zext i32 %265 to i64
  %267 = mul nuw i64 %46, %266
  %268 = load i32, ptr %246, align 8, !tbaa !26
  %269 = zext i32 %268 to i64
  %270 = mul i64 %254, %269
  %271 = load i32, ptr %247, align 4, !tbaa !26
  %272 = zext i32 %271 to i64
  %273 = mul i64 %261, %272
  %274 = load i64, ptr %0, align 8, !tbaa !43
  %275 = inttoptr i64 %274 to ptr
  %276 = getelementptr i16, ptr %275, i64 %264
  %277 = getelementptr i16, ptr %276, i64 %267
  %278 = getelementptr i16, ptr %277, i64 %270
  %279 = getelementptr i16, ptr %278, i64 %273
  %280 = load i16, ptr %279, align 2, !tbaa !44
  %281 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %280) #4, !srcloc !46
  %282 = fadd float %260, %281
  %283 = add nuw nsw i64 %261, 1
  %284 = icmp slt i64 %283, %231
  br i1 %284, label %259, label %255, !llvm.loop !36

285:                                              ; preds = %187, %210, %214, %218, %248
  %286 = phi float [ %251, %248 ], [ %188, %218 ], [ %188, %214 ], [ %188, %210 ], [ %188, %187 ]
  %287 = getelementptr inbounds i8, ptr %0, i64 164
  %288 = load float, ptr %287, align 4, !tbaa !37
  %289 = fcmp oeq float %288, 0.000000e+00
  br i1 %289, label %298, label %290

290:                                              ; preds = %285
  %291 = getelementptr inbounds i8, ptr %0, i64 8
  %292 = load i64, ptr %291, align 8, !tbaa !38
  %293 = inttoptr i64 %292 to ptr
  %294 = getelementptr inbounds i16, ptr %293, i64 %98
  %295 = load i16, ptr %294, align 2, !tbaa !44
  %296 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %295) #4, !srcloc !46
  %297 = fmul float %288, %296
  br label %298

298:                                              ; preds = %290, %285
  %299 = phi float [ %297, %290 ], [ 0.000000e+00, %285 ]
  %300 = getelementptr inbounds i8, ptr %0, i64 8
  %301 = load i64, ptr %300, align 8, !tbaa !38
  %302 = getelementptr inbounds i8, ptr %0, i64 160
  %303 = load float, ptr %302, align 8, !tbaa !39
  %304 = fmul float %286, %303
  %305 = fadd float %299, %304
  %306 = tail call noundef i16 asm sideeffect "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %305) #4, !srcloc !48
  br label %622

307:                                              ; preds = %40
  %308 = getelementptr inbounds i8, ptr %0, i64 128
  %309 = load i32, ptr %308, align 8, !tbaa !23
  %310 = getelementptr inbounds i8, ptr %0, i64 136
  %311 = load i32, ptr %310, align 8, !tbaa !22
  %312 = sext i32 %309 to i64
  %313 = add nsw i64 %49, %312
  %314 = sext i32 %56 to i64
  %315 = sub nsw i64 %313, %314
  %316 = sext i32 %311 to i64
  %317 = freeze i64 %315
  %318 = freeze i64 %316
  %319 = sdiv i64 %317, %318
  %320 = mul i64 %319, %318
  %321 = sub i64 %317, %320
  %322 = ashr i64 %321, 63
  %323 = add nsw i64 %322, %319
  %324 = freeze i64 %313
  %325 = freeze i64 %316
  %326 = sdiv i64 %324, %325
  %327 = mul i64 %326, %325
  %328 = sub i64 %324, %327
  %329 = ashr i64 %328, 63
  %330 = add nsw i64 %326, 1
  %331 = add nsw i64 %330, %329
  %332 = tail call i64 @llvm.smax.i64(i64 %323, i64 -1)
  %333 = zext i32 %20 to i64
  %334 = tail call i64 @llvm.smin.i64(i64 %331, i64 %333)
  %335 = getelementptr inbounds i8, ptr %0, i64 132
  %336 = load i32, ptr %335, align 4, !tbaa !25
  %337 = getelementptr inbounds i8, ptr %0, i64 140
  %338 = load i32, ptr %337, align 4, !tbaa !24
  %339 = sext i32 %336 to i64
  %340 = add nsw i64 %51, %339
  %341 = sext i32 %59 to i64
  %342 = sub nsw i64 %340, %341
  %343 = sext i32 %338 to i64
  %344 = freeze i64 %342
  %345 = freeze i64 %343
  %346 = sdiv i64 %344, %345
  %347 = mul i64 %346, %345
  %348 = sub i64 %344, %347
  %349 = ashr i64 %348, 63
  %350 = add nsw i64 %349, %346
  %351 = freeze i64 %340
  %352 = freeze i64 %343
  %353 = sdiv i64 %351, %352
  %354 = mul i64 %353, %352
  %355 = sub i64 %351, %354
  %356 = ashr i64 %355, 63
  %357 = add nsw i64 %353, 1
  %358 = add nsw i64 %357, %356
  %359 = tail call i64 @llvm.smax.i64(i64 %350, i64 -1)
  %360 = zext i32 %25 to i64
  %361 = tail call i64 @llvm.smin.i64(i64 %358, i64 %360)
  %362 = add nsw i64 %332, 1
  %363 = icmp slt i64 %362, %334
  %364 = add nsw i64 %359, 1
  %365 = icmp slt i64 %364, %361
  %366 = getelementptr inbounds i8, ptr %0, i64 88
  %367 = and i64 %44, 4294967295
  %368 = getelementptr inbounds i8, ptr %0, i64 92
  %369 = getelementptr inbounds i8, ptr %0, i64 96
  %370 = getelementptr inbounds i8, ptr %0, i64 100
  %371 = icmp eq i32 %6, 0
  %372 = getelementptr inbounds i8, ptr %0, i64 180
  %373 = getelementptr inbounds i8, ptr %0, i64 184
  %374 = getelementptr inbounds i8, ptr %0, i64 188
  %375 = inttoptr i64 %3 to ptr
  %376 = getelementptr inbounds i8, ptr %0, i64 56
  %377 = getelementptr inbounds i8, ptr %0, i64 60
  %378 = getelementptr inbounds i8, ptr %0, i64 64
  %379 = getelementptr inbounds i8, ptr %0, i64 68
  %380 = getelementptr inbounds i8, ptr %0, i64 152
  %381 = getelementptr inbounds i8, ptr %0, i64 16
  br i1 %363, label %410, label %382

382:                                              ; preds = %406, %307
  %383 = phi float [ 0.000000e+00, %307 ], [ %407, %406 ]
  %384 = getelementptr inbounds i8, ptr %0, i64 104
  %385 = load i32, ptr %384, align 8, !tbaa !26
  %386 = zext i32 %385 to i64
  %387 = mul nuw i64 %367, %386
  %388 = getelementptr inbounds i8, ptr %0, i64 108
  %389 = load i32, ptr %388, align 4, !tbaa !26
  %390 = zext i32 %389 to i64
  %391 = mul nuw i64 %46, %390
  %392 = add i64 %391, %387
  %393 = getelementptr inbounds i8, ptr %0, i64 112
  %394 = load i32, ptr %393, align 8, !tbaa !26
  %395 = zext i32 %394 to i64
  %396 = mul nuw i64 %49, %395
  %397 = add i64 %392, %396
  %398 = getelementptr inbounds i8, ptr %0, i64 116
  %399 = load i32, ptr %398, align 4, !tbaa !26
  %400 = zext i32 %399 to i64
  %401 = mul nuw i64 %51, %400
  %402 = add i64 %397, %401
  %403 = getelementptr inbounds i8, ptr %0, i64 164
  %404 = load float, ptr %403, align 4, !tbaa !37
  %405 = fcmp oeq float %404, 0.000000e+00
  br i1 %405, label %613, label %605

406:                                              ; preds = %601, %410
  %407 = phi float [ %412, %410 ], [ %602, %601 ]
  %408 = add nsw i64 %411, 1
  %409 = icmp slt i64 %408, %334
  br i1 %409, label %410, label %382, !llvm.loop !41

410:                                              ; preds = %307, %406
  %411 = phi i64 [ %408, %406 ], [ %362, %307 ]
  %412 = phi float [ %407, %406 ], [ 0.000000e+00, %307 ]
  br i1 %365, label %413, label %406

413:                                              ; preds = %410, %601
  %414 = phi i64 [ %603, %601 ], [ %364, %410 ]
  %415 = phi float [ %602, %601 ], [ %412, %410 ]
  %416 = load i32, ptr %310, align 8, !tbaa !22
  %417 = sext i32 %416 to i64
  %418 = mul nsw i64 %411, %417
  %419 = load i32, ptr %308, align 8, !tbaa !23
  %420 = sext i32 %419 to i64
  %421 = sub nsw i64 %418, %420
  %422 = load i32, ptr %337, align 4, !tbaa !24
  %423 = sext i32 %422 to i64
  %424 = mul nsw i64 %414, %423
  %425 = load i32, ptr %335, align 4, !tbaa !25
  %426 = sext i32 %425 to i64
  %427 = sub nsw i64 %424, %426
  %428 = load i32, ptr %366, align 8, !tbaa !26
  %429 = zext i32 %428 to i64
  %430 = mul nuw i64 %367, %429
  %431 = load i32, ptr %368, align 4, !tbaa !26
  %432 = zext i32 %431 to i64
  %433 = mul nuw i64 %46, %432
  %434 = add i64 %433, %430
  %435 = load i32, ptr %369, align 8, !tbaa !26
  %436 = zext i32 %435 to i64
  %437 = mul i64 %411, %436
  %438 = add i64 %434, %437
  %439 = load i32, ptr %370, align 4, !tbaa !26
  %440 = zext i32 %439 to i64
  %441 = mul i64 %414, %440
  %442 = add i64 %438, %441
  switch i32 %53, label %568 [
    i32 3, label %443
    i32 0, label %443
  ]

443:                                              ; preds = %413, %413
  br i1 %371, label %471, label %444

444:                                              ; preds = %443
  %445 = load i32, ptr %4, align 8, !tbaa !26
  %446 = zext i32 %445 to i64
  %447 = mul nuw i64 %367, %446
  %448 = load i32, ptr %372, align 4, !tbaa !26
  %449 = zext i32 %448 to i64
  %450 = mul nuw i64 %46, %449
  %451 = add i64 %450, %447
  %452 = load i32, ptr %373, align 8, !tbaa !26
  %453 = zext i32 %452 to i64
  %454 = mul i64 %411, %453
  %455 = add i64 %451, %454
  %456 = load i32, ptr %374, align 4, !tbaa !26
  %457 = zext i32 %456 to i64
  %458 = mul i64 %414, %457
  %459 = add i64 %455, %458
  switch i32 %6, label %468 [
    i32 1, label %460
    i32 4, label %464
  ]

460:                                              ; preds = %444
  %461 = getelementptr inbounds i8, ptr %375, i64 %459
  %462 = load i8, ptr %461, align 1, !tbaa !31
  %463 = sext i8 %462 to i64
  br label %552

464:                                              ; preds = %444
  %465 = getelementptr inbounds i32, ptr %375, i64 %459
  %466 = load i32, ptr %465, align 4, !tbaa !26
  %467 = sext i32 %466 to i64
  br label %552

468:                                              ; preds = %444
  %469 = getelementptr inbounds i64, ptr %375, i64 %459
  %470 = load i64, ptr %469, align 8, !tbaa !32
  br label %552

471:                                              ; preds = %443
  %472 = load i32, ptr %55, align 8, !tbaa !20
  %473 = load i32, ptr %19, align 8, !tbaa !49
  %474 = sext i32 %472 to i64
  %475 = add nsw i64 %421, %474
  %476 = tail call i64 @llvm.smax.i64(i64 %421, i64 0)
  %477 = zext i32 %473 to i64
  %478 = tail call i64 @llvm.smin.i64(i64 %475, i64 %477)
  %479 = load i32, ptr %58, align 4, !tbaa !21
  %480 = load i32, ptr %24, align 4, !tbaa !50
  %481 = sext i32 %479 to i64
  %482 = add nsw i64 %427, %481
  %483 = tail call i64 @llvm.smax.i64(i64 %427, i64 0)
  %484 = zext i32 %480 to i64
  %485 = tail call i64 @llvm.smin.i64(i64 %482, i64 %484)
  %486 = icmp slt i64 %476, %478
  %487 = icmp slt i64 %483, %485
  br i1 %486, label %488, label %552

488:                                              ; preds = %471, %545
  %489 = phi float [ %548, %545 ], [ 0xFFF0000000000000, %471 ]
  %490 = phi i64 [ %549, %545 ], [ %476, %471 ]
  %491 = phi i64 [ %547, %545 ], [ -1, %471 ]
  br i1 %487, label %492, label %545

492:                                              ; preds = %488
  %493 = sub nsw i64 %490, %421
  br label %494

494:                                              ; preds = %492, %542
  %495 = phi float [ %489, %492 ], [ %541, %542 ]
  %496 = phi i64 [ %483, %492 ], [ %543, %542 ]
  %497 = phi i64 [ %491, %492 ], [ %539, %542 ]
  %498 = load i32, ptr %376, align 8, !tbaa !26
  %499 = zext i32 %498 to i64
  %500 = mul nuw i64 %367, %499
  %501 = load i32, ptr %377, align 4, !tbaa !26
  %502 = zext i32 %501 to i64
  %503 = mul nuw i64 %46, %502
  %504 = load i32, ptr %378, align 8, !tbaa !26
  %505 = zext i32 %504 to i64
  %506 = mul i64 %490, %505
  %507 = load i32, ptr %379, align 4, !tbaa !26
  %508 = zext i32 %507 to i64
  %509 = mul i64 %496, %508
  %510 = load i64, ptr %0, align 8, !tbaa !43
  %511 = inttoptr i64 %510 to ptr
  %512 = getelementptr i16, ptr %511, i64 %500
  %513 = getelementptr i16, ptr %512, i64 %503
  %514 = getelementptr i16, ptr %513, i64 %506
  %515 = getelementptr i16, ptr %514, i64 %509
  %516 = load i16, ptr %515, align 2, !tbaa !44
  %517 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %516) #4, !srcloc !46
  %518 = fcmp uno float %517, 0.000000e+00
  br i1 %518, label %519, label %528

519:                                              ; preds = %494
  %520 = load i32, ptr %380, align 8, !tbaa !47
  %521 = icmp eq i32 %520, 0
  br i1 %521, label %538, label %522

522:                                              ; preds = %519
  %523 = load i32, ptr %58, align 4, !tbaa !21
  %524 = sext i32 %523 to i64
  %525 = mul nsw i64 %493, %524
  %526 = sub i64 %496, %427
  %527 = add i64 %526, %525
  br label %538

528:                                              ; preds = %494
  %529 = icmp slt i64 %497, 0
  %530 = fcmp ogt float %517, %495
  %531 = select i1 %529, i1 true, i1 %530
  br i1 %531, label %532, label %538

532:                                              ; preds = %528
  %533 = load i32, ptr %58, align 4, !tbaa !21
  %534 = sext i32 %533 to i64
  %535 = mul nsw i64 %493, %534
  %536 = sub i64 %496, %427
  %537 = add i64 %536, %535
  br label %538

538:                                              ; preds = %532, %528, %522, %519
  %539 = phi i64 [ %497, %519 ], [ %527, %522 ], [ %537, %532 ], [ %497, %528 ]
  %540 = phi i32 [ 10, %519 ], [ 1, %522 ], [ 0, %532 ], [ 0, %528 ]
  %541 = phi float [ %495, %519 ], [ %495, %522 ], [ %517, %532 ], [ %495, %528 ]
  switch i32 %540, label %545 [
    i32 0, label %542
    i32 10, label %542
  ]

542:                                              ; preds = %538, %538
  %543 = add nuw nsw i64 %496, 1
  %544 = icmp slt i64 %543, %485
  br i1 %544, label %494, label %545, !llvm.loop !28

545:                                              ; preds = %542, %538, %488
  %546 = phi i1 [ true, %488 ], [ true, %542 ], [ false, %538 ]
  %547 = phi i64 [ %491, %488 ], [ %539, %538 ], [ %539, %542 ]
  %548 = phi float [ %489, %488 ], [ %541, %538 ], [ %541, %542 ]
  %549 = add nuw nsw i64 %490, 1
  %550 = icmp slt i64 %549, %478
  %551 = select i1 %546, i1 %550, i1 false
  br i1 %551, label %488, label %552, !llvm.loop !30

552:                                              ; preds = %545, %471, %468, %464, %460
  %553 = phi i64 [ %470, %468 ], [ %467, %464 ], [ %463, %460 ], [ -1, %471 ], [ %547, %545 ]
  %554 = sub nsw i64 %49, %421
  %555 = load i32, ptr %58, align 4, !tbaa !21
  %556 = sext i32 %555 to i64
  %557 = mul nsw i64 %554, %556
  %558 = sub i64 %51, %427
  %559 = add i64 %558, %557
  %560 = icmp eq i64 %553, %559
  br i1 %560, label %561, label %601

561:                                              ; preds = %552
  %562 = load i64, ptr %381, align 8, !tbaa !51
  %563 = inttoptr i64 %562 to ptr
  %564 = getelementptr inbounds i16, ptr %563, i64 %442
  %565 = load i16, ptr %564, align 2, !tbaa !44
  %566 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %565) #4, !srcloc !46
  %567 = fadd float %415, %566
  br label %601

568:                                              ; preds = %413
  br i1 %54, label %591, label %569

569:                                              ; preds = %568
  %570 = load i32, ptr %55, align 8, !tbaa !20
  %571 = load i32, ptr %19, align 8, !tbaa !49
  %572 = sext i32 %570 to i64
  %573 = add nsw i64 %421, %572
  %574 = tail call i64 @llvm.smax.i64(i64 %421, i64 0)
  %575 = zext i32 %571 to i64
  %576 = tail call i64 @llvm.smin.i64(i64 %573, i64 %575)
  %577 = load i32, ptr %58, align 4, !tbaa !21
  %578 = load i32, ptr %24, align 4, !tbaa !50
  %579 = sext i32 %577 to i64
  %580 = add nsw i64 %427, %579
  %581 = tail call i64 @llvm.smax.i64(i64 %427, i64 0)
  %582 = zext i32 %578 to i64
  %583 = tail call i64 @llvm.smin.i64(i64 %580, i64 %582)
  %584 = icmp sgt i64 %576, %574
  %585 = icmp sgt i64 %583, %581
  %586 = select i1 %584, i1 %585, i1 false
  %587 = sub nsw i64 %576, %574
  %588 = sub nsw i64 %583, %581
  %589 = mul i64 %588, %587
  %590 = select i1 %586, i64 %589, i64 0
  br label %591

591:                                              ; preds = %569, %568
  %592 = phi i64 [ %590, %569 ], [ %61, %568 ]
  %593 = load i64, ptr %381, align 8, !tbaa !51
  %594 = inttoptr i64 %593 to ptr
  %595 = getelementptr inbounds i16, ptr %594, i64 %442
  %596 = load i16, ptr %595, align 2, !tbaa !44
  %597 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %596) #4, !srcloc !46
  %598 = uitofp i64 %592 to float
  %599 = fdiv float %597, %598
  %600 = fadd float %415, %599
  br label %601

601:                                              ; preds = %552, %561, %591
  %602 = phi float [ %600, %591 ], [ %567, %561 ], [ %415, %552 ]
  %603 = add nsw i64 %414, 1
  %604 = icmp slt i64 %603, %361
  br i1 %604, label %413, label %406, !llvm.loop !42

605:                                              ; preds = %382
  %606 = getelementptr inbounds i8, ptr %0, i64 24
  %607 = load i64, ptr %606, align 8, !tbaa !40
  %608 = inttoptr i64 %607 to ptr
  %609 = getelementptr inbounds i16, ptr %608, i64 %402
  %610 = load i16, ptr %609, align 2, !tbaa !44
  %611 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %610) #4, !srcloc !46
  %612 = fmul float %404, %611
  br label %613

613:                                              ; preds = %605, %382
  %614 = phi float [ %612, %605 ], [ 0.000000e+00, %382 ]
  %615 = getelementptr inbounds i8, ptr %0, i64 24
  %616 = load i64, ptr %615, align 8, !tbaa !40
  %617 = getelementptr inbounds i8, ptr %0, i64 160
  %618 = load float, ptr %617, align 8, !tbaa !39
  %619 = fmul float %383, %618
  %620 = fadd float %614, %619
  %621 = tail call noundef i16 asm sideeffect "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %620) #4, !srcloc !48
  br label %622

622:                                              ; preds = %613, %298
  %623 = phi i64 [ %301, %298 ], [ %616, %613 ]
  %624 = phi i64 [ %98, %298 ], [ %402, %613 ]
  %625 = phi i16 [ %306, %298 ], [ %621, %613 ]
  %626 = inttoptr i64 %623 to ptr
  %627 = getelementptr inbounds i16, ptr %626, i64 %624
  store i16 %625, ptr %627, align 2, !tbaa !44
  br label %628

628:                                              ; preds = %622, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_resample_bf16(ptr noundef readonly byval(%struct.nvk_cudnn_resample_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
  %3 = load i64, ptr %2, align 8, !tbaa !7
  %4 = getelementptr inbounds i8, ptr %0, i64 176
  %5 = getelementptr inbounds i8, ptr %0, i64 192
  %6 = load i32, ptr %5, align 8, !tbaa !15
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = zext nneg i32 %7 to i64
  %9 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %10 = zext nneg i32 %9 to i64
  %11 = mul nuw nsw i64 %8, %10
  %12 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %13 = zext nneg i32 %12 to i64
  %14 = add nuw nsw i64 %11, %13
  %15 = getelementptr inbounds i8, ptr %0, i64 148
  %16 = load i32, ptr %15, align 4, !tbaa !16
  %17 = icmp eq i32 %16, 0
  %18 = getelementptr inbounds i8, ptr %0, i64 48
  %19 = getelementptr inbounds i8, ptr %0, i64 40
  %20 = load i32, ptr %18, align 8
  %21 = load i32, ptr %19, align 8
  %22 = select i1 %17, i32 %20, i32 %21
  %23 = getelementptr inbounds i8, ptr %0, i64 52
  %24 = getelementptr inbounds i8, ptr %0, i64 44
  %25 = load i32, ptr %23, align 4
  %26 = load i32, ptr %24, align 4
  %27 = select i1 %17, i32 %25, i32 %26
  %28 = zext i32 %22 to i64
  %29 = zext i32 %27 to i64
  %30 = mul nuw i64 %29, %28
  %31 = getelementptr inbounds i8, ptr %0, i64 32
  %32 = load i32, ptr %31, align 8, !tbaa !17
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds i8, ptr %0, i64 36
  %35 = load i32, ptr %34, align 4, !tbaa !18
  %36 = zext i32 %35 to i64
  %37 = mul nuw i64 %36, %33
  %38 = mul i64 %37, %30
  %39 = icmp ult i64 %14, %38
  br i1 %39, label %40, label %643

40:                                               ; preds = %1
  %41 = udiv i64 %14, %30
  %42 = freeze i64 %41
  %43 = freeze i64 %36
  %44 = udiv i64 %42, %43
  %45 = mul i64 %44, %43
  %46 = sub i64 %42, %45
  %47 = freeze i64 %29
  %48 = udiv i64 %14, %47
  %49 = urem i64 %48, %28
  %50 = mul i64 %48, %47
  %51 = sub i64 %14, %50
  %52 = getelementptr inbounds i8, ptr %0, i64 144
  %53 = load i32, ptr %52, align 8, !tbaa !19
  %54 = icmp eq i32 %53, 1
  %55 = getelementptr inbounds i8, ptr %0, i64 120
  %56 = load i32, ptr %55, align 8, !tbaa !20
  %57 = zext i32 %56 to i64
  %58 = getelementptr inbounds i8, ptr %0, i64 124
  %59 = load i32, ptr %58, align 4, !tbaa !21
  %60 = zext i32 %59 to i64
  %61 = mul nuw i64 %60, %57
  br i1 %17, label %62, label %341

62:                                               ; preds = %40
  %63 = getelementptr inbounds i8, ptr %0, i64 136
  %64 = load i32, ptr %63, align 8, !tbaa !22
  %65 = sext i32 %64 to i64
  %66 = mul nsw i64 %49, %65
  %67 = getelementptr inbounds i8, ptr %0, i64 128
  %68 = load i32, ptr %67, align 8, !tbaa !23
  %69 = sext i32 %68 to i64
  %70 = sub nsw i64 %66, %69
  %71 = getelementptr inbounds i8, ptr %0, i64 140
  %72 = load i32, ptr %71, align 4, !tbaa !24
  %73 = sext i32 %72 to i64
  %74 = mul nsw i64 %51, %73
  %75 = getelementptr inbounds i8, ptr %0, i64 132
  %76 = load i32, ptr %75, align 4, !tbaa !25
  %77 = sext i32 %76 to i64
  %78 = sub i64 %74, %77
  %79 = getelementptr inbounds i8, ptr %0, i64 72
  %80 = and i64 %44, 4294967295
  %81 = load i32, ptr %79, align 8, !tbaa !26
  %82 = zext i32 %81 to i64
  %83 = mul nuw i64 %80, %82
  %84 = getelementptr inbounds i8, ptr %0, i64 76
  %85 = load i32, ptr %84, align 4, !tbaa !26
  %86 = zext i32 %85 to i64
  %87 = mul nuw i64 %46, %86
  %88 = add i64 %87, %83
  %89 = getelementptr inbounds i8, ptr %0, i64 80
  %90 = load i32, ptr %89, align 8, !tbaa !26
  %91 = zext i32 %90 to i64
  %92 = mul nuw i64 %49, %91
  %93 = add i64 %88, %92
  %94 = getelementptr inbounds i8, ptr %0, i64 84
  %95 = load i32, ptr %94, align 4, !tbaa !26
  %96 = zext i32 %95 to i64
  %97 = mul nuw i64 %51, %96
  %98 = add i64 %93, %97
  switch i32 %53, label %218 [
    i32 3, label %99
    i32 0, label %99
  ]

99:                                               ; preds = %62, %62
  %100 = sext i32 %56 to i64
  %101 = add nsw i64 %70, %100
  %102 = tail call i64 @llvm.smax.i64(i64 %70, i64 0)
  %103 = zext i32 %21 to i64
  %104 = tail call i64 @llvm.smin.i64(i64 %101, i64 %103)
  %105 = sext i32 %59 to i64
  %106 = add nsw i64 %78, %105
  %107 = tail call i64 @llvm.smax.i64(i64 %78, i64 0)
  %108 = zext i32 %26 to i64
  %109 = tail call i64 @llvm.smin.i64(i64 %106, i64 %108)
  %110 = icmp slt i64 %102, %104
  %111 = icmp slt i64 %107, %109
  %112 = getelementptr inbounds i8, ptr %0, i64 56
  %113 = load i32, ptr %112, align 8
  %114 = zext i32 %113 to i64
  %115 = mul nuw i64 %80, %114
  %116 = getelementptr inbounds i8, ptr %0, i64 60
  %117 = load i32, ptr %116, align 4
  %118 = zext i32 %117 to i64
  %119 = mul nuw i64 %46, %118
  %120 = getelementptr inbounds i8, ptr %0, i64 64
  %121 = load i32, ptr %120, align 8
  %122 = zext i32 %121 to i64
  %123 = getelementptr inbounds i8, ptr %0, i64 68
  %124 = load i32, ptr %123, align 4
  %125 = zext i32 %124 to i64
  %126 = load i64, ptr %0, align 8
  %127 = inttoptr i64 %126 to ptr
  %128 = getelementptr i16, ptr %127, i64 %115
  %129 = getelementptr i16, ptr %128, i64 %119
  %130 = getelementptr inbounds i8, ptr %0, i64 152
  %131 = load i32, ptr %130, align 8
  %132 = icmp eq i32 %131, 0
  br i1 %110, label %133, label %184

133:                                              ; preds = %99, %174
  %134 = phi float [ %178, %174 ], [ undef, %99 ]
  %135 = phi float [ %177, %174 ], [ 0xFFF0000000000000, %99 ]
  %136 = phi i64 [ %179, %174 ], [ %102, %99 ]
  %137 = phi i64 [ %176, %174 ], [ -1, %99 ]
  br i1 %111, label %138, label %174

138:                                              ; preds = %133
  %139 = mul i64 %136, %122
  %140 = getelementptr i16, ptr %129, i64 %139
  %141 = sub nsw i64 %136, %70
  %142 = mul nsw i64 %141, %105
  %143 = sub i64 %142, %78
  br label %144

144:                                              ; preds = %138, %171
  %145 = phi float [ %134, %138 ], [ %170, %171 ]
  %146 = phi float [ %135, %138 ], [ %169, %171 ]
  %147 = phi i64 [ %107, %138 ], [ %172, %171 ]
  %148 = phi i64 [ %137, %138 ], [ %167, %171 ]
  %149 = mul i64 %147, %125
  %150 = getelementptr i16, ptr %140, i64 %149
  %151 = load i16, ptr %150, align 2, !tbaa !44
  %152 = zext i16 %151 to i32
  %153 = shl nuw i32 %152, 16
  %154 = bitcast i32 %153 to float
  %155 = fcmp uno float %154, 0.000000e+00
  br i1 %155, label %156, label %159

156:                                              ; preds = %144
  br i1 %132, label %166, label %157

157:                                              ; preds = %156
  %158 = add i64 %143, %147
  br label %166

159:                                              ; preds = %144
  %160 = icmp slt i64 %148, 0
  %161 = fcmp olt float %146, %154
  %162 = select i1 %160, i1 true, i1 %161
  %163 = add i64 %143, %147
  %164 = select i1 %162, i64 %163, i64 %148
  %165 = select i1 %162, float %154, float %146
  br label %166

166:                                              ; preds = %159, %157, %156
  %167 = phi i64 [ %148, %156 ], [ %158, %157 ], [ %164, %159 ]
  %168 = phi i32 [ 10, %156 ], [ 1, %157 ], [ 0, %159 ]
  %169 = phi float [ %146, %156 ], [ %146, %157 ], [ %165, %159 ]
  %170 = phi float [ %145, %156 ], [ %154, %157 ], [ %145, %159 ]
  switch i32 %168, label %174 [
    i32 0, label %171
    i32 10, label %171
  ]

171:                                              ; preds = %166, %166
  %172 = add nuw nsw i64 %147, 1
  %173 = icmp slt i64 %172, %109
  br i1 %173, label %144, label %174, !llvm.loop !28

174:                                              ; preds = %171, %166, %133
  %175 = phi i1 [ false, %133 ], [ false, %171 ], [ true, %166 ]
  %176 = phi i64 [ %137, %133 ], [ %167, %166 ], [ %167, %171 ]
  %177 = phi float [ %135, %133 ], [ %169, %166 ], [ %169, %171 ]
  %178 = phi float [ %134, %133 ], [ %170, %166 ], [ %170, %171 ]
  %179 = add nuw nsw i64 %136, 1
  %180 = icmp sge i64 %179, %104
  %181 = select i1 %175, i1 true, i1 %180
  br i1 %181, label %182, label %133, !llvm.loop !30

182:                                              ; preds = %174
  %183 = select i1 %175, float %178, float %177
  br label %184

184:                                              ; preds = %182, %99
  %185 = phi float [ 0xFFF0000000000000, %99 ], [ %183, %182 ]
  %186 = phi i64 [ -1, %99 ], [ %176, %182 ]
  %187 = icmp eq i32 %6, 0
  br i1 %187, label %312, label %188

188:                                              ; preds = %184
  %189 = load i32, ptr %4, align 8, !tbaa !26
  %190 = zext i32 %189 to i64
  %191 = mul nuw i64 %80, %190
  %192 = getelementptr inbounds i8, ptr %0, i64 180
  %193 = load i32, ptr %192, align 4, !tbaa !26
  %194 = zext i32 %193 to i64
  %195 = mul nuw i64 %46, %194
  %196 = add i64 %195, %191
  %197 = getelementptr inbounds i8, ptr %0, i64 184
  %198 = load i32, ptr %197, align 8, !tbaa !26
  %199 = zext i32 %198 to i64
  %200 = mul nuw i64 %49, %199
  %201 = add i64 %196, %200
  %202 = getelementptr inbounds i8, ptr %0, i64 188
  %203 = load i32, ptr %202, align 4, !tbaa !26
  %204 = zext i32 %203 to i64
  %205 = mul nuw i64 %51, %204
  %206 = add i64 %201, %205
  switch i32 %6, label %215 [
    i32 1, label %207
    i32 4, label %211
  ]

207:                                              ; preds = %188
  %208 = trunc i64 %186 to i8
  %209 = inttoptr i64 %3 to ptr
  %210 = getelementptr inbounds i8, ptr %209, i64 %206
  store i8 %208, ptr %210, align 1, !tbaa !31
  br label %312

211:                                              ; preds = %188
  %212 = trunc i64 %186 to i32
  %213 = inttoptr i64 %3 to ptr
  %214 = getelementptr inbounds i32, ptr %213, i64 %206
  store i32 %212, ptr %214, align 4, !tbaa !26
  br label %312

215:                                              ; preds = %188
  %216 = inttoptr i64 %3 to ptr
  %217 = getelementptr inbounds i64, ptr %216, i64 %206
  store i64 %186, ptr %217, align 8, !tbaa !32
  br label %312

218:                                              ; preds = %62
  %219 = sext i32 %56 to i64
  %220 = add nsw i64 %70, %219
  %221 = tail call i64 @llvm.smax.i64(i64 %70, i64 0)
  %222 = zext i32 %21 to i64
  %223 = tail call i64 @llvm.smin.i64(i64 %220, i64 %222)
  %224 = sext i32 %59 to i64
  %225 = add i64 %78, %224
  %226 = tail call i64 @llvm.smax.i64(i64 %78, i64 0)
  %227 = zext i32 %26 to i64
  %228 = tail call i64 @llvm.smin.i64(i64 %225, i64 %227)
  br i1 %54, label %237, label %229

229:                                              ; preds = %218
  %230 = icmp sgt i64 %223, %221
  %231 = icmp sgt i64 %228, %226
  %232 = select i1 %230, i1 %231, i1 false
  %233 = sub nsw i64 %223, %221
  %234 = sub nsw i64 %228, %226
  %235 = mul i64 %234, %233
  %236 = select i1 %232, i64 %235, i64 0
  br label %237

237:                                              ; preds = %218, %229
  %238 = phi i64 [ %236, %229 ], [ %61, %218 ]
  %239 = icmp slt i64 %221, %223
  %240 = icmp slt i64 %226, %228
  %241 = getelementptr inbounds i8, ptr %0, i64 56
  %242 = load i32, ptr %241, align 8
  %243 = zext i32 %242 to i64
  %244 = mul nuw i64 %80, %243
  %245 = getelementptr inbounds i8, ptr %0, i64 60
  %246 = load i32, ptr %245, align 4
  %247 = zext i32 %246 to i64
  %248 = mul nuw i64 %46, %247
  %249 = getelementptr inbounds i8, ptr %0, i64 64
  %250 = load i32, ptr %249, align 8
  %251 = zext i32 %250 to i64
  %252 = getelementptr inbounds i8, ptr %0, i64 68
  %253 = load i32, ptr %252, align 4
  %254 = zext i32 %253 to i64
  %255 = load i64, ptr %0, align 8
  %256 = inttoptr i64 %255 to ptr
  %257 = getelementptr i16, ptr %256, i64 %244
  %258 = getelementptr i16, ptr %257, i64 %248
  br i1 %239, label %259, label %267

259:                                              ; preds = %237
  %260 = sub i64 %228, %226
  %261 = add nuw i64 %226, 1
  %262 = and i64 %260, 1
  %263 = icmp eq i64 %262, 0
  %264 = mul i64 %226, %254
  %265 = add nuw nsw i64 %226, 1
  %266 = icmp eq i64 %228, %261
  br label %271

267:                                              ; preds = %288, %237
  %268 = phi float [ 0.000000e+00, %237 ], [ %289, %288 ]
  %269 = uitofp i64 %238 to float
  %270 = fdiv float %268, %269
  br label %312

271:                                              ; preds = %259, %288
  %272 = phi float [ %289, %288 ], [ 0.000000e+00, %259 ]
  %273 = phi i64 [ %290, %288 ], [ %221, %259 ]
  br i1 %240, label %274, label %288

274:                                              ; preds = %271
  %275 = mul i64 %273, %251
  %276 = getelementptr i16, ptr %258, i64 %275
  br i1 %263, label %284, label %277

277:                                              ; preds = %274
  %278 = getelementptr i16, ptr %276, i64 %264
  %279 = load i16, ptr %278, align 2, !tbaa !44
  %280 = zext i16 %279 to i32
  %281 = shl nuw i32 %280, 16
  %282 = bitcast i32 %281 to float
  %283 = fadd float %272, %282
  br label %284

284:                                              ; preds = %277, %274
  %285 = phi float [ %272, %274 ], [ %283, %277 ]
  %286 = phi i64 [ %226, %274 ], [ %265, %277 ]
  %287 = phi float [ poison, %274 ], [ %283, %277 ]
  br i1 %266, label %288, label %292

288:                                              ; preds = %284, %292, %271
  %289 = phi float [ %272, %271 ], [ %287, %284 ], [ %309, %292 ]
  %290 = add nuw nsw i64 %273, 1
  %291 = icmp slt i64 %290, %223
  br i1 %291, label %271, label %267, !llvm.loop !35

292:                                              ; preds = %284, %292
  %293 = phi float [ %309, %292 ], [ %285, %284 ]
  %294 = phi i64 [ %310, %292 ], [ %286, %284 ]
  %295 = mul i64 %294, %254
  %296 = getelementptr i16, ptr %276, i64 %295
  %297 = load i16, ptr %296, align 2, !tbaa !44
  %298 = zext i16 %297 to i32
  %299 = shl nuw i32 %298, 16
  %300 = bitcast i32 %299 to float
  %301 = fadd float %293, %300
  %302 = add nuw nsw i64 %294, 1
  %303 = mul i64 %302, %254
  %304 = getelementptr i16, ptr %276, i64 %303
  %305 = load i16, ptr %304, align 2, !tbaa !44
  %306 = zext i16 %305 to i32
  %307 = shl nuw i32 %306, 16
  %308 = bitcast i32 %307 to float
  %309 = fadd float %301, %308
  %310 = add nuw nsw i64 %294, 2
  %311 = icmp slt i64 %310, %228
  br i1 %311, label %292, label %288, !llvm.loop !36

312:                                              ; preds = %184, %207, %211, %215, %267
  %313 = phi float [ %270, %267 ], [ %185, %215 ], [ %185, %211 ], [ %185, %207 ], [ %185, %184 ]
  %314 = getelementptr inbounds i8, ptr %0, i64 164
  %315 = load float, ptr %314, align 4, !tbaa !37
  %316 = fcmp oeq float %315, 0.000000e+00
  %317 = getelementptr inbounds i8, ptr %0, i64 8
  %318 = load i64, ptr %317, align 8, !tbaa !38
  %319 = inttoptr i64 %318 to ptr
  br i1 %316, label %327, label %320

320:                                              ; preds = %312
  %321 = getelementptr inbounds i16, ptr %319, i64 %98
  %322 = load i16, ptr %321, align 2, !tbaa !44
  %323 = zext i16 %322 to i32
  %324 = shl nuw i32 %323, 16
  %325 = bitcast i32 %324 to float
  %326 = fmul float %315, %325
  br label %327

327:                                              ; preds = %312, %320
  %328 = phi float [ %326, %320 ], [ 0.000000e+00, %312 ]
  %329 = getelementptr inbounds i8, ptr %0, i64 160
  %330 = load float, ptr %329, align 8, !tbaa !39
  %331 = fmul float %313, %330
  %332 = fadd float %328, %331
  %333 = bitcast float %332 to i32
  %334 = lshr i32 %333, 16
  %335 = and i32 %334, 1
  %336 = add i32 %333, 32767
  %337 = add i32 %336, %335
  %338 = lshr i32 %337, 16
  %339 = trunc nuw i32 %338 to i16
  %340 = getelementptr inbounds i16, ptr %319, i64 %98
  store i16 %339, ptr %340, align 2, !tbaa !44
  br label %643

341:                                              ; preds = %40
  %342 = getelementptr inbounds i8, ptr %0, i64 128
  %343 = load i32, ptr %342, align 8, !tbaa !23
  %344 = getelementptr inbounds i8, ptr %0, i64 136
  %345 = load i32, ptr %344, align 8, !tbaa !22
  %346 = sext i32 %343 to i64
  %347 = add nsw i64 %49, %346
  %348 = sext i32 %56 to i64
  %349 = sub nsw i64 %347, %348
  %350 = sext i32 %345 to i64
  %351 = freeze i64 %349
  %352 = freeze i64 %350
  %353 = sdiv i64 %351, %352
  %354 = mul i64 %353, %352
  %355 = sub i64 %351, %354
  %356 = ashr i64 %355, 63
  %357 = add nsw i64 %356, %353
  %358 = freeze i64 %347
  %359 = freeze i64 %350
  %360 = sdiv i64 %358, %359
  %361 = mul i64 %360, %359
  %362 = sub i64 %358, %361
  %363 = ashr i64 %362, 63
  %364 = add nsw i64 %360, 1
  %365 = add nsw i64 %364, %363
  %366 = tail call i64 @llvm.smax.i64(i64 %357, i64 -1)
  %367 = zext i32 %20 to i64
  %368 = tail call i64 @llvm.smin.i64(i64 %365, i64 %367)
  %369 = getelementptr inbounds i8, ptr %0, i64 132
  %370 = load i32, ptr %369, align 4, !tbaa !25
  %371 = getelementptr inbounds i8, ptr %0, i64 140
  %372 = load i32, ptr %371, align 4, !tbaa !24
  %373 = sext i32 %370 to i64
  %374 = add nsw i64 %51, %373
  %375 = sext i32 %59 to i64
  %376 = sub nsw i64 %374, %375
  %377 = sext i32 %372 to i64
  %378 = freeze i64 %376
  %379 = freeze i64 %377
  %380 = sdiv i64 %378, %379
  %381 = mul i64 %380, %379
  %382 = sub i64 %378, %381
  %383 = ashr i64 %382, 63
  %384 = add nsw i64 %383, %380
  %385 = freeze i64 %374
  %386 = freeze i64 %377
  %387 = sdiv i64 %385, %386
  %388 = mul i64 %387, %386
  %389 = sub i64 %385, %388
  %390 = ashr i64 %389, 63
  %391 = add nsw i64 %387, 1
  %392 = add nsw i64 %391, %390
  %393 = tail call i64 @llvm.smax.i64(i64 %384, i64 -1)
  %394 = zext i32 %25 to i64
  %395 = tail call i64 @llvm.smin.i64(i64 %392, i64 %394)
  %396 = add nsw i64 %366, 1
  %397 = icmp slt i64 %396, %368
  %398 = add nsw i64 %393, 1
  %399 = icmp slt i64 %398, %395
  %400 = getelementptr inbounds i8, ptr %0, i64 88
  %401 = and i64 %44, 4294967295
  %402 = load i32, ptr %400, align 8
  %403 = zext i32 %402 to i64
  %404 = mul nuw i64 %401, %403
  %405 = getelementptr inbounds i8, ptr %0, i64 92
  %406 = load i32, ptr %405, align 4
  %407 = zext i32 %406 to i64
  %408 = mul nuw i64 %46, %407
  %409 = add i64 %408, %404
  %410 = getelementptr inbounds i8, ptr %0, i64 96
  %411 = load i32, ptr %410, align 8
  %412 = zext i32 %411 to i64
  %413 = getelementptr inbounds i8, ptr %0, i64 100
  %414 = load i32, ptr %413, align 4
  %415 = zext i32 %414 to i64
  %416 = icmp eq i32 %6, 0
  %417 = load i32, ptr %4, align 8
  %418 = zext i32 %417 to i64
  %419 = mul nuw i64 %401, %418
  %420 = getelementptr inbounds i8, ptr %0, i64 180
  %421 = load i32, ptr %420, align 4
  %422 = zext i32 %421 to i64
  %423 = mul nuw i64 %46, %422
  %424 = add i64 %423, %419
  %425 = getelementptr inbounds i8, ptr %0, i64 184
  %426 = load i32, ptr %425, align 8
  %427 = zext i32 %426 to i64
  %428 = getelementptr inbounds i8, ptr %0, i64 188
  %429 = load i32, ptr %428, align 4
  %430 = zext i32 %429 to i64
  %431 = inttoptr i64 %3 to ptr
  %432 = zext i32 %21 to i64
  %433 = zext i32 %26 to i64
  %434 = getelementptr inbounds i8, ptr %0, i64 56
  %435 = load i32, ptr %434, align 8
  %436 = zext i32 %435 to i64
  %437 = mul nuw i64 %401, %436
  %438 = getelementptr inbounds i8, ptr %0, i64 60
  %439 = load i32, ptr %438, align 4
  %440 = zext i32 %439 to i64
  %441 = mul nuw i64 %46, %440
  %442 = getelementptr inbounds i8, ptr %0, i64 64
  %443 = load i32, ptr %442, align 8
  %444 = zext i32 %443 to i64
  %445 = getelementptr inbounds i8, ptr %0, i64 68
  %446 = load i32, ptr %445, align 4
  %447 = zext i32 %446 to i64
  %448 = load i64, ptr %0, align 8
  %449 = inttoptr i64 %448 to ptr
  %450 = getelementptr i16, ptr %449, i64 %437
  %451 = getelementptr i16, ptr %450, i64 %441
  %452 = getelementptr inbounds i8, ptr %0, i64 152
  %453 = load i32, ptr %452, align 8
  %454 = icmp eq i32 %453, 0
  %455 = getelementptr inbounds i8, ptr %0, i64 16
  %456 = load i64, ptr %455, align 8
  %457 = inttoptr i64 %456 to ptr
  %458 = load i32, ptr %19, align 8
  %459 = zext i32 %458 to i64
  %460 = load i32, ptr %24, align 4
  %461 = zext i32 %460 to i64
  br i1 %397, label %462, label %464

462:                                              ; preds = %341
  %463 = select i1 %454, i32 10, i32 1
  br label %495

464:                                              ; preds = %491, %341
  %465 = phi float [ 0.000000e+00, %341 ], [ %492, %491 ]
  %466 = getelementptr inbounds i8, ptr %0, i64 104
  %467 = load i32, ptr %466, align 8, !tbaa !26
  %468 = zext i32 %467 to i64
  %469 = mul nuw i64 %401, %468
  %470 = getelementptr inbounds i8, ptr %0, i64 108
  %471 = load i32, ptr %470, align 4, !tbaa !26
  %472 = zext i32 %471 to i64
  %473 = mul nuw i64 %46, %472
  %474 = add i64 %473, %469
  %475 = getelementptr inbounds i8, ptr %0, i64 112
  %476 = load i32, ptr %475, align 8, !tbaa !26
  %477 = zext i32 %476 to i64
  %478 = mul nuw i64 %49, %477
  %479 = add i64 %474, %478
  %480 = getelementptr inbounds i8, ptr %0, i64 116
  %481 = load i32, ptr %480, align 4, !tbaa !26
  %482 = zext i32 %481 to i64
  %483 = mul nuw i64 %51, %482
  %484 = add i64 %479, %483
  %485 = getelementptr inbounds i8, ptr %0, i64 164
  %486 = load float, ptr %485, align 4, !tbaa !37
  %487 = fcmp oeq float %486, 0.000000e+00
  %488 = getelementptr inbounds i8, ptr %0, i64 24
  %489 = load i64, ptr %488, align 8, !tbaa !40
  %490 = inttoptr i64 %489 to ptr
  br i1 %487, label %629, label %622

491:                                              ; preds = %618, %495
  %492 = phi float [ %497, %495 ], [ %619, %618 ]
  %493 = add nsw i64 %496, 1
  %494 = icmp slt i64 %493, %368
  br i1 %494, label %495, label %464, !llvm.loop !41

495:                                              ; preds = %462, %491
  %496 = phi i64 [ %493, %491 ], [ %396, %462 ]
  %497 = phi float [ %492, %491 ], [ 0.000000e+00, %462 ]
  br i1 %399, label %498, label %491

498:                                              ; preds = %495
  %499 = mul nsw i64 %496, %350
  %500 = sub nsw i64 %499, %346
  %501 = mul i64 %496, %412
  %502 = add i64 %409, %501
  %503 = mul i64 %496, %427
  %504 = add i64 %424, %503
  %505 = add nsw i64 %500, %348
  %506 = tail call i64 @llvm.smax.i64(i64 %500, i64 0)
  %507 = tail call i64 @llvm.smin.i64(i64 %505, i64 %432)
  %508 = icmp slt i64 %506, %507
  %509 = sub nsw i64 %49, %500
  %510 = mul nsw i64 %509, %375
  %511 = add nsw i64 %510, %51
  %512 = tail call i64 @llvm.smin.i64(i64 %505, i64 %459)
  %513 = icmp sgt i64 %512, %506
  %514 = sub nsw i64 %512, %506
  br label %515

515:                                              ; preds = %498, %618
  %516 = phi i64 [ %398, %498 ], [ %620, %618 ]
  %517 = phi float [ %497, %498 ], [ %619, %618 ]
  %518 = mul nsw i64 %516, %377
  %519 = sub nsw i64 %518, %373
  %520 = mul i64 %516, %415
  %521 = add i64 %502, %520
  switch i32 %53, label %598 [
    i32 3, label %522
    i32 0, label %522
  ]

522:                                              ; preds = %515, %515
  br i1 %416, label %537, label %523

523:                                              ; preds = %522
  %524 = mul i64 %516, %430
  %525 = add i64 %504, %524
  switch i32 %6, label %534 [
    i32 1, label %526
    i32 4, label %530
  ]

526:                                              ; preds = %523
  %527 = getelementptr inbounds i8, ptr %431, i64 %525
  %528 = load i8, ptr %527, align 1, !tbaa !31
  %529 = sext i8 %528 to i64
  br label %587

530:                                              ; preds = %523
  %531 = getelementptr inbounds i32, ptr %431, i64 %525
  %532 = load i32, ptr %531, align 4, !tbaa !26
  %533 = sext i32 %532 to i64
  br label %587

534:                                              ; preds = %523
  %535 = getelementptr inbounds i64, ptr %431, i64 %525
  %536 = load i64, ptr %535, align 8, !tbaa !32
  br label %587

537:                                              ; preds = %522
  %538 = add nsw i64 %519, %375
  %539 = tail call i64 @llvm.smax.i64(i64 %519, i64 0)
  %540 = tail call i64 @llvm.smin.i64(i64 %538, i64 %433)
  %541 = icmp slt i64 %539, %540
  br i1 %508, label %542, label %587

542:                                              ; preds = %537, %580
  %543 = phi float [ %583, %580 ], [ 0xFFF0000000000000, %537 ]
  %544 = phi i64 [ %584, %580 ], [ %506, %537 ]
  %545 = phi i64 [ %582, %580 ], [ -1, %537 ]
  br i1 %541, label %546, label %580

546:                                              ; preds = %542
  %547 = mul i64 %544, %444
  %548 = getelementptr i16, ptr %451, i64 %547
  %549 = sub nsw i64 %544, %500
  %550 = mul nsw i64 %549, %375
  %551 = sub i64 %550, %519
  br label %552

552:                                              ; preds = %546, %577
  %553 = phi float [ %543, %546 ], [ %576, %577 ]
  %554 = phi i64 [ %539, %546 ], [ %578, %577 ]
  %555 = phi i64 [ %545, %546 ], [ %574, %577 ]
  %556 = mul i64 %554, %447
  %557 = getelementptr i16, ptr %548, i64 %556
  %558 = load i16, ptr %557, align 2, !tbaa !44
  %559 = zext i16 %558 to i32
  %560 = shl nuw i32 %559, 16
  %561 = bitcast i32 %560 to float
  %562 = fcmp uno float %561, 0.000000e+00
  br i1 %562, label %563, label %566

563:                                              ; preds = %552
  %564 = add i64 %551, %554
  %565 = select i1 %454, i64 %555, i64 %564
  br label %573

566:                                              ; preds = %552
  %567 = icmp slt i64 %555, 0
  %568 = fcmp olt float %553, %561
  %569 = select i1 %567, i1 true, i1 %568
  %570 = add i64 %551, %554
  %571 = select i1 %569, i64 %570, i64 %555
  %572 = select i1 %569, float %561, float %553
  br label %573

573:                                              ; preds = %563, %566
  %574 = phi i64 [ %571, %566 ], [ %565, %563 ]
  %575 = phi i32 [ 0, %566 ], [ %463, %563 ]
  %576 = phi float [ %572, %566 ], [ %553, %563 ]
  switch i32 %575, label %580 [
    i32 0, label %577
    i32 10, label %577
  ]

577:                                              ; preds = %573, %573
  %578 = add nuw nsw i64 %554, 1
  %579 = icmp slt i64 %578, %540
  br i1 %579, label %552, label %580, !llvm.loop !28

580:                                              ; preds = %577, %573, %542
  %581 = phi i1 [ true, %542 ], [ true, %577 ], [ false, %573 ]
  %582 = phi i64 [ %545, %542 ], [ %574, %573 ], [ %574, %577 ]
  %583 = phi float [ %543, %542 ], [ %576, %573 ], [ %576, %577 ]
  %584 = add nuw nsw i64 %544, 1
  %585 = icmp slt i64 %584, %507
  %586 = select i1 %581, i1 %585, i1 false
  br i1 %586, label %542, label %587, !llvm.loop !30

587:                                              ; preds = %580, %537, %534, %530, %526
  %588 = phi i64 [ %536, %534 ], [ %533, %530 ], [ %529, %526 ], [ -1, %537 ], [ %582, %580 ]
  %589 = sub i64 %511, %519
  %590 = icmp eq i64 %588, %589
  br i1 %590, label %591, label %618

591:                                              ; preds = %587
  %592 = getelementptr inbounds i16, ptr %457, i64 %521
  %593 = load i16, ptr %592, align 2, !tbaa !44
  %594 = zext i16 %593 to i32
  %595 = shl nuw i32 %594, 16
  %596 = bitcast i32 %595 to float
  %597 = fadd float %517, %596
  br label %618

598:                                              ; preds = %515
  br i1 %54, label %608, label %599

599:                                              ; preds = %598
  %600 = add nsw i64 %519, %375
  %601 = tail call i64 @llvm.smax.i64(i64 %519, i64 0)
  %602 = tail call i64 @llvm.smin.i64(i64 %600, i64 %461)
  %603 = icmp sgt i64 %602, %601
  %604 = select i1 %513, i1 %603, i1 false
  %605 = sub nsw i64 %602, %601
  %606 = mul i64 %605, %514
  %607 = select i1 %604, i64 %606, i64 0
  br label %608

608:                                              ; preds = %599, %598
  %609 = phi i64 [ %607, %599 ], [ %61, %598 ]
  %610 = getelementptr inbounds i16, ptr %457, i64 %521
  %611 = load i16, ptr %610, align 2, !tbaa !44
  %612 = zext i16 %611 to i32
  %613 = shl nuw i32 %612, 16
  %614 = bitcast i32 %613 to float
  %615 = uitofp i64 %609 to float
  %616 = fdiv float %614, %615
  %617 = fadd float %517, %616
  br label %618

618:                                              ; preds = %587, %591, %608
  %619 = phi float [ %617, %608 ], [ %597, %591 ], [ %517, %587 ]
  %620 = add nsw i64 %516, 1
  %621 = icmp slt i64 %620, %395
  br i1 %621, label %515, label %491, !llvm.loop !42

622:                                              ; preds = %464
  %623 = getelementptr inbounds i16, ptr %490, i64 %484
  %624 = load i16, ptr %623, align 2, !tbaa !44
  %625 = zext i16 %624 to i32
  %626 = shl nuw i32 %625, 16
  %627 = bitcast i32 %626 to float
  %628 = fmul float %486, %627
  br label %629

629:                                              ; preds = %464, %622
  %630 = phi float [ %628, %622 ], [ 0.000000e+00, %464 ]
  %631 = getelementptr inbounds i8, ptr %0, i64 160
  %632 = load float, ptr %631, align 8, !tbaa !39
  %633 = fmul float %465, %632
  %634 = fadd float %630, %633
  %635 = bitcast float %634 to i32
  %636 = lshr i32 %635, 16
  %637 = and i32 %636, 1
  %638 = add i32 %635, 32767
  %639 = add i32 %638, %637
  %640 = lshr i32 %639, 16
  %641 = trunc nuw i32 %640 to i16
  %642 = getelementptr inbounds i16, ptr %490, i64 %484
  store i16 %641, ptr %642, align 2, !tbaa !44
  br label %643

643:                                              ; preds = %1, %327, %629
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smax.i64(i64, i64) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #3

attributes #0 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind }

!nvvm.annotations = !{!0, !1, !2}
!llvm.module.flags = !{!3, !4, !5}
!llvm.ident = !{!6}

!0 = !{ptr @nvk_cudnn_resample_f32, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_resample_f16, !"kernel", i32 1}
!2 = !{ptr @nvk_cudnn_resample_bf16, !"kernel", i32 1}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!5 = !{i32 7, !"frame-pointer", i32 2}
!6 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!7 = !{!8, !10, i64 168}
!8 = !{!"_ZTS25nvk_cudnn_resample_params", !9, i64 0, !10, i64 168, !11, i64 176, !13, i64 192, !13, i64 196}
!9 = !{!"_ZTS24nvk_cudnn_pooling_params", !10, i64 0, !10, i64 8, !10, i64 16, !10, i64 24, !13, i64 32, !13, i64 36, !13, i64 40, !13, i64 44, !13, i64 48, !13, i64 52, !11, i64 56, !11, i64 72, !11, i64 88, !11, i64 104, !13, i64 120, !13, i64 124, !13, i64 128, !13, i64 132, !13, i64 136, !13, i64 140, !13, i64 144, !13, i64 148, !13, i64 152, !13, i64 156, !14, i64 160, !14, i64 164}
!10 = !{!"long long", !11, i64 0}
!11 = !{!"omnipotent char", !12, i64 0}
!12 = !{!"Simple C++ TBAA"}
!13 = !{!"int", !11, i64 0}
!14 = !{!"float", !11, i64 0}
!15 = !{!8, !13, i64 192}
!16 = !{!9, !13, i64 148}
!17 = !{!9, !13, i64 32}
!18 = !{!9, !13, i64 36}
!19 = !{!9, !13, i64 144}
!20 = !{!9, !13, i64 120}
!21 = !{!9, !13, i64 124}
!22 = !{!9, !13, i64 136}
!23 = !{!9, !13, i64 128}
!24 = !{!9, !13, i64 140}
!25 = !{!9, !13, i64 132}
!26 = !{!13, !13, i64 0}
!27 = !{!14, !14, i64 0}
!28 = distinct !{!28, !29}
!29 = !{!"llvm.loop.mustprogress"}
!30 = distinct !{!30, !29}
!31 = !{!11, !11, i64 0}
!32 = !{!10, !10, i64 0}
!33 = distinct !{!33, !34}
!34 = !{!"llvm.loop.unroll.disable"}
!35 = distinct !{!35, !29}
!36 = distinct !{!36, !29}
!37 = !{!9, !14, i64 164}
!38 = !{!9, !10, i64 8}
!39 = !{!9, !14, i64 160}
!40 = !{!9, !10, i64 24}
!41 = distinct !{!41, !29}
!42 = distinct !{!42, !29}
!43 = !{!9, !10, i64 0}
!44 = !{!45, !45, i64 0}
!45 = !{!"short", !11, i64 0}
!46 = !{i64 207344}
!47 = !{!9, !13, i64 152}
!48 = !{i64 208496}
!49 = !{!9, !13, i64 40}
!50 = !{!9, !13, i64 44}
!51 = !{!9, !10, i64 16}
