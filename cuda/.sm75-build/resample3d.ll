; ModuleID = 'pooling_f32.cu'
source_filename = "pooling_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_resample3d_params = type { %struct.nvk_cudnn_resample_params, %struct.nvk_cudnn_pooling_depth }
%struct.nvk_cudnn_resample_params = type { %struct.nvk_cudnn_pooling_params, i64, [4 x i32], i32, i32 }
%struct.nvk_cudnn_pooling_params = type { i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, [4 x i32], [4 x i32], [4 x i32], [4 x i32], i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, float, float }
%struct.nvk_cudnn_pooling_depth = type { i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 }

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_resample3d_f32(ptr noundef readonly byval(%struct.nvk_cudnn_resample3d_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
  %3 = load i64, ptr %2, align 8, !tbaa !7
  %4 = getelementptr inbounds i8, ptr %0, i64 176
  %5 = getelementptr inbounds i8, ptr %0, i64 192
  %6 = load i32, ptr %5, align 8, !tbaa !17
  %7 = getelementptr inbounds i8, ptr %0, i64 200
  %8 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = add nuw nsw i64 %12, %14
  %16 = getelementptr inbounds i8, ptr %0, i64 148
  %17 = load i32, ptr %16, align 4, !tbaa !18
  %18 = icmp eq i32 %17, 0
  %19 = getelementptr inbounds i8, ptr %0, i64 204
  %20 = load i32, ptr %19, align 4
  %21 = load i32, ptr %7, align 8
  %22 = select i1 %18, i32 %20, i32 %21
  %23 = getelementptr inbounds i8, ptr %0, i64 48
  %24 = getelementptr inbounds i8, ptr %0, i64 40
  %25 = load i32, ptr %23, align 8
  %26 = load i32, ptr %24, align 8
  %27 = select i1 %18, i32 %25, i32 %26
  %28 = getelementptr inbounds i8, ptr %0, i64 52
  %29 = getelementptr inbounds i8, ptr %0, i64 44
  %30 = load i32, ptr %28, align 4
  %31 = load i32, ptr %29, align 4
  %32 = select i1 %18, i32 %30, i32 %31
  %33 = zext i32 %27 to i64
  %34 = zext i32 %32 to i64
  %35 = mul nuw i64 %34, %33
  %36 = zext i32 %22 to i64
  %37 = mul i64 %35, %36
  %38 = getelementptr inbounds i8, ptr %0, i64 32
  %39 = load i32, ptr %38, align 8, !tbaa !19
  %40 = zext i32 %39 to i64
  %41 = getelementptr inbounds i8, ptr %0, i64 36
  %42 = load i32, ptr %41, align 4, !tbaa !20
  %43 = zext i32 %42 to i64
  %44 = mul nuw i64 %43, %40
  %45 = mul i64 %44, %37
  %46 = icmp ult i64 %15, %45
  br i1 %46, label %47, label %743

47:                                               ; preds = %1
  %48 = udiv i64 %15, %37
  %49 = freeze i64 %48
  %50 = freeze i64 %43
  %51 = udiv i64 %49, %50
  %52 = mul i64 %51, %50
  %53 = sub i64 %49, %52
  %54 = udiv i64 %15, %35
  %55 = urem i64 %54, %36
  %56 = freeze i64 %34
  %57 = udiv i64 %15, %56
  %58 = urem i64 %57, %33
  %59 = mul i64 %57, %56
  %60 = sub i64 %15, %59
  %61 = getelementptr inbounds i8, ptr %0, i64 144
  %62 = load i32, ptr %61, align 8, !tbaa !21
  %63 = icmp eq i32 %62, 1
  %64 = getelementptr inbounds i8, ptr %0, i64 228
  %65 = load i32, ptr %64, align 4, !tbaa !22
  %66 = sext i32 %65 to i64
  %67 = getelementptr inbounds i8, ptr %0, i64 120
  %68 = load i32, ptr %67, align 8, !tbaa !23
  %69 = zext i32 %68 to i64
  %70 = mul nsw i64 %69, %66
  %71 = getelementptr inbounds i8, ptr %0, i64 124
  %72 = load i32, ptr %71, align 4, !tbaa !24
  %73 = zext i32 %72 to i64
  %74 = mul i64 %70, %73
  br i1 %18, label %75, label %378

75:                                               ; preds = %47
  %76 = getelementptr inbounds i8, ptr %0, i64 236
  %77 = load i32, ptr %76, align 4, !tbaa !25
  %78 = sext i32 %77 to i64
  %79 = mul nsw i64 %55, %78
  %80 = getelementptr inbounds i8, ptr %0, i64 232
  %81 = load i32, ptr %80, align 8, !tbaa !26
  %82 = sext i32 %81 to i64
  %83 = sub nsw i64 %79, %82
  %84 = getelementptr inbounds i8, ptr %0, i64 136
  %85 = load i32, ptr %84, align 8, !tbaa !27
  %86 = sext i32 %85 to i64
  %87 = mul nsw i64 %58, %86
  %88 = getelementptr inbounds i8, ptr %0, i64 128
  %89 = load i32, ptr %88, align 8, !tbaa !28
  %90 = sext i32 %89 to i64
  %91 = sub nsw i64 %87, %90
  %92 = getelementptr inbounds i8, ptr %0, i64 140
  %93 = load i32, ptr %92, align 4, !tbaa !29
  %94 = sext i32 %93 to i64
  %95 = mul nsw i64 %60, %94
  %96 = getelementptr inbounds i8, ptr %0, i64 132
  %97 = load i32, ptr %96, align 4, !tbaa !30
  %98 = sext i32 %97 to i64
  %99 = sub nsw i64 %95, %98
  %100 = getelementptr inbounds i8, ptr %0, i64 72
  %101 = getelementptr inbounds i8, ptr %0, i64 212
  %102 = load i32, ptr %101, align 4, !tbaa !31
  %103 = and i64 %51, 4294967295
  %104 = load i32, ptr %100, align 8, !tbaa !32
  %105 = zext i32 %104 to i64
  %106 = mul nuw i64 %103, %105
  %107 = getelementptr inbounds i8, ptr %0, i64 76
  %108 = load i32, ptr %107, align 4, !tbaa !32
  %109 = zext i32 %108 to i64
  %110 = mul nuw i64 %53, %109
  %111 = getelementptr inbounds i8, ptr %0, i64 80
  %112 = load i32, ptr %111, align 8, !tbaa !32
  %113 = zext i32 %112 to i64
  %114 = mul nuw i64 %58, %113
  %115 = getelementptr inbounds i8, ptr %0, i64 84
  %116 = load i32, ptr %115, align 4, !tbaa !32
  %117 = zext i32 %116 to i64
  %118 = mul nuw i64 %60, %117
  %119 = zext i32 %102 to i64
  %120 = mul nuw i64 %55, %119
  %121 = add i64 %106, %120
  %122 = add i64 %121, %110
  %123 = add i64 %122, %114
  %124 = add i64 %123, %118
  switch i32 %62, label %272 [
    i32 3, label %125
    i32 0, label %125
  ]

125:                                              ; preds = %75, %75
  %126 = add nsw i64 %83, %66
  %127 = tail call i64 @llvm.smax.i64(i64 %83, i64 0)
  %128 = zext i32 %21 to i64
  %129 = tail call i64 @llvm.smin.i64(i64 %126, i64 %128)
  %130 = sext i32 %68 to i64
  %131 = add nsw i64 %91, %130
  %132 = tail call i64 @llvm.smax.i64(i64 %91, i64 0)
  %133 = zext i32 %26 to i64
  %134 = tail call i64 @llvm.smin.i64(i64 %131, i64 %133)
  %135 = sext i32 %72 to i64
  %136 = add nsw i64 %99, %135
  %137 = tail call i64 @llvm.smax.i64(i64 %99, i64 0)
  %138 = zext i32 %31 to i64
  %139 = tail call i64 @llvm.smin.i64(i64 %136, i64 %138)
  %140 = icmp slt i64 %127, %129
  br i1 %140, label %141, label %233

141:                                              ; preds = %125
  %142 = icmp slt i64 %132, %134
  %143 = icmp slt i64 %137, %139
  %144 = getelementptr inbounds i8, ptr %0, i64 56
  %145 = getelementptr inbounds i8, ptr %0, i64 208
  %146 = load i32, ptr %145, align 8
  %147 = load i32, ptr %144, align 8
  %148 = zext i32 %147 to i64
  %149 = mul nuw i64 %103, %148
  %150 = getelementptr inbounds i8, ptr %0, i64 60
  %151 = load i32, ptr %150, align 4
  %152 = zext i32 %151 to i64
  %153 = mul nuw i64 %53, %152
  %154 = getelementptr inbounds i8, ptr %0, i64 64
  %155 = load i32, ptr %154, align 8
  %156 = zext i32 %155 to i64
  %157 = getelementptr inbounds i8, ptr %0, i64 68
  %158 = load i32, ptr %157, align 4
  %159 = zext i32 %158 to i64
  %160 = zext i32 %146 to i64
  %161 = load i64, ptr %0, align 8
  %162 = inttoptr i64 %161 to ptr
  %163 = getelementptr float, ptr %162, i64 %149
  %164 = getelementptr float, ptr %163, i64 %153
  %165 = getelementptr inbounds i8, ptr %0, i64 152
  %166 = load i32, ptr %165, align 8
  %167 = icmp eq i32 %166, 0
  br label %171

168:                                              ; preds = %228
  %169 = add nuw nsw i64 %174, 1
  %170 = icmp slt i64 %169, %129
  br i1 %170, label %171, label %233, !llvm.loop !33

171:                                              ; preds = %141, %168
  %172 = phi float [ undef, %141 ], [ %232, %168 ]
  %173 = phi float [ 0xFFF0000000000000, %141 ], [ %231, %168 ]
  %174 = phi i64 [ %127, %141 ], [ %169, %168 ]
  %175 = phi i64 [ -1, %141 ], [ %230, %168 ]
  br i1 %142, label %176, label %228

176:                                              ; preds = %171
  %177 = mul i64 %174, %160
  %178 = getelementptr float, ptr %164, i64 %177
  %179 = sub nsw i64 %174, %83
  %180 = mul nsw i64 %179, %130
  %181 = sub i64 %180, %91
  br label %182

182:                                              ; preds = %220, %176
  %183 = phi float [ %172, %176 ], [ %224, %220 ]
  %184 = phi float [ %173, %176 ], [ %223, %220 ]
  %185 = phi i64 [ %132, %176 ], [ %225, %220 ]
  %186 = phi i64 [ %175, %176 ], [ %222, %220 ]
  br i1 %143, label %187, label %220

187:                                              ; preds = %182
  %188 = mul i64 %185, %156
  %189 = getelementptr float, ptr %178, i64 %188
  %190 = add i64 %181, %185
  %191 = mul nsw i64 %190, %135
  %192 = sub i64 %191, %99
  br label %193

193:                                              ; preds = %187, %217
  %194 = phi float [ %183, %187 ], [ %216, %217 ]
  %195 = phi float [ %184, %187 ], [ %215, %217 ]
  %196 = phi i64 [ %137, %187 ], [ %218, %217 ]
  %197 = phi i64 [ %186, %187 ], [ %213, %217 ]
  %198 = mul i64 %196, %159
  %199 = getelementptr float, ptr %189, i64 %198
  %200 = load float, ptr %199, align 4, !tbaa !35
  %201 = fcmp uno float %200, 0.000000e+00
  br i1 %201, label %202, label %205

202:                                              ; preds = %193
  br i1 %167, label %212, label %203

203:                                              ; preds = %202
  %204 = add i64 %192, %196
  br label %212

205:                                              ; preds = %193
  %206 = icmp slt i64 %197, 0
  %207 = fcmp ogt float %200, %195
  %208 = select i1 %206, i1 true, i1 %207
  %209 = add i64 %192, %196
  %210 = select i1 %208, i64 %209, i64 %197
  %211 = select i1 %208, float %200, float %195
  br label %212

212:                                              ; preds = %205, %203, %202
  %213 = phi i64 [ %197, %202 ], [ %204, %203 ], [ %210, %205 ]
  %214 = phi i32 [ 10, %202 ], [ 1, %203 ], [ 0, %205 ]
  %215 = phi float [ %195, %202 ], [ %195, %203 ], [ %211, %205 ]
  %216 = phi float [ %194, %202 ], [ %200, %203 ], [ %194, %205 ]
  switch i32 %214, label %220 [
    i32 0, label %217
    i32 10, label %217
  ]

217:                                              ; preds = %212, %212
  %218 = add nuw nsw i64 %196, 1
  %219 = icmp slt i64 %218, %139
  br i1 %219, label %193, label %220, !llvm.loop !36

220:                                              ; preds = %217, %212, %182
  %221 = phi i1 [ false, %182 ], [ false, %217 ], [ true, %212 ]
  %222 = phi i64 [ %186, %182 ], [ %213, %212 ], [ %213, %217 ]
  %223 = phi float [ %184, %182 ], [ %215, %212 ], [ %215, %217 ]
  %224 = phi float [ %183, %182 ], [ %216, %212 ], [ %216, %217 ]
  %225 = add nuw nsw i64 %185, 1
  %226 = icmp sge i64 %225, %134
  %227 = select i1 %221, i1 true, i1 %226
  br i1 %227, label %228, label %182, !llvm.loop !37

228:                                              ; preds = %220, %171
  %229 = phi i1 [ false, %171 ], [ %221, %220 ]
  %230 = phi i64 [ %175, %171 ], [ %222, %220 ]
  %231 = phi float [ %173, %171 ], [ %223, %220 ]
  %232 = phi float [ %172, %171 ], [ %224, %220 ]
  br i1 %229, label %233, label %168

233:                                              ; preds = %228, %168, %125
  %234 = phi float [ 0xFFF0000000000000, %125 ], [ %232, %228 ], [ %231, %168 ]
  %235 = phi i64 [ -1, %125 ], [ %230, %168 ], [ %230, %228 ]
  %236 = icmp eq i32 %6, 0
  br i1 %236, label %359, label %237

237:                                              ; preds = %233
  %238 = getelementptr inbounds i8, ptr %0, i64 224
  %239 = load i32, ptr %238, align 8, !tbaa !38
  %240 = load i32, ptr %4, align 8, !tbaa !32
  %241 = zext i32 %240 to i64
  %242 = mul nuw i64 %103, %241
  %243 = getelementptr inbounds i8, ptr %0, i64 180
  %244 = load i32, ptr %243, align 4, !tbaa !32
  %245 = zext i32 %244 to i64
  %246 = mul nuw i64 %53, %245
  %247 = getelementptr inbounds i8, ptr %0, i64 184
  %248 = load i32, ptr %247, align 8, !tbaa !32
  %249 = zext i32 %248 to i64
  %250 = mul nuw i64 %58, %249
  %251 = getelementptr inbounds i8, ptr %0, i64 188
  %252 = load i32, ptr %251, align 4, !tbaa !32
  %253 = zext i32 %252 to i64
  %254 = mul nuw i64 %60, %253
  %255 = zext i32 %239 to i64
  %256 = mul nuw i64 %55, %255
  %257 = add i64 %242, %256
  %258 = add i64 %257, %246
  %259 = add i64 %258, %250
  %260 = add i64 %259, %254
  switch i32 %6, label %269 [
    i32 1, label %261
    i32 4, label %265
  ]

261:                                              ; preds = %237
  %262 = trunc i64 %235 to i8
  %263 = inttoptr i64 %3 to ptr
  %264 = getelementptr inbounds i8, ptr %263, i64 %260
  store i8 %262, ptr %264, align 1, !tbaa !39
  br label %359

265:                                              ; preds = %237
  %266 = trunc i64 %235 to i32
  %267 = inttoptr i64 %3 to ptr
  %268 = getelementptr inbounds i32, ptr %267, i64 %260
  store i32 %266, ptr %268, align 4, !tbaa !32
  br label %359

269:                                              ; preds = %237
  %270 = inttoptr i64 %3 to ptr
  %271 = getelementptr inbounds i64, ptr %270, i64 %260
  store i64 %235, ptr %271, align 8, !tbaa !40
  br label %359

272:                                              ; preds = %75
  %273 = add nsw i64 %83, %66
  %274 = tail call i64 @llvm.smax.i64(i64 %83, i64 0)
  %275 = zext i32 %21 to i64
  %276 = tail call i64 @llvm.smin.i64(i64 %273, i64 %275)
  %277 = sext i32 %68 to i64
  %278 = add nsw i64 %91, %277
  %279 = tail call i64 @llvm.smax.i64(i64 %91, i64 0)
  %280 = zext i32 %26 to i64
  %281 = tail call i64 @llvm.smin.i64(i64 %278, i64 %280)
  %282 = sext i32 %72 to i64
  %283 = add nsw i64 %99, %282
  %284 = tail call i64 @llvm.smax.i64(i64 %99, i64 0)
  %285 = zext i32 %31 to i64
  %286 = tail call i64 @llvm.smin.i64(i64 %283, i64 %285)
  br i1 %63, label %299, label %287

287:                                              ; preds = %272
  %288 = icmp sgt i64 %276, %274
  %289 = icmp sgt i64 %281, %279
  %290 = select i1 %288, i1 %289, i1 false
  %291 = icmp sgt i64 %286, %284
  %292 = select i1 %290, i1 %291, i1 false
  %293 = sub nsw i64 %276, %274
  %294 = sub nsw i64 %281, %279
  %295 = mul i64 %294, %293
  %296 = sub nsw i64 %286, %284
  %297 = mul i64 %295, %296
  %298 = select i1 %292, i64 %297, i64 0
  br label %299

299:                                              ; preds = %272, %287
  %300 = phi i64 [ %298, %287 ], [ %74, %272 ]
  %301 = icmp slt i64 %274, %276
  br i1 %301, label %302, label %355

302:                                              ; preds = %299
  %303 = icmp slt i64 %279, %281
  %304 = icmp slt i64 %284, %286
  %305 = getelementptr inbounds i8, ptr %0, i64 56
  %306 = getelementptr inbounds i8, ptr %0, i64 208
  %307 = load i32, ptr %306, align 8
  %308 = load i32, ptr %305, align 8
  %309 = zext i32 %308 to i64
  %310 = mul nuw i64 %103, %309
  %311 = getelementptr inbounds i8, ptr %0, i64 60
  %312 = load i32, ptr %311, align 4
  %313 = zext i32 %312 to i64
  %314 = mul nuw i64 %53, %313
  %315 = getelementptr inbounds i8, ptr %0, i64 64
  %316 = load i32, ptr %315, align 8
  %317 = zext i32 %316 to i64
  %318 = getelementptr inbounds i8, ptr %0, i64 68
  %319 = load i32, ptr %318, align 4
  %320 = zext i32 %319 to i64
  %321 = zext i32 %307 to i64
  %322 = load i64, ptr %0, align 8
  %323 = inttoptr i64 %322 to ptr
  %324 = getelementptr float, ptr %323, i64 %310
  %325 = getelementptr float, ptr %324, i64 %314
  br label %326

326:                                              ; preds = %302, %338
  %327 = phi float [ 0.000000e+00, %302 ], [ %339, %338 ]
  %328 = phi i64 [ %274, %302 ], [ %340, %338 ]
  br i1 %303, label %329, label %338

329:                                              ; preds = %326
  %330 = mul i64 %328, %321
  %331 = getelementptr float, ptr %325, i64 %330
  br label %332

332:                                              ; preds = %329, %342
  %333 = phi float [ %327, %329 ], [ %343, %342 ]
  %334 = phi i64 [ %279, %329 ], [ %344, %342 ]
  br i1 %304, label %335, label %342

335:                                              ; preds = %332
  %336 = mul i64 %334, %317
  %337 = getelementptr float, ptr %331, i64 %336
  br label %346

338:                                              ; preds = %342, %326
  %339 = phi float [ %327, %326 ], [ %343, %342 ]
  %340 = add nuw nsw i64 %328, 1
  %341 = icmp slt i64 %340, %276
  br i1 %341, label %326, label %355, !llvm.loop !41

342:                                              ; preds = %346, %332
  %343 = phi float [ %333, %332 ], [ %352, %346 ]
  %344 = add nuw nsw i64 %334, 1
  %345 = icmp slt i64 %344, %281
  br i1 %345, label %332, label %338, !llvm.loop !42

346:                                              ; preds = %335, %346
  %347 = phi float [ %333, %335 ], [ %352, %346 ]
  %348 = phi i64 [ %284, %335 ], [ %353, %346 ]
  %349 = mul i64 %348, %320
  %350 = getelementptr float, ptr %337, i64 %349
  %351 = load float, ptr %350, align 4, !tbaa !35
  %352 = fadd float %347, %351
  %353 = add nuw nsw i64 %348, 1
  %354 = icmp slt i64 %353, %286
  br i1 %354, label %346, label %342, !llvm.loop !43

355:                                              ; preds = %338, %299
  %356 = phi float [ 0.000000e+00, %299 ], [ %339, %338 ]
  %357 = uitofp i64 %300 to float
  %358 = fdiv float %356, %357
  br label %359

359:                                              ; preds = %233, %261, %265, %269, %355
  %360 = phi float [ %358, %355 ], [ %234, %269 ], [ %234, %265 ], [ %234, %261 ], [ %234, %233 ]
  %361 = getelementptr inbounds i8, ptr %0, i64 164
  %362 = load float, ptr %361, align 4, !tbaa !44
  %363 = fcmp oeq float %362, 0.000000e+00
  %364 = getelementptr inbounds i8, ptr %0, i64 8
  %365 = load i64, ptr %364, align 8, !tbaa !45
  %366 = inttoptr i64 %365 to ptr
  br i1 %363, label %371, label %367

367:                                              ; preds = %359
  %368 = getelementptr inbounds float, ptr %366, i64 %124
  %369 = load float, ptr %368, align 4, !tbaa !35
  %370 = fmul float %362, %369
  br label %371

371:                                              ; preds = %359, %367
  %372 = phi float [ %370, %367 ], [ 0.000000e+00, %359 ]
  %373 = getelementptr inbounds i8, ptr %0, i64 160
  %374 = load float, ptr %373, align 8, !tbaa !46
  %375 = fmul float %360, %374
  %376 = fadd float %372, %375
  %377 = getelementptr inbounds float, ptr %366, i64 %124
  store float %376, ptr %377, align 4, !tbaa !35
  br label %743

378:                                              ; preds = %47
  %379 = getelementptr inbounds i8, ptr %0, i64 232
  %380 = load i32, ptr %379, align 8, !tbaa !26
  %381 = getelementptr inbounds i8, ptr %0, i64 236
  %382 = load i32, ptr %381, align 4, !tbaa !25
  %383 = sext i32 %380 to i64
  %384 = add nsw i64 %55, %383
  %385 = sub nsw i64 %384, %66
  %386 = sext i32 %382 to i64
  %387 = freeze i64 %385
  %388 = freeze i64 %386
  %389 = sdiv i64 %387, %388
  %390 = mul i64 %389, %388
  %391 = sub i64 %387, %390
  %392 = ashr i64 %391, 63
  %393 = add nsw i64 %392, %389
  %394 = freeze i64 %384
  %395 = freeze i64 %386
  %396 = sdiv i64 %394, %395
  %397 = mul i64 %396, %395
  %398 = sub i64 %394, %397
  %399 = ashr i64 %398, 63
  %400 = add nsw i64 %396, 1
  %401 = add nsw i64 %400, %399
  %402 = tail call i64 @llvm.smax.i64(i64 %393, i64 -1)
  %403 = zext i32 %20 to i64
  %404 = tail call i64 @llvm.smin.i64(i64 %401, i64 %403)
  %405 = getelementptr inbounds i8, ptr %0, i64 128
  %406 = load i32, ptr %405, align 8, !tbaa !28
  %407 = getelementptr inbounds i8, ptr %0, i64 136
  %408 = load i32, ptr %407, align 8, !tbaa !27
  %409 = sext i32 %406 to i64
  %410 = add nsw i64 %58, %409
  %411 = sext i32 %68 to i64
  %412 = sext i32 %408 to i64
  %413 = freeze i64 %410
  %414 = freeze i64 %412
  %415 = sdiv i64 %413, %414
  %416 = mul i64 %415, %414
  %417 = sub i64 %413, %416
  %418 = ashr i64 %417, 63
  %419 = add nsw i64 %415, 1
  %420 = add nsw i64 %419, %418
  %421 = zext i32 %25 to i64
  %422 = tail call i64 @llvm.smin.i64(i64 %420, i64 %421)
  %423 = getelementptr inbounds i8, ptr %0, i64 132
  %424 = load i32, ptr %423, align 4, !tbaa !30
  %425 = getelementptr inbounds i8, ptr %0, i64 140
  %426 = load i32, ptr %425, align 4, !tbaa !29
  %427 = sext i32 %424 to i64
  %428 = add nsw i64 %60, %427
  %429 = sext i32 %72 to i64
  %430 = sext i32 %426 to i64
  %431 = freeze i64 %428
  %432 = freeze i64 %430
  %433 = sdiv i64 %431, %432
  %434 = mul i64 %433, %432
  %435 = sub i64 %431, %434
  %436 = ashr i64 %435, 63
  %437 = add nsw i64 %433, 1
  %438 = add nsw i64 %437, %436
  %439 = zext i32 %30 to i64
  %440 = tail call i64 @llvm.smin.i64(i64 %438, i64 %439)
  %441 = add nsw i64 %402, 1
  %442 = icmp slt i64 %441, %404
  br i1 %442, label %445, label %443

443:                                              ; preds = %378
  %444 = and i64 %51, 4294967295
  br label %559

445:                                              ; preds = %378
  %446 = sub nsw i64 %428, %429
  %447 = freeze i64 %446
  %448 = freeze i64 %430
  %449 = sdiv i64 %447, %448
  %450 = mul i64 %449, %448
  %451 = sub i64 %447, %450
  %452 = ashr i64 %451, 63
  %453 = add nsw i64 %452, %449
  %454 = tail call i64 @llvm.smax.i64(i64 %453, i64 -1)
  %455 = sub nsw i64 %410, %411
  %456 = freeze i64 %455
  %457 = freeze i64 %412
  %458 = sdiv i64 %456, %457
  %459 = mul i64 %458, %457
  %460 = sub i64 %456, %459
  %461 = ashr i64 %460, 63
  %462 = add nsw i64 %461, %458
  %463 = tail call i64 @llvm.smax.i64(i64 %462, i64 -1)
  %464 = add nsw i64 %463, 1
  %465 = icmp slt i64 %464, %422
  %466 = add nsw i64 %454, 1
  %467 = icmp slt i64 %466, %440
  %468 = getelementptr inbounds i8, ptr %0, i64 88
  %469 = getelementptr inbounds i8, ptr %0, i64 216
  %470 = load i32, ptr %469, align 8
  %471 = and i64 %51, 4294967295
  %472 = load i32, ptr %468, align 8
  %473 = zext i32 %472 to i64
  %474 = mul nuw i64 %471, %473
  %475 = getelementptr inbounds i8, ptr %0, i64 92
  %476 = load i32, ptr %475, align 4
  %477 = zext i32 %476 to i64
  %478 = mul nuw i64 %53, %477
  %479 = getelementptr inbounds i8, ptr %0, i64 96
  %480 = load i32, ptr %479, align 8
  %481 = zext i32 %480 to i64
  %482 = getelementptr inbounds i8, ptr %0, i64 100
  %483 = load i32, ptr %482, align 4
  %484 = zext i32 %483 to i64
  %485 = zext i32 %470 to i64
  %486 = icmp eq i32 %6, 0
  %487 = getelementptr inbounds i8, ptr %0, i64 224
  %488 = load i32, ptr %487, align 8
  %489 = load i32, ptr %4, align 8
  %490 = zext i32 %489 to i64
  %491 = mul nuw i64 %471, %490
  %492 = getelementptr inbounds i8, ptr %0, i64 180
  %493 = load i32, ptr %492, align 4
  %494 = zext i32 %493 to i64
  %495 = mul nuw i64 %53, %494
  %496 = getelementptr inbounds i8, ptr %0, i64 184
  %497 = load i32, ptr %496, align 8
  %498 = zext i32 %497 to i64
  %499 = getelementptr inbounds i8, ptr %0, i64 188
  %500 = load i32, ptr %499, align 4
  %501 = zext i32 %500 to i64
  %502 = zext i32 %488 to i64
  %503 = inttoptr i64 %3 to ptr
  %504 = zext i32 %21 to i64
  %505 = zext i32 %26 to i64
  %506 = zext i32 %31 to i64
  %507 = getelementptr inbounds i8, ptr %0, i64 56
  %508 = getelementptr inbounds i8, ptr %0, i64 208
  %509 = load i32, ptr %508, align 8
  %510 = load i32, ptr %507, align 8
  %511 = zext i32 %510 to i64
  %512 = mul nuw i64 %471, %511
  %513 = getelementptr inbounds i8, ptr %0, i64 60
  %514 = load i32, ptr %513, align 4
  %515 = zext i32 %514 to i64
  %516 = mul nuw i64 %53, %515
  %517 = getelementptr inbounds i8, ptr %0, i64 64
  %518 = load i32, ptr %517, align 8
  %519 = zext i32 %518 to i64
  %520 = getelementptr inbounds i8, ptr %0, i64 68
  %521 = load i32, ptr %520, align 4
  %522 = zext i32 %521 to i64
  %523 = zext i32 %509 to i64
  %524 = load i64, ptr %0, align 8
  %525 = inttoptr i64 %524 to ptr
  %526 = getelementptr float, ptr %525, i64 %512
  %527 = getelementptr float, ptr %526, i64 %516
  %528 = getelementptr inbounds i8, ptr %0, i64 152
  %529 = load i32, ptr %528, align 8
  %530 = icmp eq i32 %529, 0
  %531 = getelementptr inbounds i8, ptr %0, i64 16
  %532 = load i64, ptr %531, align 8
  %533 = inttoptr i64 %532 to ptr
  %534 = select i1 %530, i32 10, i32 1
  br label %539

535:                                              ; preds = %592, %539
  %536 = phi float [ %541, %539 ], [ %593, %592 ]
  %537 = add nsw i64 %540, 1
  %538 = icmp slt i64 %537, %404
  br i1 %538, label %539, label %559, !llvm.loop !47

539:                                              ; preds = %445, %535
  %540 = phi i64 [ %441, %445 ], [ %537, %535 ]
  %541 = phi float [ 0.000000e+00, %445 ], [ %536, %535 ]
  br i1 %465, label %542, label %535

542:                                              ; preds = %539
  %543 = mul nsw i64 %540, %386
  %544 = sub nsw i64 %543, %383
  %545 = mul i64 %540, %485
  %546 = add i64 %474, %545
  %547 = add i64 %546, %478
  %548 = mul i64 %540, %502
  %549 = add i64 %491, %548
  %550 = add i64 %549, %495
  %551 = add nsw i64 %544, %66
  %552 = tail call i64 @llvm.smax.i64(i64 %544, i64 0)
  %553 = tail call i64 @llvm.smin.i64(i64 %551, i64 %504)
  %554 = icmp slt i64 %552, %553
  %555 = sub nsw i64 %55, %544
  %556 = mul nsw i64 %555, %411
  %557 = add nsw i64 %556, %58
  %558 = sub nsw i64 %553, %552
  br label %596

559:                                              ; preds = %535, %443
  %560 = phi i64 [ %444, %443 ], [ %471, %535 ]
  %561 = phi float [ 0.000000e+00, %443 ], [ %536, %535 ]
  %562 = getelementptr inbounds i8, ptr %0, i64 104
  %563 = getelementptr inbounds i8, ptr %0, i64 220
  %564 = load i32, ptr %563, align 4, !tbaa !48
  %565 = load i32, ptr %562, align 8, !tbaa !32
  %566 = zext i32 %565 to i64
  %567 = mul nuw i64 %560, %566
  %568 = getelementptr inbounds i8, ptr %0, i64 108
  %569 = load i32, ptr %568, align 4, !tbaa !32
  %570 = zext i32 %569 to i64
  %571 = mul nuw i64 %53, %570
  %572 = getelementptr inbounds i8, ptr %0, i64 112
  %573 = load i32, ptr %572, align 8, !tbaa !32
  %574 = zext i32 %573 to i64
  %575 = mul nuw i64 %58, %574
  %576 = getelementptr inbounds i8, ptr %0, i64 116
  %577 = load i32, ptr %576, align 4, !tbaa !32
  %578 = zext i32 %577 to i64
  %579 = mul nuw i64 %60, %578
  %580 = zext i32 %564 to i64
  %581 = mul nuw i64 %55, %580
  %582 = add i64 %567, %581
  %583 = add i64 %582, %571
  %584 = add i64 %583, %575
  %585 = add i64 %584, %579
  %586 = getelementptr inbounds i8, ptr %0, i64 164
  %587 = load float, ptr %586, align 4, !tbaa !44
  %588 = fcmp oeq float %587, 0.000000e+00
  %589 = getelementptr inbounds i8, ptr %0, i64 24
  %590 = load i64, ptr %589, align 8, !tbaa !49
  %591 = inttoptr i64 %590 to ptr
  br i1 %588, label %736, label %732

592:                                              ; preds = %728, %596
  %593 = phi float [ %598, %596 ], [ %729, %728 ]
  %594 = add nsw i64 %597, 1
  %595 = icmp slt i64 %594, %422
  br i1 %595, label %596, label %535, !llvm.loop !50

596:                                              ; preds = %542, %592
  %597 = phi i64 [ %464, %542 ], [ %594, %592 ]
  %598 = phi float [ %541, %542 ], [ %593, %592 ]
  br i1 %467, label %599, label %592

599:                                              ; preds = %596
  %600 = mul nsw i64 %597, %412
  %601 = sub nsw i64 %600, %409
  %602 = mul i64 %597, %481
  %603 = add i64 %547, %602
  %604 = mul i64 %597, %498
  %605 = add i64 %550, %604
  %606 = add nsw i64 %601, %411
  %607 = tail call i64 @llvm.smax.i64(i64 %601, i64 0)
  %608 = tail call i64 @llvm.smin.i64(i64 %606, i64 %505)
  %609 = icmp slt i64 %607, %608
  %610 = sub i64 %557, %601
  %611 = mul nsw i64 %610, %429
  %612 = add nsw i64 %611, %60
  %613 = select i1 %554, i1 %609, i1 false
  %614 = sub nsw i64 %608, %607
  %615 = mul i64 %614, %558
  br label %616

616:                                              ; preds = %599, %728
  %617 = phi i64 [ %466, %599 ], [ %730, %728 ]
  %618 = phi float [ %598, %599 ], [ %729, %728 ]
  %619 = mul nsw i64 %617, %430
  %620 = sub nsw i64 %619, %427
  %621 = mul i64 %617, %484
  %622 = add i64 %603, %621
  switch i32 %62, label %711 [
    i32 3, label %623
    i32 0, label %623
  ]

623:                                              ; preds = %616, %616
  br i1 %486, label %638, label %624

624:                                              ; preds = %623
  %625 = mul i64 %617, %501
  %626 = add i64 %605, %625
  switch i32 %6, label %635 [
    i32 1, label %627
    i32 4, label %631
  ]

627:                                              ; preds = %624
  %628 = getelementptr inbounds i8, ptr %503, i64 %626
  %629 = load i8, ptr %628, align 1, !tbaa !39
  %630 = sext i8 %629 to i64
  br label %703

631:                                              ; preds = %624
  %632 = getelementptr inbounds i32, ptr %503, i64 %626
  %633 = load i32, ptr %632, align 4, !tbaa !32
  %634 = sext i32 %633 to i64
  br label %703

635:                                              ; preds = %624
  %636 = getelementptr inbounds i64, ptr %503, i64 %626
  %637 = load i64, ptr %636, align 8, !tbaa !40
  br label %703

638:                                              ; preds = %623
  %639 = add nsw i64 %620, %429
  %640 = tail call i64 @llvm.smax.i64(i64 %620, i64 0)
  %641 = tail call i64 @llvm.smin.i64(i64 %639, i64 %506)
  br i1 %554, label %642, label %703

642:                                              ; preds = %638
  %643 = icmp slt i64 %640, %641
  br label %644

644:                                              ; preds = %696, %642
  %645 = phi float [ 0xFFF0000000000000, %642 ], [ %699, %696 ]
  %646 = phi i64 [ %552, %642 ], [ %700, %696 ]
  %647 = phi i64 [ -1, %642 ], [ %698, %696 ]
  br i1 %609, label %648, label %696

648:                                              ; preds = %644
  %649 = mul i64 %646, %523
  %650 = getelementptr float, ptr %527, i64 %649
  %651 = sub nsw i64 %646, %544
  %652 = mul nsw i64 %651, %411
  %653 = sub i64 %652, %601
  br label %654

654:                                              ; preds = %689, %648
  %655 = phi float [ %645, %648 ], [ %692, %689 ]
  %656 = phi i64 [ %607, %648 ], [ %693, %689 ]
  %657 = phi i64 [ %647, %648 ], [ %691, %689 ]
  br i1 %643, label %658, label %689

658:                                              ; preds = %654
  %659 = mul i64 %656, %519
  %660 = getelementptr float, ptr %650, i64 %659
  %661 = add i64 %653, %656
  %662 = mul nsw i64 %661, %429
  %663 = sub i64 %662, %620
  br label %664

664:                                              ; preds = %658, %686
  %665 = phi float [ %655, %658 ], [ %685, %686 ]
  %666 = phi i64 [ %640, %658 ], [ %687, %686 ]
  %667 = phi i64 [ %657, %658 ], [ %683, %686 ]
  %668 = mul i64 %666, %522
  %669 = getelementptr float, ptr %660, i64 %668
  %670 = load float, ptr %669, align 4, !tbaa !35
  %671 = fcmp uno float %670, 0.000000e+00
  br i1 %671, label %672, label %675

672:                                              ; preds = %664
  %673 = add i64 %663, %666
  %674 = select i1 %530, i64 %667, i64 %673
  br label %682

675:                                              ; preds = %664
  %676 = icmp slt i64 %667, 0
  %677 = fcmp ogt float %670, %665
  %678 = select i1 %676, i1 true, i1 %677
  %679 = add i64 %663, %666
  %680 = select i1 %678, i64 %679, i64 %667
  %681 = select i1 %678, float %670, float %665
  br label %682

682:                                              ; preds = %672, %675
  %683 = phi i64 [ %680, %675 ], [ %674, %672 ]
  %684 = phi i32 [ 0, %675 ], [ %534, %672 ]
  %685 = phi float [ %681, %675 ], [ %665, %672 ]
  switch i32 %684, label %689 [
    i32 0, label %686
    i32 10, label %686
  ]

686:                                              ; preds = %682, %682
  %687 = add nuw nsw i64 %666, 1
  %688 = icmp slt i64 %687, %641
  br i1 %688, label %664, label %689, !llvm.loop !36

689:                                              ; preds = %686, %682, %654
  %690 = phi i1 [ false, %654 ], [ false, %686 ], [ true, %682 ]
  %691 = phi i64 [ %657, %654 ], [ %683, %682 ], [ %683, %686 ]
  %692 = phi float [ %655, %654 ], [ %685, %682 ], [ %685, %686 ]
  %693 = add nuw nsw i64 %656, 1
  %694 = icmp sge i64 %693, %608
  %695 = select i1 %690, i1 true, i1 %694
  br i1 %695, label %696, label %654, !llvm.loop !37

696:                                              ; preds = %689, %644
  %697 = phi i1 [ false, %644 ], [ %690, %689 ]
  %698 = phi i64 [ %647, %644 ], [ %691, %689 ]
  %699 = phi float [ %645, %644 ], [ %692, %689 ]
  %700 = add nuw nsw i64 %646, 1
  %701 = icmp sge i64 %700, %553
  %702 = select i1 %697, i1 true, i1 %701
  br i1 %702, label %703, label %644, !llvm.loop !33

703:                                              ; preds = %696, %638, %635, %631, %627
  %704 = phi i64 [ %637, %635 ], [ %634, %631 ], [ %630, %627 ], [ -1, %638 ], [ %698, %696 ]
  %705 = sub i64 %612, %620
  %706 = icmp eq i64 %704, %705
  br i1 %706, label %707, label %728

707:                                              ; preds = %703
  %708 = getelementptr inbounds float, ptr %533, i64 %622
  %709 = load float, ptr %708, align 4, !tbaa !35
  %710 = fadd float %618, %709
  br label %728

711:                                              ; preds = %616
  br i1 %63, label %721, label %712

712:                                              ; preds = %711
  %713 = add nsw i64 %620, %429
  %714 = tail call i64 @llvm.smax.i64(i64 %620, i64 0)
  %715 = tail call i64 @llvm.smin.i64(i64 %713, i64 %506)
  %716 = icmp sgt i64 %715, %714
  %717 = select i1 %613, i1 %716, i1 false
  %718 = sub nsw i64 %715, %714
  %719 = mul i64 %615, %718
  %720 = select i1 %717, i64 %719, i64 0
  br label %721

721:                                              ; preds = %712, %711
  %722 = phi i64 [ %720, %712 ], [ %74, %711 ]
  %723 = getelementptr inbounds float, ptr %533, i64 %622
  %724 = load float, ptr %723, align 4, !tbaa !35
  %725 = uitofp i64 %722 to float
  %726 = fdiv float %724, %725
  %727 = fadd float %618, %726
  br label %728

728:                                              ; preds = %703, %707, %721
  %729 = phi float [ %727, %721 ], [ %710, %707 ], [ %618, %703 ]
  %730 = add nsw i64 %617, 1
  %731 = icmp slt i64 %730, %440
  br i1 %731, label %616, label %592, !llvm.loop !51

732:                                              ; preds = %559
  %733 = getelementptr inbounds float, ptr %591, i64 %585
  %734 = load float, ptr %733, align 4, !tbaa !35
  %735 = fmul float %587, %734
  br label %736

736:                                              ; preds = %559, %732
  %737 = phi float [ %735, %732 ], [ 0.000000e+00, %559 ]
  %738 = getelementptr inbounds i8, ptr %0, i64 160
  %739 = load float, ptr %738, align 8, !tbaa !46
  %740 = fmul float %561, %739
  %741 = fadd float %737, %740
  %742 = getelementptr inbounds float, ptr %591, i64 %585
  store float %741, ptr %742, align 4, !tbaa !35
  br label %743

743:                                              ; preds = %1, %371, %736
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_resample3d_f16(ptr noundef readonly byval(%struct.nvk_cudnn_resample3d_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
  %3 = load i64, ptr %2, align 8, !tbaa !7
  %4 = getelementptr inbounds i8, ptr %0, i64 176
  %5 = getelementptr inbounds i8, ptr %0, i64 192
  %6 = load i32, ptr %5, align 8, !tbaa !17
  %7 = getelementptr inbounds i8, ptr %0, i64 200
  %8 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = add nuw nsw i64 %12, %14
  %16 = getelementptr inbounds i8, ptr %0, i64 148
  %17 = load i32, ptr %16, align 4, !tbaa !18
  %18 = icmp eq i32 %17, 0
  %19 = getelementptr inbounds i8, ptr %0, i64 204
  %20 = load i32, ptr %19, align 4
  %21 = load i32, ptr %7, align 8
  %22 = select i1 %18, i32 %20, i32 %21
  %23 = getelementptr inbounds i8, ptr %0, i64 48
  %24 = getelementptr inbounds i8, ptr %0, i64 40
  %25 = load i32, ptr %23, align 8
  %26 = load i32, ptr %24, align 8
  %27 = select i1 %18, i32 %25, i32 %26
  %28 = getelementptr inbounds i8, ptr %0, i64 52
  %29 = getelementptr inbounds i8, ptr %0, i64 44
  %30 = load i32, ptr %28, align 4
  %31 = load i32, ptr %29, align 4
  %32 = select i1 %18, i32 %30, i32 %31
  %33 = zext i32 %27 to i64
  %34 = zext i32 %32 to i64
  %35 = mul nuw i64 %34, %33
  %36 = zext i32 %22 to i64
  %37 = mul i64 %35, %36
  %38 = getelementptr inbounds i8, ptr %0, i64 32
  %39 = load i32, ptr %38, align 8, !tbaa !19
  %40 = zext i32 %39 to i64
  %41 = getelementptr inbounds i8, ptr %0, i64 36
  %42 = load i32, ptr %41, align 4, !tbaa !20
  %43 = zext i32 %42 to i64
  %44 = mul nuw i64 %43, %40
  %45 = mul i64 %44, %37
  %46 = icmp ult i64 %15, %45
  br i1 %46, label %47, label %824

47:                                               ; preds = %1
  %48 = udiv i64 %15, %37
  %49 = freeze i64 %48
  %50 = freeze i64 %43
  %51 = udiv i64 %49, %50
  %52 = mul i64 %51, %50
  %53 = sub i64 %49, %52
  %54 = udiv i64 %15, %35
  %55 = urem i64 %54, %36
  %56 = freeze i64 %34
  %57 = udiv i64 %15, %56
  %58 = urem i64 %57, %33
  %59 = mul i64 %57, %56
  %60 = sub i64 %15, %59
  %61 = getelementptr inbounds i8, ptr %0, i64 144
  %62 = load i32, ptr %61, align 8, !tbaa !21
  %63 = icmp eq i32 %62, 1
  %64 = getelementptr inbounds i8, ptr %0, i64 228
  %65 = load i32, ptr %64, align 4, !tbaa !22
  %66 = sext i32 %65 to i64
  %67 = getelementptr inbounds i8, ptr %0, i64 120
  %68 = load i32, ptr %67, align 8, !tbaa !23
  %69 = zext i32 %68 to i64
  %70 = mul nsw i64 %69, %66
  %71 = getelementptr inbounds i8, ptr %0, i64 124
  %72 = load i32, ptr %71, align 4, !tbaa !24
  %73 = zext i32 %72 to i64
  %74 = mul i64 %70, %73
  br i1 %18, label %75, label %392

75:                                               ; preds = %47
  %76 = getelementptr inbounds i8, ptr %0, i64 236
  %77 = load i32, ptr %76, align 4, !tbaa !25
  %78 = sext i32 %77 to i64
  %79 = mul nsw i64 %55, %78
  %80 = getelementptr inbounds i8, ptr %0, i64 232
  %81 = load i32, ptr %80, align 8, !tbaa !26
  %82 = sext i32 %81 to i64
  %83 = sub nsw i64 %79, %82
  %84 = getelementptr inbounds i8, ptr %0, i64 136
  %85 = load i32, ptr %84, align 8, !tbaa !27
  %86 = sext i32 %85 to i64
  %87 = mul nsw i64 %58, %86
  %88 = getelementptr inbounds i8, ptr %0, i64 128
  %89 = load i32, ptr %88, align 8, !tbaa !28
  %90 = sext i32 %89 to i64
  %91 = sub nsw i64 %87, %90
  %92 = getelementptr inbounds i8, ptr %0, i64 140
  %93 = load i32, ptr %92, align 4, !tbaa !29
  %94 = sext i32 %93 to i64
  %95 = mul nsw i64 %60, %94
  %96 = getelementptr inbounds i8, ptr %0, i64 132
  %97 = load i32, ptr %96, align 4, !tbaa !30
  %98 = sext i32 %97 to i64
  %99 = sub nsw i64 %95, %98
  %100 = getelementptr inbounds i8, ptr %0, i64 72
  %101 = getelementptr inbounds i8, ptr %0, i64 212
  %102 = load i32, ptr %101, align 4, !tbaa !31
  %103 = and i64 %51, 4294967295
  %104 = load i32, ptr %100, align 8, !tbaa !32
  %105 = zext i32 %104 to i64
  %106 = mul nuw i64 %103, %105
  %107 = getelementptr inbounds i8, ptr %0, i64 76
  %108 = load i32, ptr %107, align 4, !tbaa !32
  %109 = zext i32 %108 to i64
  %110 = mul nuw i64 %53, %109
  %111 = getelementptr inbounds i8, ptr %0, i64 80
  %112 = load i32, ptr %111, align 8, !tbaa !32
  %113 = zext i32 %112 to i64
  %114 = mul nuw i64 %58, %113
  %115 = getelementptr inbounds i8, ptr %0, i64 84
  %116 = load i32, ptr %115, align 4, !tbaa !32
  %117 = zext i32 %116 to i64
  %118 = mul nuw i64 %60, %117
  %119 = zext i32 %102 to i64
  %120 = mul nuw i64 %55, %119
  %121 = add i64 %106, %120
  %122 = add i64 %121, %110
  %123 = add i64 %122, %114
  %124 = add i64 %123, %118
  switch i32 %62, label %284 [
    i32 3, label %125
    i32 0, label %125
  ]

125:                                              ; preds = %75, %75
  %126 = add nsw i64 %83, %66
  %127 = tail call i64 @llvm.smax.i64(i64 %83, i64 0)
  %128 = zext i32 %21 to i64
  %129 = tail call i64 @llvm.smin.i64(i64 %126, i64 %128)
  %130 = sext i32 %68 to i64
  %131 = add nsw i64 %91, %130
  %132 = tail call i64 @llvm.smax.i64(i64 %91, i64 0)
  %133 = zext i32 %26 to i64
  %134 = tail call i64 @llvm.smin.i64(i64 %131, i64 %133)
  %135 = sext i32 %72 to i64
  %136 = add nsw i64 %99, %135
  %137 = tail call i64 @llvm.smax.i64(i64 %99, i64 0)
  %138 = zext i32 %31 to i64
  %139 = tail call i64 @llvm.smin.i64(i64 %136, i64 %138)
  %140 = icmp slt i64 %127, %129
  br i1 %140, label %141, label %245

141:                                              ; preds = %125
  %142 = icmp slt i64 %132, %134
  %143 = icmp slt i64 %137, %139
  %144 = getelementptr inbounds i8, ptr %0, i64 56
  %145 = getelementptr inbounds i8, ptr %0, i64 208
  %146 = getelementptr inbounds i8, ptr %0, i64 60
  %147 = getelementptr inbounds i8, ptr %0, i64 64
  %148 = getelementptr inbounds i8, ptr %0, i64 68
  %149 = getelementptr inbounds i8, ptr %0, i64 152
  br label %153

150:                                              ; preds = %240
  %151 = add nuw nsw i64 %156, 1
  %152 = icmp slt i64 %151, %129
  br i1 %152, label %153, label %245, !llvm.loop !33

153:                                              ; preds = %141, %150
  %154 = phi float [ undef, %141 ], [ %244, %150 ]
  %155 = phi float [ 0xFFF0000000000000, %141 ], [ %243, %150 ]
  %156 = phi i64 [ %127, %141 ], [ %151, %150 ]
  %157 = phi i64 [ -1, %141 ], [ %242, %150 ]
  br i1 %142, label %158, label %240

158:                                              ; preds = %153
  %159 = sub nsw i64 %156, %83
  br label %160

160:                                              ; preds = %232, %158
  %161 = phi float [ %154, %158 ], [ %236, %232 ]
  %162 = phi float [ %155, %158 ], [ %235, %232 ]
  %163 = phi i64 [ %132, %158 ], [ %237, %232 ]
  %164 = phi i64 [ %157, %158 ], [ %234, %232 ]
  br i1 %143, label %165, label %232

165:                                              ; preds = %160
  %166 = sub i64 %163, %91
  br label %167

167:                                              ; preds = %165, %229
  %168 = phi float [ %161, %165 ], [ %228, %229 ]
  %169 = phi float [ %162, %165 ], [ %227, %229 ]
  %170 = phi i64 [ %137, %165 ], [ %230, %229 ]
  %171 = phi i64 [ %164, %165 ], [ %225, %229 ]
  %172 = load i32, ptr %145, align 8, !tbaa !52
  %173 = load i32, ptr %144, align 8, !tbaa !32
  %174 = zext i32 %173 to i64
  %175 = mul nuw i64 %103, %174
  %176 = load i32, ptr %146, align 4, !tbaa !32
  %177 = zext i32 %176 to i64
  %178 = mul nuw i64 %53, %177
  %179 = load i32, ptr %147, align 8, !tbaa !32
  %180 = zext i32 %179 to i64
  %181 = mul i64 %163, %180
  %182 = load i32, ptr %148, align 4, !tbaa !32
  %183 = zext i32 %182 to i64
  %184 = mul i64 %170, %183
  %185 = zext i32 %172 to i64
  %186 = mul i64 %156, %185
  %187 = load i64, ptr %0, align 8, !tbaa !53
  %188 = inttoptr i64 %187 to ptr
  %189 = getelementptr i16, ptr %188, i64 %175
  %190 = getelementptr i16, ptr %189, i64 %178
  %191 = getelementptr i16, ptr %190, i64 %181
  %192 = getelementptr i16, ptr %191, i64 %184
  %193 = getelementptr i16, ptr %192, i64 %186
  %194 = load i16, ptr %193, align 2, !tbaa !54
  %195 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %194) #4, !srcloc !56
  %196 = fcmp uno float %195, 0.000000e+00
  br i1 %196, label %197, label %210

197:                                              ; preds = %167
  %198 = load i32, ptr %149, align 8, !tbaa !57
  %199 = icmp eq i32 %198, 0
  br i1 %199, label %224, label %200

200:                                              ; preds = %197
  %201 = load i32, ptr %67, align 8, !tbaa !23
  %202 = sext i32 %201 to i64
  %203 = mul nsw i64 %159, %202
  %204 = add i64 %166, %203
  %205 = load i32, ptr %71, align 4, !tbaa !24
  %206 = sext i32 %205 to i64
  %207 = mul nsw i64 %204, %206
  %208 = sub i64 %170, %99
  %209 = add i64 %208, %207
  br label %224

210:                                              ; preds = %167
  %211 = icmp slt i64 %171, 0
  %212 = fcmp ogt float %195, %169
  %213 = select i1 %211, i1 true, i1 %212
  br i1 %213, label %214, label %224

214:                                              ; preds = %210
  %215 = load i32, ptr %67, align 8, !tbaa !23
  %216 = sext i32 %215 to i64
  %217 = mul nsw i64 %159, %216
  %218 = add i64 %166, %217
  %219 = load i32, ptr %71, align 4, !tbaa !24
  %220 = sext i32 %219 to i64
  %221 = mul nsw i64 %218, %220
  %222 = sub i64 %170, %99
  %223 = add i64 %222, %221
  br label %224

224:                                              ; preds = %214, %210, %200, %197
  %225 = phi i64 [ %171, %197 ], [ %209, %200 ], [ %223, %214 ], [ %171, %210 ]
  %226 = phi i32 [ 10, %197 ], [ 1, %200 ], [ 0, %214 ], [ 0, %210 ]
  %227 = phi float [ %169, %197 ], [ %169, %200 ], [ %195, %214 ], [ %169, %210 ]
  %228 = phi float [ %168, %197 ], [ %195, %200 ], [ %168, %214 ], [ %168, %210 ]
  switch i32 %226, label %232 [
    i32 0, label %229
    i32 10, label %229
  ]

229:                                              ; preds = %224, %224
  %230 = add nuw nsw i64 %170, 1
  %231 = icmp slt i64 %230, %139
  br i1 %231, label %167, label %232, !llvm.loop !36

232:                                              ; preds = %229, %224, %160
  %233 = phi i1 [ false, %160 ], [ false, %229 ], [ true, %224 ]
  %234 = phi i64 [ %164, %160 ], [ %225, %224 ], [ %225, %229 ]
  %235 = phi float [ %162, %160 ], [ %227, %224 ], [ %227, %229 ]
  %236 = phi float [ %161, %160 ], [ %228, %224 ], [ %228, %229 ]
  %237 = add nuw nsw i64 %163, 1
  %238 = icmp sge i64 %237, %134
  %239 = select i1 %233, i1 true, i1 %238
  br i1 %239, label %240, label %160, !llvm.loop !37

240:                                              ; preds = %232, %153
  %241 = phi i1 [ false, %153 ], [ %233, %232 ]
  %242 = phi i64 [ %157, %153 ], [ %234, %232 ]
  %243 = phi float [ %155, %153 ], [ %235, %232 ]
  %244 = phi float [ %154, %153 ], [ %236, %232 ]
  br i1 %241, label %245, label %150

245:                                              ; preds = %240, %150, %125
  %246 = phi float [ 0xFFF0000000000000, %125 ], [ %244, %240 ], [ %243, %150 ]
  %247 = phi i64 [ -1, %125 ], [ %242, %150 ], [ %242, %240 ]
  %248 = icmp eq i32 %6, 0
  br i1 %248, label %370, label %249

249:                                              ; preds = %245
  %250 = getelementptr inbounds i8, ptr %0, i64 224
  %251 = load i32, ptr %250, align 8, !tbaa !38
  %252 = load i32, ptr %4, align 8, !tbaa !32
  %253 = zext i32 %252 to i64
  %254 = mul nuw i64 %103, %253
  %255 = getelementptr inbounds i8, ptr %0, i64 180
  %256 = load i32, ptr %255, align 4, !tbaa !32
  %257 = zext i32 %256 to i64
  %258 = mul nuw i64 %53, %257
  %259 = getelementptr inbounds i8, ptr %0, i64 184
  %260 = load i32, ptr %259, align 8, !tbaa !32
  %261 = zext i32 %260 to i64
  %262 = mul nuw i64 %58, %261
  %263 = getelementptr inbounds i8, ptr %0, i64 188
  %264 = load i32, ptr %263, align 4, !tbaa !32
  %265 = zext i32 %264 to i64
  %266 = mul nuw i64 %60, %265
  %267 = zext i32 %251 to i64
  %268 = mul nuw i64 %55, %267
  %269 = add i64 %254, %268
  %270 = add i64 %269, %258
  %271 = add i64 %270, %262
  %272 = add i64 %271, %266
  switch i32 %6, label %281 [
    i32 1, label %273
    i32 4, label %277
  ]

273:                                              ; preds = %249
  %274 = trunc i64 %247 to i8
  %275 = inttoptr i64 %3 to ptr
  %276 = getelementptr inbounds i8, ptr %275, i64 %272
  store i8 %274, ptr %276, align 1, !tbaa !39
  br label %370

277:                                              ; preds = %249
  %278 = trunc i64 %247 to i32
  %279 = inttoptr i64 %3 to ptr
  %280 = getelementptr inbounds i32, ptr %279, i64 %272
  store i32 %278, ptr %280, align 4, !tbaa !32
  br label %370

281:                                              ; preds = %249
  %282 = inttoptr i64 %3 to ptr
  %283 = getelementptr inbounds i64, ptr %282, i64 %272
  store i64 %247, ptr %283, align 8, !tbaa !40
  br label %370

284:                                              ; preds = %75
  %285 = add nsw i64 %83, %66
  %286 = tail call i64 @llvm.smax.i64(i64 %83, i64 0)
  %287 = zext i32 %21 to i64
  %288 = tail call i64 @llvm.smin.i64(i64 %285, i64 %287)
  %289 = sext i32 %68 to i64
  %290 = add nsw i64 %91, %289
  %291 = tail call i64 @llvm.smax.i64(i64 %91, i64 0)
  %292 = zext i32 %26 to i64
  %293 = tail call i64 @llvm.smin.i64(i64 %290, i64 %292)
  %294 = sext i32 %72 to i64
  %295 = add nsw i64 %99, %294
  %296 = tail call i64 @llvm.smax.i64(i64 %99, i64 0)
  %297 = zext i32 %31 to i64
  %298 = tail call i64 @llvm.smin.i64(i64 %295, i64 %297)
  br i1 %63, label %311, label %299

299:                                              ; preds = %284
  %300 = icmp sgt i64 %288, %286
  %301 = icmp sgt i64 %293, %291
  %302 = select i1 %300, i1 %301, i1 false
  %303 = icmp sgt i64 %298, %296
  %304 = select i1 %302, i1 %303, i1 false
  %305 = sub nsw i64 %288, %286
  %306 = sub nsw i64 %293, %291
  %307 = mul i64 %306, %305
  %308 = sub nsw i64 %298, %296
  %309 = mul i64 %307, %308
  %310 = select i1 %304, i64 %309, i64 0
  br label %311

311:                                              ; preds = %284, %299
  %312 = phi i64 [ %310, %299 ], [ %74, %284 ]
  %313 = icmp slt i64 %286, %288
  br i1 %313, label %314, label %366

314:                                              ; preds = %311
  %315 = icmp slt i64 %291, %293
  %316 = icmp slt i64 %296, %298
  %317 = getelementptr inbounds i8, ptr %0, i64 56
  %318 = getelementptr inbounds i8, ptr %0, i64 208
  %319 = getelementptr inbounds i8, ptr %0, i64 60
  %320 = getelementptr inbounds i8, ptr %0, i64 64
  %321 = getelementptr inbounds i8, ptr %0, i64 68
  br label %322

322:                                              ; preds = %314, %328
  %323 = phi float [ 0.000000e+00, %314 ], [ %329, %328 ]
  %324 = phi i64 [ %286, %314 ], [ %330, %328 ]
  br i1 %315, label %325, label %328

325:                                              ; preds = %322, %332
  %326 = phi float [ %333, %332 ], [ %323, %322 ]
  %327 = phi i64 [ %334, %332 ], [ %291, %322 ]
  br i1 %316, label %336, label %332

328:                                              ; preds = %332, %322
  %329 = phi float [ %323, %322 ], [ %333, %332 ]
  %330 = add nuw nsw i64 %324, 1
  %331 = icmp slt i64 %330, %288
  br i1 %331, label %322, label %366, !llvm.loop !41

332:                                              ; preds = %336, %325
  %333 = phi float [ %326, %325 ], [ %363, %336 ]
  %334 = add nuw nsw i64 %327, 1
  %335 = icmp slt i64 %334, %293
  br i1 %335, label %325, label %328, !llvm.loop !42

336:                                              ; preds = %325, %336
  %337 = phi float [ %363, %336 ], [ %326, %325 ]
  %338 = phi i64 [ %364, %336 ], [ %296, %325 ]
  %339 = load i32, ptr %318, align 8, !tbaa !52
  %340 = load i32, ptr %317, align 8, !tbaa !32
  %341 = zext i32 %340 to i64
  %342 = mul nuw i64 %103, %341
  %343 = load i32, ptr %319, align 4, !tbaa !32
  %344 = zext i32 %343 to i64
  %345 = mul nuw i64 %53, %344
  %346 = load i32, ptr %320, align 8, !tbaa !32
  %347 = zext i32 %346 to i64
  %348 = mul i64 %327, %347
  %349 = load i32, ptr %321, align 4, !tbaa !32
  %350 = zext i32 %349 to i64
  %351 = mul i64 %338, %350
  %352 = zext i32 %339 to i64
  %353 = mul i64 %324, %352
  %354 = load i64, ptr %0, align 8, !tbaa !53
  %355 = inttoptr i64 %354 to ptr
  %356 = getelementptr i16, ptr %355, i64 %342
  %357 = getelementptr i16, ptr %356, i64 %345
  %358 = getelementptr i16, ptr %357, i64 %348
  %359 = getelementptr i16, ptr %358, i64 %351
  %360 = getelementptr i16, ptr %359, i64 %353
  %361 = load i16, ptr %360, align 2, !tbaa !54
  %362 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %361) #4, !srcloc !56
  %363 = fadd float %337, %362
  %364 = add nuw nsw i64 %338, 1
  %365 = icmp slt i64 %364, %298
  br i1 %365, label %336, label %332, !llvm.loop !43

366:                                              ; preds = %328, %311
  %367 = phi float [ 0.000000e+00, %311 ], [ %329, %328 ]
  %368 = uitofp i64 %312 to float
  %369 = fdiv float %367, %368
  br label %370

370:                                              ; preds = %245, %273, %277, %281, %366
  %371 = phi float [ %369, %366 ], [ %246, %281 ], [ %246, %277 ], [ %246, %273 ], [ %246, %245 ]
  %372 = getelementptr inbounds i8, ptr %0, i64 164
  %373 = load float, ptr %372, align 4, !tbaa !44
  %374 = fcmp oeq float %373, 0.000000e+00
  br i1 %374, label %383, label %375

375:                                              ; preds = %370
  %376 = getelementptr inbounds i8, ptr %0, i64 8
  %377 = load i64, ptr %376, align 8, !tbaa !45
  %378 = inttoptr i64 %377 to ptr
  %379 = getelementptr inbounds i16, ptr %378, i64 %124
  %380 = load i16, ptr %379, align 2, !tbaa !54
  %381 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %380) #4, !srcloc !56
  %382 = fmul float %373, %381
  br label %383

383:                                              ; preds = %375, %370
  %384 = phi float [ %382, %375 ], [ 0.000000e+00, %370 ]
  %385 = getelementptr inbounds i8, ptr %0, i64 8
  %386 = load i64, ptr %385, align 8, !tbaa !45
  %387 = getelementptr inbounds i8, ptr %0, i64 160
  %388 = load float, ptr %387, align 8, !tbaa !46
  %389 = fmul float %371, %388
  %390 = fadd float %384, %389
  %391 = tail call noundef i16 asm sideeffect "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %390) #4, !srcloc !58
  br label %818

392:                                              ; preds = %47
  %393 = getelementptr inbounds i8, ptr %0, i64 232
  %394 = load i32, ptr %393, align 8, !tbaa !26
  %395 = getelementptr inbounds i8, ptr %0, i64 236
  %396 = load i32, ptr %395, align 4, !tbaa !25
  %397 = sext i32 %394 to i64
  %398 = add nsw i64 %55, %397
  %399 = sub nsw i64 %398, %66
  %400 = sext i32 %396 to i64
  %401 = freeze i64 %399
  %402 = freeze i64 %400
  %403 = sdiv i64 %401, %402
  %404 = mul i64 %403, %402
  %405 = sub i64 %401, %404
  %406 = ashr i64 %405, 63
  %407 = add nsw i64 %406, %403
  %408 = freeze i64 %398
  %409 = freeze i64 %400
  %410 = sdiv i64 %408, %409
  %411 = mul i64 %410, %409
  %412 = sub i64 %408, %411
  %413 = ashr i64 %412, 63
  %414 = add nsw i64 %410, 1
  %415 = add nsw i64 %414, %413
  %416 = tail call i64 @llvm.smax.i64(i64 %407, i64 -1)
  %417 = zext i32 %20 to i64
  %418 = tail call i64 @llvm.smin.i64(i64 %415, i64 %417)
  %419 = getelementptr inbounds i8, ptr %0, i64 128
  %420 = load i32, ptr %419, align 8, !tbaa !28
  %421 = getelementptr inbounds i8, ptr %0, i64 136
  %422 = load i32, ptr %421, align 8, !tbaa !27
  %423 = sext i32 %420 to i64
  %424 = add nsw i64 %58, %423
  %425 = sext i32 %422 to i64
  %426 = freeze i64 %424
  %427 = freeze i64 %425
  %428 = sdiv i64 %426, %427
  %429 = mul i64 %428, %427
  %430 = sub i64 %426, %429
  %431 = ashr i64 %430, 63
  %432 = add nsw i64 %428, 1
  %433 = add nsw i64 %432, %431
  %434 = zext i32 %25 to i64
  %435 = tail call i64 @llvm.smin.i64(i64 %433, i64 %434)
  %436 = getelementptr inbounds i8, ptr %0, i64 132
  %437 = load i32, ptr %436, align 4, !tbaa !30
  %438 = getelementptr inbounds i8, ptr %0, i64 140
  %439 = load i32, ptr %438, align 4, !tbaa !29
  %440 = sext i32 %437 to i64
  %441 = add nsw i64 %60, %440
  %442 = sext i32 %439 to i64
  %443 = freeze i64 %441
  %444 = freeze i64 %442
  %445 = sdiv i64 %443, %444
  %446 = mul i64 %445, %444
  %447 = sub i64 %443, %446
  %448 = ashr i64 %447, 63
  %449 = add nsw i64 %445, 1
  %450 = add nsw i64 %449, %448
  %451 = zext i32 %30 to i64
  %452 = tail call i64 @llvm.smin.i64(i64 %450, i64 %451)
  %453 = add nsw i64 %416, 1
  %454 = icmp slt i64 %453, %418
  br i1 %454, label %457, label %455

455:                                              ; preds = %392
  %456 = and i64 %51, 4294967295
  br label %508

457:                                              ; preds = %392
  %458 = sext i32 %72 to i64
  %459 = sub nsw i64 %441, %458
  %460 = freeze i64 %459
  %461 = freeze i64 %442
  %462 = sdiv i64 %460, %461
  %463 = mul i64 %462, %461
  %464 = sub i64 %460, %463
  %465 = ashr i64 %464, 63
  %466 = add nsw i64 %465, %462
  %467 = tail call i64 @llvm.smax.i64(i64 %466, i64 -1)
  %468 = sext i32 %68 to i64
  %469 = sub nsw i64 %424, %468
  %470 = freeze i64 %469
  %471 = freeze i64 %425
  %472 = sdiv i64 %470, %471
  %473 = mul i64 %472, %471
  %474 = sub i64 %470, %473
  %475 = ashr i64 %474, 63
  %476 = add nsw i64 %475, %472
  %477 = tail call i64 @llvm.smax.i64(i64 %476, i64 -1)
  %478 = add nsw i64 %477, 1
  %479 = icmp slt i64 %478, %435
  %480 = add nsw i64 %467, 1
  %481 = icmp slt i64 %480, %452
  %482 = getelementptr inbounds i8, ptr %0, i64 88
  %483 = getelementptr inbounds i8, ptr %0, i64 216
  %484 = and i64 %51, 4294967295
  %485 = getelementptr inbounds i8, ptr %0, i64 92
  %486 = getelementptr inbounds i8, ptr %0, i64 96
  %487 = getelementptr inbounds i8, ptr %0, i64 100
  %488 = icmp eq i32 %6, 0
  %489 = getelementptr inbounds i8, ptr %0, i64 224
  %490 = getelementptr inbounds i8, ptr %0, i64 180
  %491 = getelementptr inbounds i8, ptr %0, i64 184
  %492 = getelementptr inbounds i8, ptr %0, i64 188
  %493 = inttoptr i64 %3 to ptr
  %494 = getelementptr inbounds i8, ptr %0, i64 56
  %495 = getelementptr inbounds i8, ptr %0, i64 208
  %496 = getelementptr inbounds i8, ptr %0, i64 60
  %497 = getelementptr inbounds i8, ptr %0, i64 64
  %498 = getelementptr inbounds i8, ptr %0, i64 68
  %499 = getelementptr inbounds i8, ptr %0, i64 152
  %500 = getelementptr inbounds i8, ptr %0, i64 16
  br label %505

501:                                              ; preds = %538, %505
  %502 = phi float [ %507, %505 ], [ %539, %538 ]
  %503 = add nsw i64 %506, 1
  %504 = icmp slt i64 %503, %418
  br i1 %504, label %505, label %508, !llvm.loop !47

505:                                              ; preds = %457, %501
  %506 = phi i64 [ %453, %457 ], [ %503, %501 ]
  %507 = phi float [ 0.000000e+00, %457 ], [ %502, %501 ]
  br i1 %479, label %542, label %501

508:                                              ; preds = %501, %455
  %509 = phi i64 [ %456, %455 ], [ %484, %501 ]
  %510 = phi float [ 0.000000e+00, %455 ], [ %502, %501 ]
  %511 = getelementptr inbounds i8, ptr %0, i64 104
  %512 = getelementptr inbounds i8, ptr %0, i64 220
  %513 = load i32, ptr %512, align 4, !tbaa !48
  %514 = load i32, ptr %511, align 8, !tbaa !32
  %515 = zext i32 %514 to i64
  %516 = mul nuw i64 %509, %515
  %517 = getelementptr inbounds i8, ptr %0, i64 108
  %518 = load i32, ptr %517, align 4, !tbaa !32
  %519 = zext i32 %518 to i64
  %520 = mul nuw i64 %53, %519
  %521 = getelementptr inbounds i8, ptr %0, i64 112
  %522 = load i32, ptr %521, align 8, !tbaa !32
  %523 = zext i32 %522 to i64
  %524 = mul nuw i64 %58, %523
  %525 = getelementptr inbounds i8, ptr %0, i64 116
  %526 = load i32, ptr %525, align 4, !tbaa !32
  %527 = zext i32 %526 to i64
  %528 = mul nuw i64 %60, %527
  %529 = zext i32 %513 to i64
  %530 = mul nuw i64 %55, %529
  %531 = add i64 %516, %530
  %532 = add i64 %531, %520
  %533 = add i64 %532, %524
  %534 = add i64 %533, %528
  %535 = getelementptr inbounds i8, ptr %0, i64 164
  %536 = load float, ptr %535, align 4, !tbaa !44
  %537 = fcmp oeq float %536, 0.000000e+00
  br i1 %537, label %809, label %801

538:                                              ; preds = %797, %542
  %539 = phi float [ %544, %542 ], [ %798, %797 ]
  %540 = add nuw nsw i64 %543, 1
  %541 = icmp slt i64 %540, %435
  br i1 %541, label %542, label %501, !llvm.loop !50

542:                                              ; preds = %505, %538
  %543 = phi i64 [ %540, %538 ], [ %478, %505 ]
  %544 = phi float [ %539, %538 ], [ %507, %505 ]
  br i1 %481, label %545, label %538

545:                                              ; preds = %542, %797
  %546 = phi i64 [ %799, %797 ], [ %480, %542 ]
  %547 = phi float [ %798, %797 ], [ %544, %542 ]
  %548 = load i32, ptr %395, align 4, !tbaa !25
  %549 = sext i32 %548 to i64
  %550 = mul nsw i64 %506, %549
  %551 = load i32, ptr %393, align 8, !tbaa !26
  %552 = sext i32 %551 to i64
  %553 = sub nsw i64 %550, %552
  %554 = load i32, ptr %421, align 8, !tbaa !27
  %555 = sext i32 %554 to i64
  %556 = mul nsw i64 %543, %555
  %557 = load i32, ptr %419, align 8, !tbaa !28
  %558 = sext i32 %557 to i64
  %559 = sub nsw i64 %556, %558
  %560 = load i32, ptr %438, align 4, !tbaa !29
  %561 = sext i32 %560 to i64
  %562 = mul nsw i64 %546, %561
  %563 = load i32, ptr %436, align 4, !tbaa !30
  %564 = sext i32 %563 to i64
  %565 = sub nsw i64 %562, %564
  %566 = load i32, ptr %483, align 8, !tbaa !59
  %567 = load i32, ptr %482, align 8, !tbaa !32
  %568 = zext i32 %567 to i64
  %569 = mul nuw i64 %484, %568
  %570 = load i32, ptr %485, align 4, !tbaa !32
  %571 = zext i32 %570 to i64
  %572 = mul nuw i64 %53, %571
  %573 = load i32, ptr %486, align 8, !tbaa !32
  %574 = zext i32 %573 to i64
  %575 = mul i64 %543, %574
  %576 = load i32, ptr %487, align 4, !tbaa !32
  %577 = zext i32 %576 to i64
  %578 = mul i64 %546, %577
  %579 = zext i32 %566 to i64
  %580 = mul i64 %506, %579
  %581 = add i64 %569, %580
  %582 = add i64 %581, %572
  %583 = add i64 %582, %575
  %584 = add i64 %583, %578
  switch i32 %62, label %753 [
    i32 3, label %585
    i32 0, label %585
  ]

585:                                              ; preds = %545, %545
  br i1 %488, label %617, label %586

586:                                              ; preds = %585
  %587 = load i32, ptr %489, align 8, !tbaa !38
  %588 = load i32, ptr %4, align 8, !tbaa !32
  %589 = zext i32 %588 to i64
  %590 = mul nuw i64 %484, %589
  %591 = load i32, ptr %490, align 4, !tbaa !32
  %592 = zext i32 %591 to i64
  %593 = mul nuw i64 %53, %592
  %594 = load i32, ptr %491, align 8, !tbaa !32
  %595 = zext i32 %594 to i64
  %596 = mul i64 %543, %595
  %597 = load i32, ptr %492, align 4, !tbaa !32
  %598 = zext i32 %597 to i64
  %599 = mul i64 %546, %598
  %600 = zext i32 %587 to i64
  %601 = mul i64 %506, %600
  %602 = add i64 %590, %601
  %603 = add i64 %602, %593
  %604 = add i64 %603, %596
  %605 = add i64 %604, %599
  switch i32 %6, label %614 [
    i32 1, label %606
    i32 4, label %610
  ]

606:                                              ; preds = %586
  %607 = getelementptr inbounds i8, ptr %493, i64 %605
  %608 = load i8, ptr %607, align 1, !tbaa !39
  %609 = sext i8 %608 to i64
  br label %732

610:                                              ; preds = %586
  %611 = getelementptr inbounds i32, ptr %493, i64 %605
  %612 = load i32, ptr %611, align 4, !tbaa !32
  %613 = sext i32 %612 to i64
  br label %732

614:                                              ; preds = %586
  %615 = getelementptr inbounds i64, ptr %493, i64 %605
  %616 = load i64, ptr %615, align 8, !tbaa !40
  br label %732

617:                                              ; preds = %585
  %618 = load i32, ptr %64, align 4, !tbaa !22
  %619 = load i32, ptr %7, align 8, !tbaa !60
  %620 = sext i32 %618 to i64
  %621 = add nsw i64 %553, %620
  %622 = tail call i64 @llvm.smax.i64(i64 %553, i64 0)
  %623 = zext i32 %619 to i64
  %624 = tail call i64 @llvm.smin.i64(i64 %621, i64 %623)
  %625 = load i32, ptr %67, align 8, !tbaa !23
  %626 = load i32, ptr %24, align 8, !tbaa !61
  %627 = sext i32 %625 to i64
  %628 = add nsw i64 %559, %627
  %629 = tail call i64 @llvm.smax.i64(i64 %559, i64 0)
  %630 = zext i32 %626 to i64
  %631 = tail call i64 @llvm.smin.i64(i64 %628, i64 %630)
  %632 = load i32, ptr %71, align 4, !tbaa !24
  %633 = load i32, ptr %29, align 4, !tbaa !62
  %634 = sext i32 %632 to i64
  %635 = add nsw i64 %565, %634
  %636 = tail call i64 @llvm.smax.i64(i64 %565, i64 0)
  %637 = zext i32 %633 to i64
  %638 = tail call i64 @llvm.smin.i64(i64 %635, i64 %637)
  %639 = icmp slt i64 %622, %624
  br i1 %639, label %640, label %732

640:                                              ; preds = %617
  %641 = icmp slt i64 %629, %631
  %642 = icmp slt i64 %636, %638
  br label %643

643:                                              ; preds = %725, %640
  %644 = phi float [ 0xFFF0000000000000, %640 ], [ %728, %725 ]
  %645 = phi i64 [ %622, %640 ], [ %729, %725 ]
  %646 = phi i64 [ -1, %640 ], [ %727, %725 ]
  br i1 %641, label %647, label %725

647:                                              ; preds = %643
  %648 = sub nsw i64 %645, %553
  br label %649

649:                                              ; preds = %718, %647
  %650 = phi float [ %644, %647 ], [ %721, %718 ]
  %651 = phi i64 [ %629, %647 ], [ %722, %718 ]
  %652 = phi i64 [ %646, %647 ], [ %720, %718 ]
  br i1 %642, label %653, label %718

653:                                              ; preds = %649
  %654 = sub i64 %651, %559
  br label %655

655:                                              ; preds = %653, %715
  %656 = phi float [ %650, %653 ], [ %714, %715 ]
  %657 = phi i64 [ %636, %653 ], [ %716, %715 ]
  %658 = phi i64 [ %652, %653 ], [ %712, %715 ]
  %659 = load i32, ptr %495, align 8, !tbaa !52
  %660 = load i32, ptr %494, align 8, !tbaa !32
  %661 = zext i32 %660 to i64
  %662 = mul nuw i64 %484, %661
  %663 = load i32, ptr %496, align 4, !tbaa !32
  %664 = zext i32 %663 to i64
  %665 = mul nuw i64 %53, %664
  %666 = load i32, ptr %497, align 8, !tbaa !32
  %667 = zext i32 %666 to i64
  %668 = mul i64 %651, %667
  %669 = load i32, ptr %498, align 4, !tbaa !32
  %670 = zext i32 %669 to i64
  %671 = mul i64 %657, %670
  %672 = zext i32 %659 to i64
  %673 = mul i64 %645, %672
  %674 = load i64, ptr %0, align 8, !tbaa !53
  %675 = inttoptr i64 %674 to ptr
  %676 = getelementptr i16, ptr %675, i64 %662
  %677 = getelementptr i16, ptr %676, i64 %665
  %678 = getelementptr i16, ptr %677, i64 %668
  %679 = getelementptr i16, ptr %678, i64 %671
  %680 = getelementptr i16, ptr %679, i64 %673
  %681 = load i16, ptr %680, align 2, !tbaa !54
  %682 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %681) #4, !srcloc !56
  %683 = fcmp uno float %682, 0.000000e+00
  br i1 %683, label %684, label %697

684:                                              ; preds = %655
  %685 = load i32, ptr %499, align 8, !tbaa !57
  %686 = icmp eq i32 %685, 0
  br i1 %686, label %711, label %687

687:                                              ; preds = %684
  %688 = load i32, ptr %67, align 8, !tbaa !23
  %689 = sext i32 %688 to i64
  %690 = mul nsw i64 %648, %689
  %691 = add i64 %654, %690
  %692 = load i32, ptr %71, align 4, !tbaa !24
  %693 = sext i32 %692 to i64
  %694 = mul nsw i64 %691, %693
  %695 = sub i64 %657, %565
  %696 = add i64 %695, %694
  br label %711

697:                                              ; preds = %655
  %698 = icmp slt i64 %658, 0
  %699 = fcmp ogt float %682, %656
  %700 = select i1 %698, i1 true, i1 %699
  br i1 %700, label %701, label %711

701:                                              ; preds = %697
  %702 = load i32, ptr %67, align 8, !tbaa !23
  %703 = sext i32 %702 to i64
  %704 = mul nsw i64 %648, %703
  %705 = add i64 %654, %704
  %706 = load i32, ptr %71, align 4, !tbaa !24
  %707 = sext i32 %706 to i64
  %708 = mul nsw i64 %705, %707
  %709 = sub i64 %657, %565
  %710 = add i64 %709, %708
  br label %711

711:                                              ; preds = %701, %697, %687, %684
  %712 = phi i64 [ %658, %684 ], [ %696, %687 ], [ %710, %701 ], [ %658, %697 ]
  %713 = phi i32 [ 10, %684 ], [ 1, %687 ], [ 0, %701 ], [ 0, %697 ]
  %714 = phi float [ %656, %684 ], [ %656, %687 ], [ %682, %701 ], [ %656, %697 ]
  switch i32 %713, label %718 [
    i32 0, label %715
    i32 10, label %715
  ]

715:                                              ; preds = %711, %711
  %716 = add nuw nsw i64 %657, 1
  %717 = icmp slt i64 %716, %638
  br i1 %717, label %655, label %718, !llvm.loop !36

718:                                              ; preds = %715, %711, %649
  %719 = phi i1 [ false, %649 ], [ false, %715 ], [ true, %711 ]
  %720 = phi i64 [ %652, %649 ], [ %712, %711 ], [ %712, %715 ]
  %721 = phi float [ %650, %649 ], [ %714, %711 ], [ %714, %715 ]
  %722 = add nuw nsw i64 %651, 1
  %723 = icmp sge i64 %722, %631
  %724 = select i1 %719, i1 true, i1 %723
  br i1 %724, label %725, label %649, !llvm.loop !37

725:                                              ; preds = %718, %643
  %726 = phi i1 [ false, %643 ], [ %719, %718 ]
  %727 = phi i64 [ %646, %643 ], [ %720, %718 ]
  %728 = phi float [ %644, %643 ], [ %721, %718 ]
  %729 = add nuw nsw i64 %645, 1
  %730 = icmp sge i64 %729, %624
  %731 = select i1 %726, i1 true, i1 %730
  br i1 %731, label %732, label %643, !llvm.loop !33

732:                                              ; preds = %725, %617, %614, %610, %606
  %733 = phi i64 [ %616, %614 ], [ %613, %610 ], [ %609, %606 ], [ -1, %617 ], [ %727, %725 ]
  %734 = sub nsw i64 %55, %553
  %735 = load i32, ptr %67, align 8, !tbaa !23
  %736 = sext i32 %735 to i64
  %737 = mul nsw i64 %734, %736
  %738 = sub i64 %58, %559
  %739 = add i64 %738, %737
  %740 = load i32, ptr %71, align 4, !tbaa !24
  %741 = sext i32 %740 to i64
  %742 = mul nsw i64 %739, %741
  %743 = sub i64 %60, %565
  %744 = add i64 %743, %742
  %745 = icmp eq i64 %733, %744
  br i1 %745, label %746, label %797

746:                                              ; preds = %732
  %747 = load i64, ptr %500, align 8, !tbaa !63
  %748 = inttoptr i64 %747 to ptr
  %749 = getelementptr inbounds i16, ptr %748, i64 %584
  %750 = load i16, ptr %749, align 2, !tbaa !54
  %751 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %750) #4, !srcloc !56
  %752 = fadd float %547, %751
  br label %797

753:                                              ; preds = %545
  br i1 %63, label %787, label %754

754:                                              ; preds = %753
  %755 = load i32, ptr %64, align 4, !tbaa !22
  %756 = load i32, ptr %7, align 8, !tbaa !60
  %757 = sext i32 %755 to i64
  %758 = add nsw i64 %553, %757
  %759 = tail call i64 @llvm.smax.i64(i64 %553, i64 0)
  %760 = zext i32 %756 to i64
  %761 = tail call i64 @llvm.smin.i64(i64 %758, i64 %760)
  %762 = load i32, ptr %67, align 8, !tbaa !23
  %763 = load i32, ptr %24, align 8, !tbaa !61
  %764 = sext i32 %762 to i64
  %765 = add nsw i64 %559, %764
  %766 = tail call i64 @llvm.smax.i64(i64 %559, i64 0)
  %767 = zext i32 %763 to i64
  %768 = tail call i64 @llvm.smin.i64(i64 %765, i64 %767)
  %769 = load i32, ptr %71, align 4, !tbaa !24
  %770 = load i32, ptr %29, align 4, !tbaa !62
  %771 = sext i32 %769 to i64
  %772 = add nsw i64 %565, %771
  %773 = tail call i64 @llvm.smax.i64(i64 %565, i64 0)
  %774 = zext i32 %770 to i64
  %775 = tail call i64 @llvm.smin.i64(i64 %772, i64 %774)
  %776 = icmp sgt i64 %761, %759
  %777 = icmp sgt i64 %768, %766
  %778 = select i1 %776, i1 %777, i1 false
  %779 = icmp sgt i64 %775, %773
  %780 = select i1 %778, i1 %779, i1 false
  %781 = sub nsw i64 %761, %759
  %782 = sub nsw i64 %768, %766
  %783 = mul i64 %782, %781
  %784 = sub nsw i64 %775, %773
  %785 = mul i64 %783, %784
  %786 = select i1 %780, i64 %785, i64 0
  br label %787

787:                                              ; preds = %754, %753
  %788 = phi i64 [ %786, %754 ], [ %74, %753 ]
  %789 = load i64, ptr %500, align 8, !tbaa !63
  %790 = inttoptr i64 %789 to ptr
  %791 = getelementptr inbounds i16, ptr %790, i64 %584
  %792 = load i16, ptr %791, align 2, !tbaa !54
  %793 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %792) #4, !srcloc !56
  %794 = uitofp i64 %788 to float
  %795 = fdiv float %793, %794
  %796 = fadd float %547, %795
  br label %797

797:                                              ; preds = %732, %746, %787
  %798 = phi float [ %796, %787 ], [ %752, %746 ], [ %547, %732 ]
  %799 = add nsw i64 %546, 1
  %800 = icmp slt i64 %799, %452
  br i1 %800, label %545, label %538, !llvm.loop !51

801:                                              ; preds = %508
  %802 = getelementptr inbounds i8, ptr %0, i64 24
  %803 = load i64, ptr %802, align 8, !tbaa !49
  %804 = inttoptr i64 %803 to ptr
  %805 = getelementptr inbounds i16, ptr %804, i64 %534
  %806 = load i16, ptr %805, align 2, !tbaa !54
  %807 = tail call noundef float asm sideeffect "cvt.f32.f16 $0, $1;", "=f,h"(i16 %806) #4, !srcloc !56
  %808 = fmul float %536, %807
  br label %809

809:                                              ; preds = %801, %508
  %810 = phi float [ %808, %801 ], [ 0.000000e+00, %508 ]
  %811 = getelementptr inbounds i8, ptr %0, i64 24
  %812 = load i64, ptr %811, align 8, !tbaa !49
  %813 = getelementptr inbounds i8, ptr %0, i64 160
  %814 = load float, ptr %813, align 8, !tbaa !46
  %815 = fmul float %510, %814
  %816 = fadd float %810, %815
  %817 = tail call noundef i16 asm sideeffect "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %816) #4, !srcloc !58
  br label %818

818:                                              ; preds = %809, %383
  %819 = phi i64 [ %386, %383 ], [ %812, %809 ]
  %820 = phi i64 [ %124, %383 ], [ %534, %809 ]
  %821 = phi i16 [ %391, %383 ], [ %817, %809 ]
  %822 = inttoptr i64 %819 to ptr
  %823 = getelementptr inbounds i16, ptr %822, i64 %820
  store i16 %821, ptr %823, align 2, !tbaa !54
  br label %824

824:                                              ; preds = %818, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_resample3d_bf16(ptr noundef readonly byval(%struct.nvk_cudnn_resample3d_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
  %3 = load i64, ptr %2, align 8, !tbaa !7
  %4 = getelementptr inbounds i8, ptr %0, i64 176
  %5 = getelementptr inbounds i8, ptr %0, i64 192
  %6 = load i32, ptr %5, align 8, !tbaa !17
  %7 = getelementptr inbounds i8, ptr %0, i64 200
  %8 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = add nuw nsw i64 %12, %14
  %16 = getelementptr inbounds i8, ptr %0, i64 148
  %17 = load i32, ptr %16, align 4, !tbaa !18
  %18 = icmp eq i32 %17, 0
  %19 = getelementptr inbounds i8, ptr %0, i64 204
  %20 = load i32, ptr %19, align 4
  %21 = load i32, ptr %7, align 8
  %22 = select i1 %18, i32 %20, i32 %21
  %23 = getelementptr inbounds i8, ptr %0, i64 48
  %24 = getelementptr inbounds i8, ptr %0, i64 40
  %25 = load i32, ptr %23, align 8
  %26 = load i32, ptr %24, align 8
  %27 = select i1 %18, i32 %25, i32 %26
  %28 = getelementptr inbounds i8, ptr %0, i64 52
  %29 = getelementptr inbounds i8, ptr %0, i64 44
  %30 = load i32, ptr %28, align 4
  %31 = load i32, ptr %29, align 4
  %32 = select i1 %18, i32 %30, i32 %31
  %33 = zext i32 %27 to i64
  %34 = zext i32 %32 to i64
  %35 = mul nuw i64 %34, %33
  %36 = zext i32 %22 to i64
  %37 = mul i64 %35, %36
  %38 = getelementptr inbounds i8, ptr %0, i64 32
  %39 = load i32, ptr %38, align 8, !tbaa !19
  %40 = zext i32 %39 to i64
  %41 = getelementptr inbounds i8, ptr %0, i64 36
  %42 = load i32, ptr %41, align 4, !tbaa !20
  %43 = zext i32 %42 to i64
  %44 = mul nuw i64 %43, %40
  %45 = mul i64 %44, %37
  %46 = icmp ult i64 %15, %45
  br i1 %46, label %47, label %778

47:                                               ; preds = %1
  %48 = udiv i64 %15, %37
  %49 = freeze i64 %48
  %50 = freeze i64 %43
  %51 = udiv i64 %49, %50
  %52 = mul i64 %51, %50
  %53 = sub i64 %49, %52
  %54 = udiv i64 %15, %35
  %55 = urem i64 %54, %36
  %56 = freeze i64 %34
  %57 = udiv i64 %15, %56
  %58 = urem i64 %57, %33
  %59 = mul i64 %57, %56
  %60 = sub i64 %15, %59
  %61 = getelementptr inbounds i8, ptr %0, i64 144
  %62 = load i32, ptr %61, align 8, !tbaa !21
  %63 = icmp eq i32 %62, 1
  %64 = getelementptr inbounds i8, ptr %0, i64 228
  %65 = load i32, ptr %64, align 4, !tbaa !22
  %66 = sext i32 %65 to i64
  %67 = getelementptr inbounds i8, ptr %0, i64 120
  %68 = load i32, ptr %67, align 8, !tbaa !23
  %69 = zext i32 %68 to i64
  %70 = mul nsw i64 %69, %66
  %71 = getelementptr inbounds i8, ptr %0, i64 124
  %72 = load i32, ptr %71, align 4, !tbaa !24
  %73 = zext i32 %72 to i64
  %74 = mul i64 %70, %73
  br i1 %18, label %75, label %394

75:                                               ; preds = %47
  %76 = getelementptr inbounds i8, ptr %0, i64 236
  %77 = load i32, ptr %76, align 4, !tbaa !25
  %78 = sext i32 %77 to i64
  %79 = mul nsw i64 %55, %78
  %80 = getelementptr inbounds i8, ptr %0, i64 232
  %81 = load i32, ptr %80, align 8, !tbaa !26
  %82 = sext i32 %81 to i64
  %83 = sub nsw i64 %79, %82
  %84 = getelementptr inbounds i8, ptr %0, i64 136
  %85 = load i32, ptr %84, align 8, !tbaa !27
  %86 = sext i32 %85 to i64
  %87 = mul nsw i64 %58, %86
  %88 = getelementptr inbounds i8, ptr %0, i64 128
  %89 = load i32, ptr %88, align 8, !tbaa !28
  %90 = sext i32 %89 to i64
  %91 = sub nsw i64 %87, %90
  %92 = getelementptr inbounds i8, ptr %0, i64 140
  %93 = load i32, ptr %92, align 4, !tbaa !29
  %94 = sext i32 %93 to i64
  %95 = mul nsw i64 %60, %94
  %96 = getelementptr inbounds i8, ptr %0, i64 132
  %97 = load i32, ptr %96, align 4, !tbaa !30
  %98 = sext i32 %97 to i64
  %99 = sub nsw i64 %95, %98
  %100 = getelementptr inbounds i8, ptr %0, i64 72
  %101 = getelementptr inbounds i8, ptr %0, i64 212
  %102 = load i32, ptr %101, align 4, !tbaa !31
  %103 = and i64 %51, 4294967295
  %104 = load i32, ptr %100, align 8, !tbaa !32
  %105 = zext i32 %104 to i64
  %106 = mul nuw i64 %103, %105
  %107 = getelementptr inbounds i8, ptr %0, i64 76
  %108 = load i32, ptr %107, align 4, !tbaa !32
  %109 = zext i32 %108 to i64
  %110 = mul nuw i64 %53, %109
  %111 = getelementptr inbounds i8, ptr %0, i64 80
  %112 = load i32, ptr %111, align 8, !tbaa !32
  %113 = zext i32 %112 to i64
  %114 = mul nuw i64 %58, %113
  %115 = getelementptr inbounds i8, ptr %0, i64 84
  %116 = load i32, ptr %115, align 4, !tbaa !32
  %117 = zext i32 %116 to i64
  %118 = mul nuw i64 %60, %117
  %119 = zext i32 %102 to i64
  %120 = mul nuw i64 %55, %119
  %121 = add i64 %106, %120
  %122 = add i64 %121, %110
  %123 = add i64 %122, %114
  %124 = add i64 %123, %118
  switch i32 %62, label %275 [
    i32 3, label %125
    i32 0, label %125
  ]

125:                                              ; preds = %75, %75
  %126 = add nsw i64 %83, %66
  %127 = tail call i64 @llvm.smax.i64(i64 %83, i64 0)
  %128 = zext i32 %21 to i64
  %129 = tail call i64 @llvm.smin.i64(i64 %126, i64 %128)
  %130 = sext i32 %68 to i64
  %131 = add nsw i64 %91, %130
  %132 = tail call i64 @llvm.smax.i64(i64 %91, i64 0)
  %133 = zext i32 %26 to i64
  %134 = tail call i64 @llvm.smin.i64(i64 %131, i64 %133)
  %135 = sext i32 %72 to i64
  %136 = add nsw i64 %99, %135
  %137 = tail call i64 @llvm.smax.i64(i64 %99, i64 0)
  %138 = zext i32 %31 to i64
  %139 = tail call i64 @llvm.smin.i64(i64 %136, i64 %138)
  %140 = icmp slt i64 %127, %129
  br i1 %140, label %141, label %236

141:                                              ; preds = %125
  %142 = icmp slt i64 %132, %134
  %143 = icmp slt i64 %137, %139
  %144 = getelementptr inbounds i8, ptr %0, i64 56
  %145 = getelementptr inbounds i8, ptr %0, i64 208
  %146 = load i32, ptr %145, align 8
  %147 = load i32, ptr %144, align 8
  %148 = zext i32 %147 to i64
  %149 = mul nuw i64 %103, %148
  %150 = getelementptr inbounds i8, ptr %0, i64 60
  %151 = load i32, ptr %150, align 4
  %152 = zext i32 %151 to i64
  %153 = mul nuw i64 %53, %152
  %154 = getelementptr inbounds i8, ptr %0, i64 64
  %155 = load i32, ptr %154, align 8
  %156 = zext i32 %155 to i64
  %157 = getelementptr inbounds i8, ptr %0, i64 68
  %158 = load i32, ptr %157, align 4
  %159 = zext i32 %158 to i64
  %160 = zext i32 %146 to i64
  %161 = load i64, ptr %0, align 8
  %162 = inttoptr i64 %161 to ptr
  %163 = getelementptr i16, ptr %162, i64 %149
  %164 = getelementptr i16, ptr %163, i64 %153
  %165 = getelementptr inbounds i8, ptr %0, i64 152
  %166 = load i32, ptr %165, align 8
  %167 = icmp eq i32 %166, 0
  br label %171

168:                                              ; preds = %231
  %169 = add nuw nsw i64 %174, 1
  %170 = icmp slt i64 %169, %129
  br i1 %170, label %171, label %236, !llvm.loop !33

171:                                              ; preds = %141, %168
  %172 = phi float [ undef, %141 ], [ %235, %168 ]
  %173 = phi float [ 0xFFF0000000000000, %141 ], [ %234, %168 ]
  %174 = phi i64 [ %127, %141 ], [ %169, %168 ]
  %175 = phi i64 [ -1, %141 ], [ %233, %168 ]
  br i1 %142, label %176, label %231

176:                                              ; preds = %171
  %177 = mul i64 %174, %160
  %178 = getelementptr i16, ptr %164, i64 %177
  %179 = sub nsw i64 %174, %83
  %180 = mul nsw i64 %179, %130
  %181 = sub i64 %180, %91
  br label %182

182:                                              ; preds = %223, %176
  %183 = phi float [ %172, %176 ], [ %227, %223 ]
  %184 = phi float [ %173, %176 ], [ %226, %223 ]
  %185 = phi i64 [ %132, %176 ], [ %228, %223 ]
  %186 = phi i64 [ %175, %176 ], [ %225, %223 ]
  br i1 %143, label %187, label %223

187:                                              ; preds = %182
  %188 = mul i64 %185, %156
  %189 = getelementptr i16, ptr %178, i64 %188
  %190 = add i64 %181, %185
  %191 = mul nsw i64 %190, %135
  %192 = sub i64 %191, %99
  br label %193

193:                                              ; preds = %187, %220
  %194 = phi float [ %183, %187 ], [ %219, %220 ]
  %195 = phi float [ %184, %187 ], [ %218, %220 ]
  %196 = phi i64 [ %137, %187 ], [ %221, %220 ]
  %197 = phi i64 [ %186, %187 ], [ %216, %220 ]
  %198 = mul i64 %196, %159
  %199 = getelementptr i16, ptr %189, i64 %198
  %200 = load i16, ptr %199, align 2, !tbaa !54
  %201 = zext i16 %200 to i32
  %202 = shl nuw i32 %201, 16
  %203 = bitcast i32 %202 to float
  %204 = fcmp uno float %203, 0.000000e+00
  br i1 %204, label %205, label %208

205:                                              ; preds = %193
  br i1 %167, label %215, label %206

206:                                              ; preds = %205
  %207 = add i64 %192, %196
  br label %215

208:                                              ; preds = %193
  %209 = icmp slt i64 %197, 0
  %210 = fcmp olt float %195, %203
  %211 = select i1 %209, i1 true, i1 %210
  %212 = add i64 %192, %196
  %213 = select i1 %211, i64 %212, i64 %197
  %214 = select i1 %211, float %203, float %195
  br label %215

215:                                              ; preds = %208, %206, %205
  %216 = phi i64 [ %197, %205 ], [ %207, %206 ], [ %213, %208 ]
  %217 = phi i32 [ 10, %205 ], [ 1, %206 ], [ 0, %208 ]
  %218 = phi float [ %195, %205 ], [ %195, %206 ], [ %214, %208 ]
  %219 = phi float [ %194, %205 ], [ %203, %206 ], [ %194, %208 ]
  switch i32 %217, label %223 [
    i32 0, label %220
    i32 10, label %220
  ]

220:                                              ; preds = %215, %215
  %221 = add nuw nsw i64 %196, 1
  %222 = icmp slt i64 %221, %139
  br i1 %222, label %193, label %223, !llvm.loop !36

223:                                              ; preds = %220, %215, %182
  %224 = phi i1 [ false, %182 ], [ false, %220 ], [ true, %215 ]
  %225 = phi i64 [ %186, %182 ], [ %216, %215 ], [ %216, %220 ]
  %226 = phi float [ %184, %182 ], [ %218, %215 ], [ %218, %220 ]
  %227 = phi float [ %183, %182 ], [ %219, %215 ], [ %219, %220 ]
  %228 = add nuw nsw i64 %185, 1
  %229 = icmp sge i64 %228, %134
  %230 = select i1 %224, i1 true, i1 %229
  br i1 %230, label %231, label %182, !llvm.loop !37

231:                                              ; preds = %223, %171
  %232 = phi i1 [ false, %171 ], [ %224, %223 ]
  %233 = phi i64 [ %175, %171 ], [ %225, %223 ]
  %234 = phi float [ %173, %171 ], [ %226, %223 ]
  %235 = phi float [ %172, %171 ], [ %227, %223 ]
  br i1 %232, label %236, label %168

236:                                              ; preds = %231, %168, %125
  %237 = phi float [ 0xFFF0000000000000, %125 ], [ %235, %231 ], [ %234, %168 ]
  %238 = phi i64 [ -1, %125 ], [ %233, %168 ], [ %233, %231 ]
  %239 = icmp eq i32 %6, 0
  br i1 %239, label %365, label %240

240:                                              ; preds = %236
  %241 = getelementptr inbounds i8, ptr %0, i64 224
  %242 = load i32, ptr %241, align 8, !tbaa !38
  %243 = load i32, ptr %4, align 8, !tbaa !32
  %244 = zext i32 %243 to i64
  %245 = mul nuw i64 %103, %244
  %246 = getelementptr inbounds i8, ptr %0, i64 180
  %247 = load i32, ptr %246, align 4, !tbaa !32
  %248 = zext i32 %247 to i64
  %249 = mul nuw i64 %53, %248
  %250 = getelementptr inbounds i8, ptr %0, i64 184
  %251 = load i32, ptr %250, align 8, !tbaa !32
  %252 = zext i32 %251 to i64
  %253 = mul nuw i64 %58, %252
  %254 = getelementptr inbounds i8, ptr %0, i64 188
  %255 = load i32, ptr %254, align 4, !tbaa !32
  %256 = zext i32 %255 to i64
  %257 = mul nuw i64 %60, %256
  %258 = zext i32 %242 to i64
  %259 = mul nuw i64 %55, %258
  %260 = add i64 %245, %259
  %261 = add i64 %260, %249
  %262 = add i64 %261, %253
  %263 = add i64 %262, %257
  switch i32 %6, label %272 [
    i32 1, label %264
    i32 4, label %268
  ]

264:                                              ; preds = %240
  %265 = trunc i64 %238 to i8
  %266 = inttoptr i64 %3 to ptr
  %267 = getelementptr inbounds i8, ptr %266, i64 %263
  store i8 %265, ptr %267, align 1, !tbaa !39
  br label %365

268:                                              ; preds = %240
  %269 = trunc i64 %238 to i32
  %270 = inttoptr i64 %3 to ptr
  %271 = getelementptr inbounds i32, ptr %270, i64 %263
  store i32 %269, ptr %271, align 4, !tbaa !32
  br label %365

272:                                              ; preds = %240
  %273 = inttoptr i64 %3 to ptr
  %274 = getelementptr inbounds i64, ptr %273, i64 %263
  store i64 %238, ptr %274, align 8, !tbaa !40
  br label %365

275:                                              ; preds = %75
  %276 = add nsw i64 %83, %66
  %277 = tail call i64 @llvm.smax.i64(i64 %83, i64 0)
  %278 = zext i32 %21 to i64
  %279 = tail call i64 @llvm.smin.i64(i64 %276, i64 %278)
  %280 = sext i32 %68 to i64
  %281 = add nsw i64 %91, %280
  %282 = tail call i64 @llvm.smax.i64(i64 %91, i64 0)
  %283 = zext i32 %26 to i64
  %284 = tail call i64 @llvm.smin.i64(i64 %281, i64 %283)
  %285 = sext i32 %72 to i64
  %286 = add nsw i64 %99, %285
  %287 = tail call i64 @llvm.smax.i64(i64 %99, i64 0)
  %288 = zext i32 %31 to i64
  %289 = tail call i64 @llvm.smin.i64(i64 %286, i64 %288)
  br i1 %63, label %302, label %290

290:                                              ; preds = %275
  %291 = icmp sgt i64 %279, %277
  %292 = icmp sgt i64 %284, %282
  %293 = select i1 %291, i1 %292, i1 false
  %294 = icmp sgt i64 %289, %287
  %295 = select i1 %293, i1 %294, i1 false
  %296 = sub nsw i64 %279, %277
  %297 = sub nsw i64 %284, %282
  %298 = mul i64 %297, %296
  %299 = sub nsw i64 %289, %287
  %300 = mul i64 %298, %299
  %301 = select i1 %295, i64 %300, i64 0
  br label %302

302:                                              ; preds = %275, %290
  %303 = phi i64 [ %301, %290 ], [ %74, %275 ]
  %304 = icmp slt i64 %277, %279
  br i1 %304, label %305, label %361

305:                                              ; preds = %302
  %306 = icmp slt i64 %282, %284
  %307 = icmp slt i64 %287, %289
  %308 = getelementptr inbounds i8, ptr %0, i64 56
  %309 = getelementptr inbounds i8, ptr %0, i64 208
  %310 = load i32, ptr %309, align 8
  %311 = load i32, ptr %308, align 8
  %312 = zext i32 %311 to i64
  %313 = mul nuw i64 %103, %312
  %314 = getelementptr inbounds i8, ptr %0, i64 60
  %315 = load i32, ptr %314, align 4
  %316 = zext i32 %315 to i64
  %317 = mul nuw i64 %53, %316
  %318 = getelementptr inbounds i8, ptr %0, i64 64
  %319 = load i32, ptr %318, align 8
  %320 = zext i32 %319 to i64
  %321 = getelementptr inbounds i8, ptr %0, i64 68
  %322 = load i32, ptr %321, align 4
  %323 = zext i32 %322 to i64
  %324 = zext i32 %310 to i64
  %325 = load i64, ptr %0, align 8
  %326 = inttoptr i64 %325 to ptr
  %327 = getelementptr i16, ptr %326, i64 %313
  %328 = getelementptr i16, ptr %327, i64 %317
  br label %329

329:                                              ; preds = %305, %341
  %330 = phi float [ 0.000000e+00, %305 ], [ %342, %341 ]
  %331 = phi i64 [ %277, %305 ], [ %343, %341 ]
  br i1 %306, label %332, label %341

332:                                              ; preds = %329
  %333 = mul i64 %331, %324
  %334 = getelementptr i16, ptr %328, i64 %333
  br label %335

335:                                              ; preds = %332, %345
  %336 = phi float [ %330, %332 ], [ %346, %345 ]
  %337 = phi i64 [ %282, %332 ], [ %347, %345 ]
  br i1 %307, label %338, label %345

338:                                              ; preds = %335
  %339 = mul i64 %337, %320
  %340 = getelementptr i16, ptr %334, i64 %339
  br label %349

341:                                              ; preds = %345, %329
  %342 = phi float [ %330, %329 ], [ %346, %345 ]
  %343 = add nuw nsw i64 %331, 1
  %344 = icmp slt i64 %343, %279
  br i1 %344, label %329, label %361, !llvm.loop !41

345:                                              ; preds = %349, %335
  %346 = phi float [ %336, %335 ], [ %358, %349 ]
  %347 = add nuw nsw i64 %337, 1
  %348 = icmp slt i64 %347, %284
  br i1 %348, label %335, label %341, !llvm.loop !42

349:                                              ; preds = %338, %349
  %350 = phi float [ %336, %338 ], [ %358, %349 ]
  %351 = phi i64 [ %287, %338 ], [ %359, %349 ]
  %352 = mul i64 %351, %323
  %353 = getelementptr i16, ptr %340, i64 %352
  %354 = load i16, ptr %353, align 2, !tbaa !54
  %355 = zext i16 %354 to i32
  %356 = shl nuw i32 %355, 16
  %357 = bitcast i32 %356 to float
  %358 = fadd float %350, %357
  %359 = add nuw nsw i64 %351, 1
  %360 = icmp slt i64 %359, %289
  br i1 %360, label %349, label %345, !llvm.loop !43

361:                                              ; preds = %341, %302
  %362 = phi float [ 0.000000e+00, %302 ], [ %342, %341 ]
  %363 = uitofp i64 %303 to float
  %364 = fdiv float %362, %363
  br label %365

365:                                              ; preds = %236, %264, %268, %272, %361
  %366 = phi float [ %364, %361 ], [ %237, %272 ], [ %237, %268 ], [ %237, %264 ], [ %237, %236 ]
  %367 = getelementptr inbounds i8, ptr %0, i64 164
  %368 = load float, ptr %367, align 4, !tbaa !44
  %369 = fcmp oeq float %368, 0.000000e+00
  %370 = getelementptr inbounds i8, ptr %0, i64 8
  %371 = load i64, ptr %370, align 8, !tbaa !45
  %372 = inttoptr i64 %371 to ptr
  br i1 %369, label %380, label %373

373:                                              ; preds = %365
  %374 = getelementptr inbounds i16, ptr %372, i64 %124
  %375 = load i16, ptr %374, align 2, !tbaa !54
  %376 = zext i16 %375 to i32
  %377 = shl nuw i32 %376, 16
  %378 = bitcast i32 %377 to float
  %379 = fmul float %368, %378
  br label %380

380:                                              ; preds = %365, %373
  %381 = phi float [ %379, %373 ], [ 0.000000e+00, %365 ]
  %382 = getelementptr inbounds i8, ptr %0, i64 160
  %383 = load float, ptr %382, align 8, !tbaa !46
  %384 = fmul float %366, %383
  %385 = fadd float %381, %384
  %386 = bitcast float %385 to i32
  %387 = lshr i32 %386, 16
  %388 = and i32 %387, 1
  %389 = add i32 %386, 32767
  %390 = add i32 %389, %388
  %391 = lshr i32 %390, 16
  %392 = trunc nuw i32 %391 to i16
  %393 = getelementptr inbounds i16, ptr %372, i64 %124
  store i16 %392, ptr %393, align 2, !tbaa !54
  br label %778

394:                                              ; preds = %47
  %395 = getelementptr inbounds i8, ptr %0, i64 232
  %396 = load i32, ptr %395, align 8, !tbaa !26
  %397 = getelementptr inbounds i8, ptr %0, i64 236
  %398 = load i32, ptr %397, align 4, !tbaa !25
  %399 = sext i32 %396 to i64
  %400 = add nsw i64 %55, %399
  %401 = sub nsw i64 %400, %66
  %402 = sext i32 %398 to i64
  %403 = freeze i64 %401
  %404 = freeze i64 %402
  %405 = sdiv i64 %403, %404
  %406 = mul i64 %405, %404
  %407 = sub i64 %403, %406
  %408 = ashr i64 %407, 63
  %409 = add nsw i64 %408, %405
  %410 = freeze i64 %400
  %411 = freeze i64 %402
  %412 = sdiv i64 %410, %411
  %413 = mul i64 %412, %411
  %414 = sub i64 %410, %413
  %415 = ashr i64 %414, 63
  %416 = add nsw i64 %412, 1
  %417 = add nsw i64 %416, %415
  %418 = tail call i64 @llvm.smax.i64(i64 %409, i64 -1)
  %419 = zext i32 %20 to i64
  %420 = tail call i64 @llvm.smin.i64(i64 %417, i64 %419)
  %421 = getelementptr inbounds i8, ptr %0, i64 128
  %422 = load i32, ptr %421, align 8, !tbaa !28
  %423 = getelementptr inbounds i8, ptr %0, i64 136
  %424 = load i32, ptr %423, align 8, !tbaa !27
  %425 = sext i32 %422 to i64
  %426 = add nsw i64 %58, %425
  %427 = sext i32 %68 to i64
  %428 = sext i32 %424 to i64
  %429 = freeze i64 %426
  %430 = freeze i64 %428
  %431 = sdiv i64 %429, %430
  %432 = mul i64 %431, %430
  %433 = sub i64 %429, %432
  %434 = ashr i64 %433, 63
  %435 = add nsw i64 %431, 1
  %436 = add nsw i64 %435, %434
  %437 = zext i32 %25 to i64
  %438 = tail call i64 @llvm.smin.i64(i64 %436, i64 %437)
  %439 = getelementptr inbounds i8, ptr %0, i64 132
  %440 = load i32, ptr %439, align 4, !tbaa !30
  %441 = getelementptr inbounds i8, ptr %0, i64 140
  %442 = load i32, ptr %441, align 4, !tbaa !29
  %443 = sext i32 %440 to i64
  %444 = add nsw i64 %60, %443
  %445 = sext i32 %72 to i64
  %446 = sext i32 %442 to i64
  %447 = freeze i64 %444
  %448 = freeze i64 %446
  %449 = sdiv i64 %447, %448
  %450 = mul i64 %449, %448
  %451 = sub i64 %447, %450
  %452 = ashr i64 %451, 63
  %453 = add nsw i64 %449, 1
  %454 = add nsw i64 %453, %452
  %455 = zext i32 %30 to i64
  %456 = tail call i64 @llvm.smin.i64(i64 %454, i64 %455)
  %457 = add nsw i64 %418, 1
  %458 = icmp slt i64 %457, %420
  br i1 %458, label %461, label %459

459:                                              ; preds = %394
  %460 = and i64 %51, 4294967295
  br label %575

461:                                              ; preds = %394
  %462 = sub nsw i64 %444, %445
  %463 = freeze i64 %462
  %464 = freeze i64 %446
  %465 = sdiv i64 %463, %464
  %466 = mul i64 %465, %464
  %467 = sub i64 %463, %466
  %468 = ashr i64 %467, 63
  %469 = add nsw i64 %468, %465
  %470 = tail call i64 @llvm.smax.i64(i64 %469, i64 -1)
  %471 = sub nsw i64 %426, %427
  %472 = freeze i64 %471
  %473 = freeze i64 %428
  %474 = sdiv i64 %472, %473
  %475 = mul i64 %474, %473
  %476 = sub i64 %472, %475
  %477 = ashr i64 %476, 63
  %478 = add nsw i64 %477, %474
  %479 = tail call i64 @llvm.smax.i64(i64 %478, i64 -1)
  %480 = add nsw i64 %479, 1
  %481 = icmp slt i64 %480, %438
  %482 = add nsw i64 %470, 1
  %483 = icmp slt i64 %482, %456
  %484 = getelementptr inbounds i8, ptr %0, i64 88
  %485 = getelementptr inbounds i8, ptr %0, i64 216
  %486 = load i32, ptr %485, align 8
  %487 = and i64 %51, 4294967295
  %488 = load i32, ptr %484, align 8
  %489 = zext i32 %488 to i64
  %490 = mul nuw i64 %487, %489
  %491 = getelementptr inbounds i8, ptr %0, i64 92
  %492 = load i32, ptr %491, align 4
  %493 = zext i32 %492 to i64
  %494 = mul nuw i64 %53, %493
  %495 = getelementptr inbounds i8, ptr %0, i64 96
  %496 = load i32, ptr %495, align 8
  %497 = zext i32 %496 to i64
  %498 = getelementptr inbounds i8, ptr %0, i64 100
  %499 = load i32, ptr %498, align 4
  %500 = zext i32 %499 to i64
  %501 = zext i32 %486 to i64
  %502 = icmp eq i32 %6, 0
  %503 = getelementptr inbounds i8, ptr %0, i64 224
  %504 = load i32, ptr %503, align 8
  %505 = load i32, ptr %4, align 8
  %506 = zext i32 %505 to i64
  %507 = mul nuw i64 %487, %506
  %508 = getelementptr inbounds i8, ptr %0, i64 180
  %509 = load i32, ptr %508, align 4
  %510 = zext i32 %509 to i64
  %511 = mul nuw i64 %53, %510
  %512 = getelementptr inbounds i8, ptr %0, i64 184
  %513 = load i32, ptr %512, align 8
  %514 = zext i32 %513 to i64
  %515 = getelementptr inbounds i8, ptr %0, i64 188
  %516 = load i32, ptr %515, align 4
  %517 = zext i32 %516 to i64
  %518 = zext i32 %504 to i64
  %519 = inttoptr i64 %3 to ptr
  %520 = zext i32 %21 to i64
  %521 = zext i32 %26 to i64
  %522 = zext i32 %31 to i64
  %523 = getelementptr inbounds i8, ptr %0, i64 56
  %524 = getelementptr inbounds i8, ptr %0, i64 208
  %525 = load i32, ptr %524, align 8
  %526 = load i32, ptr %523, align 8
  %527 = zext i32 %526 to i64
  %528 = mul nuw i64 %487, %527
  %529 = getelementptr inbounds i8, ptr %0, i64 60
  %530 = load i32, ptr %529, align 4
  %531 = zext i32 %530 to i64
  %532 = mul nuw i64 %53, %531
  %533 = getelementptr inbounds i8, ptr %0, i64 64
  %534 = load i32, ptr %533, align 8
  %535 = zext i32 %534 to i64
  %536 = getelementptr inbounds i8, ptr %0, i64 68
  %537 = load i32, ptr %536, align 4
  %538 = zext i32 %537 to i64
  %539 = zext i32 %525 to i64
  %540 = load i64, ptr %0, align 8
  %541 = inttoptr i64 %540 to ptr
  %542 = getelementptr i16, ptr %541, i64 %528
  %543 = getelementptr i16, ptr %542, i64 %532
  %544 = getelementptr inbounds i8, ptr %0, i64 152
  %545 = load i32, ptr %544, align 8
  %546 = icmp eq i32 %545, 0
  %547 = getelementptr inbounds i8, ptr %0, i64 16
  %548 = load i64, ptr %547, align 8
  %549 = inttoptr i64 %548 to ptr
  %550 = select i1 %546, i32 10, i32 1
  br label %555

551:                                              ; preds = %608, %555
  %552 = phi float [ %557, %555 ], [ %609, %608 ]
  %553 = add nsw i64 %556, 1
  %554 = icmp slt i64 %553, %420
  br i1 %554, label %555, label %575, !llvm.loop !47

555:                                              ; preds = %461, %551
  %556 = phi i64 [ %457, %461 ], [ %553, %551 ]
  %557 = phi float [ 0.000000e+00, %461 ], [ %552, %551 ]
  br i1 %481, label %558, label %551

558:                                              ; preds = %555
  %559 = mul nsw i64 %556, %402
  %560 = sub nsw i64 %559, %399
  %561 = mul i64 %556, %501
  %562 = add i64 %490, %561
  %563 = add i64 %562, %494
  %564 = mul i64 %556, %518
  %565 = add i64 %507, %564
  %566 = add i64 %565, %511
  %567 = add nsw i64 %560, %66
  %568 = tail call i64 @llvm.smax.i64(i64 %560, i64 0)
  %569 = tail call i64 @llvm.smin.i64(i64 %567, i64 %520)
  %570 = icmp slt i64 %568, %569
  %571 = sub nsw i64 %55, %560
  %572 = mul nsw i64 %571, %427
  %573 = add nsw i64 %572, %58
  %574 = sub nsw i64 %569, %568
  br label %612

575:                                              ; preds = %551, %459
  %576 = phi i64 [ %460, %459 ], [ %487, %551 ]
  %577 = phi float [ 0.000000e+00, %459 ], [ %552, %551 ]
  %578 = getelementptr inbounds i8, ptr %0, i64 104
  %579 = getelementptr inbounds i8, ptr %0, i64 220
  %580 = load i32, ptr %579, align 4, !tbaa !48
  %581 = load i32, ptr %578, align 8, !tbaa !32
  %582 = zext i32 %581 to i64
  %583 = mul nuw i64 %576, %582
  %584 = getelementptr inbounds i8, ptr %0, i64 108
  %585 = load i32, ptr %584, align 4, !tbaa !32
  %586 = zext i32 %585 to i64
  %587 = mul nuw i64 %53, %586
  %588 = getelementptr inbounds i8, ptr %0, i64 112
  %589 = load i32, ptr %588, align 8, !tbaa !32
  %590 = zext i32 %589 to i64
  %591 = mul nuw i64 %58, %590
  %592 = getelementptr inbounds i8, ptr %0, i64 116
  %593 = load i32, ptr %592, align 4, !tbaa !32
  %594 = zext i32 %593 to i64
  %595 = mul nuw i64 %60, %594
  %596 = zext i32 %580 to i64
  %597 = mul nuw i64 %55, %596
  %598 = add i64 %583, %597
  %599 = add i64 %598, %587
  %600 = add i64 %599, %591
  %601 = add i64 %600, %595
  %602 = getelementptr inbounds i8, ptr %0, i64 164
  %603 = load float, ptr %602, align 4, !tbaa !44
  %604 = fcmp oeq float %603, 0.000000e+00
  %605 = getelementptr inbounds i8, ptr %0, i64 24
  %606 = load i64, ptr %605, align 8, !tbaa !49
  %607 = inttoptr i64 %606 to ptr
  br i1 %604, label %764, label %757

608:                                              ; preds = %753, %612
  %609 = phi float [ %614, %612 ], [ %754, %753 ]
  %610 = add nsw i64 %613, 1
  %611 = icmp slt i64 %610, %438
  br i1 %611, label %612, label %551, !llvm.loop !50

612:                                              ; preds = %558, %608
  %613 = phi i64 [ %480, %558 ], [ %610, %608 ]
  %614 = phi float [ %557, %558 ], [ %609, %608 ]
  br i1 %483, label %615, label %608

615:                                              ; preds = %612
  %616 = mul nsw i64 %613, %428
  %617 = sub nsw i64 %616, %425
  %618 = mul i64 %613, %497
  %619 = add i64 %563, %618
  %620 = mul i64 %613, %514
  %621 = add i64 %566, %620
  %622 = add nsw i64 %617, %427
  %623 = tail call i64 @llvm.smax.i64(i64 %617, i64 0)
  %624 = tail call i64 @llvm.smin.i64(i64 %622, i64 %521)
  %625 = icmp slt i64 %623, %624
  %626 = sub i64 %573, %617
  %627 = mul nsw i64 %626, %445
  %628 = add nsw i64 %627, %60
  %629 = select i1 %570, i1 %625, i1 false
  %630 = sub nsw i64 %624, %623
  %631 = mul i64 %630, %574
  br label %632

632:                                              ; preds = %615, %753
  %633 = phi i64 [ %482, %615 ], [ %755, %753 ]
  %634 = phi float [ %614, %615 ], [ %754, %753 ]
  %635 = mul nsw i64 %633, %446
  %636 = sub nsw i64 %635, %443
  %637 = mul i64 %633, %500
  %638 = add i64 %619, %637
  switch i32 %62, label %733 [
    i32 3, label %639
    i32 0, label %639
  ]

639:                                              ; preds = %632, %632
  br i1 %502, label %654, label %640

640:                                              ; preds = %639
  %641 = mul i64 %633, %517
  %642 = add i64 %621, %641
  switch i32 %6, label %651 [
    i32 1, label %643
    i32 4, label %647
  ]

643:                                              ; preds = %640
  %644 = getelementptr inbounds i8, ptr %519, i64 %642
  %645 = load i8, ptr %644, align 1, !tbaa !39
  %646 = sext i8 %645 to i64
  br label %722

647:                                              ; preds = %640
  %648 = getelementptr inbounds i32, ptr %519, i64 %642
  %649 = load i32, ptr %648, align 4, !tbaa !32
  %650 = sext i32 %649 to i64
  br label %722

651:                                              ; preds = %640
  %652 = getelementptr inbounds i64, ptr %519, i64 %642
  %653 = load i64, ptr %652, align 8, !tbaa !40
  br label %722

654:                                              ; preds = %639
  %655 = add nsw i64 %636, %445
  %656 = tail call i64 @llvm.smax.i64(i64 %636, i64 0)
  %657 = tail call i64 @llvm.smin.i64(i64 %655, i64 %522)
  br i1 %570, label %658, label %722

658:                                              ; preds = %654
  %659 = icmp slt i64 %656, %657
  br label %660

660:                                              ; preds = %715, %658
  %661 = phi float [ 0xFFF0000000000000, %658 ], [ %718, %715 ]
  %662 = phi i64 [ %568, %658 ], [ %719, %715 ]
  %663 = phi i64 [ -1, %658 ], [ %717, %715 ]
  br i1 %625, label %664, label %715

664:                                              ; preds = %660
  %665 = mul i64 %662, %539
  %666 = getelementptr i16, ptr %543, i64 %665
  %667 = sub nsw i64 %662, %560
  %668 = mul nsw i64 %667, %427
  %669 = sub i64 %668, %617
  br label %670

670:                                              ; preds = %708, %664
  %671 = phi float [ %661, %664 ], [ %711, %708 ]
  %672 = phi i64 [ %623, %664 ], [ %712, %708 ]
  %673 = phi i64 [ %663, %664 ], [ %710, %708 ]
  br i1 %659, label %674, label %708

674:                                              ; preds = %670
  %675 = mul i64 %672, %535
  %676 = getelementptr i16, ptr %666, i64 %675
  %677 = add i64 %669, %672
  %678 = mul nsw i64 %677, %445
  %679 = sub i64 %678, %636
  br label %680

680:                                              ; preds = %674, %705
  %681 = phi float [ %671, %674 ], [ %704, %705 ]
  %682 = phi i64 [ %656, %674 ], [ %706, %705 ]
  %683 = phi i64 [ %673, %674 ], [ %702, %705 ]
  %684 = mul i64 %682, %538
  %685 = getelementptr i16, ptr %676, i64 %684
  %686 = load i16, ptr %685, align 2, !tbaa !54
  %687 = zext i16 %686 to i32
  %688 = shl nuw i32 %687, 16
  %689 = bitcast i32 %688 to float
  %690 = fcmp uno float %689, 0.000000e+00
  br i1 %690, label %691, label %694

691:                                              ; preds = %680
  %692 = add i64 %679, %682
  %693 = select i1 %546, i64 %683, i64 %692
  br label %701

694:                                              ; preds = %680
  %695 = icmp slt i64 %683, 0
  %696 = fcmp olt float %681, %689
  %697 = select i1 %695, i1 true, i1 %696
  %698 = add i64 %679, %682
  %699 = select i1 %697, i64 %698, i64 %683
  %700 = select i1 %697, float %689, float %681
  br label %701

701:                                              ; preds = %691, %694
  %702 = phi i64 [ %699, %694 ], [ %693, %691 ]
  %703 = phi i32 [ 0, %694 ], [ %550, %691 ]
  %704 = phi float [ %700, %694 ], [ %681, %691 ]
  switch i32 %703, label %708 [
    i32 0, label %705
    i32 10, label %705
  ]

705:                                              ; preds = %701, %701
  %706 = add nuw nsw i64 %682, 1
  %707 = icmp slt i64 %706, %657
  br i1 %707, label %680, label %708, !llvm.loop !36

708:                                              ; preds = %705, %701, %670
  %709 = phi i1 [ false, %670 ], [ false, %705 ], [ true, %701 ]
  %710 = phi i64 [ %673, %670 ], [ %702, %701 ], [ %702, %705 ]
  %711 = phi float [ %671, %670 ], [ %704, %701 ], [ %704, %705 ]
  %712 = add nuw nsw i64 %672, 1
  %713 = icmp sge i64 %712, %624
  %714 = select i1 %709, i1 true, i1 %713
  br i1 %714, label %715, label %670, !llvm.loop !37

715:                                              ; preds = %708, %660
  %716 = phi i1 [ false, %660 ], [ %709, %708 ]
  %717 = phi i64 [ %663, %660 ], [ %710, %708 ]
  %718 = phi float [ %661, %660 ], [ %711, %708 ]
  %719 = add nuw nsw i64 %662, 1
  %720 = icmp sge i64 %719, %569
  %721 = select i1 %716, i1 true, i1 %720
  br i1 %721, label %722, label %660, !llvm.loop !33

722:                                              ; preds = %715, %654, %651, %647, %643
  %723 = phi i64 [ %653, %651 ], [ %650, %647 ], [ %646, %643 ], [ -1, %654 ], [ %717, %715 ]
  %724 = sub i64 %628, %636
  %725 = icmp eq i64 %723, %724
  br i1 %725, label %726, label %753

726:                                              ; preds = %722
  %727 = getelementptr inbounds i16, ptr %549, i64 %638
  %728 = load i16, ptr %727, align 2, !tbaa !54
  %729 = zext i16 %728 to i32
  %730 = shl nuw i32 %729, 16
  %731 = bitcast i32 %730 to float
  %732 = fadd float %634, %731
  br label %753

733:                                              ; preds = %632
  br i1 %63, label %743, label %734

734:                                              ; preds = %733
  %735 = add nsw i64 %636, %445
  %736 = tail call i64 @llvm.smax.i64(i64 %636, i64 0)
  %737 = tail call i64 @llvm.smin.i64(i64 %735, i64 %522)
  %738 = icmp sgt i64 %737, %736
  %739 = select i1 %629, i1 %738, i1 false
  %740 = sub nsw i64 %737, %736
  %741 = mul i64 %631, %740
  %742 = select i1 %739, i64 %741, i64 0
  br label %743

743:                                              ; preds = %734, %733
  %744 = phi i64 [ %742, %734 ], [ %74, %733 ]
  %745 = getelementptr inbounds i16, ptr %549, i64 %638
  %746 = load i16, ptr %745, align 2, !tbaa !54
  %747 = zext i16 %746 to i32
  %748 = shl nuw i32 %747, 16
  %749 = bitcast i32 %748 to float
  %750 = uitofp i64 %744 to float
  %751 = fdiv float %749, %750
  %752 = fadd float %634, %751
  br label %753

753:                                              ; preds = %722, %726, %743
  %754 = phi float [ %752, %743 ], [ %732, %726 ], [ %634, %722 ]
  %755 = add nsw i64 %633, 1
  %756 = icmp slt i64 %755, %456
  br i1 %756, label %632, label %608, !llvm.loop !51

757:                                              ; preds = %575
  %758 = getelementptr inbounds i16, ptr %607, i64 %601
  %759 = load i16, ptr %758, align 2, !tbaa !54
  %760 = zext i16 %759 to i32
  %761 = shl nuw i32 %760, 16
  %762 = bitcast i32 %761 to float
  %763 = fmul float %603, %762
  br label %764

764:                                              ; preds = %575, %757
  %765 = phi float [ %763, %757 ], [ 0.000000e+00, %575 ]
  %766 = getelementptr inbounds i8, ptr %0, i64 160
  %767 = load float, ptr %766, align 8, !tbaa !46
  %768 = fmul float %577, %767
  %769 = fadd float %765, %768
  %770 = bitcast float %769 to i32
  %771 = lshr i32 %770, 16
  %772 = and i32 %771, 1
  %773 = add i32 %770, 32767
  %774 = add i32 %773, %772
  %775 = lshr i32 %774, 16
  %776 = trunc nuw i32 %775 to i16
  %777 = getelementptr inbounds i16, ptr %607, i64 %601
  store i16 %776, ptr %777, align 2, !tbaa !54
  br label %778

778:                                              ; preds = %1, %380, %764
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

!0 = !{ptr @nvk_cudnn_resample3d_f32, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_resample3d_f16, !"kernel", i32 1}
!2 = !{ptr @nvk_cudnn_resample3d_bf16, !"kernel", i32 1}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!5 = !{i32 7, !"frame-pointer", i32 2}
!6 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!7 = !{!8, !11, i64 168}
!8 = !{!"_ZTS27nvk_cudnn_resample3d_params", !9, i64 0, !16, i64 200}
!9 = !{!"_ZTS25nvk_cudnn_resample_params", !10, i64 0, !11, i64 168, !12, i64 176, !14, i64 192, !14, i64 196}
!10 = !{!"_ZTS24nvk_cudnn_pooling_params", !11, i64 0, !11, i64 8, !11, i64 16, !11, i64 24, !14, i64 32, !14, i64 36, !14, i64 40, !14, i64 44, !14, i64 48, !14, i64 52, !12, i64 56, !12, i64 72, !12, i64 88, !12, i64 104, !14, i64 120, !14, i64 124, !14, i64 128, !14, i64 132, !14, i64 136, !14, i64 140, !14, i64 144, !14, i64 148, !14, i64 152, !14, i64 156, !15, i64 160, !15, i64 164}
!11 = !{!"long long", !12, i64 0}
!12 = !{!"omnipotent char", !13, i64 0}
!13 = !{!"Simple C++ TBAA"}
!14 = !{!"int", !12, i64 0}
!15 = !{!"float", !12, i64 0}
!16 = !{!"_ZTS23nvk_cudnn_pooling_depth", !14, i64 0, !14, i64 4, !14, i64 8, !14, i64 12, !14, i64 16, !14, i64 20, !14, i64 24, !14, i64 28, !14, i64 32, !14, i64 36}
!17 = !{!8, !14, i64 192}
!18 = !{!10, !14, i64 148}
!19 = !{!10, !14, i64 32}
!20 = !{!10, !14, i64 36}
!21 = !{!10, !14, i64 144}
!22 = !{!16, !14, i64 28}
!23 = !{!10, !14, i64 120}
!24 = !{!10, !14, i64 124}
!25 = !{!16, !14, i64 36}
!26 = !{!16, !14, i64 32}
!27 = !{!10, !14, i64 136}
!28 = !{!10, !14, i64 128}
!29 = !{!10, !14, i64 140}
!30 = !{!10, !14, i64 132}
!31 = !{!16, !14, i64 12}
!32 = !{!14, !14, i64 0}
!33 = distinct !{!33, !34}
!34 = !{!"llvm.loop.mustprogress"}
!35 = !{!15, !15, i64 0}
!36 = distinct !{!36, !34}
!37 = distinct !{!37, !34}
!38 = !{!16, !14, i64 24}
!39 = !{!12, !12, i64 0}
!40 = !{!11, !11, i64 0}
!41 = distinct !{!41, !34}
!42 = distinct !{!42, !34}
!43 = distinct !{!43, !34}
!44 = !{!10, !15, i64 164}
!45 = !{!10, !11, i64 8}
!46 = !{!10, !15, i64 160}
!47 = distinct !{!47, !34}
!48 = !{!16, !14, i64 20}
!49 = !{!10, !11, i64 24}
!50 = distinct !{!50, !34}
!51 = distinct !{!51, !34}
!52 = !{!16, !14, i64 8}
!53 = !{!10, !11, i64 0}
!54 = !{!55, !55, i64 0}
!55 = !{!"short", !12, i64 0}
!56 = !{i64 207347}
!57 = !{!10, !14, i64 152}
!58 = !{i64 208499}
!59 = !{!16, !14, i64 16}
!60 = !{!16, !14, i64 0}
!61 = !{!10, !14, i64 40}
!62 = !{!10, !14, i64 44}
!63 = !{!10, !11, i64 16}
