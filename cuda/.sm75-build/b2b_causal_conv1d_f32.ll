; ModuleID = 'b2b_causal_conv1d_f32.cu'
source_filename = "b2b_causal_conv1d_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_b2b_causal_conv1d_params = type { i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32 }
%struct.nvk_cudnn_b2b_causal_backward_params = type { %struct.nvk_cudnn_b2b_causal_conv1d_params, i64, i64, i64, i64, i64, i64 }

; Function Attrs: convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_causal_conv1d_forward_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_conv1d_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %16 = zext nneg i32 %15 to i64
  %17 = mul nuw nsw i64 %14, %16
  %18 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = add nuw nsw i64 %17, %19
  %21 = icmp ult i64 %20, %12
  br i1 %21, label %22, label %408

22:                                               ; preds = %1
  %23 = getelementptr inbounds i8, ptr %0, i64 64
  %24 = load i32, ptr %23, align 8, !tbaa !23
  %25 = icmp eq i32 %24, 0
  %26 = getelementptr inbounds i8, ptr %0, i64 60
  %27 = load i32, ptr %26, align 4
  %28 = zext i32 %27 to i64
  %29 = icmp eq i32 %27, 0
  %30 = load i64, ptr %0, align 8
  %31 = getelementptr inbounds i8, ptr %0, i64 68
  %32 = load i32, ptr %31, align 4
  %33 = icmp eq i32 %32, 0
  %34 = inttoptr i64 %30 to ptr
  %35 = icmp eq i32 %32, 2
  %36 = getelementptr inbounds i8, ptr %0, i64 8
  %37 = load i64, ptr %36, align 8
  %38 = inttoptr i64 %37 to ptr
  %39 = getelementptr inbounds i8, ptr %0, i64 16
  %40 = load i64, ptr %39, align 8
  %41 = zext i32 %24 to i64
  %42 = inttoptr i64 %40 to ptr
  %43 = getelementptr inbounds i8, ptr %0, i64 24
  %44 = load i64, ptr %43, align 8
  %45 = inttoptr i64 %44 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 32
  %47 = load i64, ptr %46, align 8
  %48 = inttoptr i64 %47 to ptr
  %49 = getelementptr inbounds i8, ptr %0, i64 40
  %50 = load i64, ptr %49, align 8
  %51 = inttoptr i64 %50 to ptr
  %52 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %53 = zext nneg i32 %52 to i64
  %54 = mul nuw nsw i64 %53, %16
  br label %55

55:                                               ; preds = %22, %280
  %56 = phi i64 [ %20, %22 ], [ %281, %280 ]
  %57 = freeze i64 %56
  %58 = freeze i64 %11
  %59 = udiv i64 %57, %58
  %60 = urem i64 %59, %7
  %61 = mul i64 %59, %58
  %62 = sub i64 %57, %61
  %63 = trunc nuw i64 %62 to i32
  br i1 %25, label %76, label %64

64:                                               ; preds = %55
  %65 = mul i64 %59, 3
  %66 = add i64 %65, 1
  %67 = mul i64 %66, %11
  %68 = mul nuw nsw i64 %60, 3
  %69 = add nuw nsw i64 %68, 1
  %70 = mul i64 %69, %28
  %71 = add i64 %65, 2
  %72 = mul i64 %71, %11
  %73 = add nuw nsw i64 %68, 2
  %74 = mul i64 %73, %28
  %75 = mul nuw i64 %60, %41
  br label %283

76:                                               ; preds = %400, %55
  %77 = phi float [ 0.000000e+00, %55 ], [ %403, %400 ]
  br i1 %33, label %78, label %81

78:                                               ; preds = %76
  %79 = getelementptr inbounds float, ptr %45, i64 %60
  %80 = load float, ptr %79, align 4, !tbaa !24
  br label %90

81:                                               ; preds = %76
  %82 = getelementptr inbounds i16, ptr %45, i64 %60
  %83 = load i16, ptr %82, align 2, !tbaa !26
  br i1 %35, label %84, label %86

84:                                               ; preds = %81
  %85 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %83) #4, !srcloc !28
  br label %90

86:                                               ; preds = %81
  %87 = zext i16 %83 to i32
  %88 = shl nuw i32 %87, 16
  %89 = bitcast i32 %88 to float
  br label %90

90:                                               ; preds = %86, %84, %78
  %91 = phi float [ %80, %78 ], [ %85, %84 ], [ %89, %86 ]
  %92 = mul i64 %59, 3
  %93 = mul nuw nsw i64 %60, 3
  %94 = add nuw nsw i64 %93, 1
  %95 = mul i64 %94, %28
  br i1 %29, label %143, label %96

96:                                               ; preds = %90
  %97 = add i64 %92, 1
  %98 = mul i64 %97, %11
  %99 = add i64 %98, %62
  br label %100

100:                                              ; preds = %96, %135
  %101 = phi float [ 0.000000e+00, %96 ], [ %138, %135 ]
  %102 = phi i32 [ 0, %96 ], [ %139, %135 ]
  %103 = xor i32 %102, -1
  %104 = add i32 %27, %103
  %105 = zext i32 %102 to i64
  %106 = sub i64 %99, %105
  br i1 %33, label %107, label %110

107:                                              ; preds = %100
  %108 = getelementptr inbounds float, ptr %34, i64 %106
  %109 = load float, ptr %108, align 4, !tbaa !24
  br label %119

110:                                              ; preds = %100
  %111 = getelementptr inbounds i16, ptr %34, i64 %106
  %112 = load i16, ptr %111, align 2, !tbaa !26
  br i1 %35, label %113, label %115

113:                                              ; preds = %110
  %114 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %112) #4, !srcloc !28
  br label %119

115:                                              ; preds = %110
  %116 = zext i16 %112 to i32
  %117 = shl nuw i32 %116, 16
  %118 = bitcast i32 %117 to float
  br label %119

119:                                              ; preds = %115, %113, %107
  %120 = phi float [ %109, %107 ], [ %114, %113 ], [ %118, %115 ]
  %121 = zext i32 %104 to i64
  %122 = add i64 %95, %121
  br i1 %33, label %123, label %126

123:                                              ; preds = %119
  %124 = getelementptr inbounds float, ptr %38, i64 %122
  %125 = load float, ptr %124, align 4, !tbaa !24
  br label %135

126:                                              ; preds = %119
  %127 = getelementptr inbounds i16, ptr %38, i64 %122
  %128 = load i16, ptr %127, align 2, !tbaa !26
  br i1 %35, label %129, label %131

129:                                              ; preds = %126
  %130 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %128) #4, !srcloc !28
  br label %135

131:                                              ; preds = %126
  %132 = zext i16 %128 to i32
  %133 = shl nuw i32 %132, 16
  %134 = bitcast i32 %133 to float
  br label %135

135:                                              ; preds = %131, %129, %123
  %136 = phi float [ %125, %123 ], [ %130, %129 ], [ %134, %131 ]
  %137 = fmul float %120, %136
  %138 = fadd float %101, %137
  %139 = add nuw i32 %102, 1
  %140 = icmp ult i32 %139, %27
  %141 = icmp ult i32 %102, %63
  %142 = and i1 %140, %141
  br i1 %142, label %100, label %143, !llvm.loop !29

143:                                              ; preds = %135, %90
  %144 = phi float [ 0.000000e+00, %90 ], [ %138, %135 ]
  %145 = add nuw nsw i64 %93, 2
  %146 = mul i64 %145, %28
  br i1 %29, label %194, label %147

147:                                              ; preds = %143
  %148 = add i64 %92, 2
  %149 = mul i64 %148, %11
  %150 = add i64 %149, %62
  br label %151

151:                                              ; preds = %147, %186
  %152 = phi float [ 0.000000e+00, %147 ], [ %189, %186 ]
  %153 = phi i32 [ 0, %147 ], [ %190, %186 ]
  %154 = xor i32 %153, -1
  %155 = add i32 %27, %154
  %156 = zext i32 %153 to i64
  %157 = sub i64 %150, %156
  br i1 %33, label %158, label %161

158:                                              ; preds = %151
  %159 = getelementptr inbounds float, ptr %34, i64 %157
  %160 = load float, ptr %159, align 4, !tbaa !24
  br label %170

161:                                              ; preds = %151
  %162 = getelementptr inbounds i16, ptr %34, i64 %157
  %163 = load i16, ptr %162, align 2, !tbaa !26
  br i1 %35, label %164, label %166

164:                                              ; preds = %161
  %165 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %163) #4, !srcloc !28
  br label %170

166:                                              ; preds = %161
  %167 = zext i16 %163 to i32
  %168 = shl nuw i32 %167, 16
  %169 = bitcast i32 %168 to float
  br label %170

170:                                              ; preds = %166, %164, %158
  %171 = phi float [ %160, %158 ], [ %165, %164 ], [ %169, %166 ]
  %172 = zext i32 %155 to i64
  %173 = add i64 %146, %172
  br i1 %33, label %174, label %177

174:                                              ; preds = %170
  %175 = getelementptr inbounds float, ptr %38, i64 %173
  %176 = load float, ptr %175, align 4, !tbaa !24
  br label %186

177:                                              ; preds = %170
  %178 = getelementptr inbounds i16, ptr %38, i64 %173
  %179 = load i16, ptr %178, align 2, !tbaa !26
  br i1 %35, label %180, label %182

180:                                              ; preds = %177
  %181 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %179) #4, !srcloc !28
  br label %186

182:                                              ; preds = %177
  %183 = zext i16 %179 to i32
  %184 = shl nuw i32 %183, 16
  %185 = bitcast i32 %184 to float
  br label %186

186:                                              ; preds = %182, %180, %174
  %187 = phi float [ %176, %174 ], [ %181, %180 ], [ %185, %182 ]
  %188 = fmul float %171, %187
  %189 = fadd float %152, %188
  %190 = add nuw i32 %153, 1
  %191 = icmp ult i32 %190, %27
  %192 = icmp ult i32 %153, %63
  %193 = and i1 %191, %192
  br i1 %193, label %151, label %194, !llvm.loop !29

194:                                              ; preds = %186, %143
  %195 = phi float [ 0.000000e+00, %143 ], [ %189, %186 ]
  %196 = fmul float %144, %195
  %197 = fmul float %91, %196
  %198 = fadd float %77, %197
  switch i32 %32, label %203 [
    i32 0, label %199
    i32 2, label %201
  ]

199:                                              ; preds = %194
  %200 = getelementptr inbounds float, ptr %48, i64 %56
  store float %198, ptr %200, align 4, !tbaa !24
  br label %214

201:                                              ; preds = %194
  %202 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %198) #4, !srcloc !31
  br label %211

203:                                              ; preds = %194
  %204 = bitcast float %198 to i32
  %205 = add i32 %204, 32767
  %206 = lshr i32 %204, 16
  %207 = and i32 %206, 1
  %208 = add i32 %205, %207
  %209 = lshr i32 %208, 16
  %210 = trunc nuw i32 %209 to i16
  br label %211

211:                                              ; preds = %203, %201
  %212 = phi i16 [ %202, %201 ], [ %210, %203 ]
  %213 = getelementptr inbounds i16, ptr %48, i64 %56
  store i16 %212, ptr %213, align 2, !tbaa !26
  br label %214

214:                                              ; preds = %199, %211
  %215 = mul i64 %93, %28
  br i1 %29, label %262, label %216

216:                                              ; preds = %214
  %217 = mul i64 %92, %11
  %218 = add i64 %217, %62
  br label %219

219:                                              ; preds = %216, %254
  %220 = phi float [ 0.000000e+00, %216 ], [ %257, %254 ]
  %221 = phi i32 [ 0, %216 ], [ %258, %254 ]
  %222 = xor i32 %221, -1
  %223 = add i32 %27, %222
  %224 = zext i32 %221 to i64
  %225 = sub i64 %218, %224
  br i1 %33, label %226, label %229

226:                                              ; preds = %219
  %227 = getelementptr inbounds float, ptr %34, i64 %225
  %228 = load float, ptr %227, align 4, !tbaa !24
  br label %238

229:                                              ; preds = %219
  %230 = getelementptr inbounds i16, ptr %34, i64 %225
  %231 = load i16, ptr %230, align 2, !tbaa !26
  br i1 %35, label %232, label %234

232:                                              ; preds = %229
  %233 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %231) #4, !srcloc !28
  br label %238

234:                                              ; preds = %229
  %235 = zext i16 %231 to i32
  %236 = shl nuw i32 %235, 16
  %237 = bitcast i32 %236 to float
  br label %238

238:                                              ; preds = %234, %232, %226
  %239 = phi float [ %228, %226 ], [ %233, %232 ], [ %237, %234 ]
  %240 = zext i32 %223 to i64
  %241 = add i64 %215, %240
  br i1 %33, label %242, label %245

242:                                              ; preds = %238
  %243 = getelementptr inbounds float, ptr %38, i64 %241
  %244 = load float, ptr %243, align 4, !tbaa !24
  br label %254

245:                                              ; preds = %238
  %246 = getelementptr inbounds i16, ptr %38, i64 %241
  %247 = load i16, ptr %246, align 2, !tbaa !26
  br i1 %35, label %248, label %250

248:                                              ; preds = %245
  %249 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %247) #4, !srcloc !28
  br label %254

250:                                              ; preds = %245
  %251 = zext i16 %247 to i32
  %252 = shl nuw i32 %251, 16
  %253 = bitcast i32 %252 to float
  br label %254

254:                                              ; preds = %250, %248, %242
  %255 = phi float [ %244, %242 ], [ %249, %248 ], [ %253, %250 ]
  %256 = fmul float %239, %255
  %257 = fadd float %220, %256
  %258 = add nuw i32 %221, 1
  %259 = icmp ult i32 %258, %27
  %260 = icmp ult i32 %221, %63
  %261 = and i1 %259, %260
  br i1 %261, label %219, label %262, !llvm.loop !29

262:                                              ; preds = %254, %214
  %263 = phi float [ 0.000000e+00, %214 ], [ %257, %254 ]
  %264 = fmul float %198, %263
  switch i32 %32, label %269 [
    i32 0, label %265
    i32 2, label %267
  ]

265:                                              ; preds = %262
  %266 = getelementptr inbounds float, ptr %51, i64 %56
  store float %264, ptr %266, align 4, !tbaa !24
  br label %280

267:                                              ; preds = %262
  %268 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %264) #4, !srcloc !31
  br label %277

269:                                              ; preds = %262
  %270 = bitcast float %264 to i32
  %271 = add i32 %270, 32767
  %272 = lshr i32 %270, 16
  %273 = and i32 %272, 1
  %274 = add i32 %271, %273
  %275 = lshr i32 %274, 16
  %276 = trunc nuw i32 %275 to i16
  br label %277

277:                                              ; preds = %269, %267
  %278 = phi i16 [ %268, %267 ], [ %276, %269 ]
  %279 = getelementptr inbounds i16, ptr %51, i64 %56
  store i16 %278, ptr %279, align 2, !tbaa !26
  br label %280

280:                                              ; preds = %265, %277
  %281 = add i64 %56, %54
  %282 = icmp ult i64 %281, %12
  br i1 %282, label %55, label %408, !llvm.loop !32

283:                                              ; preds = %64, %400
  %284 = phi i32 [ 0, %64 ], [ %404, %400 ]
  %285 = phi float [ 0.000000e+00, %64 ], [ %403, %400 ]
  %286 = xor i32 %284, -1
  %287 = add i32 %24, %286
  %288 = sub i32 %63, %284
  br i1 %29, label %335, label %289

289:                                              ; preds = %283
  %290 = zext i32 %288 to i64
  %291 = add i64 %67, %290
  br label %292

292:                                              ; preds = %289, %327
  %293 = phi float [ 0.000000e+00, %289 ], [ %330, %327 ]
  %294 = phi i32 [ 0, %289 ], [ %331, %327 ]
  %295 = xor i32 %294, -1
  %296 = add i32 %27, %295
  %297 = zext i32 %294 to i64
  %298 = sub i64 %291, %297
  br i1 %33, label %299, label %302

299:                                              ; preds = %292
  %300 = getelementptr inbounds float, ptr %34, i64 %298
  %301 = load float, ptr %300, align 4, !tbaa !24
  br label %311

302:                                              ; preds = %292
  %303 = getelementptr inbounds i16, ptr %34, i64 %298
  %304 = load i16, ptr %303, align 2, !tbaa !26
  br i1 %35, label %305, label %307

305:                                              ; preds = %302
  %306 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %304) #4, !srcloc !28
  br label %311

307:                                              ; preds = %302
  %308 = zext i16 %304 to i32
  %309 = shl nuw i32 %308, 16
  %310 = bitcast i32 %309 to float
  br label %311

311:                                              ; preds = %307, %305, %299
  %312 = phi float [ %301, %299 ], [ %306, %305 ], [ %310, %307 ]
  %313 = zext i32 %296 to i64
  %314 = add i64 %70, %313
  br i1 %33, label %315, label %318

315:                                              ; preds = %311
  %316 = getelementptr inbounds float, ptr %38, i64 %314
  %317 = load float, ptr %316, align 4, !tbaa !24
  br label %327

318:                                              ; preds = %311
  %319 = getelementptr inbounds i16, ptr %38, i64 %314
  %320 = load i16, ptr %319, align 2, !tbaa !26
  br i1 %35, label %321, label %323

321:                                              ; preds = %318
  %322 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %320) #4, !srcloc !28
  br label %327

323:                                              ; preds = %318
  %324 = zext i16 %320 to i32
  %325 = shl nuw i32 %324, 16
  %326 = bitcast i32 %325 to float
  br label %327

327:                                              ; preds = %323, %321, %315
  %328 = phi float [ %317, %315 ], [ %322, %321 ], [ %326, %323 ]
  %329 = fmul float %312, %328
  %330 = fadd float %293, %329
  %331 = add nuw i32 %294, 1
  %332 = icmp ult i32 %331, %27
  %333 = icmp ult i32 %294, %288
  %334 = and i1 %332, %333
  br i1 %334, label %292, label %335, !llvm.loop !29

335:                                              ; preds = %327, %283
  %336 = phi float [ 0.000000e+00, %283 ], [ %330, %327 ]
  br i1 %29, label %383, label %337

337:                                              ; preds = %335
  %338 = zext i32 %288 to i64
  %339 = add i64 %72, %338
  br label %340

340:                                              ; preds = %337, %375
  %341 = phi float [ 0.000000e+00, %337 ], [ %378, %375 ]
  %342 = phi i32 [ 0, %337 ], [ %379, %375 ]
  %343 = xor i32 %342, -1
  %344 = add i32 %27, %343
  %345 = zext i32 %342 to i64
  %346 = sub i64 %339, %345
  br i1 %33, label %347, label %350

347:                                              ; preds = %340
  %348 = getelementptr inbounds float, ptr %34, i64 %346
  %349 = load float, ptr %348, align 4, !tbaa !24
  br label %359

350:                                              ; preds = %340
  %351 = getelementptr inbounds i16, ptr %34, i64 %346
  %352 = load i16, ptr %351, align 2, !tbaa !26
  br i1 %35, label %353, label %355

353:                                              ; preds = %350
  %354 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %352) #4, !srcloc !28
  br label %359

355:                                              ; preds = %350
  %356 = zext i16 %352 to i32
  %357 = shl nuw i32 %356, 16
  %358 = bitcast i32 %357 to float
  br label %359

359:                                              ; preds = %355, %353, %347
  %360 = phi float [ %349, %347 ], [ %354, %353 ], [ %358, %355 ]
  %361 = zext i32 %344 to i64
  %362 = add i64 %74, %361
  br i1 %33, label %363, label %366

363:                                              ; preds = %359
  %364 = getelementptr inbounds float, ptr %38, i64 %362
  %365 = load float, ptr %364, align 4, !tbaa !24
  br label %375

366:                                              ; preds = %359
  %367 = getelementptr inbounds i16, ptr %38, i64 %362
  %368 = load i16, ptr %367, align 2, !tbaa !26
  br i1 %35, label %369, label %371

369:                                              ; preds = %366
  %370 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %368) #4, !srcloc !28
  br label %375

371:                                              ; preds = %366
  %372 = zext i16 %368 to i32
  %373 = shl nuw i32 %372, 16
  %374 = bitcast i32 %373 to float
  br label %375

375:                                              ; preds = %371, %369, %363
  %376 = phi float [ %365, %363 ], [ %370, %369 ], [ %374, %371 ]
  %377 = fmul float %360, %376
  %378 = fadd float %341, %377
  %379 = add nuw i32 %342, 1
  %380 = icmp ult i32 %379, %27
  %381 = icmp ult i32 %342, %288
  %382 = and i1 %380, %381
  br i1 %382, label %340, label %383, !llvm.loop !29

383:                                              ; preds = %375, %335
  %384 = phi float [ 0.000000e+00, %335 ], [ %378, %375 ]
  %385 = fmul float %336, %384
  %386 = zext i32 %287 to i64
  %387 = add nuw i64 %75, %386
  br i1 %33, label %388, label %391

388:                                              ; preds = %383
  %389 = getelementptr inbounds float, ptr %42, i64 %387
  %390 = load float, ptr %389, align 4, !tbaa !24
  br label %400

391:                                              ; preds = %383
  %392 = getelementptr inbounds i16, ptr %42, i64 %387
  %393 = load i16, ptr %392, align 2, !tbaa !26
  br i1 %35, label %394, label %396

394:                                              ; preds = %391
  %395 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %393) #4, !srcloc !28
  br label %400

396:                                              ; preds = %391
  %397 = zext i16 %393 to i32
  %398 = shl nuw i32 %397, 16
  %399 = bitcast i32 %398 to float
  br label %400

400:                                              ; preds = %396, %394, %388
  %401 = phi float [ %390, %388 ], [ %395, %394 ], [ %399, %396 ]
  %402 = fmul float %385, %401
  %403 = fadd float %285, %402
  %404 = add nuw i32 %284, 1
  %405 = icmp ult i32 %404, %24
  %406 = icmp ult i32 %284, %63
  %407 = select i1 %405, i1 %406, i1 false
  br i1 %407, label %283, label %76, !llvm.loop !33

408:                                              ; preds = %280, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_prepare_gradients_f32(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = mul nuw nsw i64 %17, %19
  %21 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %22 = zext nneg i32 %21 to i64
  %23 = add nuw nsw i64 %20, %22
  %24 = icmp ult i64 %23, %12
  br i1 %24, label %25, label %230

25:                                               ; preds = %1
  %26 = getelementptr inbounds i8, ptr %0, i64 60
  %27 = load i32, ptr %26, align 4, !tbaa !36
  %28 = zext i32 %27 to i64
  %29 = icmp eq i32 %27, 0
  %30 = load i64, ptr %0, align 8
  %31 = getelementptr inbounds i8, ptr %0, i64 68
  %32 = load i32, ptr %31, align 4
  %33 = icmp eq i32 %32, 0
  %34 = inttoptr i64 %30 to ptr
  %35 = icmp eq i32 %32, 2
  %36 = getelementptr inbounds i8, ptr %0, i64 8
  %37 = load i64, ptr %36, align 8
  %38 = inttoptr i64 %37 to ptr
  %39 = getelementptr float, ptr %15, i64 %12
  %40 = getelementptr inbounds i8, ptr %0, i64 72
  %41 = load i64, ptr %40, align 8
  %42 = inttoptr i64 %41 to ptr
  %43 = shl i64 %12, 3
  %44 = getelementptr i8, ptr %15, i64 %43
  %45 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %46 = zext nneg i32 %45 to i64
  %47 = mul nuw nsw i64 %46, %19
  br label %48

48:                                               ; preds = %25, %224
  %49 = phi i64 [ %23, %25 ], [ %228, %224 ]
  %50 = freeze i64 %49
  %51 = freeze i64 %11
  %52 = udiv i64 %50, %51
  %53 = mul i64 %52, %51
  %54 = sub i64 %50, %53
  %55 = trunc nuw i64 %54 to i32
  %56 = mul i64 %52, 3
  %57 = urem i64 %52, %7
  %58 = mul nuw nsw i64 %57, 3
  %59 = add nuw nsw i64 %58, 1
  %60 = mul i64 %59, %28
  br i1 %29, label %108, label %61

61:                                               ; preds = %48
  %62 = add i64 %56, 1
  %63 = mul i64 %62, %11
  %64 = add i64 %63, %54
  br label %65

65:                                               ; preds = %61, %100
  %66 = phi float [ 0.000000e+00, %61 ], [ %103, %100 ]
  %67 = phi i32 [ 0, %61 ], [ %104, %100 ]
  %68 = xor i32 %67, -1
  %69 = add i32 %27, %68
  %70 = zext i32 %67 to i64
  %71 = sub i64 %64, %70
  br i1 %33, label %72, label %75

72:                                               ; preds = %65
  %73 = getelementptr inbounds float, ptr %34, i64 %71
  %74 = load float, ptr %73, align 4, !tbaa !24
  br label %84

75:                                               ; preds = %65
  %76 = getelementptr inbounds i16, ptr %34, i64 %71
  %77 = load i16, ptr %76, align 2, !tbaa !26
  br i1 %35, label %78, label %80

78:                                               ; preds = %75
  %79 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %77) #4, !srcloc !28
  br label %84

80:                                               ; preds = %75
  %81 = zext i16 %77 to i32
  %82 = shl nuw i32 %81, 16
  %83 = bitcast i32 %82 to float
  br label %84

84:                                               ; preds = %80, %78, %72
  %85 = phi float [ %74, %72 ], [ %79, %78 ], [ %83, %80 ]
  %86 = zext i32 %69 to i64
  %87 = add i64 %60, %86
  br i1 %33, label %88, label %91

88:                                               ; preds = %84
  %89 = getelementptr inbounds float, ptr %38, i64 %87
  %90 = load float, ptr %89, align 4, !tbaa !24
  br label %100

91:                                               ; preds = %84
  %92 = getelementptr inbounds i16, ptr %38, i64 %87
  %93 = load i16, ptr %92, align 2, !tbaa !26
  br i1 %35, label %94, label %96

94:                                               ; preds = %91
  %95 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %93) #4, !srcloc !28
  br label %100

96:                                               ; preds = %91
  %97 = zext i16 %93 to i32
  %98 = shl nuw i32 %97, 16
  %99 = bitcast i32 %98 to float
  br label %100

100:                                              ; preds = %96, %94, %88
  %101 = phi float [ %90, %88 ], [ %95, %94 ], [ %99, %96 ]
  %102 = fmul float %85, %101
  %103 = fadd float %66, %102
  %104 = add nuw i32 %67, 1
  %105 = icmp ult i32 %104, %27
  %106 = icmp ult i32 %67, %55
  %107 = and i1 %105, %106
  br i1 %107, label %65, label %108, !llvm.loop !29

108:                                              ; preds = %100, %48
  %109 = phi float [ 0.000000e+00, %48 ], [ %103, %100 ]
  %110 = getelementptr inbounds float, ptr %15, i64 %49
  store float %109, ptr %110, align 4, !tbaa !24
  %111 = add nuw nsw i64 %58, 2
  %112 = mul i64 %111, %28
  br i1 %29, label %160, label %113

113:                                              ; preds = %108
  %114 = add i64 %56, 2
  %115 = mul i64 %114, %11
  %116 = add i64 %115, %54
  br label %117

117:                                              ; preds = %113, %152
  %118 = phi float [ 0.000000e+00, %113 ], [ %155, %152 ]
  %119 = phi i32 [ 0, %113 ], [ %156, %152 ]
  %120 = xor i32 %119, -1
  %121 = add i32 %27, %120
  %122 = zext i32 %119 to i64
  %123 = sub i64 %116, %122
  br i1 %33, label %124, label %127

124:                                              ; preds = %117
  %125 = getelementptr inbounds float, ptr %34, i64 %123
  %126 = load float, ptr %125, align 4, !tbaa !24
  br label %136

127:                                              ; preds = %117
  %128 = getelementptr inbounds i16, ptr %34, i64 %123
  %129 = load i16, ptr %128, align 2, !tbaa !26
  br i1 %35, label %130, label %132

130:                                              ; preds = %127
  %131 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %129) #4, !srcloc !28
  br label %136

132:                                              ; preds = %127
  %133 = zext i16 %129 to i32
  %134 = shl nuw i32 %133, 16
  %135 = bitcast i32 %134 to float
  br label %136

136:                                              ; preds = %132, %130, %124
  %137 = phi float [ %126, %124 ], [ %131, %130 ], [ %135, %132 ]
  %138 = zext i32 %121 to i64
  %139 = add i64 %112, %138
  br i1 %33, label %140, label %143

140:                                              ; preds = %136
  %141 = getelementptr inbounds float, ptr %38, i64 %139
  %142 = load float, ptr %141, align 4, !tbaa !24
  br label %152

143:                                              ; preds = %136
  %144 = getelementptr inbounds i16, ptr %38, i64 %139
  %145 = load i16, ptr %144, align 2, !tbaa !26
  br i1 %35, label %146, label %148

146:                                              ; preds = %143
  %147 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %145) #4, !srcloc !28
  br label %152

148:                                              ; preds = %143
  %149 = zext i16 %145 to i32
  %150 = shl nuw i32 %149, 16
  %151 = bitcast i32 %150 to float
  br label %152

152:                                              ; preds = %148, %146, %140
  %153 = phi float [ %142, %140 ], [ %147, %146 ], [ %151, %148 ]
  %154 = fmul float %137, %153
  %155 = fadd float %118, %154
  %156 = add nuw i32 %119, 1
  %157 = icmp ult i32 %156, %27
  %158 = icmp ult i32 %119, %55
  %159 = and i1 %157, %158
  br i1 %159, label %117, label %160, !llvm.loop !29

160:                                              ; preds = %152, %108
  %161 = phi float [ 0.000000e+00, %108 ], [ %155, %152 ]
  %162 = getelementptr float, ptr %39, i64 %49
  store float %161, ptr %162, align 4, !tbaa !24
  br i1 %33, label %163, label %166

163:                                              ; preds = %160
  %164 = getelementptr inbounds float, ptr %42, i64 %49
  %165 = load float, ptr %164, align 4, !tbaa !24
  br label %175

166:                                              ; preds = %160
  %167 = getelementptr inbounds i16, ptr %42, i64 %49
  %168 = load i16, ptr %167, align 2, !tbaa !26
  br i1 %35, label %169, label %171

169:                                              ; preds = %166
  %170 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %168) #4, !srcloc !28
  br label %175

171:                                              ; preds = %166
  %172 = zext i16 %168 to i32
  %173 = shl nuw i32 %172, 16
  %174 = bitcast i32 %173 to float
  br label %175

175:                                              ; preds = %171, %169, %163
  %176 = phi float [ %165, %163 ], [ %170, %169 ], [ %174, %171 ]
  %177 = mul i64 %58, %28
  br i1 %29, label %224, label %178

178:                                              ; preds = %175
  %179 = mul i64 %56, %11
  %180 = add i64 %179, %54
  br label %181

181:                                              ; preds = %178, %216
  %182 = phi float [ 0.000000e+00, %178 ], [ %219, %216 ]
  %183 = phi i32 [ 0, %178 ], [ %220, %216 ]
  %184 = xor i32 %183, -1
  %185 = add i32 %27, %184
  %186 = zext i32 %183 to i64
  %187 = sub i64 %180, %186
  br i1 %33, label %188, label %191

188:                                              ; preds = %181
  %189 = getelementptr inbounds float, ptr %34, i64 %187
  %190 = load float, ptr %189, align 4, !tbaa !24
  br label %200

191:                                              ; preds = %181
  %192 = getelementptr inbounds i16, ptr %34, i64 %187
  %193 = load i16, ptr %192, align 2, !tbaa !26
  br i1 %35, label %194, label %196

194:                                              ; preds = %191
  %195 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %193) #4, !srcloc !28
  br label %200

196:                                              ; preds = %191
  %197 = zext i16 %193 to i32
  %198 = shl nuw i32 %197, 16
  %199 = bitcast i32 %198 to float
  br label %200

200:                                              ; preds = %196, %194, %188
  %201 = phi float [ %190, %188 ], [ %195, %194 ], [ %199, %196 ]
  %202 = zext i32 %185 to i64
  %203 = add i64 %177, %202
  br i1 %33, label %204, label %207

204:                                              ; preds = %200
  %205 = getelementptr inbounds float, ptr %38, i64 %203
  %206 = load float, ptr %205, align 4, !tbaa !24
  br label %216

207:                                              ; preds = %200
  %208 = getelementptr inbounds i16, ptr %38, i64 %203
  %209 = load i16, ptr %208, align 2, !tbaa !26
  br i1 %35, label %210, label %212

210:                                              ; preds = %207
  %211 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %209) #4, !srcloc !28
  br label %216

212:                                              ; preds = %207
  %213 = zext i16 %209 to i32
  %214 = shl nuw i32 %213, 16
  %215 = bitcast i32 %214 to float
  br label %216

216:                                              ; preds = %212, %210, %204
  %217 = phi float [ %206, %204 ], [ %211, %210 ], [ %215, %212 ]
  %218 = fmul float %201, %217
  %219 = fadd float %182, %218
  %220 = add nuw i32 %183, 1
  %221 = icmp ult i32 %220, %27
  %222 = icmp ult i32 %183, %55
  %223 = and i1 %221, %222
  br i1 %223, label %181, label %224, !llvm.loop !29

224:                                              ; preds = %216, %175
  %225 = phi float [ 0.000000e+00, %175 ], [ %219, %216 ]
  %226 = fmul float %176, %225
  %227 = getelementptr float, ptr %44, i64 %49
  store float %226, ptr %227, align 4, !tbaa !24
  %228 = add i64 %49, %47
  %229 = icmp ult i64 %228, %12
  br i1 %229, label %48, label %230, !llvm.loop !37

230:                                              ; preds = %224, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_propagate_mixer_f32(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = shl i64 %12, 3
  %17 = getelementptr inbounds i8, ptr %15, i64 %16
  %18 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %21 = zext nneg i32 %20 to i64
  %22 = mul nuw nsw i64 %19, %21
  %23 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %24 = zext nneg i32 %23 to i64
  %25 = add nuw nsw i64 %22, %24
  %26 = icmp ult i64 %25, %12
  br i1 %26, label %27, label %121

27:                                               ; preds = %1
  %28 = getelementptr inbounds i8, ptr %0, i64 24
  %29 = load i64, ptr %28, align 8, !tbaa !38
  %30 = getelementptr inbounds i8, ptr %0, i64 68
  %31 = load i32, ptr %30, align 4, !tbaa !39
  %32 = icmp eq i32 %31, 0
  %33 = inttoptr i64 %29 to ptr
  %34 = icmp eq i32 %31, 2
  %35 = getelementptr inbounds i8, ptr %0, i64 64
  %36 = load i32, ptr %35, align 8
  %37 = getelementptr inbounds i8, ptr %0, i64 16
  %38 = load i64, ptr %37, align 8
  %39 = zext i32 %36 to i64
  %40 = inttoptr i64 %38 to ptr
  %41 = getelementptr float, ptr %15, i64 %12
  %42 = mul i64 %12, 12
  %43 = getelementptr i8, ptr %15, i64 %42
  %44 = shl i64 %12, 4
  %45 = getelementptr i8, ptr %15, i64 %44
  %46 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %47 = zext nneg i32 %46 to i64
  %48 = mul nuw nsw i64 %47, %21
  br label %49

49:                                               ; preds = %27, %81
  %50 = phi i64 [ %25, %27 ], [ %91, %81 ]
  %51 = freeze i64 %50
  %52 = freeze i64 %11
  %53 = udiv i64 %51, %52
  %54 = urem i64 %53, %7
  %55 = mul i64 %53, %52
  %56 = sub i64 %51, %55
  %57 = trunc nuw i64 %56 to i32
  %58 = sub i32 %10, %57
  br i1 %32, label %59, label %62

59:                                               ; preds = %49
  %60 = getelementptr inbounds float, ptr %33, i64 %54
  %61 = load float, ptr %60, align 4, !tbaa !24
  br label %71

62:                                               ; preds = %49
  %63 = getelementptr inbounds i16, ptr %33, i64 %54
  %64 = load i16, ptr %63, align 2, !tbaa !26
  br i1 %34, label %65, label %67

65:                                               ; preds = %62
  %66 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %64) #4, !srcloc !28
  br label %71

67:                                               ; preds = %62
  %68 = zext i16 %64 to i32
  %69 = shl nuw i32 %68, 16
  %70 = bitcast i32 %69 to float
  br label %71

71:                                               ; preds = %67, %65, %59
  %72 = phi float [ %61, %59 ], [ %66, %65 ], [ %70, %67 ]
  %73 = getelementptr inbounds float, ptr %17, i64 %50
  %74 = load float, ptr %73, align 4, !tbaa !24
  %75 = fmul float %72, %74
  %76 = freeze i32 %58
  %77 = tail call i32 @llvm.umin.i32(i32 %36, i32 %76)
  %78 = icmp eq i32 %77, 0
  br i1 %78, label %81, label %79

79:                                               ; preds = %71
  %80 = mul nuw i64 %54, %39
  br label %93

81:                                               ; preds = %115, %71
  %82 = phi float [ %75, %71 ], [ %118, %115 ]
  %83 = getelementptr float, ptr %41, i64 %50
  %84 = load float, ptr %83, align 4, !tbaa !24
  %85 = fmul float %82, %84
  %86 = getelementptr float, ptr %43, i64 %50
  store float %85, ptr %86, align 4, !tbaa !24
  %87 = getelementptr inbounds float, ptr %15, i64 %50
  %88 = load float, ptr %87, align 4, !tbaa !24
  %89 = fmul float %82, %88
  %90 = getelementptr float, ptr %45, i64 %50
  store float %89, ptr %90, align 4, !tbaa !24
  %91 = add i64 %50, %48
  %92 = icmp ult i64 %91, %12
  br i1 %92, label %49, label %121, !llvm.loop !40

93:                                               ; preds = %79, %115
  %94 = phi i32 [ 0, %79 ], [ %119, %115 ]
  %95 = phi float [ %75, %79 ], [ %118, %115 ]
  %96 = xor i32 %94, -1
  %97 = add i32 %36, %96
  %98 = zext i32 %94 to i64
  %99 = getelementptr float, ptr %73, i64 %98
  %100 = load float, ptr %99, align 4, !tbaa !24
  %101 = zext i32 %97 to i64
  %102 = add nuw i64 %80, %101
  br i1 %32, label %103, label %106

103:                                              ; preds = %93
  %104 = getelementptr inbounds float, ptr %40, i64 %102
  %105 = load float, ptr %104, align 4, !tbaa !24
  br label %115

106:                                              ; preds = %93
  %107 = getelementptr inbounds i16, ptr %40, i64 %102
  %108 = load i16, ptr %107, align 2, !tbaa !26
  br i1 %34, label %109, label %111

109:                                              ; preds = %106
  %110 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %108) #4, !srcloc !28
  br label %115

111:                                              ; preds = %106
  %112 = zext i16 %108 to i32
  %113 = shl nuw i32 %112, 16
  %114 = bitcast i32 %113 to float
  br label %115

115:                                              ; preds = %111, %109, %103
  %116 = phi float [ %105, %103 ], [ %110, %109 ], [ %114, %111 ]
  %117 = fmul float %100, %116
  %118 = fadd float %95, %117
  %119 = add nuw i32 %94, 1
  %120 = icmp eq i32 %119, %77
  br i1 %120, label %81, label %93, !llvm.loop !41

121:                                              ; preds = %81, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_input_gradient_f32(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = mul nuw nsw i64 %17, %19
  %21 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %22 = zext nneg i32 %21 to i64
  %23 = add nuw nsw i64 %20, %22
  %24 = mul i64 %12, 3
  %25 = icmp ult i64 %23, %24
  br i1 %25, label %26, label %156

26:                                               ; preds = %1
  %27 = mul nuw nsw i64 %7, 3
  %28 = getelementptr inbounds i8, ptr %0, i64 60
  %29 = load i32, ptr %28, align 4, !tbaa !36
  %30 = zext i32 %29 to i64
  %31 = getelementptr inbounds i8, ptr %0, i64 72
  %32 = load i64, ptr %31, align 8
  %33 = getelementptr inbounds i8, ptr %0, i64 68
  %34 = load i32, ptr %33, align 4
  %35 = icmp eq i32 %34, 0
  %36 = inttoptr i64 %32 to ptr
  %37 = icmp eq i32 %34, 2
  %38 = getelementptr inbounds i8, ptr %0, i64 32
  %39 = load i64, ptr %38, align 8
  %40 = inttoptr i64 %39 to ptr
  %41 = getelementptr inbounds i8, ptr %0, i64 8
  %42 = load i64, ptr %41, align 8
  %43 = inttoptr i64 %42 to ptr
  %44 = getelementptr inbounds i8, ptr %0, i64 80
  %45 = load i64, ptr %44, align 8
  %46 = inttoptr i64 %45 to ptr
  %47 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %48 = zext nneg i32 %47 to i64
  %49 = mul nuw nsw i64 %48, %19
  br label %50

50:                                               ; preds = %26, %91
  %51 = phi i64 [ %23, %26 ], [ %92, %91 ]
  %52 = freeze i64 %51
  %53 = freeze i64 %11
  %54 = udiv i64 %52, %53
  %55 = mul i64 %54, %53
  %56 = sub i64 %52, %55
  %57 = trunc nuw i64 %56 to i32
  %58 = udiv i64 %54, 3
  %59 = mul i64 %58, %11
  %60 = add i64 %59, %56
  %61 = urem i64 %54, %27
  %62 = mul i64 %61, %30
  %63 = sub i32 %10, %57
  %64 = freeze i32 %63
  %65 = tail call i32 @llvm.umin.i32(i32 %29, i32 %64)
  %66 = icmp eq i32 %65, 0
  br i1 %66, label %74, label %67

67:                                               ; preds = %50
  %68 = mul i64 %58, 3
  %69 = sub i64 %54, %68
  %70 = icmp eq i64 %69, 0
  %71 = add nuw nsw i64 %69, 2
  %72 = mul i64 %71, %12
  %73 = getelementptr float, ptr %15, i64 %72
  br label %94

74:                                               ; preds = %150, %50
  %75 = phi float [ 0.000000e+00, %50 ], [ %153, %150 ]
  switch i32 %34, label %80 [
    i32 0, label %76
    i32 2, label %78
  ]

76:                                               ; preds = %74
  %77 = getelementptr inbounds float, ptr %46, i64 %51
  store float %75, ptr %77, align 4, !tbaa !24
  br label %91

78:                                               ; preds = %74
  %79 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %75) #4, !srcloc !31
  br label %88

80:                                               ; preds = %74
  %81 = bitcast float %75 to i32
  %82 = add i32 %81, 32767
  %83 = lshr i32 %81, 16
  %84 = and i32 %83, 1
  %85 = add i32 %82, %84
  %86 = lshr i32 %85, 16
  %87 = trunc nuw i32 %86 to i16
  br label %88

88:                                               ; preds = %80, %78
  %89 = phi i16 [ %79, %78 ], [ %87, %80 ]
  %90 = getelementptr inbounds i16, ptr %46, i64 %51
  store i16 %89, ptr %90, align 2, !tbaa !26
  br label %91

91:                                               ; preds = %76, %88
  %92 = add i64 %51, %49
  %93 = icmp ult i64 %92, %24
  br i1 %93, label %50, label %156, !llvm.loop !42

94:                                               ; preds = %67, %150
  %95 = phi i32 [ 0, %67 ], [ %154, %150 ]
  %96 = phi float [ 0.000000e+00, %67 ], [ %153, %150 ]
  %97 = xor i32 %95, -1
  %98 = add i32 %29, %97
  %99 = zext i32 %95 to i64
  %100 = add i64 %60, %99
  br i1 %70, label %101, label %131

101:                                              ; preds = %94
  br i1 %35, label %102, label %105

102:                                              ; preds = %101
  %103 = getelementptr inbounds float, ptr %36, i64 %100
  %104 = load float, ptr %103, align 4, !tbaa !24
  br label %114

105:                                              ; preds = %101
  %106 = getelementptr inbounds i16, ptr %36, i64 %100
  %107 = load i16, ptr %106, align 2, !tbaa !26
  br i1 %37, label %108, label %110

108:                                              ; preds = %105
  %109 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %107) #4, !srcloc !28
  br label %114

110:                                              ; preds = %105
  %111 = zext i16 %107 to i32
  %112 = shl nuw i32 %111, 16
  %113 = bitcast i32 %112 to float
  br label %114

114:                                              ; preds = %108, %110, %102
  %115 = phi float [ %104, %102 ], [ %109, %108 ], [ %113, %110 ]
  br i1 %35, label %116, label %119

116:                                              ; preds = %114
  %117 = getelementptr inbounds float, ptr %40, i64 %100
  %118 = load float, ptr %117, align 4, !tbaa !24
  br label %128

119:                                              ; preds = %114
  %120 = getelementptr inbounds i16, ptr %40, i64 %100
  %121 = load i16, ptr %120, align 2, !tbaa !26
  br i1 %37, label %122, label %124

122:                                              ; preds = %119
  %123 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %121) #4, !srcloc !28
  br label %128

124:                                              ; preds = %119
  %125 = zext i16 %121 to i32
  %126 = shl nuw i32 %125, 16
  %127 = bitcast i32 %126 to float
  br label %128

128:                                              ; preds = %122, %124, %116
  %129 = phi float [ %118, %116 ], [ %123, %122 ], [ %127, %124 ]
  %130 = fmul float %115, %129
  br label %134

131:                                              ; preds = %94
  %132 = getelementptr float, ptr %73, i64 %100
  %133 = load float, ptr %132, align 4, !tbaa !24
  br label %134

134:                                              ; preds = %128, %131
  %135 = phi float [ %130, %128 ], [ %133, %131 ]
  %136 = zext i32 %98 to i64
  %137 = add i64 %62, %136
  br i1 %35, label %138, label %141

138:                                              ; preds = %134
  %139 = getelementptr inbounds float, ptr %43, i64 %137
  %140 = load float, ptr %139, align 4, !tbaa !24
  br label %150

141:                                              ; preds = %134
  %142 = getelementptr inbounds i16, ptr %43, i64 %137
  %143 = load i16, ptr %142, align 2, !tbaa !26
  br i1 %37, label %144, label %146

144:                                              ; preds = %141
  %145 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %143) #4, !srcloc !28
  br label %150

146:                                              ; preds = %141
  %147 = zext i16 %143 to i32
  %148 = shl nuw i32 %147, 16
  %149 = bitcast i32 %148 to float
  br label %150

150:                                              ; preds = %146, %144, %138
  %151 = phi float [ %140, %138 ], [ %145, %144 ], [ %149, %146 ]
  %152 = fmul float %135, %151
  %153 = fadd float %96, %152
  %154 = add nuw i32 %95, 1
  %155 = icmp eq i32 %154, %65
  br i1 %155, label %74, label %94, !llvm.loop !43

156:                                              ; preds = %91, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_parameter_gradients_f32(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = getelementptr inbounds i8, ptr %0, i64 60
  %17 = load i32, ptr %16, align 4, !tbaa !36
  %18 = mul i32 %17, 3
  %19 = getelementptr inbounds i8, ptr %0, i64 64
  %20 = load i32, ptr %19, align 8, !tbaa !23
  %21 = add i32 %20, 1
  %22 = add i32 %21, %18
  %23 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %24 = zext nneg i32 %23 to i64
  %25 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %26 = zext nneg i32 %25 to i64
  %27 = mul nuw nsw i64 %24, %26
  %28 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %29 = zext nneg i32 %28 to i64
  %30 = add nuw nsw i64 %27, %29
  %31 = zext i32 %22 to i64
  %32 = mul nuw i64 %31, %7
  %33 = icmp ult i64 %30, %32
  br i1 %33, label %34, label %265

34:                                               ; preds = %1
  %35 = icmp eq i32 %3, 0
  %36 = getelementptr float, ptr %15, i64 %12
  %37 = shl i64 %12, 3
  %38 = getelementptr i8, ptr %15, i64 %37
  %39 = getelementptr inbounds i8, ptr %0, i64 96
  %40 = load i64, ptr %39, align 8
  %41 = inttoptr i64 %40 to ptr
  %42 = zext i32 %20 to i64
  %43 = getelementptr inbounds i8, ptr %0, i64 104
  %44 = load i64, ptr %43, align 8
  %45 = inttoptr i64 %44 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 72
  %47 = load i64, ptr %46, align 8
  %48 = getelementptr inbounds i8, ptr %0, i64 68
  %49 = load i32, ptr %48, align 4
  %50 = icmp eq i32 %49, 0
  %51 = inttoptr i64 %47 to ptr
  %52 = icmp eq i32 %49, 2
  %53 = getelementptr inbounds i8, ptr %0, i64 32
  %54 = load i64, ptr %53, align 8
  %55 = inttoptr i64 %54 to ptr
  %56 = load i64, ptr %0, align 8
  %57 = inttoptr i64 %56 to ptr
  %58 = getelementptr inbounds i8, ptr %0, i64 88
  %59 = load i64, ptr %58, align 8
  %60 = inttoptr i64 %59 to ptr
  %61 = zext i32 %18 to i64
  %62 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %63 = zext nneg i32 %62 to i64
  %64 = mul nuw nsw i64 %63, %26
  br label %65

65:                                               ; preds = %34, %258
  %66 = phi i64 [ %30, %34 ], [ %263, %258 ]
  %67 = freeze i64 %66
  %68 = freeze i64 %31
  %69 = udiv i64 %67, %68
  %70 = mul i64 %69, %68
  %71 = sub i64 %67, %70
  %72 = trunc nuw i64 %71 to i32
  %73 = icmp ugt i32 %18, %72
  br i1 %73, label %74, label %174

74:                                               ; preds = %65
  %75 = freeze i32 %17
  %76 = udiv i32 %72, %75
  %77 = mul i32 %76, %75
  %78 = sub i32 %72, %77
  %79 = xor i32 %78, -1
  %80 = add i32 %17, %79
  br i1 %35, label %81, label %83

81:                                               ; preds = %74
  %82 = and i64 %69, 4294967295
  br label %93

83:                                               ; preds = %74
  %84 = and i64 %69, 4294967295
  %85 = zext i32 %76 to i64
  %86 = icmp ult i32 %80, %10
  %87 = icmp ugt i32 %17, %72
  %88 = add i32 %76, 2
  %89 = zext i32 %88 to i64
  %90 = mul i64 %12, %89
  %91 = getelementptr float, ptr %15, i64 %90
  %92 = zext i32 %80 to i64
  br label %99

93:                                               ; preds = %111, %81
  %94 = phi i64 [ %82, %81 ], [ %84, %111 ]
  %95 = phi float [ 0.000000e+00, %81 ], [ %112, %111 ]
  %96 = mul nuw i64 %94, %61
  %97 = getelementptr float, ptr %60, i64 %96
  %98 = getelementptr float, ptr %97, i64 %71
  br label %258

99:                                               ; preds = %83, %111
  %100 = phi float [ 0.000000e+00, %83 ], [ %112, %111 ]
  %101 = phi i32 [ 0, %83 ], [ %113, %111 ]
  %102 = zext i32 %101 to i64
  %103 = mul nuw i64 %102, %7
  %104 = add nuw i64 %103, %84
  %105 = mul i64 %104, %11
  br i1 %86, label %106, label %111

106:                                              ; preds = %99
  %107 = mul i64 %104, 3
  %108 = add i64 %107, %85
  %109 = mul i64 %108, %11
  %110 = sub i64 %109, %92
  br label %115

111:                                              ; preds = %168, %99
  %112 = phi float [ %100, %99 ], [ %171, %168 ]
  %113 = add nuw i32 %101, 1
  %114 = icmp eq i32 %113, %3
  br i1 %114, label %93, label %99, !llvm.loop !44

115:                                              ; preds = %106, %168
  %116 = phi float [ %100, %106 ], [ %171, %168 ]
  %117 = phi i32 [ %80, %106 ], [ %172, %168 ]
  %118 = zext i32 %117 to i64
  %119 = add i64 %105, %118
  br i1 %87, label %120, label %150

120:                                              ; preds = %115
  br i1 %50, label %121, label %124

121:                                              ; preds = %120
  %122 = getelementptr inbounds float, ptr %51, i64 %119
  %123 = load float, ptr %122, align 4, !tbaa !24
  br label %133

124:                                              ; preds = %120
  %125 = getelementptr inbounds i16, ptr %51, i64 %119
  %126 = load i16, ptr %125, align 2, !tbaa !26
  br i1 %52, label %127, label %129

127:                                              ; preds = %124
  %128 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %126) #4, !srcloc !28
  br label %133

129:                                              ; preds = %124
  %130 = zext i16 %126 to i32
  %131 = shl nuw i32 %130, 16
  %132 = bitcast i32 %131 to float
  br label %133

133:                                              ; preds = %127, %129, %121
  %134 = phi float [ %123, %121 ], [ %128, %127 ], [ %132, %129 ]
  br i1 %50, label %135, label %138

135:                                              ; preds = %133
  %136 = getelementptr inbounds float, ptr %55, i64 %119
  %137 = load float, ptr %136, align 4, !tbaa !24
  br label %147

138:                                              ; preds = %133
  %139 = getelementptr inbounds i16, ptr %55, i64 %119
  %140 = load i16, ptr %139, align 2, !tbaa !26
  br i1 %52, label %141, label %143

141:                                              ; preds = %138
  %142 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %140) #4, !srcloc !28
  br label %147

143:                                              ; preds = %138
  %144 = zext i16 %140 to i32
  %145 = shl nuw i32 %144, 16
  %146 = bitcast i32 %145 to float
  br label %147

147:                                              ; preds = %141, %143, %135
  %148 = phi float [ %137, %135 ], [ %142, %141 ], [ %146, %143 ]
  %149 = fmul float %134, %148
  br label %153

150:                                              ; preds = %115
  %151 = getelementptr float, ptr %91, i64 %119
  %152 = load float, ptr %151, align 4, !tbaa !24
  br label %153

153:                                              ; preds = %147, %150
  %154 = phi float [ %149, %147 ], [ %152, %150 ]
  %155 = add i64 %110, %118
  br i1 %50, label %156, label %159

156:                                              ; preds = %153
  %157 = getelementptr inbounds float, ptr %57, i64 %155
  %158 = load float, ptr %157, align 4, !tbaa !24
  br label %168

159:                                              ; preds = %153
  %160 = getelementptr inbounds i16, ptr %57, i64 %155
  %161 = load i16, ptr %160, align 2, !tbaa !26
  br i1 %52, label %162, label %164

162:                                              ; preds = %159
  %163 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %161) #4, !srcloc !28
  br label %168

164:                                              ; preds = %159
  %165 = zext i16 %161 to i32
  %166 = shl nuw i32 %165, 16
  %167 = bitcast i32 %166 to float
  br label %168

168:                                              ; preds = %164, %162, %156
  %169 = phi float [ %158, %156 ], [ %163, %162 ], [ %167, %164 ]
  %170 = fmul float %154, %169
  %171 = fadd float %116, %170
  %172 = add nuw i32 %117, 1
  %173 = icmp ult i32 %172, %10
  br i1 %173, label %115, label %111, !llvm.loop !45

174:                                              ; preds = %65
  %175 = sub i32 %72, %18
  %176 = icmp eq i32 %175, %20
  %177 = xor i32 %175, -1
  %178 = add i32 %20, %177
  %179 = select i1 %176, i32 0, i32 %178
  br i1 %35, label %191, label %180

180:                                              ; preds = %174
  %181 = and i64 %69, 4294967295
  %182 = icmp ult i32 %179, %10
  %183 = zext i32 %179 to i64
  %184 = sub i32 %10, %179
  %185 = add i32 %179, 1
  %186 = and i32 %184, 1
  %187 = icmp eq i32 %186, 0
  %188 = zext i32 %179 to i64
  %189 = add nuw i32 %179, 1
  %190 = icmp eq i32 %10, %185
  br label %194

191:                                              ; preds = %219, %174
  %192 = phi float [ 0.000000e+00, %174 ], [ %220, %219 ]
  %193 = and i64 %69, 4294967295
  br i1 %176, label %251, label %253

194:                                              ; preds = %180, %219
  %195 = phi float [ 0.000000e+00, %180 ], [ %220, %219 ]
  %196 = phi i32 [ 0, %180 ], [ %221, %219 ]
  br i1 %182, label %197, label %219

197:                                              ; preds = %194
  %198 = zext i32 %196 to i64
  %199 = mul nuw i64 %198, %7
  %200 = add nuw i64 %199, %181
  %201 = mul i64 %200, %11
  %202 = sub i64 %201, %183
  %203 = getelementptr float, ptr %38, i64 %201
  br i1 %187, label %215, label %204

204:                                              ; preds = %197
  %205 = add i64 %202, %188
  %206 = getelementptr inbounds float, ptr %15, i64 %205
  %207 = load float, ptr %206, align 4, !tbaa !24
  %208 = getelementptr float, ptr %36, i64 %205
  %209 = load float, ptr %208, align 4, !tbaa !24
  %210 = fmul float %207, %209
  %211 = getelementptr float, ptr %203, i64 %188
  %212 = load float, ptr %211, align 4, !tbaa !24
  %213 = fmul float %212, %210
  %214 = fadd float %195, %213
  br label %215

215:                                              ; preds = %204, %197
  %216 = phi float [ poison, %197 ], [ %214, %204 ]
  %217 = phi i32 [ %179, %197 ], [ %189, %204 ]
  %218 = phi float [ %195, %197 ], [ %214, %204 ]
  br i1 %190, label %219, label %223

219:                                              ; preds = %215, %223, %194
  %220 = phi float [ %195, %194 ], [ %216, %215 ], [ %248, %223 ]
  %221 = add nuw i32 %196, 1
  %222 = icmp eq i32 %221, %3
  br i1 %222, label %191, label %194, !llvm.loop !46

223:                                              ; preds = %215, %223
  %224 = phi i32 [ %249, %223 ], [ %217, %215 ]
  %225 = phi float [ %248, %223 ], [ %218, %215 ]
  %226 = zext i32 %224 to i64
  %227 = add i64 %202, %226
  %228 = getelementptr inbounds float, ptr %15, i64 %227
  %229 = load float, ptr %228, align 4, !tbaa !24
  %230 = getelementptr float, ptr %36, i64 %227
  %231 = load float, ptr %230, align 4, !tbaa !24
  %232 = fmul float %229, %231
  %233 = getelementptr float, ptr %203, i64 %226
  %234 = load float, ptr %233, align 4, !tbaa !24
  %235 = fmul float %234, %232
  %236 = fadd float %225, %235
  %237 = add nuw i32 %224, 1
  %238 = zext i32 %237 to i64
  %239 = add i64 %202, %238
  %240 = getelementptr inbounds float, ptr %15, i64 %239
  %241 = load float, ptr %240, align 4, !tbaa !24
  %242 = getelementptr float, ptr %36, i64 %239
  %243 = load float, ptr %242, align 4, !tbaa !24
  %244 = fmul float %241, %243
  %245 = getelementptr float, ptr %203, i64 %238
  %246 = load float, ptr %245, align 4, !tbaa !24
  %247 = fmul float %246, %244
  %248 = fadd float %236, %247
  %249 = add nuw i32 %224, 2
  %250 = icmp eq i32 %249, %10
  br i1 %250, label %219, label %223, !llvm.loop !47

251:                                              ; preds = %191
  %252 = getelementptr inbounds float, ptr %45, i64 %193
  br label %258

253:                                              ; preds = %191
  %254 = mul nuw i64 %193, %42
  %255 = zext i32 %175 to i64
  %256 = getelementptr float, ptr %41, i64 %254
  %257 = getelementptr float, ptr %256, i64 %255
  br label %258

258:                                              ; preds = %253, %251, %93
  %259 = phi ptr [ %257, %253 ], [ %252, %251 ], [ %98, %93 ]
  %260 = phi float [ %192, %253 ], [ %192, %251 ], [ %95, %93 ]
  %261 = load float, ptr %259, align 4, !tbaa !24
  %262 = fadd float %260, %261
  store float %262, ptr %259, align 4, !tbaa !24
  %263 = add i64 %66, %64
  %264 = icmp ult i64 %263, %32
  br i1 %264, label %65, label %265, !llvm.loop !48

265:                                              ; preds = %258, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_causal_conv1d_forward_f64_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_conv1d_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %16 = zext nneg i32 %15 to i64
  %17 = mul nuw nsw i64 %14, %16
  %18 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = add nuw nsw i64 %17, %19
  %21 = icmp ult i64 %20, %12
  br i1 %21, label %22, label %407

22:                                               ; preds = %1
  %23 = getelementptr inbounds i8, ptr %0, i64 64
  %24 = load i32, ptr %23, align 8, !tbaa !23
  %25 = icmp eq i32 %24, 0
  %26 = getelementptr inbounds i8, ptr %0, i64 60
  %27 = load i32, ptr %26, align 4
  %28 = zext i32 %27 to i64
  %29 = icmp eq i32 %27, 0
  %30 = load i64, ptr %0, align 8
  %31 = inttoptr i64 %30 to ptr
  %32 = getelementptr inbounds i8, ptr %0, i64 8
  %33 = load i64, ptr %32, align 8
  %34 = inttoptr i64 %33 to ptr
  %35 = getelementptr inbounds i8, ptr %0, i64 16
  %36 = load i64, ptr %35, align 8
  %37 = zext i32 %24 to i64
  %38 = inttoptr i64 %36 to ptr
  %39 = getelementptr inbounds i8, ptr %0, i64 24
  %40 = load i64, ptr %39, align 8, !tbaa !38
  %41 = inttoptr i64 %40 to ptr
  %42 = getelementptr inbounds i8, ptr %0, i64 32
  %43 = load i64, ptr %42, align 8, !tbaa !49
  %44 = inttoptr i64 %43 to ptr
  %45 = getelementptr inbounds i8, ptr %0, i64 40
  %46 = load i64, ptr %45, align 8, !tbaa !50
  %47 = inttoptr i64 %46 to ptr
  %48 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %49 = zext nneg i32 %48 to i64
  %50 = mul nuw nsw i64 %49, %16
  %51 = add i32 %27, -1
  br label %52

52:                                               ; preds = %22, %269
  %53 = phi i64 [ %20, %22 ], [ %273, %269 ]
  %54 = freeze i64 %53
  %55 = freeze i64 %11
  %56 = udiv i64 %54, %55
  %57 = urem i64 %56, %7
  %58 = mul i64 %56, %55
  %59 = sub i64 %54, %58
  %60 = trunc nuw i64 %59 to i32
  %61 = mul i64 %56, 3
  br i1 %25, label %62, label %64

62:                                               ; preds = %52
  %63 = mul nuw nsw i64 %57, 3
  br label %78

64:                                               ; preds = %52
  %65 = add i64 %61, 1
  %66 = mul i64 %65, %11
  %67 = mul nuw nsw i64 %57, 3
  %68 = add nuw nsw i64 %67, 1
  %69 = mul i64 %68, %28
  %70 = getelementptr double, ptr %34, i64 %69
  %71 = add i64 %61, 2
  %72 = mul i64 %71, %11
  %73 = add nuw nsw i64 %67, 2
  %74 = mul i64 %73, %28
  %75 = getelementptr double, ptr %34, i64 %74
  %76 = mul nuw i64 %57, %37
  %77 = getelementptr double, ptr %38, i64 %76
  br label %275

78:                                               ; preds = %395, %62
  %79 = phi i64 [ %63, %62 ], [ %67, %395 ]
  %80 = phi double [ 0.000000e+00, %62 ], [ %402, %395 ]
  %81 = getelementptr inbounds double, ptr %41, i64 %57
  %82 = load double, ptr %81, align 8, !tbaa !51
  br i1 %29, label %143, label %83

83:                                               ; preds = %78
  %84 = add nuw nsw i64 %79, 1
  %85 = mul i64 %84, %28
  %86 = add i64 %61, 1
  %87 = mul i64 %86, %11
  %88 = add i64 %87, %59
  %89 = getelementptr double, ptr %34, i64 %85
  %90 = tail call i32 @llvm.umin.i32(i32 %60, i32 %51)
  %91 = icmp eq i32 %90, 0
  br i1 %91, label %125, label %92

92:                                               ; preds = %83
  %93 = add i32 %90, 1
  %94 = and i32 %93, -2
  br label %95

95:                                               ; preds = %95, %92
  %96 = phi double [ 0.000000e+00, %92 ], [ %121, %95 ]
  %97 = phi i32 [ 0, %92 ], [ %122, %95 ]
  %98 = phi i32 [ 0, %92 ], [ %123, %95 ]
  %99 = xor i32 %97, -1
  %100 = add i32 %27, %99
  %101 = zext i32 %97 to i64
  %102 = sub i64 %88, %101
  %103 = getelementptr inbounds double, ptr %31, i64 %102
  %104 = load double, ptr %103, align 8, !tbaa !51
  %105 = zext i32 %100 to i64
  %106 = getelementptr double, ptr %89, i64 %105
  %107 = load double, ptr %106, align 8, !tbaa !51
  %108 = fmul double %104, %107
  %109 = fadd double %96, %108
  %110 = or disjoint i32 %97, 1
  %111 = xor i32 %97, -2
  %112 = add i32 %27, %111
  %113 = zext i32 %110 to i64
  %114 = sub i64 %88, %113
  %115 = getelementptr inbounds double, ptr %31, i64 %114
  %116 = load double, ptr %115, align 8, !tbaa !51
  %117 = zext i32 %112 to i64
  %118 = getelementptr double, ptr %89, i64 %117
  %119 = load double, ptr %118, align 8, !tbaa !51
  %120 = fmul double %116, %119
  %121 = fadd double %109, %120
  %122 = add nuw i32 %97, 2
  %123 = add i32 %98, 2
  %124 = icmp eq i32 %123, %94
  br i1 %124, label %125, label %95, !llvm.loop !53

125:                                              ; preds = %95, %83
  %126 = phi double [ poison, %83 ], [ %121, %95 ]
  %127 = phi double [ 0.000000e+00, %83 ], [ %121, %95 ]
  %128 = phi i32 [ 0, %83 ], [ %122, %95 ]
  %129 = and i32 %90, 1
  %130 = icmp eq i32 %129, 0
  br i1 %130, label %131, label %143

131:                                              ; preds = %125
  %132 = xor i32 %128, -1
  %133 = add i32 %27, %132
  %134 = zext i32 %128 to i64
  %135 = sub i64 %88, %134
  %136 = getelementptr inbounds double, ptr %31, i64 %135
  %137 = load double, ptr %136, align 8, !tbaa !51
  %138 = zext i32 %133 to i64
  %139 = getelementptr double, ptr %89, i64 %138
  %140 = load double, ptr %139, align 8, !tbaa !51
  %141 = fmul double %137, %140
  %142 = fadd double %127, %141
  br label %143

143:                                              ; preds = %131, %125, %78
  %144 = phi double [ 0.000000e+00, %78 ], [ %126, %125 ], [ %142, %131 ]
  br i1 %29, label %205, label %145

145:                                              ; preds = %143
  %146 = add nuw nsw i64 %79, 2
  %147 = mul i64 %146, %28
  %148 = add i64 %61, 2
  %149 = mul i64 %148, %11
  %150 = add i64 %149, %59
  %151 = getelementptr double, ptr %34, i64 %147
  %152 = tail call i32 @llvm.umin.i32(i32 %60, i32 %51)
  %153 = icmp eq i32 %152, 0
  br i1 %153, label %187, label %154

154:                                              ; preds = %145
  %155 = add i32 %152, 1
  %156 = and i32 %155, -2
  br label %157

157:                                              ; preds = %157, %154
  %158 = phi double [ 0.000000e+00, %154 ], [ %183, %157 ]
  %159 = phi i32 [ 0, %154 ], [ %184, %157 ]
  %160 = phi i32 [ 0, %154 ], [ %185, %157 ]
  %161 = xor i32 %159, -1
  %162 = add i32 %27, %161
  %163 = zext i32 %159 to i64
  %164 = sub i64 %150, %163
  %165 = getelementptr inbounds double, ptr %31, i64 %164
  %166 = load double, ptr %165, align 8, !tbaa !51
  %167 = zext i32 %162 to i64
  %168 = getelementptr double, ptr %151, i64 %167
  %169 = load double, ptr %168, align 8, !tbaa !51
  %170 = fmul double %166, %169
  %171 = fadd double %158, %170
  %172 = or disjoint i32 %159, 1
  %173 = xor i32 %159, -2
  %174 = add i32 %27, %173
  %175 = zext i32 %172 to i64
  %176 = sub i64 %150, %175
  %177 = getelementptr inbounds double, ptr %31, i64 %176
  %178 = load double, ptr %177, align 8, !tbaa !51
  %179 = zext i32 %174 to i64
  %180 = getelementptr double, ptr %151, i64 %179
  %181 = load double, ptr %180, align 8, !tbaa !51
  %182 = fmul double %178, %181
  %183 = fadd double %171, %182
  %184 = add nuw i32 %159, 2
  %185 = add i32 %160, 2
  %186 = icmp eq i32 %185, %156
  br i1 %186, label %187, label %157, !llvm.loop !53

187:                                              ; preds = %157, %145
  %188 = phi double [ poison, %145 ], [ %183, %157 ]
  %189 = phi double [ 0.000000e+00, %145 ], [ %183, %157 ]
  %190 = phi i32 [ 0, %145 ], [ %184, %157 ]
  %191 = and i32 %152, 1
  %192 = icmp eq i32 %191, 0
  br i1 %192, label %193, label %205

193:                                              ; preds = %187
  %194 = xor i32 %190, -1
  %195 = add i32 %27, %194
  %196 = zext i32 %190 to i64
  %197 = sub i64 %150, %196
  %198 = getelementptr inbounds double, ptr %31, i64 %197
  %199 = load double, ptr %198, align 8, !tbaa !51
  %200 = zext i32 %195 to i64
  %201 = getelementptr double, ptr %151, i64 %200
  %202 = load double, ptr %201, align 8, !tbaa !51
  %203 = fmul double %199, %202
  %204 = fadd double %189, %203
  br label %205

205:                                              ; preds = %193, %187, %143
  %206 = phi double [ 0.000000e+00, %143 ], [ %188, %187 ], [ %204, %193 ]
  %207 = fmul double %144, %206
  %208 = fmul double %82, %207
  %209 = fadd double %80, %208
  %210 = getelementptr inbounds double, ptr %44, i64 %53
  store double %209, ptr %210, align 8, !tbaa !51
  br i1 %29, label %269, label %211

211:                                              ; preds = %205
  %212 = mul i64 %79, %28
  %213 = mul i64 %61, %11
  %214 = add i64 %213, %59
  %215 = getelementptr double, ptr %34, i64 %212
  %216 = tail call i32 @llvm.umin.i32(i32 %60, i32 %51)
  %217 = icmp eq i32 %216, 0
  br i1 %217, label %251, label %218

218:                                              ; preds = %211
  %219 = add i32 %216, 1
  %220 = and i32 %219, -2
  br label %221

221:                                              ; preds = %221, %218
  %222 = phi double [ 0.000000e+00, %218 ], [ %247, %221 ]
  %223 = phi i32 [ 0, %218 ], [ %248, %221 ]
  %224 = phi i32 [ 0, %218 ], [ %249, %221 ]
  %225 = xor i32 %223, -1
  %226 = add i32 %27, %225
  %227 = zext i32 %223 to i64
  %228 = sub i64 %214, %227
  %229 = getelementptr inbounds double, ptr %31, i64 %228
  %230 = load double, ptr %229, align 8, !tbaa !51
  %231 = zext i32 %226 to i64
  %232 = getelementptr double, ptr %215, i64 %231
  %233 = load double, ptr %232, align 8, !tbaa !51
  %234 = fmul double %230, %233
  %235 = fadd double %222, %234
  %236 = or disjoint i32 %223, 1
  %237 = xor i32 %223, -2
  %238 = add i32 %27, %237
  %239 = zext i32 %236 to i64
  %240 = sub i64 %214, %239
  %241 = getelementptr inbounds double, ptr %31, i64 %240
  %242 = load double, ptr %241, align 8, !tbaa !51
  %243 = zext i32 %238 to i64
  %244 = getelementptr double, ptr %215, i64 %243
  %245 = load double, ptr %244, align 8, !tbaa !51
  %246 = fmul double %242, %245
  %247 = fadd double %235, %246
  %248 = add nuw i32 %223, 2
  %249 = add i32 %224, 2
  %250 = icmp eq i32 %249, %220
  br i1 %250, label %251, label %221, !llvm.loop !53

251:                                              ; preds = %221, %211
  %252 = phi double [ poison, %211 ], [ %247, %221 ]
  %253 = phi double [ 0.000000e+00, %211 ], [ %247, %221 ]
  %254 = phi i32 [ 0, %211 ], [ %248, %221 ]
  %255 = and i32 %216, 1
  %256 = icmp eq i32 %255, 0
  br i1 %256, label %257, label %269

257:                                              ; preds = %251
  %258 = xor i32 %254, -1
  %259 = add i32 %27, %258
  %260 = zext i32 %254 to i64
  %261 = sub i64 %214, %260
  %262 = getelementptr inbounds double, ptr %31, i64 %261
  %263 = load double, ptr %262, align 8, !tbaa !51
  %264 = zext i32 %259 to i64
  %265 = getelementptr double, ptr %215, i64 %264
  %266 = load double, ptr %265, align 8, !tbaa !51
  %267 = fmul double %263, %266
  %268 = fadd double %253, %267
  br label %269

269:                                              ; preds = %257, %251, %205
  %270 = phi double [ 0.000000e+00, %205 ], [ %252, %251 ], [ %268, %257 ]
  %271 = fmul double %209, %270
  %272 = getelementptr inbounds double, ptr %47, i64 %53
  store double %271, ptr %272, align 8, !tbaa !51
  %273 = add i64 %53, %50
  %274 = icmp ult i64 %273, %12
  br i1 %274, label %52, label %407, !llvm.loop !54

275:                                              ; preds = %64, %395
  %276 = phi i32 [ 0, %64 ], [ %403, %395 ]
  %277 = phi double [ 0.000000e+00, %64 ], [ %402, %395 ]
  %278 = xor i32 %276, -1
  %279 = add i32 %24, %278
  %280 = sub i32 %60, %276
  br i1 %29, label %337, label %281

281:                                              ; preds = %275
  %282 = zext i32 %280 to i64
  %283 = add i64 %66, %282
  %284 = tail call i32 @llvm.umin.i32(i32 %280, i32 %51)
  %285 = icmp eq i32 %284, 0
  br i1 %285, label %319, label %286

286:                                              ; preds = %281
  %287 = add i32 %284, 1
  %288 = and i32 %287, -2
  br label %289

289:                                              ; preds = %289, %286
  %290 = phi double [ 0.000000e+00, %286 ], [ %315, %289 ]
  %291 = phi i32 [ 0, %286 ], [ %316, %289 ]
  %292 = phi i32 [ 0, %286 ], [ %317, %289 ]
  %293 = xor i32 %291, -1
  %294 = add i32 %27, %293
  %295 = zext i32 %291 to i64
  %296 = sub i64 %283, %295
  %297 = getelementptr inbounds double, ptr %31, i64 %296
  %298 = load double, ptr %297, align 8, !tbaa !51
  %299 = zext i32 %294 to i64
  %300 = getelementptr double, ptr %70, i64 %299
  %301 = load double, ptr %300, align 8, !tbaa !51
  %302 = fmul double %298, %301
  %303 = fadd double %290, %302
  %304 = or disjoint i32 %291, 1
  %305 = xor i32 %291, -2
  %306 = add i32 %27, %305
  %307 = zext i32 %304 to i64
  %308 = sub i64 %283, %307
  %309 = getelementptr inbounds double, ptr %31, i64 %308
  %310 = load double, ptr %309, align 8, !tbaa !51
  %311 = zext i32 %306 to i64
  %312 = getelementptr double, ptr %70, i64 %311
  %313 = load double, ptr %312, align 8, !tbaa !51
  %314 = fmul double %310, %313
  %315 = fadd double %303, %314
  %316 = add nuw i32 %291, 2
  %317 = add i32 %292, 2
  %318 = icmp eq i32 %317, %288
  br i1 %318, label %319, label %289, !llvm.loop !53

319:                                              ; preds = %289, %281
  %320 = phi double [ poison, %281 ], [ %315, %289 ]
  %321 = phi double [ 0.000000e+00, %281 ], [ %315, %289 ]
  %322 = phi i32 [ 0, %281 ], [ %316, %289 ]
  %323 = and i32 %284, 1
  %324 = icmp eq i32 %323, 0
  br i1 %324, label %325, label %337

325:                                              ; preds = %319
  %326 = xor i32 %322, -1
  %327 = add i32 %27, %326
  %328 = zext i32 %322 to i64
  %329 = sub i64 %283, %328
  %330 = getelementptr inbounds double, ptr %31, i64 %329
  %331 = load double, ptr %330, align 8, !tbaa !51
  %332 = zext i32 %327 to i64
  %333 = getelementptr double, ptr %70, i64 %332
  %334 = load double, ptr %333, align 8, !tbaa !51
  %335 = fmul double %331, %334
  %336 = fadd double %321, %335
  br label %337

337:                                              ; preds = %325, %319, %275
  %338 = phi double [ 0.000000e+00, %275 ], [ %320, %319 ], [ %336, %325 ]
  br i1 %29, label %395, label %339

339:                                              ; preds = %337
  %340 = zext i32 %280 to i64
  %341 = add i64 %72, %340
  %342 = tail call i32 @llvm.umin.i32(i32 %280, i32 %51)
  %343 = icmp eq i32 %342, 0
  br i1 %343, label %377, label %344

344:                                              ; preds = %339
  %345 = add i32 %342, 1
  %346 = and i32 %345, -2
  br label %347

347:                                              ; preds = %347, %344
  %348 = phi double [ 0.000000e+00, %344 ], [ %373, %347 ]
  %349 = phi i32 [ 0, %344 ], [ %374, %347 ]
  %350 = phi i32 [ 0, %344 ], [ %375, %347 ]
  %351 = xor i32 %349, -1
  %352 = add i32 %27, %351
  %353 = zext i32 %349 to i64
  %354 = sub i64 %341, %353
  %355 = getelementptr inbounds double, ptr %31, i64 %354
  %356 = load double, ptr %355, align 8, !tbaa !51
  %357 = zext i32 %352 to i64
  %358 = getelementptr double, ptr %75, i64 %357
  %359 = load double, ptr %358, align 8, !tbaa !51
  %360 = fmul double %356, %359
  %361 = fadd double %348, %360
  %362 = or disjoint i32 %349, 1
  %363 = xor i32 %349, -2
  %364 = add i32 %27, %363
  %365 = zext i32 %362 to i64
  %366 = sub i64 %341, %365
  %367 = getelementptr inbounds double, ptr %31, i64 %366
  %368 = load double, ptr %367, align 8, !tbaa !51
  %369 = zext i32 %364 to i64
  %370 = getelementptr double, ptr %75, i64 %369
  %371 = load double, ptr %370, align 8, !tbaa !51
  %372 = fmul double %368, %371
  %373 = fadd double %361, %372
  %374 = add nuw i32 %349, 2
  %375 = add i32 %350, 2
  %376 = icmp eq i32 %375, %346
  br i1 %376, label %377, label %347, !llvm.loop !53

377:                                              ; preds = %347, %339
  %378 = phi double [ poison, %339 ], [ %373, %347 ]
  %379 = phi double [ 0.000000e+00, %339 ], [ %373, %347 ]
  %380 = phi i32 [ 0, %339 ], [ %374, %347 ]
  %381 = and i32 %342, 1
  %382 = icmp eq i32 %381, 0
  br i1 %382, label %383, label %395

383:                                              ; preds = %377
  %384 = xor i32 %380, -1
  %385 = add i32 %27, %384
  %386 = zext i32 %380 to i64
  %387 = sub i64 %341, %386
  %388 = getelementptr inbounds double, ptr %31, i64 %387
  %389 = load double, ptr %388, align 8, !tbaa !51
  %390 = zext i32 %385 to i64
  %391 = getelementptr double, ptr %75, i64 %390
  %392 = load double, ptr %391, align 8, !tbaa !51
  %393 = fmul double %389, %392
  %394 = fadd double %379, %393
  br label %395

395:                                              ; preds = %383, %377, %337
  %396 = phi double [ 0.000000e+00, %337 ], [ %378, %377 ], [ %394, %383 ]
  %397 = fmul double %338, %396
  %398 = zext i32 %279 to i64
  %399 = getelementptr double, ptr %77, i64 %398
  %400 = load double, ptr %399, align 8, !tbaa !51
  %401 = fmul double %397, %400
  %402 = fadd double %277, %401
  %403 = add nuw i32 %276, 1
  %404 = icmp ult i32 %403, %24
  %405 = icmp ult i32 %276, %60
  %406 = select i1 %404, i1 %405, i1 false
  br i1 %406, label %275, label %78, !llvm.loop !55

407:                                              ; preds = %269, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_prepare_gradients_f64(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = mul nuw nsw i64 %17, %19
  %21 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %22 = zext nneg i32 %21 to i64
  %23 = add nuw nsw i64 %20, %22
  %24 = icmp ult i64 %23, %12
  br i1 %24, label %25, label %248

25:                                               ; preds = %1
  %26 = getelementptr inbounds i8, ptr %0, i64 60
  %27 = load i32, ptr %26, align 4, !tbaa !36
  %28 = zext i32 %27 to i64
  %29 = icmp eq i32 %27, 0
  %30 = load i64, ptr %0, align 8
  %31 = inttoptr i64 %30 to ptr
  %32 = getelementptr inbounds i8, ptr %0, i64 8
  %33 = load i64, ptr %32, align 8
  %34 = inttoptr i64 %33 to ptr
  %35 = getelementptr double, ptr %15, i64 %12
  %36 = getelementptr inbounds i8, ptr %0, i64 72
  %37 = load i64, ptr %36, align 8, !tbaa !56
  %38 = inttoptr i64 %37 to ptr
  %39 = shl i64 %12, 4
  %40 = getelementptr i8, ptr %15, i64 %39
  %41 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %42 = zext nneg i32 %41 to i64
  %43 = mul nuw nsw i64 %42, %19
  %44 = add i32 %27, -1
  br label %45

45:                                               ; preds = %25, %242
  %46 = phi i64 [ %23, %25 ], [ %246, %242 ]
  %47 = freeze i64 %46
  %48 = freeze i64 %11
  %49 = udiv i64 %47, %48
  %50 = mul i64 %49, %48
  %51 = sub i64 %47, %50
  %52 = trunc nuw i64 %51 to i32
  %53 = mul i64 %49, 3
  %54 = urem i64 %49, %7
  %55 = mul nuw nsw i64 %54, 3
  br i1 %29, label %159, label %56

56:                                               ; preds = %45
  %57 = add nuw nsw i64 %55, 1
  %58 = mul i64 %57, %28
  %59 = add i64 %53, 1
  %60 = mul i64 %59, %11
  %61 = add i64 %60, %51
  %62 = getelementptr double, ptr %34, i64 %58
  %63 = tail call i32 @llvm.umin.i32(i32 %52, i32 %44)
  %64 = add i32 %63, 1
  %65 = icmp eq i32 %63, 0
  br i1 %65, label %98, label %66

66:                                               ; preds = %56
  %67 = and i32 %64, -2
  br label %68

68:                                               ; preds = %68, %66
  %69 = phi double [ 0.000000e+00, %66 ], [ %94, %68 ]
  %70 = phi i32 [ 0, %66 ], [ %95, %68 ]
  %71 = phi i32 [ 0, %66 ], [ %96, %68 ]
  %72 = xor i32 %70, -1
  %73 = add i32 %27, %72
  %74 = zext i32 %70 to i64
  %75 = sub i64 %61, %74
  %76 = getelementptr inbounds double, ptr %31, i64 %75
  %77 = load double, ptr %76, align 8, !tbaa !51
  %78 = zext i32 %73 to i64
  %79 = getelementptr double, ptr %62, i64 %78
  %80 = load double, ptr %79, align 8, !tbaa !51
  %81 = fmul double %77, %80
  %82 = fadd double %69, %81
  %83 = or disjoint i32 %70, 1
  %84 = xor i32 %70, -2
  %85 = add i32 %27, %84
  %86 = zext i32 %83 to i64
  %87 = sub i64 %61, %86
  %88 = getelementptr inbounds double, ptr %31, i64 %87
  %89 = load double, ptr %88, align 8, !tbaa !51
  %90 = zext i32 %85 to i64
  %91 = getelementptr double, ptr %62, i64 %90
  %92 = load double, ptr %91, align 8, !tbaa !51
  %93 = fmul double %89, %92
  %94 = fadd double %82, %93
  %95 = add nuw i32 %70, 2
  %96 = add i32 %71, 2
  %97 = icmp eq i32 %96, %67
  br i1 %97, label %98, label %68, !llvm.loop !53

98:                                               ; preds = %68, %56
  %99 = phi double [ poison, %56 ], [ %94, %68 ]
  %100 = phi double [ 0.000000e+00, %56 ], [ %94, %68 ]
  %101 = phi i32 [ 0, %56 ], [ %95, %68 ]
  %102 = and i32 %63, 1
  %103 = icmp eq i32 %102, 0
  br i1 %103, label %104, label %116

104:                                              ; preds = %98
  %105 = xor i32 %101, -1
  %106 = add i32 %27, %105
  %107 = zext i32 %101 to i64
  %108 = sub i64 %61, %107
  %109 = getelementptr inbounds double, ptr %31, i64 %108
  %110 = load double, ptr %109, align 8, !tbaa !51
  %111 = zext i32 %106 to i64
  %112 = getelementptr double, ptr %62, i64 %111
  %113 = load double, ptr %112, align 8, !tbaa !51
  %114 = fmul double %110, %113
  %115 = fadd double %100, %114
  br label %116

116:                                              ; preds = %98, %104
  %117 = phi double [ %99, %98 ], [ %115, %104 ]
  %118 = getelementptr inbounds double, ptr %15, i64 %46
  store double %117, ptr %118, align 8, !tbaa !51
  br i1 %29, label %179, label %119

119:                                              ; preds = %116
  %120 = add nuw nsw i64 %55, 2
  %121 = mul i64 %120, %28
  %122 = add i64 %53, 2
  %123 = mul i64 %122, %11
  %124 = add i64 %123, %51
  %125 = getelementptr double, ptr %34, i64 %121
  %126 = icmp eq i32 %63, 0
  br i1 %126, label %161, label %127

127:                                              ; preds = %119
  %128 = and i32 %64, -2
  br label %129

129:                                              ; preds = %129, %127
  %130 = phi double [ 0.000000e+00, %127 ], [ %155, %129 ]
  %131 = phi i32 [ 0, %127 ], [ %156, %129 ]
  %132 = phi i32 [ 0, %127 ], [ %157, %129 ]
  %133 = xor i32 %131, -1
  %134 = add i32 %27, %133
  %135 = zext i32 %131 to i64
  %136 = sub i64 %124, %135
  %137 = getelementptr inbounds double, ptr %31, i64 %136
  %138 = load double, ptr %137, align 8, !tbaa !51
  %139 = zext i32 %134 to i64
  %140 = getelementptr double, ptr %125, i64 %139
  %141 = load double, ptr %140, align 8, !tbaa !51
  %142 = fmul double %138, %141
  %143 = fadd double %130, %142
  %144 = or disjoint i32 %131, 1
  %145 = xor i32 %131, -2
  %146 = add i32 %27, %145
  %147 = zext i32 %144 to i64
  %148 = sub i64 %124, %147
  %149 = getelementptr inbounds double, ptr %31, i64 %148
  %150 = load double, ptr %149, align 8, !tbaa !51
  %151 = zext i32 %146 to i64
  %152 = getelementptr double, ptr %125, i64 %151
  %153 = load double, ptr %152, align 8, !tbaa !51
  %154 = fmul double %150, %153
  %155 = fadd double %143, %154
  %156 = add nuw i32 %131, 2
  %157 = add i32 %132, 2
  %158 = icmp eq i32 %157, %128
  br i1 %158, label %161, label %129, !llvm.loop !53

159:                                              ; preds = %45
  %160 = getelementptr inbounds double, ptr %15, i64 %46
  store double 0.000000e+00, ptr %160, align 8, !tbaa !51
  br label %179

161:                                              ; preds = %129, %119
  %162 = phi double [ poison, %119 ], [ %155, %129 ]
  %163 = phi double [ 0.000000e+00, %119 ], [ %155, %129 ]
  %164 = phi i32 [ 0, %119 ], [ %156, %129 ]
  %165 = and i32 %63, 1
  %166 = icmp eq i32 %165, 0
  br i1 %166, label %167, label %179

167:                                              ; preds = %161
  %168 = xor i32 %164, -1
  %169 = add i32 %27, %168
  %170 = zext i32 %164 to i64
  %171 = sub i64 %124, %170
  %172 = getelementptr inbounds double, ptr %31, i64 %171
  %173 = load double, ptr %172, align 8, !tbaa !51
  %174 = zext i32 %169 to i64
  %175 = getelementptr double, ptr %125, i64 %174
  %176 = load double, ptr %175, align 8, !tbaa !51
  %177 = fmul double %173, %176
  %178 = fadd double %163, %177
  br label %179

179:                                              ; preds = %167, %161, %159, %116
  %180 = phi double [ 0.000000e+00, %116 ], [ 0.000000e+00, %159 ], [ %162, %161 ], [ %178, %167 ]
  %181 = getelementptr double, ptr %35, i64 %46
  store double %180, ptr %181, align 8, !tbaa !51
  %182 = getelementptr inbounds double, ptr %38, i64 %46
  %183 = load double, ptr %182, align 8, !tbaa !51
  br i1 %29, label %242, label %184

184:                                              ; preds = %179
  %185 = mul i64 %55, %28
  %186 = mul i64 %53, %11
  %187 = add i64 %186, %51
  %188 = getelementptr double, ptr %34, i64 %185
  %189 = tail call i32 @llvm.umin.i32(i32 %52, i32 %44)
  %190 = icmp eq i32 %189, 0
  br i1 %190, label %224, label %191

191:                                              ; preds = %184
  %192 = add i32 %189, 1
  %193 = and i32 %192, -2
  br label %194

194:                                              ; preds = %194, %191
  %195 = phi double [ 0.000000e+00, %191 ], [ %220, %194 ]
  %196 = phi i32 [ 0, %191 ], [ %221, %194 ]
  %197 = phi i32 [ 0, %191 ], [ %222, %194 ]
  %198 = xor i32 %196, -1
  %199 = add i32 %27, %198
  %200 = zext i32 %196 to i64
  %201 = sub i64 %187, %200
  %202 = getelementptr inbounds double, ptr %31, i64 %201
  %203 = load double, ptr %202, align 8, !tbaa !51
  %204 = zext i32 %199 to i64
  %205 = getelementptr double, ptr %188, i64 %204
  %206 = load double, ptr %205, align 8, !tbaa !51
  %207 = fmul double %203, %206
  %208 = fadd double %195, %207
  %209 = or disjoint i32 %196, 1
  %210 = xor i32 %196, -2
  %211 = add i32 %27, %210
  %212 = zext i32 %209 to i64
  %213 = sub i64 %187, %212
  %214 = getelementptr inbounds double, ptr %31, i64 %213
  %215 = load double, ptr %214, align 8, !tbaa !51
  %216 = zext i32 %211 to i64
  %217 = getelementptr double, ptr %188, i64 %216
  %218 = load double, ptr %217, align 8, !tbaa !51
  %219 = fmul double %215, %218
  %220 = fadd double %208, %219
  %221 = add nuw i32 %196, 2
  %222 = add i32 %197, 2
  %223 = icmp eq i32 %222, %193
  br i1 %223, label %224, label %194, !llvm.loop !53

224:                                              ; preds = %194, %184
  %225 = phi double [ poison, %184 ], [ %220, %194 ]
  %226 = phi double [ 0.000000e+00, %184 ], [ %220, %194 ]
  %227 = phi i32 [ 0, %184 ], [ %221, %194 ]
  %228 = and i32 %189, 1
  %229 = icmp eq i32 %228, 0
  br i1 %229, label %230, label %242

230:                                              ; preds = %224
  %231 = xor i32 %227, -1
  %232 = add i32 %27, %231
  %233 = zext i32 %227 to i64
  %234 = sub i64 %187, %233
  %235 = getelementptr inbounds double, ptr %31, i64 %234
  %236 = load double, ptr %235, align 8, !tbaa !51
  %237 = zext i32 %232 to i64
  %238 = getelementptr double, ptr %188, i64 %237
  %239 = load double, ptr %238, align 8, !tbaa !51
  %240 = fmul double %236, %239
  %241 = fadd double %226, %240
  br label %242

242:                                              ; preds = %230, %224, %179
  %243 = phi double [ 0.000000e+00, %179 ], [ %225, %224 ], [ %241, %230 ]
  %244 = fmul double %183, %243
  %245 = getelementptr double, ptr %40, i64 %46
  store double %244, ptr %245, align 8, !tbaa !51
  %246 = add i64 %46, %43
  %247 = icmp ult i64 %246, %12
  br i1 %247, label %45, label %248, !llvm.loop !57

248:                                              ; preds = %242, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_propagate_mixer_f64(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = shl i64 %12, 4
  %17 = getelementptr inbounds i8, ptr %15, i64 %16
  %18 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %21 = zext nneg i32 %20 to i64
  %22 = mul nuw nsw i64 %19, %21
  %23 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %24 = zext nneg i32 %23 to i64
  %25 = add nuw nsw i64 %22, %24
  %26 = icmp ult i64 %25, %12
  br i1 %26, label %27, label %126

27:                                               ; preds = %1
  %28 = getelementptr inbounds i8, ptr %0, i64 24
  %29 = load i64, ptr %28, align 8, !tbaa !38
  %30 = inttoptr i64 %29 to ptr
  %31 = getelementptr inbounds i8, ptr %0, i64 64
  %32 = load i32, ptr %31, align 8, !tbaa !23
  %33 = getelementptr inbounds i8, ptr %0, i64 16
  %34 = load i64, ptr %33, align 8
  %35 = zext i32 %32 to i64
  %36 = inttoptr i64 %34 to ptr
  %37 = getelementptr double, ptr %15, i64 %12
  %38 = mul i64 %12, 24
  %39 = getelementptr i8, ptr %15, i64 %38
  %40 = shl i64 %12, 5
  %41 = getelementptr i8, ptr %15, i64 %40
  %42 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %43 = zext nneg i32 %42 to i64
  %44 = mul nuw nsw i64 %43, %21
  br label %45

45:                                               ; preds = %27, %86
  %46 = phi i64 [ %25, %27 ], [ %96, %86 ]
  %47 = freeze i64 %46
  %48 = freeze i64 %11
  %49 = udiv i64 %47, %48
  %50 = urem i64 %49, %7
  %51 = mul i64 %49, %48
  %52 = sub i64 %47, %51
  %53 = trunc nuw i64 %52 to i32
  %54 = sub i32 %10, %53
  %55 = getelementptr inbounds double, ptr %30, i64 %50
  %56 = load double, ptr %55, align 8, !tbaa !51
  %57 = getelementptr inbounds double, ptr %17, i64 %46
  %58 = load double, ptr %57, align 8, !tbaa !51
  %59 = fmul double %56, %58
  %60 = freeze i32 %54
  %61 = tail call i32 @llvm.umin.i32(i32 %32, i32 %60)
  %62 = icmp eq i32 %61, 0
  br i1 %62, label %86, label %63

63:                                               ; preds = %45
  %64 = mul nuw i64 %50, %35
  %65 = getelementptr double, ptr %36, i64 %64
  %66 = and i32 %61, 1
  %67 = icmp eq i32 %61, 1
  br i1 %67, label %70, label %68

68:                                               ; preds = %63
  %69 = and i32 %61, -2
  br label %98

70:                                               ; preds = %98, %63
  %71 = phi double [ poison, %63 ], [ %122, %98 ]
  %72 = phi i32 [ 0, %63 ], [ %123, %98 ]
  %73 = phi double [ %59, %63 ], [ %122, %98 ]
  %74 = icmp eq i32 %66, 0
  br i1 %74, label %86, label %75

75:                                               ; preds = %70
  %76 = xor i32 %72, -1
  %77 = add i32 %32, %76
  %78 = zext i32 %72 to i64
  %79 = getelementptr double, ptr %57, i64 %78
  %80 = load double, ptr %79, align 8, !tbaa !51
  %81 = zext i32 %77 to i64
  %82 = getelementptr double, ptr %65, i64 %81
  %83 = load double, ptr %82, align 8, !tbaa !51
  %84 = fmul double %80, %83
  %85 = fadd double %73, %84
  br label %86

86:                                               ; preds = %75, %70, %45
  %87 = phi double [ %59, %45 ], [ %71, %70 ], [ %85, %75 ]
  %88 = getelementptr double, ptr %37, i64 %46
  %89 = load double, ptr %88, align 8, !tbaa !51
  %90 = fmul double %87, %89
  %91 = getelementptr double, ptr %39, i64 %46
  store double %90, ptr %91, align 8, !tbaa !51
  %92 = getelementptr inbounds double, ptr %15, i64 %46
  %93 = load double, ptr %92, align 8, !tbaa !51
  %94 = fmul double %87, %93
  %95 = getelementptr double, ptr %41, i64 %46
  store double %94, ptr %95, align 8, !tbaa !51
  %96 = add i64 %46, %44
  %97 = icmp ult i64 %96, %12
  br i1 %97, label %45, label %126, !llvm.loop !58

98:                                               ; preds = %98, %68
  %99 = phi i32 [ 0, %68 ], [ %123, %98 ]
  %100 = phi double [ %59, %68 ], [ %122, %98 ]
  %101 = phi i32 [ 0, %68 ], [ %124, %98 ]
  %102 = xor i32 %99, -1
  %103 = add i32 %32, %102
  %104 = zext i32 %99 to i64
  %105 = getelementptr double, ptr %57, i64 %104
  %106 = load double, ptr %105, align 8, !tbaa !51
  %107 = zext i32 %103 to i64
  %108 = getelementptr double, ptr %65, i64 %107
  %109 = load double, ptr %108, align 8, !tbaa !51
  %110 = fmul double %106, %109
  %111 = fadd double %100, %110
  %112 = or disjoint i32 %99, 1
  %113 = xor i32 %99, -2
  %114 = add i32 %32, %113
  %115 = zext i32 %112 to i64
  %116 = getelementptr double, ptr %57, i64 %115
  %117 = load double, ptr %116, align 8, !tbaa !51
  %118 = zext i32 %114 to i64
  %119 = getelementptr double, ptr %65, i64 %118
  %120 = load double, ptr %119, align 8, !tbaa !51
  %121 = fmul double %117, %120
  %122 = fadd double %111, %121
  %123 = add nuw i32 %99, 2
  %124 = add i32 %101, 2
  %125 = icmp eq i32 %124, %69
  br i1 %125, label %70, label %98, !llvm.loop !59

126:                                              ; preds = %86, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_input_gradient_f64(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = mul nuw nsw i64 %17, %19
  %21 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %22 = zext nneg i32 %21 to i64
  %23 = add nuw nsw i64 %20, %22
  %24 = mul i64 %12, 3
  %25 = icmp ult i64 %23, %24
  br i1 %25, label %26, label %101

26:                                               ; preds = %1
  %27 = mul nuw nsw i64 %7, 3
  %28 = getelementptr inbounds i8, ptr %0, i64 60
  %29 = load i32, ptr %28, align 4, !tbaa !36
  %30 = zext i32 %29 to i64
  %31 = getelementptr inbounds i8, ptr %0, i64 72
  %32 = load i64, ptr %31, align 8
  %33 = inttoptr i64 %32 to ptr
  %34 = getelementptr inbounds i8, ptr %0, i64 32
  %35 = load i64, ptr %34, align 8
  %36 = inttoptr i64 %35 to ptr
  %37 = getelementptr inbounds i8, ptr %0, i64 8
  %38 = load i64, ptr %37, align 8
  %39 = inttoptr i64 %38 to ptr
  %40 = getelementptr inbounds i8, ptr %0, i64 80
  %41 = load i64, ptr %40, align 8, !tbaa !60
  %42 = inttoptr i64 %41 to ptr
  %43 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %44 = zext nneg i32 %43 to i64
  %45 = mul nuw nsw i64 %44, %19
  br label %46

46:                                               ; preds = %26, %71
  %47 = phi i64 [ %23, %26 ], [ %74, %71 ]
  %48 = freeze i64 %47
  %49 = freeze i64 %11
  %50 = udiv i64 %48, %49
  %51 = mul i64 %50, %49
  %52 = sub i64 %48, %51
  %53 = trunc nuw i64 %52 to i32
  %54 = udiv i64 %50, 3
  %55 = mul i64 %54, %11
  %56 = add i64 %55, %52
  %57 = sub i32 %10, %53
  %58 = freeze i32 %57
  %59 = tail call i32 @llvm.umin.i32(i32 %29, i32 %58)
  %60 = icmp eq i32 %59, 0
  br i1 %60, label %71, label %61

61:                                               ; preds = %46
  %62 = urem i64 %50, %27
  %63 = mul i64 %62, %30
  %64 = mul i64 %54, 3
  %65 = sub i64 %50, %64
  %66 = icmp eq i64 %65, 0
  %67 = add nuw nsw i64 %65, 2
  %68 = mul i64 %67, %12
  %69 = getelementptr double, ptr %15, i64 %68
  %70 = getelementptr double, ptr %39, i64 %63
  br label %76

71:                                               ; preds = %92, %46
  %72 = phi double [ 0.000000e+00, %46 ], [ %98, %92 ]
  %73 = getelementptr inbounds double, ptr %42, i64 %47
  store double %72, ptr %73, align 8, !tbaa !51
  %74 = add i64 %47, %45
  %75 = icmp ult i64 %74, %24
  br i1 %75, label %46, label %101, !llvm.loop !61

76:                                               ; preds = %61, %92
  %77 = phi i32 [ 0, %61 ], [ %99, %92 ]
  %78 = phi double [ 0.000000e+00, %61 ], [ %98, %92 ]
  %79 = xor i32 %77, -1
  %80 = add i32 %29, %79
  %81 = zext i32 %77 to i64
  %82 = add i64 %56, %81
  br i1 %66, label %83, label %89

83:                                               ; preds = %76
  %84 = getelementptr inbounds double, ptr %33, i64 %82
  %85 = load double, ptr %84, align 8, !tbaa !51
  %86 = getelementptr inbounds double, ptr %36, i64 %82
  %87 = load double, ptr %86, align 8, !tbaa !51
  %88 = fmul double %85, %87
  br label %92

89:                                               ; preds = %76
  %90 = getelementptr double, ptr %69, i64 %82
  %91 = load double, ptr %90, align 8, !tbaa !51
  br label %92

92:                                               ; preds = %83, %89
  %93 = phi double [ %88, %83 ], [ %91, %89 ]
  %94 = zext i32 %80 to i64
  %95 = getelementptr double, ptr %70, i64 %94
  %96 = load double, ptr %95, align 8, !tbaa !51
  %97 = fmul double %93, %96
  %98 = fadd double %78, %97
  %99 = add nuw i32 %77, 1
  %100 = icmp eq i32 %99, %59
  br i1 %100, label %71, label %76, !llvm.loop !62

101:                                              ; preds = %71, %1
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_parameter_gradients_f64(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 112
  %14 = load i64, ptr %13, align 8, !tbaa !34
  %15 = inttoptr i64 %14 to ptr
  %16 = getelementptr inbounds i8, ptr %0, i64 60
  %17 = load i32, ptr %16, align 4, !tbaa !36
  %18 = mul i32 %17, 3
  %19 = getelementptr inbounds i8, ptr %0, i64 64
  %20 = load i32, ptr %19, align 8, !tbaa !23
  %21 = add i32 %20, 1
  %22 = add i32 %21, %18
  %23 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %24 = zext nneg i32 %23 to i64
  %25 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %26 = zext nneg i32 %25 to i64
  %27 = mul nuw nsw i64 %24, %26
  %28 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %29 = zext nneg i32 %28 to i64
  %30 = add nuw nsw i64 %27, %29
  %31 = zext i32 %22 to i64
  %32 = mul nuw i64 %31, %7
  %33 = icmp ult i64 %30, %32
  br i1 %33, label %34, label %225

34:                                               ; preds = %1
  %35 = icmp eq i32 %3, 0
  %36 = getelementptr double, ptr %15, i64 %12
  %37 = shl i64 %12, 4
  %38 = getelementptr i8, ptr %15, i64 %37
  %39 = getelementptr inbounds i8, ptr %0, i64 96
  %40 = load i64, ptr %39, align 8
  %41 = inttoptr i64 %40 to ptr
  %42 = zext i32 %20 to i64
  %43 = getelementptr inbounds i8, ptr %0, i64 104
  %44 = load i64, ptr %43, align 8
  %45 = inttoptr i64 %44 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 72
  %47 = load i64, ptr %46, align 8
  %48 = inttoptr i64 %47 to ptr
  %49 = getelementptr inbounds i8, ptr %0, i64 32
  %50 = load i64, ptr %49, align 8
  %51 = inttoptr i64 %50 to ptr
  %52 = load i64, ptr %0, align 8
  %53 = inttoptr i64 %52 to ptr
  %54 = getelementptr inbounds i8, ptr %0, i64 88
  %55 = load i64, ptr %54, align 8
  %56 = inttoptr i64 %55 to ptr
  %57 = zext i32 %18 to i64
  %58 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %59 = zext nneg i32 %58 to i64
  %60 = mul nuw nsw i64 %59, %26
  br label %61

61:                                               ; preds = %34, %218
  %62 = phi i64 [ %30, %34 ], [ %223, %218 ]
  %63 = freeze i64 %62
  %64 = freeze i64 %31
  %65 = udiv i64 %63, %64
  %66 = mul i64 %65, %64
  %67 = sub i64 %63, %66
  %68 = trunc nuw i64 %67 to i32
  %69 = icmp ugt i32 %18, %68
  br i1 %69, label %70, label %134

70:                                               ; preds = %61
  %71 = freeze i32 %17
  %72 = udiv i32 %68, %71
  %73 = mul i32 %72, %71
  %74 = sub i32 %68, %73
  %75 = xor i32 %74, -1
  %76 = add i32 %17, %75
  br i1 %35, label %77, label %79

77:                                               ; preds = %70
  %78 = and i64 %65, 4294967295
  br label %89

79:                                               ; preds = %70
  %80 = and i64 %65, 4294967295
  %81 = zext i32 %72 to i64
  %82 = icmp ult i32 %76, %10
  %83 = icmp ugt i32 %17, %68
  %84 = add i32 %72, 2
  %85 = zext i32 %84 to i64
  %86 = mul i64 %12, %85
  %87 = getelementptr double, ptr %15, i64 %86
  %88 = zext i32 %76 to i64
  br label %95

89:                                               ; preds = %108, %77
  %90 = phi i64 [ %78, %77 ], [ %80, %108 ]
  %91 = phi double [ 0.000000e+00, %77 ], [ %109, %108 ]
  %92 = mul nuw i64 %90, %57
  %93 = getelementptr double, ptr %56, i64 %92
  %94 = getelementptr double, ptr %93, i64 %67
  br label %218

95:                                               ; preds = %79, %108
  %96 = phi double [ 0.000000e+00, %79 ], [ %109, %108 ]
  %97 = phi i32 [ 0, %79 ], [ %110, %108 ]
  %98 = zext i32 %97 to i64
  %99 = mul nuw i64 %98, %7
  %100 = add nuw i64 %99, %80
  %101 = mul i64 %100, %11
  br i1 %82, label %102, label %108

102:                                              ; preds = %95
  %103 = mul i64 %100, 3
  %104 = add i64 %103, %81
  %105 = mul i64 %104, %11
  %106 = sub i64 %105, %88
  %107 = getelementptr double, ptr %53, i64 %106
  br label %112

108:                                              ; preds = %126, %95
  %109 = phi double [ %96, %95 ], [ %131, %126 ]
  %110 = add nuw i32 %97, 1
  %111 = icmp eq i32 %110, %3
  br i1 %111, label %89, label %95, !llvm.loop !63

112:                                              ; preds = %102, %126
  %113 = phi double [ %96, %102 ], [ %131, %126 ]
  %114 = phi i32 [ %76, %102 ], [ %132, %126 ]
  %115 = zext i32 %114 to i64
  %116 = add i64 %101, %115
  br i1 %83, label %117, label %123

117:                                              ; preds = %112
  %118 = getelementptr inbounds double, ptr %48, i64 %116
  %119 = load double, ptr %118, align 8, !tbaa !51
  %120 = getelementptr inbounds double, ptr %51, i64 %116
  %121 = load double, ptr %120, align 8, !tbaa !51
  %122 = fmul double %119, %121
  br label %126

123:                                              ; preds = %112
  %124 = getelementptr double, ptr %87, i64 %116
  %125 = load double, ptr %124, align 8, !tbaa !51
  br label %126

126:                                              ; preds = %117, %123
  %127 = phi double [ %122, %117 ], [ %125, %123 ]
  %128 = getelementptr double, ptr %107, i64 %115
  %129 = load double, ptr %128, align 8, !tbaa !51
  %130 = fmul double %127, %129
  %131 = fadd double %113, %130
  %132 = add nuw i32 %114, 1
  %133 = icmp ult i32 %132, %10
  br i1 %133, label %112, label %108, !llvm.loop !64

134:                                              ; preds = %61
  %135 = sub i32 %68, %18
  %136 = icmp eq i32 %135, %20
  %137 = xor i32 %135, -1
  %138 = add i32 %20, %137
  %139 = select i1 %136, i32 0, i32 %138
  br i1 %35, label %151, label %140

140:                                              ; preds = %134
  %141 = and i64 %65, 4294967295
  %142 = icmp ult i32 %139, %10
  %143 = zext i32 %139 to i64
  %144 = sub i32 %10, %139
  %145 = add i32 %139, 1
  %146 = and i32 %144, 1
  %147 = icmp eq i32 %146, 0
  %148 = zext i32 %139 to i64
  %149 = add nuw i32 %139, 1
  %150 = icmp eq i32 %10, %145
  br label %154

151:                                              ; preds = %179, %134
  %152 = phi double [ 0.000000e+00, %134 ], [ %180, %179 ]
  %153 = and i64 %65, 4294967295
  br i1 %136, label %211, label %213

154:                                              ; preds = %140, %179
  %155 = phi double [ 0.000000e+00, %140 ], [ %180, %179 ]
  %156 = phi i32 [ 0, %140 ], [ %181, %179 ]
  br i1 %142, label %157, label %179

157:                                              ; preds = %154
  %158 = zext i32 %156 to i64
  %159 = mul nuw i64 %158, %7
  %160 = add nuw i64 %159, %141
  %161 = mul i64 %160, %11
  %162 = sub i64 %161, %143
  %163 = getelementptr double, ptr %38, i64 %161
  br i1 %147, label %175, label %164

164:                                              ; preds = %157
  %165 = add i64 %162, %148
  %166 = getelementptr inbounds double, ptr %15, i64 %165
  %167 = load double, ptr %166, align 8, !tbaa !51
  %168 = getelementptr double, ptr %36, i64 %165
  %169 = load double, ptr %168, align 8, !tbaa !51
  %170 = fmul double %167, %169
  %171 = getelementptr double, ptr %163, i64 %148
  %172 = load double, ptr %171, align 8, !tbaa !51
  %173 = fmul double %172, %170
  %174 = fadd double %155, %173
  br label %175

175:                                              ; preds = %164, %157
  %176 = phi double [ poison, %157 ], [ %174, %164 ]
  %177 = phi i32 [ %139, %157 ], [ %149, %164 ]
  %178 = phi double [ %155, %157 ], [ %174, %164 ]
  br i1 %150, label %179, label %183

179:                                              ; preds = %175, %183, %154
  %180 = phi double [ %155, %154 ], [ %176, %175 ], [ %208, %183 ]
  %181 = add nuw i32 %156, 1
  %182 = icmp eq i32 %181, %3
  br i1 %182, label %151, label %154, !llvm.loop !65

183:                                              ; preds = %175, %183
  %184 = phi i32 [ %209, %183 ], [ %177, %175 ]
  %185 = phi double [ %208, %183 ], [ %178, %175 ]
  %186 = zext i32 %184 to i64
  %187 = add i64 %162, %186
  %188 = getelementptr inbounds double, ptr %15, i64 %187
  %189 = load double, ptr %188, align 8, !tbaa !51
  %190 = getelementptr double, ptr %36, i64 %187
  %191 = load double, ptr %190, align 8, !tbaa !51
  %192 = fmul double %189, %191
  %193 = getelementptr double, ptr %163, i64 %186
  %194 = load double, ptr %193, align 8, !tbaa !51
  %195 = fmul double %194, %192
  %196 = fadd double %185, %195
  %197 = add nuw i32 %184, 1
  %198 = zext i32 %197 to i64
  %199 = add i64 %162, %198
  %200 = getelementptr inbounds double, ptr %15, i64 %199
  %201 = load double, ptr %200, align 8, !tbaa !51
  %202 = getelementptr double, ptr %36, i64 %199
  %203 = load double, ptr %202, align 8, !tbaa !51
  %204 = fmul double %201, %203
  %205 = getelementptr double, ptr %163, i64 %198
  %206 = load double, ptr %205, align 8, !tbaa !51
  %207 = fmul double %206, %204
  %208 = fadd double %196, %207
  %209 = add nuw i32 %184, 2
  %210 = icmp eq i32 %209, %10
  br i1 %210, label %179, label %183, !llvm.loop !66

211:                                              ; preds = %151
  %212 = getelementptr inbounds double, ptr %45, i64 %153
  br label %218

213:                                              ; preds = %151
  %214 = mul nuw i64 %153, %42
  %215 = zext i32 %135 to i64
  %216 = getelementptr double, ptr %41, i64 %214
  %217 = getelementptr double, ptr %216, i64 %215
  br label %218

218:                                              ; preds = %213, %211, %89
  %219 = phi ptr [ %217, %213 ], [ %212, %211 ], [ %94, %89 ]
  %220 = phi double [ %152, %213 ], [ %152, %211 ], [ %91, %89 ]
  %221 = load double, ptr %219, align 8, !tbaa !51
  %222 = fadd double %220, %221
  store double %222, ptr %219, align 8, !tbaa !51
  %223 = add i64 %62, %60
  %224 = icmp ult i64 %223, %32
  br i1 %224, label %61, label %225, !llvm.loop !67

225:                                              ; preds = %218, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_b2b_causal_conv1d_forward_16bit_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_b2b_causal_conv1d_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 48
  %3 = load i32, ptr %2, align 8, !tbaa !15
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i8, ptr %0, i64 52
  %6 = load i32, ptr %5, align 4, !tbaa !21
  %7 = zext i32 %6 to i64
  %8 = mul nuw i64 %7, %4
  %9 = getelementptr inbounds i8, ptr %0, i64 56
  %10 = load i32, ptr %9, align 8, !tbaa !22
  %11 = zext i32 %10 to i64
  %12 = mul i64 %8, %11
  %13 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %16 = zext nneg i32 %15 to i64
  %17 = mul nuw nsw i64 %14, %16
  %18 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = add nuw nsw i64 %17, %19
  %21 = icmp ult i64 %20, %12
  br i1 %21, label %22, label %408

22:                                               ; preds = %1
  %23 = getelementptr inbounds i8, ptr %0, i64 64
  %24 = load i32, ptr %23, align 8, !tbaa !23
  %25 = icmp eq i32 %24, 0
  %26 = getelementptr inbounds i8, ptr %0, i64 60
  %27 = load i32, ptr %26, align 4
  %28 = zext i32 %27 to i64
  %29 = icmp eq i32 %27, 0
  %30 = load i64, ptr %0, align 8
  %31 = getelementptr inbounds i8, ptr %0, i64 68
  %32 = load i32, ptr %31, align 4
  %33 = icmp eq i32 %32, 0
  %34 = inttoptr i64 %30 to ptr
  %35 = icmp eq i32 %32, 2
  %36 = getelementptr inbounds i8, ptr %0, i64 8
  %37 = load i64, ptr %36, align 8
  %38 = inttoptr i64 %37 to ptr
  %39 = getelementptr inbounds i8, ptr %0, i64 16
  %40 = load i64, ptr %39, align 8
  %41 = zext i32 %24 to i64
  %42 = inttoptr i64 %40 to ptr
  %43 = getelementptr inbounds i8, ptr %0, i64 24
  %44 = load i64, ptr %43, align 8
  %45 = inttoptr i64 %44 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 32
  %47 = load i64, ptr %46, align 8
  %48 = inttoptr i64 %47 to ptr
  %49 = getelementptr inbounds i8, ptr %0, i64 40
  %50 = load i64, ptr %49, align 8
  %51 = inttoptr i64 %50 to ptr
  %52 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %53 = zext nneg i32 %52 to i64
  %54 = mul nuw nsw i64 %53, %16
  br label %55

55:                                               ; preds = %22, %280
  %56 = phi i64 [ %20, %22 ], [ %281, %280 ]
  %57 = freeze i64 %56
  %58 = freeze i64 %11
  %59 = udiv i64 %57, %58
  %60 = urem i64 %59, %7
  %61 = mul i64 %59, %58
  %62 = sub i64 %57, %61
  %63 = trunc nuw i64 %62 to i32
  br i1 %25, label %76, label %64

64:                                               ; preds = %55
  %65 = mul i64 %59, 3
  %66 = add i64 %65, 1
  %67 = mul i64 %66, %11
  %68 = mul nuw nsw i64 %60, 3
  %69 = add nuw nsw i64 %68, 1
  %70 = mul i64 %69, %28
  %71 = add i64 %65, 2
  %72 = mul i64 %71, %11
  %73 = add nuw nsw i64 %68, 2
  %74 = mul i64 %73, %28
  %75 = mul nuw i64 %60, %41
  br label %283

76:                                               ; preds = %400, %55
  %77 = phi float [ 0.000000e+00, %55 ], [ %403, %400 ]
  br i1 %33, label %78, label %81

78:                                               ; preds = %76
  %79 = getelementptr inbounds float, ptr %45, i64 %60
  %80 = load float, ptr %79, align 4, !tbaa !24
  br label %90

81:                                               ; preds = %76
  %82 = getelementptr inbounds i16, ptr %45, i64 %60
  %83 = load i16, ptr %82, align 2, !tbaa !26
  br i1 %35, label %84, label %86

84:                                               ; preds = %81
  %85 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %83) #4, !srcloc !28
  br label %90

86:                                               ; preds = %81
  %87 = zext i16 %83 to i32
  %88 = shl nuw i32 %87, 16
  %89 = bitcast i32 %88 to float
  br label %90

90:                                               ; preds = %86, %84, %78
  %91 = phi float [ %80, %78 ], [ %85, %84 ], [ %89, %86 ]
  %92 = mul i64 %59, 3
  %93 = mul nuw nsw i64 %60, 3
  %94 = add nuw nsw i64 %93, 1
  %95 = mul i64 %94, %28
  br i1 %29, label %143, label %96

96:                                               ; preds = %90
  %97 = add i64 %92, 1
  %98 = mul i64 %97, %11
  %99 = add i64 %98, %62
  br label %100

100:                                              ; preds = %96, %135
  %101 = phi float [ 0.000000e+00, %96 ], [ %138, %135 ]
  %102 = phi i32 [ 0, %96 ], [ %139, %135 ]
  %103 = xor i32 %102, -1
  %104 = add i32 %27, %103
  %105 = zext i32 %102 to i64
  %106 = sub i64 %99, %105
  br i1 %33, label %107, label %110

107:                                              ; preds = %100
  %108 = getelementptr inbounds float, ptr %34, i64 %106
  %109 = load float, ptr %108, align 4, !tbaa !24
  br label %119

110:                                              ; preds = %100
  %111 = getelementptr inbounds i16, ptr %34, i64 %106
  %112 = load i16, ptr %111, align 2, !tbaa !26
  br i1 %35, label %113, label %115

113:                                              ; preds = %110
  %114 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %112) #4, !srcloc !28
  br label %119

115:                                              ; preds = %110
  %116 = zext i16 %112 to i32
  %117 = shl nuw i32 %116, 16
  %118 = bitcast i32 %117 to float
  br label %119

119:                                              ; preds = %115, %113, %107
  %120 = phi float [ %109, %107 ], [ %114, %113 ], [ %118, %115 ]
  %121 = zext i32 %104 to i64
  %122 = add i64 %95, %121
  br i1 %33, label %123, label %126

123:                                              ; preds = %119
  %124 = getelementptr inbounds float, ptr %38, i64 %122
  %125 = load float, ptr %124, align 4, !tbaa !24
  br label %135

126:                                              ; preds = %119
  %127 = getelementptr inbounds i16, ptr %38, i64 %122
  %128 = load i16, ptr %127, align 2, !tbaa !26
  br i1 %35, label %129, label %131

129:                                              ; preds = %126
  %130 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %128) #4, !srcloc !28
  br label %135

131:                                              ; preds = %126
  %132 = zext i16 %128 to i32
  %133 = shl nuw i32 %132, 16
  %134 = bitcast i32 %133 to float
  br label %135

135:                                              ; preds = %131, %129, %123
  %136 = phi float [ %125, %123 ], [ %130, %129 ], [ %134, %131 ]
  %137 = fmul float %120, %136
  %138 = fadd float %101, %137
  %139 = add nuw i32 %102, 1
  %140 = icmp ult i32 %139, %27
  %141 = icmp ult i32 %102, %63
  %142 = and i1 %140, %141
  br i1 %142, label %100, label %143, !llvm.loop !29

143:                                              ; preds = %135, %90
  %144 = phi float [ 0.000000e+00, %90 ], [ %138, %135 ]
  %145 = add nuw nsw i64 %93, 2
  %146 = mul i64 %145, %28
  br i1 %29, label %194, label %147

147:                                              ; preds = %143
  %148 = add i64 %92, 2
  %149 = mul i64 %148, %11
  %150 = add i64 %149, %62
  br label %151

151:                                              ; preds = %147, %186
  %152 = phi float [ 0.000000e+00, %147 ], [ %189, %186 ]
  %153 = phi i32 [ 0, %147 ], [ %190, %186 ]
  %154 = xor i32 %153, -1
  %155 = add i32 %27, %154
  %156 = zext i32 %153 to i64
  %157 = sub i64 %150, %156
  br i1 %33, label %158, label %161

158:                                              ; preds = %151
  %159 = getelementptr inbounds float, ptr %34, i64 %157
  %160 = load float, ptr %159, align 4, !tbaa !24
  br label %170

161:                                              ; preds = %151
  %162 = getelementptr inbounds i16, ptr %34, i64 %157
  %163 = load i16, ptr %162, align 2, !tbaa !26
  br i1 %35, label %164, label %166

164:                                              ; preds = %161
  %165 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %163) #4, !srcloc !28
  br label %170

166:                                              ; preds = %161
  %167 = zext i16 %163 to i32
  %168 = shl nuw i32 %167, 16
  %169 = bitcast i32 %168 to float
  br label %170

170:                                              ; preds = %166, %164, %158
  %171 = phi float [ %160, %158 ], [ %165, %164 ], [ %169, %166 ]
  %172 = zext i32 %155 to i64
  %173 = add i64 %146, %172
  br i1 %33, label %174, label %177

174:                                              ; preds = %170
  %175 = getelementptr inbounds float, ptr %38, i64 %173
  %176 = load float, ptr %175, align 4, !tbaa !24
  br label %186

177:                                              ; preds = %170
  %178 = getelementptr inbounds i16, ptr %38, i64 %173
  %179 = load i16, ptr %178, align 2, !tbaa !26
  br i1 %35, label %180, label %182

180:                                              ; preds = %177
  %181 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %179) #4, !srcloc !28
  br label %186

182:                                              ; preds = %177
  %183 = zext i16 %179 to i32
  %184 = shl nuw i32 %183, 16
  %185 = bitcast i32 %184 to float
  br label %186

186:                                              ; preds = %182, %180, %174
  %187 = phi float [ %176, %174 ], [ %181, %180 ], [ %185, %182 ]
  %188 = fmul float %171, %187
  %189 = fadd float %152, %188
  %190 = add nuw i32 %153, 1
  %191 = icmp ult i32 %190, %27
  %192 = icmp ult i32 %153, %63
  %193 = and i1 %191, %192
  br i1 %193, label %151, label %194, !llvm.loop !29

194:                                              ; preds = %186, %143
  %195 = phi float [ 0.000000e+00, %143 ], [ %189, %186 ]
  %196 = fmul float %144, %195
  %197 = fmul float %91, %196
  %198 = fadd float %77, %197
  switch i32 %32, label %203 [
    i32 0, label %199
    i32 2, label %201
  ]

199:                                              ; preds = %194
  %200 = getelementptr inbounds float, ptr %48, i64 %56
  store float %198, ptr %200, align 4, !tbaa !24
  br label %214

201:                                              ; preds = %194
  %202 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %198) #4, !srcloc !31
  br label %211

203:                                              ; preds = %194
  %204 = bitcast float %198 to i32
  %205 = add i32 %204, 32767
  %206 = lshr i32 %204, 16
  %207 = and i32 %206, 1
  %208 = add i32 %205, %207
  %209 = lshr i32 %208, 16
  %210 = trunc nuw i32 %209 to i16
  br label %211

211:                                              ; preds = %203, %201
  %212 = phi i16 [ %202, %201 ], [ %210, %203 ]
  %213 = getelementptr inbounds i16, ptr %48, i64 %56
  store i16 %212, ptr %213, align 2, !tbaa !26
  br label %214

214:                                              ; preds = %199, %211
  %215 = mul i64 %93, %28
  br i1 %29, label %262, label %216

216:                                              ; preds = %214
  %217 = mul i64 %92, %11
  %218 = add i64 %217, %62
  br label %219

219:                                              ; preds = %216, %254
  %220 = phi float [ 0.000000e+00, %216 ], [ %257, %254 ]
  %221 = phi i32 [ 0, %216 ], [ %258, %254 ]
  %222 = xor i32 %221, -1
  %223 = add i32 %27, %222
  %224 = zext i32 %221 to i64
  %225 = sub i64 %218, %224
  br i1 %33, label %226, label %229

226:                                              ; preds = %219
  %227 = getelementptr inbounds float, ptr %34, i64 %225
  %228 = load float, ptr %227, align 4, !tbaa !24
  br label %238

229:                                              ; preds = %219
  %230 = getelementptr inbounds i16, ptr %34, i64 %225
  %231 = load i16, ptr %230, align 2, !tbaa !26
  br i1 %35, label %232, label %234

232:                                              ; preds = %229
  %233 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %231) #4, !srcloc !28
  br label %238

234:                                              ; preds = %229
  %235 = zext i16 %231 to i32
  %236 = shl nuw i32 %235, 16
  %237 = bitcast i32 %236 to float
  br label %238

238:                                              ; preds = %234, %232, %226
  %239 = phi float [ %228, %226 ], [ %233, %232 ], [ %237, %234 ]
  %240 = zext i32 %223 to i64
  %241 = add i64 %215, %240
  br i1 %33, label %242, label %245

242:                                              ; preds = %238
  %243 = getelementptr inbounds float, ptr %38, i64 %241
  %244 = load float, ptr %243, align 4, !tbaa !24
  br label %254

245:                                              ; preds = %238
  %246 = getelementptr inbounds i16, ptr %38, i64 %241
  %247 = load i16, ptr %246, align 2, !tbaa !26
  br i1 %35, label %248, label %250

248:                                              ; preds = %245
  %249 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %247) #4, !srcloc !28
  br label %254

250:                                              ; preds = %245
  %251 = zext i16 %247 to i32
  %252 = shl nuw i32 %251, 16
  %253 = bitcast i32 %252 to float
  br label %254

254:                                              ; preds = %250, %248, %242
  %255 = phi float [ %244, %242 ], [ %249, %248 ], [ %253, %250 ]
  %256 = fmul float %239, %255
  %257 = fadd float %220, %256
  %258 = add nuw i32 %221, 1
  %259 = icmp ult i32 %258, %27
  %260 = icmp ult i32 %221, %63
  %261 = and i1 %259, %260
  br i1 %261, label %219, label %262, !llvm.loop !29

262:                                              ; preds = %254, %214
  %263 = phi float [ 0.000000e+00, %214 ], [ %257, %254 ]
  %264 = fmul float %198, %263
  switch i32 %32, label %269 [
    i32 0, label %265
    i32 2, label %267
  ]

265:                                              ; preds = %262
  %266 = getelementptr inbounds float, ptr %51, i64 %56
  store float %264, ptr %266, align 4, !tbaa !24
  br label %280

267:                                              ; preds = %262
  %268 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %264) #4, !srcloc !31
  br label %277

269:                                              ; preds = %262
  %270 = bitcast float %264 to i32
  %271 = add i32 %270, 32767
  %272 = lshr i32 %270, 16
  %273 = and i32 %272, 1
  %274 = add i32 %271, %273
  %275 = lshr i32 %274, 16
  %276 = trunc nuw i32 %275 to i16
  br label %277

277:                                              ; preds = %269, %267
  %278 = phi i16 [ %268, %267 ], [ %276, %269 ]
  %279 = getelementptr inbounds i16, ptr %51, i64 %56
  store i16 %278, ptr %279, align 2, !tbaa !26
  br label %280

280:                                              ; preds = %265, %277
  %281 = add i64 %56, %54
  %282 = icmp ult i64 %281, %12
  br i1 %282, label %55, label %408, !llvm.loop !32

283:                                              ; preds = %64, %400
  %284 = phi i32 [ 0, %64 ], [ %404, %400 ]
  %285 = phi float [ 0.000000e+00, %64 ], [ %403, %400 ]
  %286 = xor i32 %284, -1
  %287 = add i32 %24, %286
  %288 = sub i32 %63, %284
  br i1 %29, label %335, label %289

289:                                              ; preds = %283
  %290 = zext i32 %288 to i64
  %291 = add i64 %67, %290
  br label %292

292:                                              ; preds = %289, %327
  %293 = phi float [ 0.000000e+00, %289 ], [ %330, %327 ]
  %294 = phi i32 [ 0, %289 ], [ %331, %327 ]
  %295 = xor i32 %294, -1
  %296 = add i32 %27, %295
  %297 = zext i32 %294 to i64
  %298 = sub i64 %291, %297
  br i1 %33, label %299, label %302

299:                                              ; preds = %292
  %300 = getelementptr inbounds float, ptr %34, i64 %298
  %301 = load float, ptr %300, align 4, !tbaa !24
  br label %311

302:                                              ; preds = %292
  %303 = getelementptr inbounds i16, ptr %34, i64 %298
  %304 = load i16, ptr %303, align 2, !tbaa !26
  br i1 %35, label %305, label %307

305:                                              ; preds = %302
  %306 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %304) #4, !srcloc !28
  br label %311

307:                                              ; preds = %302
  %308 = zext i16 %304 to i32
  %309 = shl nuw i32 %308, 16
  %310 = bitcast i32 %309 to float
  br label %311

311:                                              ; preds = %307, %305, %299
  %312 = phi float [ %301, %299 ], [ %306, %305 ], [ %310, %307 ]
  %313 = zext i32 %296 to i64
  %314 = add i64 %70, %313
  br i1 %33, label %315, label %318

315:                                              ; preds = %311
  %316 = getelementptr inbounds float, ptr %38, i64 %314
  %317 = load float, ptr %316, align 4, !tbaa !24
  br label %327

318:                                              ; preds = %311
  %319 = getelementptr inbounds i16, ptr %38, i64 %314
  %320 = load i16, ptr %319, align 2, !tbaa !26
  br i1 %35, label %321, label %323

321:                                              ; preds = %318
  %322 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %320) #4, !srcloc !28
  br label %327

323:                                              ; preds = %318
  %324 = zext i16 %320 to i32
  %325 = shl nuw i32 %324, 16
  %326 = bitcast i32 %325 to float
  br label %327

327:                                              ; preds = %323, %321, %315
  %328 = phi float [ %317, %315 ], [ %322, %321 ], [ %326, %323 ]
  %329 = fmul float %312, %328
  %330 = fadd float %293, %329
  %331 = add nuw i32 %294, 1
  %332 = icmp ult i32 %331, %27
  %333 = icmp ult i32 %294, %288
  %334 = and i1 %332, %333
  br i1 %334, label %292, label %335, !llvm.loop !29

335:                                              ; preds = %327, %283
  %336 = phi float [ 0.000000e+00, %283 ], [ %330, %327 ]
  br i1 %29, label %383, label %337

337:                                              ; preds = %335
  %338 = zext i32 %288 to i64
  %339 = add i64 %72, %338
  br label %340

340:                                              ; preds = %337, %375
  %341 = phi float [ 0.000000e+00, %337 ], [ %378, %375 ]
  %342 = phi i32 [ 0, %337 ], [ %379, %375 ]
  %343 = xor i32 %342, -1
  %344 = add i32 %27, %343
  %345 = zext i32 %342 to i64
  %346 = sub i64 %339, %345
  br i1 %33, label %347, label %350

347:                                              ; preds = %340
  %348 = getelementptr inbounds float, ptr %34, i64 %346
  %349 = load float, ptr %348, align 4, !tbaa !24
  br label %359

350:                                              ; preds = %340
  %351 = getelementptr inbounds i16, ptr %34, i64 %346
  %352 = load i16, ptr %351, align 2, !tbaa !26
  br i1 %35, label %353, label %355

353:                                              ; preds = %350
  %354 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %352) #4, !srcloc !28
  br label %359

355:                                              ; preds = %350
  %356 = zext i16 %352 to i32
  %357 = shl nuw i32 %356, 16
  %358 = bitcast i32 %357 to float
  br label %359

359:                                              ; preds = %355, %353, %347
  %360 = phi float [ %349, %347 ], [ %354, %353 ], [ %358, %355 ]
  %361 = zext i32 %344 to i64
  %362 = add i64 %74, %361
  br i1 %33, label %363, label %366

363:                                              ; preds = %359
  %364 = getelementptr inbounds float, ptr %38, i64 %362
  %365 = load float, ptr %364, align 4, !tbaa !24
  br label %375

366:                                              ; preds = %359
  %367 = getelementptr inbounds i16, ptr %38, i64 %362
  %368 = load i16, ptr %367, align 2, !tbaa !26
  br i1 %35, label %369, label %371

369:                                              ; preds = %366
  %370 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %368) #4, !srcloc !28
  br label %375

371:                                              ; preds = %366
  %372 = zext i16 %368 to i32
  %373 = shl nuw i32 %372, 16
  %374 = bitcast i32 %373 to float
  br label %375

375:                                              ; preds = %371, %369, %363
  %376 = phi float [ %365, %363 ], [ %370, %369 ], [ %374, %371 ]
  %377 = fmul float %360, %376
  %378 = fadd float %341, %377
  %379 = add nuw i32 %342, 1
  %380 = icmp ult i32 %379, %27
  %381 = icmp ult i32 %342, %288
  %382 = and i1 %380, %381
  br i1 %382, label %340, label %383, !llvm.loop !29

383:                                              ; preds = %375, %335
  %384 = phi float [ 0.000000e+00, %335 ], [ %378, %375 ]
  %385 = fmul float %336, %384
  %386 = zext i32 %287 to i64
  %387 = add nuw i64 %75, %386
  br i1 %33, label %388, label %391

388:                                              ; preds = %383
  %389 = getelementptr inbounds float, ptr %42, i64 %387
  %390 = load float, ptr %389, align 4, !tbaa !24
  br label %400

391:                                              ; preds = %383
  %392 = getelementptr inbounds i16, ptr %42, i64 %387
  %393 = load i16, ptr %392, align 2, !tbaa !26
  br i1 %35, label %394, label %396

394:                                              ; preds = %391
  %395 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %393) #4, !srcloc !28
  br label %400

396:                                              ; preds = %391
  %397 = zext i16 %393 to i32
  %398 = shl nuw i32 %397, 16
  %399 = bitcast i32 %398 to float
  br label %400

400:                                              ; preds = %396, %394, %388
  %401 = phi float [ %390, %388 ], [ %395, %394 ], [ %399, %396 ]
  %402 = fmul float %385, %401
  %403 = fadd float %285, %402
  %404 = add nuw i32 %284, 1
  %405 = icmp ult i32 %404, %24
  %406 = icmp ult i32 %284, %63
  %407 = select i1 %405, i1 %406, i1 false
  br i1 %407, label %283, label %76, !llvm.loop !33

408:                                              ; preds = %280, %1
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #2

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umin.i32(i32, i32) #3

attributes #0 = { convergent mustprogress norecurse nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind memory(none) }

!nvvm.annotations = !{!0, !1, !2, !3, !4, !5, !6, !7, !8, !9, !10}
!llvm.module.flags = !{!11, !12, !13}
!llvm.ident = !{!14}

!0 = !{ptr @nvk_cudnn_b2b_causal_conv1d_forward_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_b2b_prepare_gradients_f32, !"kernel", i32 1}
!2 = !{ptr @nvk_cudnn_b2b_propagate_mixer_f32, !"kernel", i32 1}
!3 = !{ptr @nvk_cudnn_b2b_input_gradient_f32, !"kernel", i32 1}
!4 = !{ptr @nvk_cudnn_b2b_parameter_gradients_f32, !"kernel", i32 1}
!5 = !{ptr @nvk_cudnn_b2b_causal_conv1d_forward_f64_v1, !"kernel", i32 1}
!6 = !{ptr @nvk_cudnn_b2b_prepare_gradients_f64, !"kernel", i32 1}
!7 = !{ptr @nvk_cudnn_b2b_propagate_mixer_f64, !"kernel", i32 1}
!8 = !{ptr @nvk_cudnn_b2b_input_gradient_f64, !"kernel", i32 1}
!9 = !{ptr @nvk_cudnn_b2b_parameter_gradients_f64, !"kernel", i32 1}
!10 = !{ptr @nvk_cudnn_b2b_causal_conv1d_forward_16bit_v1, !"kernel", i32 1}
!11 = !{i32 1, !"wchar_size", i32 4}
!12 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!13 = !{i32 7, !"frame-pointer", i32 2}
!14 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!15 = !{!16, !20, i64 48}
!16 = !{!"_ZTS34nvk_cudnn_b2b_causal_conv1d_params", !17, i64 0, !17, i64 8, !17, i64 16, !17, i64 24, !17, i64 32, !17, i64 40, !20, i64 48, !20, i64 52, !20, i64 56, !20, i64 60, !20, i64 64, !20, i64 68}
!17 = !{!"long long", !18, i64 0}
!18 = !{!"omnipotent char", !19, i64 0}
!19 = !{!"Simple C++ TBAA"}
!20 = !{!"int", !18, i64 0}
!21 = !{!16, !20, i64 52}
!22 = !{!16, !20, i64 56}
!23 = !{!16, !20, i64 64}
!24 = !{!25, !25, i64 0}
!25 = !{!"float", !18, i64 0}
!26 = !{!27, !27, i64 0}
!27 = !{!"short", !18, i64 0}
!28 = !{i64 214}
!29 = distinct !{!29, !30}
!30 = !{!"llvm.loop.mustprogress"}
!31 = !{i64 1145}
!32 = distinct !{!32, !30}
!33 = distinct !{!33, !30}
!34 = !{!35, !17, i64 112}
!35 = !{!"_ZTS36nvk_cudnn_b2b_causal_backward_params", !16, i64 0, !17, i64 72, !17, i64 80, !17, i64 88, !17, i64 96, !17, i64 104, !17, i64 112}
!36 = !{!16, !20, i64 60}
!37 = distinct !{!37, !30}
!38 = !{!16, !17, i64 24}
!39 = !{!16, !20, i64 68}
!40 = distinct !{!40, !30}
!41 = distinct !{!41, !30}
!42 = distinct !{!42, !30}
!43 = distinct !{!43, !30}
!44 = distinct !{!44, !30}
!45 = distinct !{!45, !30}
!46 = distinct !{!46, !30}
!47 = distinct !{!47, !30}
!48 = distinct !{!48, !30}
!49 = !{!16, !17, i64 32}
!50 = !{!16, !17, i64 40}
!51 = !{!52, !52, i64 0}
!52 = !{!"double", !18, i64 0}
!53 = distinct !{!53, !30}
!54 = distinct !{!54, !30}
!55 = distinct !{!55, !30}
!56 = !{!35, !17, i64 72}
!57 = distinct !{!57, !30}
!58 = distinct !{!58, !30}
!59 = distinct !{!59, !30}
!60 = !{!35, !17, i64 80}
!61 = distinct !{!61, !30}
!62 = distinct !{!62, !30}
!63 = distinct !{!63, !30}
!64 = distinct !{!64, !30}
!65 = distinct !{!65, !30}
!66 = distinct !{!66, !30}
!67 = distinct !{!67, !30}
