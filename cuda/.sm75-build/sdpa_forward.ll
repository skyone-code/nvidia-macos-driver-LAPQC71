; ModuleID = 'sdpa_forward.cu'
source_filename = "sdpa_forward.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_sdpa_forward_params = type { [7 x i64], [7 x [4 x i64]], i64, [2 x i64], [2 x i64], [2 x i32], i32, i32, i32, i32, i32, i32, i32, [4 x i32], i32, float, i32, [2 x %struct.nvk_cudnn_sdpa_band], %struct.nvk_cudnn_sdpa_dropout }
%struct.nvk_cudnn_sdpa_band = type { [2 x %struct.nvk_cudnn_sdpa_length], i64, i32, i32 }
%struct.nvk_cudnn_sdpa_length = type { i64, i64, i32, i32 }
%struct.nvk_cudnn_sdpa_dropout = type { i64, i64, i64, [4 x i64], i32, float }
%struct.nvk_cudnn_sdpa_forward_bias_params = type { %struct.nvk_cudnn_sdpa_forward_params, %struct.nvk_cudnn_sdpa_bias_tensor }
%struct.nvk_cudnn_sdpa_bias_tensor = type { i64, [4 x i64], i32, i32 }
%struct.nvk_cudnn_sdpa_forward_sink_params = type { %struct.nvk_cudnn_sdpa_forward_bias_params, i64, i64 }

@_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_forward(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_forward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %3 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %4 = shl nuw nsw i32 %3, 7
  %5 = add nuw nsw i32 %4, %2
  %6 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %7 = getelementptr inbounds i8, ptr %0, i64 340
  %8 = load i32, ptr %7, align 4, !tbaa !8
  %9 = freeze i32 %8
  %10 = udiv i32 %6, %9
  %11 = mul i32 %10, %9
  %12 = sub i32 %6, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 328
  %14 = load i32, ptr %13, align 8, !tbaa !16
  %15 = freeze i32 %14
  %16 = udiv i32 %10, %15
  %17 = mul i32 %16, %15
  %18 = sub i32 %10, %17
  %19 = zext nneg i32 %16 to i64
  %20 = getelementptr inbounds i8, ptr %0, i64 332
  %21 = load i32, ptr %20, align 4, !tbaa !17
  %22 = udiv i32 %14, %21
  %23 = udiv i32 %18, %22
  %24 = getelementptr inbounds i8, ptr %0, i64 336
  %25 = load i32, ptr %24, align 8, !tbaa !18
  %26 = udiv i32 %14, %25
  %27 = udiv i32 %18, %26
  %28 = getelementptr inbounds i8, ptr %0, i64 288
  %29 = load i64, ptr %28, align 8, !tbaa !19
  %30 = icmp eq i64 %29, 0
  br i1 %30, label %54, label %31

31:                                               ; preds = %1
  %32 = getelementptr inbounds i8, ptr %0, i64 320
  %33 = getelementptr inbounds i8, ptr %0, i64 304
  %34 = load i32, ptr %32, align 8, !tbaa !20
  %35 = load i64, ptr %33, align 8, !tbaa !19
  %36 = mul i64 %35, %19
  %37 = icmp eq i32 %34, 4
  %38 = inttoptr i64 %29 to ptr
  br i1 %37, label %39, label %43

39:                                               ; preds = %31
  %40 = getelementptr inbounds i32, ptr %38, i64 %36
  %41 = load i32, ptr %40, align 4, !tbaa !20
  %42 = sext i32 %41 to i64
  br label %46

43:                                               ; preds = %31
  %44 = getelementptr inbounds i64, ptr %38, i64 %36
  %45 = load i64, ptr %44, align 8, !tbaa !19
  br label %46

46:                                               ; preds = %43, %39
  %47 = phi i64 [ %42, %39 ], [ %45, %43 ]
  %48 = icmp slt i64 %47, 1
  %49 = zext i32 %8 to i64
  %50 = icmp slt i64 %47, %49
  %51 = trunc i64 %47 to i32
  %52 = select i1 %50, i32 %51, i32 %8
  %53 = select i1 %48, i32 0, i32 %52
  br label %54

54:                                               ; preds = %1, %46
  %55 = phi i32 [ %53, %46 ], [ %8, %1 ]
  %56 = icmp ugt i32 %55, %12
  br i1 %56, label %57, label %89

57:                                               ; preds = %54
  %58 = getelementptr inbounds i8, ptr %0, i64 344
  %59 = load i32, ptr %58, align 8, !tbaa !21
  %60 = getelementptr inbounds i8, ptr %0, i64 296
  %61 = load i64, ptr %60, align 8, !tbaa !19
  %62 = icmp eq i64 %61, 0
  br i1 %62, label %86, label %63

63:                                               ; preds = %57
  %64 = getelementptr inbounds i8, ptr %0, i64 324
  %65 = load i32, ptr %64, align 4, !tbaa !20
  %66 = getelementptr inbounds i8, ptr %0, i64 312
  %67 = load i64, ptr %66, align 8, !tbaa !19
  %68 = mul i64 %67, %19
  %69 = icmp eq i32 %65, 4
  %70 = inttoptr i64 %61 to ptr
  br i1 %69, label %71, label %75

71:                                               ; preds = %63
  %72 = getelementptr inbounds i32, ptr %70, i64 %68
  %73 = load i32, ptr %72, align 4, !tbaa !20
  %74 = sext i32 %73 to i64
  br label %78

75:                                               ; preds = %63
  %76 = getelementptr inbounds i64, ptr %70, i64 %68
  %77 = load i64, ptr %76, align 8, !tbaa !19
  br label %78

78:                                               ; preds = %75, %71
  %79 = phi i64 [ %74, %71 ], [ %77, %75 ]
  %80 = icmp slt i64 %79, 1
  %81 = zext i32 %59 to i64
  %82 = icmp slt i64 %79, %81
  %83 = trunc i64 %79 to i32
  %84 = select i1 %82, i32 %83, i32 %59
  %85 = select i1 %80, i32 0, i32 %84
  br label %86

86:                                               ; preds = %57, %78
  %87 = phi i32 [ %85, %78 ], [ %59, %57 ]
  %88 = zext i32 %87 to i64
  br label %89

89:                                               ; preds = %86, %54
  %90 = phi i64 [ %88, %86 ], [ 0, %54 ]
  %91 = getelementptr inbounds i8, ptr %0, i64 448
  %92 = getelementptr inbounds i8, ptr %0, i64 440
  %93 = load i32, ptr %92, align 8, !tbaa !22
  %94 = icmp eq i32 %93, 0
  br i1 %94, label %177, label %95

95:                                               ; preds = %89
  %96 = getelementptr inbounds i8, ptr %0, i64 444
  %97 = load i32, ptr %96, align 4, !tbaa !24
  %98 = icmp eq i32 %97, 0
  br i1 %98, label %169, label %99

99:                                               ; preds = %95
  %100 = getelementptr inbounds i8, ptr %0, i64 384
  %101 = getelementptr inbounds i8, ptr %0, i64 408
  %102 = load i64, ptr %100, align 8, !tbaa !25
  %103 = icmp eq i64 %102, 0
  br i1 %103, label %104, label %108

104:                                              ; preds = %99
  %105 = getelementptr inbounds i8, ptr %0, i64 404
  %106 = load i32, ptr %105, align 4, !tbaa !27
  %107 = tail call i32 @llvm.umin.i32(i32 %106, i32 %8)
  br label %131

108:                                              ; preds = %99
  %109 = getelementptr inbounds i8, ptr %0, i64 400
  %110 = load i32, ptr %109, align 8, !tbaa !28
  %111 = getelementptr inbounds i8, ptr %0, i64 392
  %112 = load i64, ptr %111, align 8, !tbaa !29
  %113 = mul i64 %112, %19
  %114 = icmp eq i32 %110, 4
  %115 = inttoptr i64 %102 to ptr
  br i1 %114, label %116, label %120

116:                                              ; preds = %108
  %117 = getelementptr inbounds i32, ptr %115, i64 %113
  %118 = load i32, ptr %117, align 4, !tbaa !20
  %119 = sext i32 %118 to i64
  br label %123

120:                                              ; preds = %108
  %121 = getelementptr inbounds i64, ptr %115, i64 %113
  %122 = load i64, ptr %121, align 8, !tbaa !19
  br label %123

123:                                              ; preds = %120, %116
  %124 = phi i64 [ %119, %116 ], [ %122, %120 ]
  %125 = icmp slt i64 %124, 1
  %126 = zext i32 %8 to i64
  %127 = icmp slt i64 %124, %126
  %128 = trunc i64 %124 to i32
  %129 = select i1 %127, i32 %128, i32 %8
  %130 = select i1 %125, i32 0, i32 %129
  br label %131

131:                                              ; preds = %104, %123
  %132 = phi i32 [ %130, %123 ], [ %107, %104 ]
  %133 = zext i32 %132 to i64
  %134 = load i64, ptr %101, align 8, !tbaa !25
  %135 = getelementptr inbounds i8, ptr %0, i64 344
  %136 = load i32, ptr %135, align 8, !tbaa !21
  %137 = icmp eq i64 %134, 0
  br i1 %137, label %138, label %142

138:                                              ; preds = %131
  %139 = getelementptr inbounds i8, ptr %0, i64 428
  %140 = load i32, ptr %139, align 4, !tbaa !27
  %141 = tail call i32 @llvm.umin.i32(i32 %140, i32 %136)
  br label %165

142:                                              ; preds = %131
  %143 = getelementptr inbounds i8, ptr %0, i64 424
  %144 = load i32, ptr %143, align 8, !tbaa !28
  %145 = getelementptr inbounds i8, ptr %0, i64 416
  %146 = load i64, ptr %145, align 8, !tbaa !29
  %147 = mul i64 %146, %19
  %148 = icmp eq i32 %144, 4
  %149 = inttoptr i64 %134 to ptr
  br i1 %148, label %150, label %154

150:                                              ; preds = %142
  %151 = getelementptr inbounds i32, ptr %149, i64 %147
  %152 = load i32, ptr %151, align 4, !tbaa !20
  %153 = sext i32 %152 to i64
  br label %157

154:                                              ; preds = %142
  %155 = getelementptr inbounds i64, ptr %149, i64 %147
  %156 = load i64, ptr %155, align 8, !tbaa !19
  br label %157

157:                                              ; preds = %154, %150
  %158 = phi i64 [ %153, %150 ], [ %156, %154 ]
  %159 = icmp slt i64 %158, 1
  %160 = zext i32 %136 to i64
  %161 = icmp slt i64 %158, %160
  %162 = trunc i64 %158 to i32
  %163 = select i1 %161, i32 %162, i32 %136
  %164 = select i1 %159, i32 0, i32 %163
  br label %165

165:                                              ; preds = %138, %157
  %166 = phi i32 [ %164, %157 ], [ %141, %138 ]
  %167 = zext i32 %166 to i64
  %168 = sub nsw i64 %167, %133
  br label %169

169:                                              ; preds = %95, %165
  %170 = phi i64 [ %168, %165 ], [ 0, %95 ]
  %171 = getelementptr inbounds i8, ptr %0, i64 432
  %172 = load i64, ptr %171, align 8, !tbaa !30
  %173 = add nuw nsw i32 %12, 1
  %174 = zext nneg i32 %173 to i64
  %175 = add nsw i64 %170, %174
  %176 = sub i64 %175, %172
  br label %177

177:                                              ; preds = %169, %89
  %178 = phi i64 [ %176, %169 ], [ 0, %89 ]
  %179 = getelementptr inbounds i8, ptr %0, i64 504
  %180 = load i32, ptr %179, align 8, !tbaa !22
  %181 = icmp eq i32 %180, 0
  br i1 %181, label %263, label %182

182:                                              ; preds = %177
  %183 = getelementptr inbounds i8, ptr %0, i64 508
  %184 = load i32, ptr %183, align 4, !tbaa !24
  %185 = icmp eq i32 %184, 0
  br i1 %185, label %255, label %186

186:                                              ; preds = %182
  %187 = getelementptr inbounds i8, ptr %0, i64 472
  %188 = load i64, ptr %91, align 8, !tbaa !25
  %189 = icmp eq i64 %188, 0
  br i1 %189, label %190, label %194

190:                                              ; preds = %186
  %191 = getelementptr inbounds i8, ptr %0, i64 468
  %192 = load i32, ptr %191, align 4, !tbaa !27
  %193 = tail call i32 @llvm.umin.i32(i32 %192, i32 %8)
  br label %217

194:                                              ; preds = %186
  %195 = getelementptr inbounds i8, ptr %0, i64 464
  %196 = load i32, ptr %195, align 8, !tbaa !28
  %197 = getelementptr inbounds i8, ptr %0, i64 456
  %198 = load i64, ptr %197, align 8, !tbaa !29
  %199 = mul i64 %198, %19
  %200 = icmp eq i32 %196, 4
  %201 = inttoptr i64 %188 to ptr
  br i1 %200, label %202, label %206

202:                                              ; preds = %194
  %203 = getelementptr inbounds i32, ptr %201, i64 %199
  %204 = load i32, ptr %203, align 4, !tbaa !20
  %205 = sext i32 %204 to i64
  br label %209

206:                                              ; preds = %194
  %207 = getelementptr inbounds i64, ptr %201, i64 %199
  %208 = load i64, ptr %207, align 8, !tbaa !19
  br label %209

209:                                              ; preds = %206, %202
  %210 = phi i64 [ %205, %202 ], [ %208, %206 ]
  %211 = icmp slt i64 %210, 1
  %212 = zext i32 %8 to i64
  %213 = icmp slt i64 %210, %212
  %214 = trunc i64 %210 to i32
  %215 = select i1 %213, i32 %214, i32 %8
  %216 = select i1 %211, i32 0, i32 %215
  br label %217

217:                                              ; preds = %190, %209
  %218 = phi i32 [ %216, %209 ], [ %193, %190 ]
  %219 = zext i32 %218 to i64
  %220 = load i64, ptr %187, align 8, !tbaa !25
  %221 = getelementptr inbounds i8, ptr %0, i64 344
  %222 = load i32, ptr %221, align 8, !tbaa !21
  %223 = icmp eq i64 %220, 0
  br i1 %223, label %224, label %228

224:                                              ; preds = %217
  %225 = getelementptr inbounds i8, ptr %0, i64 492
  %226 = load i32, ptr %225, align 4, !tbaa !27
  %227 = tail call i32 @llvm.umin.i32(i32 %226, i32 %222)
  br label %251

228:                                              ; preds = %217
  %229 = getelementptr inbounds i8, ptr %0, i64 488
  %230 = load i32, ptr %229, align 8, !tbaa !28
  %231 = getelementptr inbounds i8, ptr %0, i64 480
  %232 = load i64, ptr %231, align 8, !tbaa !29
  %233 = mul i64 %232, %19
  %234 = icmp eq i32 %230, 4
  %235 = inttoptr i64 %220 to ptr
  br i1 %234, label %236, label %240

236:                                              ; preds = %228
  %237 = getelementptr inbounds i32, ptr %235, i64 %233
  %238 = load i32, ptr %237, align 4, !tbaa !20
  %239 = sext i32 %238 to i64
  br label %243

240:                                              ; preds = %228
  %241 = getelementptr inbounds i64, ptr %235, i64 %233
  %242 = load i64, ptr %241, align 8, !tbaa !19
  br label %243

243:                                              ; preds = %240, %236
  %244 = phi i64 [ %239, %236 ], [ %242, %240 ]
  %245 = icmp slt i64 %244, 1
  %246 = zext i32 %222 to i64
  %247 = icmp slt i64 %244, %246
  %248 = trunc i64 %244 to i32
  %249 = select i1 %247, i32 %248, i32 %222
  %250 = select i1 %245, i32 0, i32 %249
  br label %251

251:                                              ; preds = %224, %243
  %252 = phi i32 [ %250, %243 ], [ %227, %224 ]
  %253 = zext i32 %252 to i64
  %254 = sub nsw i64 %253, %219
  br label %255

255:                                              ; preds = %182, %251
  %256 = phi i64 [ %254, %251 ], [ 0, %182 ]
  %257 = getelementptr inbounds i8, ptr %0, i64 496
  %258 = load i64, ptr %257, align 8, !tbaa !30
  %259 = add nuw nsw i32 %12, 1
  %260 = zext nneg i32 %259 to i64
  %261 = add nsw i64 %256, %260
  %262 = add i64 %261, %258
  br label %263

263:                                              ; preds = %177, %255
  %264 = phi i64 [ %262, %255 ], [ %90, %177 ]
  %265 = tail call i64 @llvm.smax.i64(i64 %178, i64 0)
  %266 = tail call i64 @llvm.smin.i64(i64 %264, i64 %90)
  %267 = tail call i64 @llvm.smax.i64(i64 %266, i64 0)
  %268 = getelementptr inbounds i8, ptr %0, i64 376
  %269 = load float, ptr %268, align 8, !tbaa !31
  %270 = getelementptr inbounds i8, ptr %0, i64 280
  %271 = load i64, ptr %270, align 8, !tbaa !32
  %272 = icmp eq i64 %271, 0
  br i1 %272, label %275, label %273

273:                                              ; preds = %263
  %274 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %271) #4, !srcloc !33
  br label %275

275:                                              ; preds = %263, %273
  %276 = phi float [ %274, %273 ], [ %269, %263 ]
  %277 = getelementptr inbounds i8, ptr %0, i64 512
  %278 = load i64, ptr %277, align 8, !tbaa !34
  %279 = icmp eq i64 %278, 0
  br i1 %279, label %291, label %280

280:                                              ; preds = %275
  %281 = inttoptr i64 %278 to ptr
  %282 = load i64, ptr %281, align 8, !tbaa !19
  %283 = getelementptr inbounds i8, ptr %0, i64 520
  %284 = load i64, ptr %283, align 8, !tbaa !35
  %285 = inttoptr i64 %284 to ptr
  %286 = load i64, ptr %285, align 8, !tbaa !19
  %287 = getelementptr inbounds i8, ptr %0, i64 568
  %288 = load i32, ptr %287, align 8, !tbaa !36
  %289 = getelementptr inbounds i8, ptr %0, i64 572
  %290 = load float, ptr %289, align 4, !tbaa !37
  br label %291

291:                                              ; preds = %275, %280
  %292 = phi i64 [ %286, %280 ], [ 0, %275 ]
  %293 = phi i32 [ %288, %280 ], [ 0, %275 ]
  %294 = phi float [ %290, %280 ], [ 1.000000e+00, %275 ]
  %295 = phi i64 [ %282, %280 ], [ 0, %275 ]
  %296 = zext nneg i32 %6 to i64
  %297 = icmp eq i32 %3, 0
  br i1 %297, label %298, label %472

298:                                              ; preds = %291
  %299 = getelementptr inbounds i8, ptr %0, i64 528
  %300 = load i64, ptr %299, align 8, !tbaa !38
  %301 = icmp eq i64 %300, 0
  br i1 %301, label %472, label %302

302:                                              ; preds = %298
  %303 = getelementptr inbounds i8, ptr %0, i64 344
  %304 = load i32, ptr %303, align 8, !tbaa !21
  %305 = zext i32 %304 to i64
  %306 = icmp ult i32 %2, %304
  br i1 %306, label %307, label %472

307:                                              ; preds = %302
  %308 = zext nneg i32 %2 to i64
  %309 = inttoptr i64 %300 to ptr
  %310 = getelementptr inbounds i8, ptr %0, i64 552
  %311 = load i64, ptr %310, align 8, !tbaa !19
  %312 = zext nneg i32 %12 to i64
  %313 = mul i64 %311, %312
  %314 = getelementptr inbounds i8, ptr %0, i64 544
  %315 = load i64, ptr %314, align 8, !tbaa !19
  %316 = zext nneg i32 %18 to i64
  %317 = mul i64 %315, %316
  %318 = getelementptr inbounds i8, ptr %0, i64 536
  %319 = load i64, ptr %318, align 8, !tbaa !19
  %320 = mul i64 %319, %19
  %321 = mul nuw nsw i64 %305, %296
  %322 = fcmp oeq float %294, 0.000000e+00
  %323 = icmp eq i32 %293, 0
  %324 = trunc i64 %295 to i32
  %325 = lshr i64 %295, 32
  %326 = trunc nuw i64 %325 to i32
  %327 = getelementptr inbounds i8, ptr %0, i64 560
  %328 = load i64, ptr %327, align 8
  %329 = getelementptr float, ptr %309, i64 %320
  %330 = getelementptr float, ptr %329, i64 %317
  %331 = getelementptr float, ptr %330, i64 %313
  %332 = select i1 %322, i1 true, i1 %323
  %333 = xor i1 %322, true
  %334 = add i64 %295, 2654435769
  %335 = add nuw nsw i64 %325, 3144134277
  %336 = and i64 %295, 4294967295
  %337 = add i64 %295, 1013904242
  %338 = add nuw nsw i64 %325, 1993301258
  %339 = and i64 %334, 4294967295
  %340 = add i64 %295, 3668340011
  %341 = add nuw nsw i64 %325, 842468239
  %342 = add i64 %295, 2027808484
  %343 = add nuw nsw i64 %325, 3986602516
  %344 = add i64 %295, 387276957
  %345 = add nuw nsw i64 %325, 2835769497
  %346 = add i64 %295, 3041712726
  %347 = add nuw nsw i64 %325, 1684936478
  %348 = add i64 %295, 1401181199
  %349 = add nuw nsw i64 %325, 534103459
  %350 = add i64 %295, 4055616968
  %351 = add nuw nsw i64 %325, 3678237736
  %352 = add i32 %324, -1879881855
  %353 = add i32 %326, -1767562579
  br label %354

354:                                              ; preds = %307, %465
  %355 = phi i64 [ %308, %307 ], [ %470, %465 ]
  br i1 %332, label %465, label %356

356:                                              ; preds = %354
  %357 = add i64 %355, %292
  %358 = add i64 %357, %321
  %359 = lshr i64 %358, 2
  %360 = lshr i64 %358, 34
  %361 = and i64 %359, 4294967295
  %362 = mul nuw i64 %361, 3528531795
  %363 = xor i64 %362, %295
  %364 = lshr i64 %363, 32
  %365 = xor i64 %336, %360
  %366 = mul nuw i64 %365, 3528531795
  %367 = mul nuw i64 %364, 3449720151
  %368 = lshr i64 %367, 32
  %369 = lshr i64 %366, 32
  %370 = xor i64 %369, %335
  %371 = xor i64 %370, %362
  %372 = xor i64 %339, %368
  %373 = mul nuw i64 %372, 3528531795
  %374 = and i64 %371, 4294967295
  %375 = mul nuw i64 %374, 3449720151
  %376 = lshr i64 %375, 32
  %377 = xor i64 %376, %337
  %378 = xor i64 %377, %367
  %379 = lshr i64 %373, 32
  %380 = xor i64 %379, %338
  %381 = xor i64 %380, %366
  %382 = and i64 %378, 4294967295
  %383 = mul nuw i64 %382, 3528531795
  %384 = and i64 %381, 4294967295
  %385 = mul nuw i64 %384, 3449720151
  %386 = lshr i64 %385, 32
  %387 = xor i64 %386, %340
  %388 = xor i64 %387, %375
  %389 = lshr i64 %383, 32
  %390 = xor i64 %389, %341
  %391 = xor i64 %390, %373
  %392 = and i64 %388, 4294967295
  %393 = mul nuw i64 %392, 3528531795
  %394 = and i64 %391, 4294967295
  %395 = mul nuw i64 %394, 3449720151
  %396 = lshr i64 %395, 32
  %397 = xor i64 %396, %342
  %398 = xor i64 %397, %385
  %399 = lshr i64 %393, 32
  %400 = xor i64 %399, %343
  %401 = xor i64 %400, %383
  %402 = and i64 %398, 4294967295
  %403 = mul nuw i64 %402, 3528531795
  %404 = and i64 %401, 4294967295
  %405 = mul nuw i64 %404, 3449720151
  %406 = lshr i64 %405, 32
  %407 = xor i64 %406, %344
  %408 = xor i64 %407, %395
  %409 = lshr i64 %403, 32
  %410 = xor i64 %409, %345
  %411 = xor i64 %410, %393
  %412 = and i64 %408, 4294967295
  %413 = mul nuw i64 %412, 3528531795
  %414 = and i64 %411, 4294967295
  %415 = mul nuw i64 %414, 3449720151
  %416 = lshr i64 %415, 32
  %417 = xor i64 %416, %346
  %418 = xor i64 %417, %405
  %419 = lshr i64 %413, 32
  %420 = xor i64 %419, %347
  %421 = xor i64 %420, %403
  %422 = and i64 %418, 4294967295
  %423 = mul nuw i64 %422, 3528531795
  %424 = and i64 %421, 4294967295
  %425 = mul nuw i64 %424, 3449720151
  %426 = lshr i64 %425, 32
  %427 = xor i64 %426, %348
  %428 = xor i64 %427, %415
  %429 = lshr i64 %423, 32
  %430 = xor i64 %429, %349
  %431 = xor i64 %430, %413
  %432 = and i64 %428, 4294967295
  %433 = mul nuw i64 %432, 3528531795
  %434 = and i64 %431, 4294967295
  %435 = mul nuw i64 %434, 3449720151
  %436 = lshr i64 %435, 32
  %437 = xor i64 %436, %350
  %438 = xor i64 %437, %425
  %439 = lshr i64 %433, 32
  %440 = xor i64 %439, %351
  %441 = xor i64 %440, %423
  %442 = and i64 %438, 4294967295
  %443 = mul nuw i64 %442, 3528531795
  %444 = and i64 %441, 4294967295
  %445 = mul nuw i64 %444, 3449720151
  %446 = lshr i64 %445, 32
  %447 = xor i64 %446, %435
  %448 = trunc i64 %447 to i32
  %449 = xor i32 %352, %448
  %450 = and i64 %358, 3
  switch i64 %450, label %458 [
    i64 0, label %462
    i64 1, label %451
    i64 2, label %453
    i64 3, label %460
  ]

451:                                              ; preds = %356
  %452 = trunc i64 %445 to i32
  br label %462

453:                                              ; preds = %356
  %454 = lshr i64 %443, 32
  %455 = xor i64 %433, %454
  %456 = trunc i64 %455 to i32
  %457 = xor i32 %353, %456
  br label %462

458:                                              ; preds = %356
  unreachable

459:                                              ; preds = %773
  unreachable

460:                                              ; preds = %356
  %461 = trunc i64 %443 to i32
  br label %462

462:                                              ; preds = %356, %460, %453, %451
  %463 = phi i32 [ %461, %460 ], [ %457, %453 ], [ %452, %451 ], [ %449, %356 ]
  %464 = icmp uge i32 %463, %293
  br label %465

465:                                              ; preds = %354, %462
  %466 = phi i1 [ %464, %462 ], [ %333, %354 ]
  %467 = select i1 %466, float 1.000000e+00, float 0.000000e+00
  %468 = mul i64 %328, %355
  %469 = getelementptr float, ptr %331, i64 %468
  store float %467, ptr %469, align 4, !tbaa !39
  %470 = add nuw nsw i64 %355, 128
  %471 = icmp ult i64 %470, %305
  br i1 %471, label %354, label %472, !llvm.loop !40

472:                                              ; preds = %465, %302, %291, %298
  %473 = getelementptr inbounds i8, ptr %0, i64 56
  %474 = load i64, ptr %473, align 8, !tbaa !19
  %475 = mul i64 %474, %19
  %476 = zext nneg i32 %18 to i64
  %477 = getelementptr inbounds i8, ptr %0, i64 64
  %478 = load i64, ptr %477, align 8, !tbaa !19
  %479 = mul i64 %478, %476
  %480 = add i64 %479, %475
  %481 = zext nneg i32 %12 to i64
  %482 = getelementptr inbounds i8, ptr %0, i64 72
  %483 = load i64, ptr %482, align 8, !tbaa !19
  %484 = mul i64 %483, %481
  %485 = add i64 %480, %484
  %486 = icmp sgt i64 %266, %265
  br i1 %486, label %487, label %581

487:                                              ; preds = %472
  %488 = zext nneg i32 %2 to i64
  %489 = getelementptr inbounds i8, ptr %0, i64 88
  %490 = zext nneg i32 %23 to i64
  %491 = getelementptr inbounds i8, ptr %0, i64 96
  %492 = getelementptr inbounds i8, ptr %0, i64 104
  %493 = getelementptr inbounds i8, ptr %0, i64 348
  %494 = getelementptr inbounds i8, ptr %0, i64 80
  %495 = getelementptr inbounds i8, ptr %0, i64 356
  %496 = getelementptr inbounds i8, ptr %0, i64 8
  %497 = getelementptr inbounds i8, ptr %0, i64 112
  %498 = getelementptr inbounds i8, ptr %0, i64 360
  %499 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %488
  %500 = getelementptr inbounds i8, ptr %0, i64 344
  %501 = fcmp oeq float %294, 0.000000e+00
  %502 = icmp eq i32 %293, 0
  %503 = trunc i64 %295 to i32
  %504 = lshr i64 %295, 32
  %505 = trunc nuw i64 %504 to i32
  %506 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %488
  %507 = getelementptr inbounds i8, ptr %0, i64 352
  %508 = getelementptr inbounds i8, ptr %0, i64 120
  %509 = zext nneg i32 %27 to i64
  %510 = getelementptr inbounds i8, ptr %0, i64 128
  %511 = getelementptr inbounds i8, ptr %0, i64 136
  %512 = getelementptr inbounds i8, ptr %0, i64 16
  %513 = zext nneg i32 %5 to i64
  %514 = getelementptr inbounds i8, ptr %0, i64 144
  %515 = getelementptr inbounds i8, ptr %0, i64 364
  %516 = icmp ult i32 %2, 64
  %517 = or disjoint i32 %2, 64
  %518 = zext nneg i32 %517 to i64
  %519 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %518
  %520 = icmp ult i32 %2, 32
  %521 = or disjoint i32 %2, 32
  %522 = zext nneg i32 %521 to i64
  %523 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %522
  %524 = icmp ult i32 %2, 16
  %525 = or disjoint i32 %2, 16
  %526 = zext nneg i32 %525 to i64
  %527 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %526
  %528 = icmp ult i32 %2, 8
  %529 = or disjoint i32 %2, 8
  %530 = zext nneg i32 %529 to i64
  %531 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %530
  %532 = icmp ult i32 %2, 4
  %533 = or disjoint i32 %2, 4
  %534 = zext nneg i32 %533 to i64
  %535 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %534
  %536 = icmp ult i32 %2, 2
  %537 = or disjoint i32 %2, 2
  %538 = zext nneg i32 %537 to i64
  %539 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %538
  %540 = icmp eq i32 %2, 0
  %541 = select i1 %501, i1 true, i1 %502
  %542 = xor i1 %501, true
  %543 = add i64 %295, 2654435769
  %544 = add nuw nsw i64 %504, 3144134277
  %545 = and i64 %295, 4294967295
  %546 = add i64 %295, 1013904242
  %547 = add nuw nsw i64 %504, 1993301258
  %548 = and i64 %543, 4294967295
  %549 = add i64 %295, 3668340011
  %550 = add nuw nsw i64 %504, 842468239
  %551 = add i64 %295, 2027808484
  %552 = add nuw nsw i64 %504, 3986602516
  %553 = add i64 %295, 387276957
  %554 = add nuw nsw i64 %504, 2835769497
  %555 = add i64 %295, 3041712726
  %556 = add nuw nsw i64 %504, 1684936478
  %557 = add i64 %295, 1401181199
  %558 = add nuw nsw i64 %504, 534103459
  %559 = add i64 %295, 4055616968
  %560 = add nuw nsw i64 %504, 3678237736
  %561 = add i32 %503, -1879881855
  %562 = add i32 %505, -1767562579
  %563 = or disjoint i32 %2, 64
  %564 = zext nneg i32 %563 to i64
  %565 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %564
  %566 = or disjoint i32 %2, 32
  %567 = zext nneg i32 %566 to i64
  %568 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %567
  %569 = or disjoint i32 %2, 16
  %570 = zext nneg i32 %569 to i64
  %571 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %570
  %572 = or disjoint i32 %2, 8
  %573 = zext nneg i32 %572 to i64
  %574 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %573
  %575 = or disjoint i32 %2, 4
  %576 = zext nneg i32 %575 to i64
  %577 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %576
  %578 = or disjoint i32 %2, 2
  %579 = zext nneg i32 %578 to i64
  %580 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %579
  br label %588

581:                                              ; preds = %983, %472
  %582 = phi float [ 0.000000e+00, %472 ], [ %984, %983 ]
  %583 = phi float [ 0.000000e+00, %472 ], [ %926, %983 ]
  %584 = phi float [ 0xFFF0000000000000, %472 ], [ %756, %983 ]
  %585 = getelementptr inbounds i8, ptr %0, i64 352
  %586 = load i32, ptr %585, align 8, !tbaa !42
  %587 = icmp ult i32 %5, %586
  br i1 %587, label %987, label %1038

588:                                              ; preds = %487, %983
  %589 = phi float [ 0xFFF0000000000000, %487 ], [ %756, %983 ]
  %590 = phi float [ 0.000000e+00, %487 ], [ %926, %983 ]
  %591 = phi float [ 0.000000e+00, %487 ], [ %984, %983 ]
  %592 = phi i64 [ %265, %487 ], [ %985, %983 ]
  %593 = add nuw i64 %592, %488
  %594 = icmp uge i64 %593, %267
  br i1 %594, label %662, label %595

595:                                              ; preds = %588
  %596 = load i64, ptr %489, align 8, !tbaa !19
  %597 = mul i64 %596, %19
  %598 = load i64, ptr %491, align 8, !tbaa !19
  %599 = mul i64 %598, %490
  %600 = add i64 %599, %597
  %601 = and i64 %593, 4294967295
  %602 = load i64, ptr %492, align 8, !tbaa !19
  %603 = mul i64 %602, %601
  %604 = add i64 %600, %603
  %605 = load i32, ptr %493, align 4, !tbaa !43
  %606 = icmp eq i32 %605, 0
  br i1 %606, label %620, label %607

607:                                              ; preds = %595
  %608 = load i64, ptr %0, align 8, !tbaa !19
  %609 = load i64, ptr %494, align 8, !tbaa !19
  %610 = load i32, ptr %495, align 4, !tbaa !20
  %611 = icmp eq i32 %610, 0
  %612 = inttoptr i64 %608 to ptr
  %613 = icmp eq i32 %610, 2
  %614 = load i64, ptr %496, align 8
  %615 = load i64, ptr %497, align 8
  %616 = load i32, ptr %498, align 8
  %617 = icmp eq i32 %616, 0
  %618 = inttoptr i64 %614 to ptr
  %619 = icmp eq i32 %616, 2
  br label %623

620:                                              ; preds = %657, %595
  %621 = phi float [ 0.000000e+00, %595 ], [ %659, %657 ]
  %622 = fmul float %276, %621
  br label %662

623:                                              ; preds = %607, %657
  %624 = phi float [ 0.000000e+00, %607 ], [ %659, %657 ]
  %625 = phi i32 [ 0, %607 ], [ %660, %657 ]
  %626 = zext i32 %625 to i64
  %627 = mul i64 %609, %626
  %628 = add i64 %485, %627
  br i1 %611, label %629, label %632

629:                                              ; preds = %623
  %630 = getelementptr inbounds float, ptr %612, i64 %628
  %631 = load float, ptr %630, align 4, !tbaa !39
  br label %641

632:                                              ; preds = %623
  %633 = getelementptr inbounds i16, ptr %612, i64 %628
  %634 = load i16, ptr %633, align 2, !tbaa !44
  br i1 %613, label %635, label %637

635:                                              ; preds = %632
  %636 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %634) #5, !srcloc !46
  br label %641

637:                                              ; preds = %632
  %638 = zext i16 %634 to i32
  %639 = shl nuw i32 %638, 16
  %640 = bitcast i32 %639 to float
  br label %641

641:                                              ; preds = %629, %635, %637
  %642 = phi float [ %631, %629 ], [ %636, %635 ], [ %640, %637 ]
  %643 = mul i64 %615, %626
  %644 = add i64 %604, %643
  br i1 %617, label %645, label %648

645:                                              ; preds = %641
  %646 = getelementptr inbounds float, ptr %618, i64 %644
  %647 = load float, ptr %646, align 4, !tbaa !39
  br label %657

648:                                              ; preds = %641
  %649 = getelementptr inbounds i16, ptr %618, i64 %644
  %650 = load i16, ptr %649, align 2, !tbaa !44
  br i1 %619, label %651, label %653

651:                                              ; preds = %648
  %652 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %650) #5, !srcloc !46
  br label %657

653:                                              ; preds = %648
  %654 = zext i16 %650 to i32
  %655 = shl nuw i32 %654, 16
  %656 = bitcast i32 %655 to float
  br label %657

657:                                              ; preds = %645, %651, %653
  %658 = phi float [ %647, %645 ], [ %652, %651 ], [ %656, %653 ]
  %659 = tail call float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %642, float %658, float %624) #5, !srcloc !47
  %660 = add nuw i32 %625, 1
  %661 = icmp eq i32 %660, %605
  br i1 %661, label %620, label %623, !llvm.loop !48

662:                                              ; preds = %620, %588
  %663 = phi float [ 0xFFF0000000000000, %588 ], [ %622, %620 ]
  store float %663, ptr %499, align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  br i1 %516, label %664, label %675

664:                                              ; preds = %662
  %665 = load float, ptr %499, align 4, !tbaa !39
  %666 = fcmp uno float %665, 0.000000e+00
  br i1 %666, label %673, label %667

667:                                              ; preds = %664
  %668 = load float, ptr %519, align 4, !tbaa !39
  %669 = fcmp uno float %668, 0.000000e+00
  br i1 %669, label %673, label %670

670:                                              ; preds = %667
  %671 = fcmp ogt float %665, %668
  %672 = select i1 %671, float %665, float %668
  br label %673

673:                                              ; preds = %664, %667, %670
  %674 = phi float [ %672, %670 ], [ %665, %664 ], [ %668, %667 ]
  store float %674, ptr %499, align 4, !tbaa !39
  br label %675

675:                                              ; preds = %673, %662
  tail call void @llvm.nvvm.barrier0()
  br i1 %520, label %676, label %687

676:                                              ; preds = %675
  %677 = load float, ptr %499, align 4, !tbaa !39
  %678 = fcmp uno float %677, 0.000000e+00
  br i1 %678, label %685, label %679

679:                                              ; preds = %676
  %680 = load float, ptr %523, align 4, !tbaa !39
  %681 = fcmp uno float %680, 0.000000e+00
  br i1 %681, label %685, label %682

682:                                              ; preds = %679
  %683 = fcmp ogt float %677, %680
  %684 = select i1 %683, float %677, float %680
  br label %685

685:                                              ; preds = %682, %679, %676
  %686 = phi float [ %684, %682 ], [ %677, %676 ], [ %680, %679 ]
  store float %686, ptr %499, align 4, !tbaa !39
  br label %687

687:                                              ; preds = %685, %675
  tail call void @llvm.nvvm.barrier0()
  br i1 %524, label %688, label %699

688:                                              ; preds = %687
  %689 = load float, ptr %499, align 4, !tbaa !39
  %690 = fcmp uno float %689, 0.000000e+00
  br i1 %690, label %697, label %691

691:                                              ; preds = %688
  %692 = load float, ptr %527, align 4, !tbaa !39
  %693 = fcmp uno float %692, 0.000000e+00
  br i1 %693, label %697, label %694

694:                                              ; preds = %691
  %695 = fcmp ogt float %689, %692
  %696 = select i1 %695, float %689, float %692
  br label %697

697:                                              ; preds = %694, %691, %688
  %698 = phi float [ %696, %694 ], [ %689, %688 ], [ %692, %691 ]
  store float %698, ptr %499, align 4, !tbaa !39
  br label %699

699:                                              ; preds = %697, %687
  tail call void @llvm.nvvm.barrier0()
  br i1 %528, label %700, label %711

700:                                              ; preds = %699
  %701 = load float, ptr %499, align 4, !tbaa !39
  %702 = fcmp uno float %701, 0.000000e+00
  br i1 %702, label %709, label %703

703:                                              ; preds = %700
  %704 = load float, ptr %531, align 4, !tbaa !39
  %705 = fcmp uno float %704, 0.000000e+00
  br i1 %705, label %709, label %706

706:                                              ; preds = %703
  %707 = fcmp ogt float %701, %704
  %708 = select i1 %707, float %701, float %704
  br label %709

709:                                              ; preds = %706, %703, %700
  %710 = phi float [ %708, %706 ], [ %701, %700 ], [ %704, %703 ]
  store float %710, ptr %499, align 4, !tbaa !39
  br label %711

711:                                              ; preds = %709, %699
  tail call void @llvm.nvvm.barrier0()
  br i1 %532, label %712, label %723

712:                                              ; preds = %711
  %713 = load float, ptr %499, align 4, !tbaa !39
  %714 = fcmp uno float %713, 0.000000e+00
  br i1 %714, label %721, label %715

715:                                              ; preds = %712
  %716 = load float, ptr %535, align 4, !tbaa !39
  %717 = fcmp uno float %716, 0.000000e+00
  br i1 %717, label %721, label %718

718:                                              ; preds = %715
  %719 = fcmp ogt float %713, %716
  %720 = select i1 %719, float %713, float %716
  br label %721

721:                                              ; preds = %718, %715, %712
  %722 = phi float [ %720, %718 ], [ %713, %712 ], [ %716, %715 ]
  store float %722, ptr %499, align 4, !tbaa !39
  br label %723

723:                                              ; preds = %721, %711
  tail call void @llvm.nvvm.barrier0()
  br i1 %536, label %724, label %735

724:                                              ; preds = %723
  %725 = load float, ptr %499, align 4, !tbaa !39
  %726 = fcmp uno float %725, 0.000000e+00
  br i1 %726, label %733, label %727

727:                                              ; preds = %724
  %728 = load float, ptr %539, align 4, !tbaa !39
  %729 = fcmp uno float %728, 0.000000e+00
  br i1 %729, label %733, label %730

730:                                              ; preds = %727
  %731 = fcmp ogt float %725, %728
  %732 = select i1 %731, float %725, float %728
  br label %733

733:                                              ; preds = %730, %727, %724
  %734 = phi float [ %732, %730 ], [ %725, %724 ], [ %728, %727 ]
  store float %734, ptr %499, align 4, !tbaa !39
  br label %735

735:                                              ; preds = %733, %723
  tail call void @llvm.nvvm.barrier0()
  br i1 %540, label %736, label %747

736:                                              ; preds = %735
  %737 = load float, ptr %499, align 4, !tbaa !39
  %738 = fcmp uno float %737, 0.000000e+00
  br i1 %738, label %745, label %739

739:                                              ; preds = %736
  %740 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 4), align 4, !tbaa !39
  %741 = fcmp uno float %740, 0.000000e+00
  br i1 %741, label %745, label %742

742:                                              ; preds = %739
  %743 = fcmp ogt float %737, %740
  %744 = select i1 %743, float %737, float %740
  br label %745

745:                                              ; preds = %742, %739, %736
  %746 = phi float [ %744, %742 ], [ %737, %736 ], [ %740, %739 ]
  store float %746, ptr %499, align 4, !tbaa !39
  br label %747

747:                                              ; preds = %745, %735
  tail call void @llvm.nvvm.barrier0()
  %748 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  %749 = fcmp uno float %589, 0.000000e+00
  br i1 %749, label %755, label %750

750:                                              ; preds = %747
  %751 = fcmp uno float %748, 0.000000e+00
  br i1 %751, label %755, label %752

752:                                              ; preds = %750
  %753 = fcmp ogt float %589, %748
  %754 = select i1 %753, float %589, float %748
  br label %755

755:                                              ; preds = %747, %750, %752
  %756 = phi float [ %754, %752 ], [ %589, %747 ], [ %748, %750 ]
  %757 = fcmp oeq float %756, 0xFFF0000000000000
  %758 = fcmp oeq float %590, 0.000000e+00
  br i1 %758, label %763, label %759

759:                                              ; preds = %755
  %760 = fsub float %589, %756
  %761 = fmul float %760, 0x3FF7154760000000
  %762 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %761) #5, !srcloc !49
  br label %763

763:                                              ; preds = %759, %755
  %764 = phi float [ %762, %759 ], [ 0.000000e+00, %755 ]
  %765 = or i1 %594, %757
  br i1 %765, label %770, label %766

766:                                              ; preds = %763
  %767 = fsub float %663, %756
  %768 = fmul float %767, 0x3FF7154760000000
  %769 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %768) #5, !srcloc !49
  br label %770

770:                                              ; preds = %766, %763
  %771 = phi float [ %769, %766 ], [ 0.000000e+00, %763 ]
  br i1 %594, label %887, label %772

772:                                              ; preds = %770
  br i1 %541, label %883, label %773

773:                                              ; preds = %772
  %774 = load i32, ptr %500, align 8, !tbaa !21
  %775 = zext i32 %774 to i64
  %776 = mul nuw nsw i64 %775, %296
  %777 = add i64 %593, %292
  %778 = add i64 %777, %776
  %779 = lshr i64 %778, 2
  %780 = lshr i64 %778, 34
  %781 = and i64 %779, 4294967295
  %782 = mul nuw i64 %781, 3528531795
  %783 = xor i64 %782, %295
  %784 = lshr i64 %783, 32
  %785 = xor i64 %545, %780
  %786 = mul nuw i64 %785, 3528531795
  %787 = mul nuw i64 %784, 3449720151
  %788 = lshr i64 %787, 32
  %789 = lshr i64 %786, 32
  %790 = xor i64 %789, %544
  %791 = xor i64 %790, %782
  %792 = xor i64 %548, %788
  %793 = mul nuw i64 %792, 3528531795
  %794 = and i64 %791, 4294967295
  %795 = mul nuw i64 %794, 3449720151
  %796 = lshr i64 %795, 32
  %797 = xor i64 %796, %546
  %798 = xor i64 %797, %787
  %799 = lshr i64 %793, 32
  %800 = xor i64 %799, %547
  %801 = xor i64 %800, %786
  %802 = and i64 %798, 4294967295
  %803 = mul nuw i64 %802, 3528531795
  %804 = and i64 %801, 4294967295
  %805 = mul nuw i64 %804, 3449720151
  %806 = lshr i64 %805, 32
  %807 = xor i64 %806, %549
  %808 = xor i64 %807, %795
  %809 = lshr i64 %803, 32
  %810 = xor i64 %809, %550
  %811 = xor i64 %810, %793
  %812 = and i64 %808, 4294967295
  %813 = mul nuw i64 %812, 3528531795
  %814 = and i64 %811, 4294967295
  %815 = mul nuw i64 %814, 3449720151
  %816 = lshr i64 %815, 32
  %817 = xor i64 %816, %551
  %818 = xor i64 %817, %805
  %819 = lshr i64 %813, 32
  %820 = xor i64 %819, %552
  %821 = xor i64 %820, %803
  %822 = and i64 %818, 4294967295
  %823 = mul nuw i64 %822, 3528531795
  %824 = and i64 %821, 4294967295
  %825 = mul nuw i64 %824, 3449720151
  %826 = lshr i64 %825, 32
  %827 = xor i64 %826, %553
  %828 = xor i64 %827, %815
  %829 = lshr i64 %823, 32
  %830 = xor i64 %829, %554
  %831 = xor i64 %830, %813
  %832 = and i64 %828, 4294967295
  %833 = mul nuw i64 %832, 3528531795
  %834 = and i64 %831, 4294967295
  %835 = mul nuw i64 %834, 3449720151
  %836 = lshr i64 %835, 32
  %837 = xor i64 %836, %555
  %838 = xor i64 %837, %825
  %839 = lshr i64 %833, 32
  %840 = xor i64 %839, %556
  %841 = xor i64 %840, %823
  %842 = and i64 %838, 4294967295
  %843 = mul nuw i64 %842, 3528531795
  %844 = and i64 %841, 4294967295
  %845 = mul nuw i64 %844, 3449720151
  %846 = lshr i64 %845, 32
  %847 = xor i64 %846, %557
  %848 = xor i64 %847, %835
  %849 = lshr i64 %843, 32
  %850 = xor i64 %849, %558
  %851 = xor i64 %850, %833
  %852 = and i64 %848, 4294967295
  %853 = mul nuw i64 %852, 3528531795
  %854 = and i64 %851, 4294967295
  %855 = mul nuw i64 %854, 3449720151
  %856 = lshr i64 %855, 32
  %857 = xor i64 %856, %559
  %858 = xor i64 %857, %845
  %859 = lshr i64 %853, 32
  %860 = xor i64 %859, %560
  %861 = xor i64 %860, %843
  %862 = and i64 %858, 4294967295
  %863 = mul nuw i64 %862, 3528531795
  %864 = and i64 %861, 4294967295
  %865 = mul nuw i64 %864, 3449720151
  %866 = lshr i64 %865, 32
  %867 = xor i64 %866, %855
  %868 = trunc i64 %867 to i32
  %869 = xor i32 %561, %868
  %870 = and i64 %778, 3
  switch i64 %870, label %459 [
    i64 0, label %880
    i64 1, label %871
    i64 2, label %873
    i64 3, label %878
  ]

871:                                              ; preds = %773
  %872 = trunc i64 %865 to i32
  br label %880

873:                                              ; preds = %773
  %874 = lshr i64 %863, 32
  %875 = xor i64 %853, %874
  %876 = trunc i64 %875 to i32
  %877 = xor i32 %562, %876
  br label %880

878:                                              ; preds = %773
  %879 = trunc i64 %863 to i32
  br label %880

880:                                              ; preds = %773, %878, %873, %871
  %881 = phi i32 [ %879, %878 ], [ %877, %873 ], [ %872, %871 ], [ %869, %773 ]
  %882 = icmp uge i32 %881, %293
  br label %883

883:                                              ; preds = %772, %880
  %884 = phi i1 [ %882, %880 ], [ %542, %772 ]
  %885 = fmul float %294, %771
  %886 = select i1 %884, float %885, float 0.000000e+00
  br label %887

887:                                              ; preds = %883, %770
  %888 = phi float [ 0.000000e+00, %770 ], [ %886, %883 ]
  store float %888, ptr %506, align 4, !tbaa !39
  store float %771, ptr %499, align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  br i1 %516, label %889, label %893

889:                                              ; preds = %887
  %890 = load float, ptr %499, align 4, !tbaa !39
  %891 = load float, ptr %565, align 4, !tbaa !39
  %892 = fadd float %890, %891
  store float %892, ptr %499, align 4, !tbaa !39
  br label %893

893:                                              ; preds = %889, %887
  tail call void @llvm.nvvm.barrier0()
  br i1 %520, label %894, label %898

894:                                              ; preds = %893
  %895 = load float, ptr %499, align 4, !tbaa !39
  %896 = load float, ptr %568, align 4, !tbaa !39
  %897 = fadd float %895, %896
  store float %897, ptr %499, align 4, !tbaa !39
  br label %898

898:                                              ; preds = %894, %893
  tail call void @llvm.nvvm.barrier0()
  br i1 %524, label %899, label %903

899:                                              ; preds = %898
  %900 = load float, ptr %499, align 4, !tbaa !39
  %901 = load float, ptr %571, align 4, !tbaa !39
  %902 = fadd float %900, %901
  store float %902, ptr %499, align 4, !tbaa !39
  br label %903

903:                                              ; preds = %899, %898
  tail call void @llvm.nvvm.barrier0()
  br i1 %528, label %904, label %908

904:                                              ; preds = %903
  %905 = load float, ptr %499, align 4, !tbaa !39
  %906 = load float, ptr %574, align 4, !tbaa !39
  %907 = fadd float %905, %906
  store float %907, ptr %499, align 4, !tbaa !39
  br label %908

908:                                              ; preds = %904, %903
  tail call void @llvm.nvvm.barrier0()
  br i1 %532, label %909, label %913

909:                                              ; preds = %908
  %910 = load float, ptr %499, align 4, !tbaa !39
  %911 = load float, ptr %577, align 4, !tbaa !39
  %912 = fadd float %910, %911
  store float %912, ptr %499, align 4, !tbaa !39
  br label %913

913:                                              ; preds = %909, %908
  tail call void @llvm.nvvm.barrier0()
  br i1 %536, label %914, label %918

914:                                              ; preds = %913
  %915 = load float, ptr %499, align 4, !tbaa !39
  %916 = load float, ptr %580, align 4, !tbaa !39
  %917 = fadd float %915, %916
  store float %917, ptr %499, align 4, !tbaa !39
  br label %918

918:                                              ; preds = %914, %913
  tail call void @llvm.nvvm.barrier0()
  br i1 %540, label %919, label %923

919:                                              ; preds = %918
  %920 = load float, ptr %499, align 4, !tbaa !39
  %921 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 4), align 4, !tbaa !39
  %922 = fadd float %920, %921
  store float %922, ptr %499, align 4, !tbaa !39
  br label %923

923:                                              ; preds = %919, %918
  tail call void @llvm.nvvm.barrier0()
  %924 = fmul float %590, %764
  %925 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  %926 = fadd float %924, %925
  %927 = load i32, ptr %507, align 8, !tbaa !42
  %928 = icmp ult i32 %5, %927
  br i1 %928, label %929, label %983

929:                                              ; preds = %923
  %930 = fmul float %591, %764
  %931 = load i64, ptr %277, align 8
  %932 = icmp eq i64 %931, 0
  %933 = load i64, ptr %508, align 8
  %934 = mul i64 %933, %19
  %935 = load i64, ptr %510, align 8
  %936 = mul i64 %935, %509
  %937 = add i64 %936, %934
  %938 = load i64, ptr %511, align 8
  %939 = load i64, ptr %512, align 8
  %940 = load i64, ptr %514, align 8
  %941 = mul i64 %940, %513
  %942 = load i32, ptr %515, align 4
  %943 = icmp eq i32 %942, 0
  %944 = inttoptr i64 %939 to ptr
  %945 = icmp eq i32 %942, 2
  br label %946

946:                                              ; preds = %929, %979
  %947 = phi float [ %930, %929 ], [ %980, %979 ]
  %948 = phi i32 [ 0, %929 ], [ %981, %979 ]
  %949 = zext nneg i32 %948 to i64
  %950 = add nuw nsw i64 %592, %949
  %951 = icmp sgt i64 %266, %950
  br i1 %951, label %952, label %983

952:                                              ; preds = %946
  br i1 %932, label %957, label %953

953:                                              ; preds = %952
  %954 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %949
  %955 = load float, ptr %954, align 4, !tbaa !39
  %956 = fcmp oeq float %955, 0.000000e+00
  br i1 %956, label %979, label %957

957:                                              ; preds = %952, %953
  %958 = and i64 %950, 4294967295
  %959 = mul i64 %938, %958
  %960 = add i64 %937, %959
  %961 = add i64 %960, %941
  br i1 %943, label %962, label %965

962:                                              ; preds = %957
  %963 = getelementptr inbounds float, ptr %944, i64 %961
  %964 = load float, ptr %963, align 4, !tbaa !39
  br label %974

965:                                              ; preds = %957
  %966 = getelementptr inbounds i16, ptr %944, i64 %961
  %967 = load i16, ptr %966, align 2, !tbaa !44
  br i1 %945, label %968, label %970

968:                                              ; preds = %965
  %969 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %967) #5, !srcloc !46
  br label %974

970:                                              ; preds = %965
  %971 = zext i16 %967 to i32
  %972 = shl nuw i32 %971, 16
  %973 = bitcast i32 %972 to float
  br label %974

974:                                              ; preds = %962, %968, %970
  %975 = phi float [ %964, %962 ], [ %969, %968 ], [ %973, %970 ]
  %976 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %949
  %977 = load float, ptr %976, align 4, !tbaa !39
  %978 = tail call float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %977, float %975, float %947) #5, !srcloc !50
  br label %979

979:                                              ; preds = %974, %953
  %980 = phi float [ %947, %953 ], [ %978, %974 ]
  %981 = add nuw nsw i32 %948, 1
  %982 = icmp eq i32 %981, 128
  br i1 %982, label %983, label %946, !llvm.loop !51

983:                                              ; preds = %946, %979, %923
  %984 = phi float [ %591, %923 ], [ %947, %946 ], [ %980, %979 ]
  tail call void @llvm.nvvm.barrier0()
  %985 = add nuw nsw i64 %592, 128
  %986 = icmp sgt i64 %266, %985
  br i1 %986, label %588, label %581, !llvm.loop !52

987:                                              ; preds = %581
  %988 = getelementptr inbounds i8, ptr %0, i64 152
  %989 = load i64, ptr %988, align 8, !tbaa !19
  %990 = mul i64 %989, %19
  %991 = getelementptr inbounds i8, ptr %0, i64 160
  %992 = load i64, ptr %991, align 8, !tbaa !19
  %993 = mul i64 %992, %476
  %994 = add i64 %993, %990
  %995 = getelementptr inbounds i8, ptr %0, i64 168
  %996 = load i64, ptr %995, align 8, !tbaa !19
  %997 = mul i64 %996, %481
  %998 = add i64 %994, %997
  %999 = fcmp une float %583, 0.000000e+00
  %1000 = select i1 %486, i1 %999, i1 false
  %1001 = fdiv float %582, %583
  %1002 = select i1 %1000, float %1001, float 0.000000e+00
  %1003 = getelementptr inbounds i8, ptr %0, i64 24
  %1004 = load i64, ptr %1003, align 8, !tbaa !19
  %1005 = zext nneg i32 %5 to i64
  %1006 = getelementptr inbounds i8, ptr %0, i64 176
  %1007 = load i64, ptr %1006, align 8, !tbaa !19
  %1008 = mul i64 %1007, %1005
  %1009 = add i64 %998, %1008
  %1010 = getelementptr inbounds i8, ptr %0, i64 368
  %1011 = load i32, ptr %1010, align 8, !tbaa !20
  switch i32 %1011, label %1017 [
    i32 0, label %1012
    i32 2, label %1015
  ]

1012:                                             ; preds = %987
  %1013 = inttoptr i64 %1004 to ptr
  %1014 = getelementptr inbounds float, ptr %1013, i64 %1009
  store float %1002, ptr %1014, align 4, !tbaa !39
  br label %1038

1015:                                             ; preds = %987
  %1016 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %1002) #5, !srcloc !53
  br label %1034

1017:                                             ; preds = %987
  %1018 = bitcast float %1002 to i32
  %1019 = tail call float @llvm.fabs.f32(float %1001)
  %1020 = bitcast float %1019 to i32
  %1021 = icmp ugt i32 %1020, 2139095040
  %1022 = select i1 %1000, i1 %1021, i1 false
  br i1 %1022, label %1023, label %1027

1023:                                             ; preds = %1017
  %1024 = lshr i32 %1018, 16
  %1025 = trunc nuw i32 %1024 to i16
  %1026 = or i16 %1025, 64
  br label %1034

1027:                                             ; preds = %1017
  %1028 = add i32 %1018, 32767
  %1029 = lshr i32 %1018, 16
  %1030 = and i32 %1029, 1
  %1031 = add i32 %1028, %1030
  %1032 = lshr i32 %1031, 16
  %1033 = trunc nuw i32 %1032 to i16
  br label %1034

1034:                                             ; preds = %1027, %1023, %1015
  %1035 = phi i16 [ %1016, %1015 ], [ %1026, %1023 ], [ %1033, %1027 ]
  %1036 = inttoptr i64 %1004 to ptr
  %1037 = getelementptr inbounds i16, ptr %1036, i64 %1009
  store i16 %1035, ptr %1037, align 2, !tbaa !44
  br label %1038

1038:                                             ; preds = %1034, %1012, %581
  %1039 = icmp eq i32 %5, 0
  br i1 %1039, label %1040, label %1103

1040:                                             ; preds = %1038
  %1041 = getelementptr inbounds i8, ptr %0, i64 32
  %1042 = load i64, ptr %1041, align 8, !tbaa !19
  %1043 = icmp eq i64 %1042, 0
  br i1 %1043, label %1067, label %1044

1044:                                             ; preds = %1040
  %1045 = tail call noundef float asm "lg2.approx.f32 $0, $1;", "=f,f"(float %583) #5, !srcloc !54
  %1046 = getelementptr inbounds i8, ptr %0, i64 372
  %1047 = load i32, ptr %1046, align 4, !tbaa !55
  %1048 = icmp eq i32 %1047, 0
  %1049 = fmul float %584, 0x3FF7154760000000
  %1050 = fadd float %1049, %1045
  %1051 = fmul float %1045, 0x3FE62E4300000000
  %1052 = fadd float %584, %1051
  %1053 = select i1 %1048, float %1052, float %1050
  %1054 = inttoptr i64 %1042 to ptr
  %1055 = getelementptr inbounds i8, ptr %0, i64 184
  %1056 = load i64, ptr %1055, align 8, !tbaa !19
  %1057 = mul i64 %1056, %19
  %1058 = getelementptr inbounds i8, ptr %0, i64 192
  %1059 = load i64, ptr %1058, align 8, !tbaa !19
  %1060 = mul i64 %1059, %476
  %1061 = getelementptr inbounds i8, ptr %0, i64 200
  %1062 = load i64, ptr %1061, align 8, !tbaa !19
  %1063 = mul i64 %1062, %481
  %1064 = getelementptr float, ptr %1054, i64 %1057
  %1065 = getelementptr float, ptr %1064, i64 %1060
  %1066 = getelementptr float, ptr %1065, i64 %1063
  store float %1053, ptr %1066, align 4, !tbaa !39
  br label %1067

1067:                                             ; preds = %1044, %1040
  %1068 = getelementptr inbounds i8, ptr %0, i64 40
  %1069 = load i64, ptr %1068, align 8, !tbaa !19
  %1070 = icmp eq i64 %1069, 0
  br i1 %1070, label %1085, label %1071

1071:                                             ; preds = %1067
  %1072 = inttoptr i64 %1069 to ptr
  %1073 = getelementptr inbounds i8, ptr %0, i64 216
  %1074 = load i64, ptr %1073, align 8, !tbaa !19
  %1075 = mul i64 %1074, %19
  %1076 = getelementptr inbounds i8, ptr %0, i64 224
  %1077 = load i64, ptr %1076, align 8, !tbaa !19
  %1078 = mul i64 %1077, %476
  %1079 = getelementptr inbounds i8, ptr %0, i64 232
  %1080 = load i64, ptr %1079, align 8, !tbaa !19
  %1081 = mul i64 %1080, %481
  %1082 = getelementptr float, ptr %1072, i64 %1075
  %1083 = getelementptr float, ptr %1082, i64 %1078
  %1084 = getelementptr float, ptr %1083, i64 %1081
  store float %584, ptr %1084, align 4, !tbaa !39
  br label %1085

1085:                                             ; preds = %1071, %1067
  %1086 = getelementptr inbounds i8, ptr %0, i64 48
  %1087 = load i64, ptr %1086, align 8, !tbaa !19
  %1088 = icmp eq i64 %1087, 0
  br i1 %1088, label %1103, label %1089

1089:                                             ; preds = %1085
  %1090 = inttoptr i64 %1087 to ptr
  %1091 = getelementptr inbounds i8, ptr %0, i64 248
  %1092 = load i64, ptr %1091, align 8, !tbaa !19
  %1093 = mul i64 %1092, %19
  %1094 = getelementptr inbounds i8, ptr %0, i64 256
  %1095 = load i64, ptr %1094, align 8, !tbaa !19
  %1096 = mul i64 %1095, %476
  %1097 = getelementptr inbounds i8, ptr %0, i64 264
  %1098 = load i64, ptr %1097, align 8, !tbaa !19
  %1099 = mul i64 %1098, %481
  %1100 = getelementptr float, ptr %1090, i64 %1093
  %1101 = getelementptr float, ptr %1100, i64 %1096
  %1102 = getelementptr float, ptr %1101, i64 %1099
  store float %583, ptr %1102, align 4, !tbaa !39
  br label %1103

1103:                                             ; preds = %1038, %1085, %1089
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_forward_bias_v1(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_forward_bias_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 576
  %3 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %4 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %5 = shl nuw nsw i32 %4, 7
  %6 = add nuw nsw i32 %5, %3
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = getelementptr inbounds i8, ptr %0, i64 340
  %9 = load i32, ptr %8, align 4, !tbaa !8
  %10 = freeze i32 %9
  %11 = udiv i32 %7, %10
  %12 = mul i32 %11, %10
  %13 = sub i32 %7, %12
  %14 = getelementptr inbounds i8, ptr %0, i64 328
  %15 = load i32, ptr %14, align 8, !tbaa !16
  %16 = freeze i32 %15
  %17 = udiv i32 %11, %16
  %18 = mul i32 %17, %16
  %19 = sub i32 %11, %18
  %20 = zext nneg i32 %17 to i64
  %21 = getelementptr inbounds i8, ptr %0, i64 332
  %22 = load i32, ptr %21, align 4, !tbaa !17
  %23 = udiv i32 %15, %22
  %24 = udiv i32 %19, %23
  %25 = getelementptr inbounds i8, ptr %0, i64 336
  %26 = load i32, ptr %25, align 8, !tbaa !18
  %27 = udiv i32 %15, %26
  %28 = udiv i32 %19, %27
  %29 = getelementptr inbounds i8, ptr %0, i64 288
  %30 = load i64, ptr %29, align 8, !tbaa !19
  %31 = icmp eq i64 %30, 0
  br i1 %31, label %55, label %32

32:                                               ; preds = %1
  %33 = getelementptr inbounds i8, ptr %0, i64 320
  %34 = getelementptr inbounds i8, ptr %0, i64 304
  %35 = load i32, ptr %33, align 8, !tbaa !20
  %36 = load i64, ptr %34, align 8, !tbaa !19
  %37 = mul i64 %36, %20
  %38 = icmp eq i32 %35, 4
  %39 = inttoptr i64 %30 to ptr
  br i1 %38, label %40, label %44

40:                                               ; preds = %32
  %41 = getelementptr inbounds i32, ptr %39, i64 %37
  %42 = load i32, ptr %41, align 4, !tbaa !20
  %43 = sext i32 %42 to i64
  br label %47

44:                                               ; preds = %32
  %45 = getelementptr inbounds i64, ptr %39, i64 %37
  %46 = load i64, ptr %45, align 8, !tbaa !19
  br label %47

47:                                               ; preds = %44, %40
  %48 = phi i64 [ %43, %40 ], [ %46, %44 ]
  %49 = icmp slt i64 %48, 1
  %50 = zext i32 %9 to i64
  %51 = icmp slt i64 %48, %50
  %52 = trunc i64 %48 to i32
  %53 = select i1 %51, i32 %52, i32 %9
  %54 = select i1 %49, i32 0, i32 %53
  br label %55

55:                                               ; preds = %1, %47
  %56 = phi i32 [ %54, %47 ], [ %9, %1 ]
  %57 = icmp ugt i32 %56, %13
  br i1 %57, label %58, label %90

58:                                               ; preds = %55
  %59 = getelementptr inbounds i8, ptr %0, i64 344
  %60 = load i32, ptr %59, align 8, !tbaa !21
  %61 = getelementptr inbounds i8, ptr %0, i64 296
  %62 = load i64, ptr %61, align 8, !tbaa !19
  %63 = icmp eq i64 %62, 0
  br i1 %63, label %87, label %64

64:                                               ; preds = %58
  %65 = getelementptr inbounds i8, ptr %0, i64 324
  %66 = load i32, ptr %65, align 4, !tbaa !20
  %67 = getelementptr inbounds i8, ptr %0, i64 312
  %68 = load i64, ptr %67, align 8, !tbaa !19
  %69 = mul i64 %68, %20
  %70 = icmp eq i32 %66, 4
  %71 = inttoptr i64 %62 to ptr
  br i1 %70, label %72, label %76

72:                                               ; preds = %64
  %73 = getelementptr inbounds i32, ptr %71, i64 %69
  %74 = load i32, ptr %73, align 4, !tbaa !20
  %75 = sext i32 %74 to i64
  br label %79

76:                                               ; preds = %64
  %77 = getelementptr inbounds i64, ptr %71, i64 %69
  %78 = load i64, ptr %77, align 8, !tbaa !19
  br label %79

79:                                               ; preds = %76, %72
  %80 = phi i64 [ %75, %72 ], [ %78, %76 ]
  %81 = icmp slt i64 %80, 1
  %82 = zext i32 %60 to i64
  %83 = icmp slt i64 %80, %82
  %84 = trunc i64 %80 to i32
  %85 = select i1 %83, i32 %84, i32 %60
  %86 = select i1 %81, i32 0, i32 %85
  br label %87

87:                                               ; preds = %58, %79
  %88 = phi i32 [ %86, %79 ], [ %60, %58 ]
  %89 = zext i32 %88 to i64
  br label %90

90:                                               ; preds = %87, %55
  %91 = phi i64 [ %89, %87 ], [ 0, %55 ]
  %92 = getelementptr inbounds i8, ptr %0, i64 448
  %93 = getelementptr inbounds i8, ptr %0, i64 440
  %94 = load i32, ptr %93, align 8, !tbaa !22
  %95 = icmp eq i32 %94, 0
  br i1 %95, label %178, label %96

96:                                               ; preds = %90
  %97 = getelementptr inbounds i8, ptr %0, i64 444
  %98 = load i32, ptr %97, align 4, !tbaa !24
  %99 = icmp eq i32 %98, 0
  br i1 %99, label %170, label %100

100:                                              ; preds = %96
  %101 = getelementptr inbounds i8, ptr %0, i64 384
  %102 = getelementptr inbounds i8, ptr %0, i64 408
  %103 = load i64, ptr %101, align 8, !tbaa !25
  %104 = icmp eq i64 %103, 0
  br i1 %104, label %105, label %109

105:                                              ; preds = %100
  %106 = getelementptr inbounds i8, ptr %0, i64 404
  %107 = load i32, ptr %106, align 4, !tbaa !27
  %108 = tail call i32 @llvm.umin.i32(i32 %107, i32 %9)
  br label %132

109:                                              ; preds = %100
  %110 = getelementptr inbounds i8, ptr %0, i64 400
  %111 = load i32, ptr %110, align 8, !tbaa !28
  %112 = getelementptr inbounds i8, ptr %0, i64 392
  %113 = load i64, ptr %112, align 8, !tbaa !29
  %114 = mul i64 %113, %20
  %115 = icmp eq i32 %111, 4
  %116 = inttoptr i64 %103 to ptr
  br i1 %115, label %117, label %121

117:                                              ; preds = %109
  %118 = getelementptr inbounds i32, ptr %116, i64 %114
  %119 = load i32, ptr %118, align 4, !tbaa !20
  %120 = sext i32 %119 to i64
  br label %124

121:                                              ; preds = %109
  %122 = getelementptr inbounds i64, ptr %116, i64 %114
  %123 = load i64, ptr %122, align 8, !tbaa !19
  br label %124

124:                                              ; preds = %121, %117
  %125 = phi i64 [ %120, %117 ], [ %123, %121 ]
  %126 = icmp slt i64 %125, 1
  %127 = zext i32 %9 to i64
  %128 = icmp slt i64 %125, %127
  %129 = trunc i64 %125 to i32
  %130 = select i1 %128, i32 %129, i32 %9
  %131 = select i1 %126, i32 0, i32 %130
  br label %132

132:                                              ; preds = %105, %124
  %133 = phi i32 [ %131, %124 ], [ %108, %105 ]
  %134 = zext i32 %133 to i64
  %135 = load i64, ptr %102, align 8, !tbaa !25
  %136 = getelementptr inbounds i8, ptr %0, i64 344
  %137 = load i32, ptr %136, align 8, !tbaa !21
  %138 = icmp eq i64 %135, 0
  br i1 %138, label %139, label %143

139:                                              ; preds = %132
  %140 = getelementptr inbounds i8, ptr %0, i64 428
  %141 = load i32, ptr %140, align 4, !tbaa !27
  %142 = tail call i32 @llvm.umin.i32(i32 %141, i32 %137)
  br label %166

143:                                              ; preds = %132
  %144 = getelementptr inbounds i8, ptr %0, i64 424
  %145 = load i32, ptr %144, align 8, !tbaa !28
  %146 = getelementptr inbounds i8, ptr %0, i64 416
  %147 = load i64, ptr %146, align 8, !tbaa !29
  %148 = mul i64 %147, %20
  %149 = icmp eq i32 %145, 4
  %150 = inttoptr i64 %135 to ptr
  br i1 %149, label %151, label %155

151:                                              ; preds = %143
  %152 = getelementptr inbounds i32, ptr %150, i64 %148
  %153 = load i32, ptr %152, align 4, !tbaa !20
  %154 = sext i32 %153 to i64
  br label %158

155:                                              ; preds = %143
  %156 = getelementptr inbounds i64, ptr %150, i64 %148
  %157 = load i64, ptr %156, align 8, !tbaa !19
  br label %158

158:                                              ; preds = %155, %151
  %159 = phi i64 [ %154, %151 ], [ %157, %155 ]
  %160 = icmp slt i64 %159, 1
  %161 = zext i32 %137 to i64
  %162 = icmp slt i64 %159, %161
  %163 = trunc i64 %159 to i32
  %164 = select i1 %162, i32 %163, i32 %137
  %165 = select i1 %160, i32 0, i32 %164
  br label %166

166:                                              ; preds = %139, %158
  %167 = phi i32 [ %165, %158 ], [ %142, %139 ]
  %168 = zext i32 %167 to i64
  %169 = sub nsw i64 %168, %134
  br label %170

170:                                              ; preds = %96, %166
  %171 = phi i64 [ %169, %166 ], [ 0, %96 ]
  %172 = getelementptr inbounds i8, ptr %0, i64 432
  %173 = load i64, ptr %172, align 8, !tbaa !30
  %174 = add nuw nsw i32 %13, 1
  %175 = zext nneg i32 %174 to i64
  %176 = add nsw i64 %171, %175
  %177 = sub i64 %176, %173
  br label %178

178:                                              ; preds = %170, %90
  %179 = phi i64 [ %177, %170 ], [ 0, %90 ]
  %180 = getelementptr inbounds i8, ptr %0, i64 504
  %181 = load i32, ptr %180, align 8, !tbaa !22
  %182 = icmp eq i32 %181, 0
  br i1 %182, label %264, label %183

183:                                              ; preds = %178
  %184 = getelementptr inbounds i8, ptr %0, i64 508
  %185 = load i32, ptr %184, align 4, !tbaa !24
  %186 = icmp eq i32 %185, 0
  br i1 %186, label %256, label %187

187:                                              ; preds = %183
  %188 = getelementptr inbounds i8, ptr %0, i64 472
  %189 = load i64, ptr %92, align 8, !tbaa !25
  %190 = icmp eq i64 %189, 0
  br i1 %190, label %191, label %195

191:                                              ; preds = %187
  %192 = getelementptr inbounds i8, ptr %0, i64 468
  %193 = load i32, ptr %192, align 4, !tbaa !27
  %194 = tail call i32 @llvm.umin.i32(i32 %193, i32 %9)
  br label %218

195:                                              ; preds = %187
  %196 = getelementptr inbounds i8, ptr %0, i64 464
  %197 = load i32, ptr %196, align 8, !tbaa !28
  %198 = getelementptr inbounds i8, ptr %0, i64 456
  %199 = load i64, ptr %198, align 8, !tbaa !29
  %200 = mul i64 %199, %20
  %201 = icmp eq i32 %197, 4
  %202 = inttoptr i64 %189 to ptr
  br i1 %201, label %203, label %207

203:                                              ; preds = %195
  %204 = getelementptr inbounds i32, ptr %202, i64 %200
  %205 = load i32, ptr %204, align 4, !tbaa !20
  %206 = sext i32 %205 to i64
  br label %210

207:                                              ; preds = %195
  %208 = getelementptr inbounds i64, ptr %202, i64 %200
  %209 = load i64, ptr %208, align 8, !tbaa !19
  br label %210

210:                                              ; preds = %207, %203
  %211 = phi i64 [ %206, %203 ], [ %209, %207 ]
  %212 = icmp slt i64 %211, 1
  %213 = zext i32 %9 to i64
  %214 = icmp slt i64 %211, %213
  %215 = trunc i64 %211 to i32
  %216 = select i1 %214, i32 %215, i32 %9
  %217 = select i1 %212, i32 0, i32 %216
  br label %218

218:                                              ; preds = %191, %210
  %219 = phi i32 [ %217, %210 ], [ %194, %191 ]
  %220 = zext i32 %219 to i64
  %221 = load i64, ptr %188, align 8, !tbaa !25
  %222 = getelementptr inbounds i8, ptr %0, i64 344
  %223 = load i32, ptr %222, align 8, !tbaa !21
  %224 = icmp eq i64 %221, 0
  br i1 %224, label %225, label %229

225:                                              ; preds = %218
  %226 = getelementptr inbounds i8, ptr %0, i64 492
  %227 = load i32, ptr %226, align 4, !tbaa !27
  %228 = tail call i32 @llvm.umin.i32(i32 %227, i32 %223)
  br label %252

229:                                              ; preds = %218
  %230 = getelementptr inbounds i8, ptr %0, i64 488
  %231 = load i32, ptr %230, align 8, !tbaa !28
  %232 = getelementptr inbounds i8, ptr %0, i64 480
  %233 = load i64, ptr %232, align 8, !tbaa !29
  %234 = mul i64 %233, %20
  %235 = icmp eq i32 %231, 4
  %236 = inttoptr i64 %221 to ptr
  br i1 %235, label %237, label %241

237:                                              ; preds = %229
  %238 = getelementptr inbounds i32, ptr %236, i64 %234
  %239 = load i32, ptr %238, align 4, !tbaa !20
  %240 = sext i32 %239 to i64
  br label %244

241:                                              ; preds = %229
  %242 = getelementptr inbounds i64, ptr %236, i64 %234
  %243 = load i64, ptr %242, align 8, !tbaa !19
  br label %244

244:                                              ; preds = %241, %237
  %245 = phi i64 [ %240, %237 ], [ %243, %241 ]
  %246 = icmp slt i64 %245, 1
  %247 = zext i32 %223 to i64
  %248 = icmp slt i64 %245, %247
  %249 = trunc i64 %245 to i32
  %250 = select i1 %248, i32 %249, i32 %223
  %251 = select i1 %246, i32 0, i32 %250
  br label %252

252:                                              ; preds = %225, %244
  %253 = phi i32 [ %251, %244 ], [ %228, %225 ]
  %254 = zext i32 %253 to i64
  %255 = sub nsw i64 %254, %220
  br label %256

256:                                              ; preds = %183, %252
  %257 = phi i64 [ %255, %252 ], [ 0, %183 ]
  %258 = getelementptr inbounds i8, ptr %0, i64 496
  %259 = load i64, ptr %258, align 8, !tbaa !30
  %260 = add nuw nsw i32 %13, 1
  %261 = zext nneg i32 %260 to i64
  %262 = add nsw i64 %257, %261
  %263 = add i64 %262, %259
  br label %264

264:                                              ; preds = %178, %256
  %265 = phi i64 [ %263, %256 ], [ %91, %178 ]
  %266 = tail call i64 @llvm.smax.i64(i64 %179, i64 0)
  %267 = tail call i64 @llvm.smin.i64(i64 %265, i64 %91)
  %268 = tail call i64 @llvm.smax.i64(i64 %267, i64 0)
  %269 = getelementptr inbounds i8, ptr %0, i64 376
  %270 = load float, ptr %269, align 8, !tbaa !31
  %271 = getelementptr inbounds i8, ptr %0, i64 280
  %272 = load i64, ptr %271, align 8, !tbaa !32
  %273 = icmp eq i64 %272, 0
  br i1 %273, label %276, label %274

274:                                              ; preds = %264
  %275 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %272) #4, !srcloc !33
  br label %276

276:                                              ; preds = %264, %274
  %277 = phi float [ %275, %274 ], [ %270, %264 ]
  %278 = getelementptr inbounds i8, ptr %0, i64 512
  %279 = load i64, ptr %278, align 8, !tbaa !34
  %280 = icmp eq i64 %279, 0
  br i1 %280, label %292, label %281

281:                                              ; preds = %276
  %282 = inttoptr i64 %279 to ptr
  %283 = load i64, ptr %282, align 8, !tbaa !19
  %284 = getelementptr inbounds i8, ptr %0, i64 520
  %285 = load i64, ptr %284, align 8, !tbaa !35
  %286 = inttoptr i64 %285 to ptr
  %287 = load i64, ptr %286, align 8, !tbaa !19
  %288 = getelementptr inbounds i8, ptr %0, i64 568
  %289 = load i32, ptr %288, align 8, !tbaa !36
  %290 = getelementptr inbounds i8, ptr %0, i64 572
  %291 = load float, ptr %290, align 4, !tbaa !37
  br label %292

292:                                              ; preds = %276, %281
  %293 = phi i64 [ %287, %281 ], [ 0, %276 ]
  %294 = phi i32 [ %289, %281 ], [ 0, %276 ]
  %295 = phi float [ %291, %281 ], [ 1.000000e+00, %276 ]
  %296 = phi i64 [ %283, %281 ], [ 0, %276 ]
  %297 = zext nneg i32 %7 to i64
  %298 = icmp eq i32 %4, 0
  br i1 %298, label %299, label %473

299:                                              ; preds = %292
  %300 = getelementptr inbounds i8, ptr %0, i64 528
  %301 = load i64, ptr %300, align 8, !tbaa !38
  %302 = icmp eq i64 %301, 0
  br i1 %302, label %473, label %303

303:                                              ; preds = %299
  %304 = getelementptr inbounds i8, ptr %0, i64 344
  %305 = load i32, ptr %304, align 8, !tbaa !21
  %306 = zext i32 %305 to i64
  %307 = icmp ult i32 %3, %305
  br i1 %307, label %308, label %473

308:                                              ; preds = %303
  %309 = zext nneg i32 %3 to i64
  %310 = inttoptr i64 %301 to ptr
  %311 = getelementptr inbounds i8, ptr %0, i64 552
  %312 = load i64, ptr %311, align 8, !tbaa !19
  %313 = zext nneg i32 %13 to i64
  %314 = mul i64 %312, %313
  %315 = getelementptr inbounds i8, ptr %0, i64 544
  %316 = load i64, ptr %315, align 8, !tbaa !19
  %317 = zext nneg i32 %19 to i64
  %318 = mul i64 %316, %317
  %319 = getelementptr inbounds i8, ptr %0, i64 536
  %320 = load i64, ptr %319, align 8, !tbaa !19
  %321 = mul i64 %320, %20
  %322 = mul nuw nsw i64 %306, %297
  %323 = fcmp oeq float %295, 0.000000e+00
  %324 = icmp eq i32 %294, 0
  %325 = trunc i64 %296 to i32
  %326 = lshr i64 %296, 32
  %327 = trunc nuw i64 %326 to i32
  %328 = getelementptr inbounds i8, ptr %0, i64 560
  %329 = load i64, ptr %328, align 8
  %330 = getelementptr float, ptr %310, i64 %321
  %331 = getelementptr float, ptr %330, i64 %318
  %332 = getelementptr float, ptr %331, i64 %314
  %333 = select i1 %323, i1 true, i1 %324
  %334 = xor i1 %323, true
  %335 = add i64 %296, 2654435769
  %336 = add nuw nsw i64 %326, 3144134277
  %337 = and i64 %296, 4294967295
  %338 = add i64 %296, 1013904242
  %339 = add nuw nsw i64 %326, 1993301258
  %340 = and i64 %335, 4294967295
  %341 = add i64 %296, 3668340011
  %342 = add nuw nsw i64 %326, 842468239
  %343 = add i64 %296, 2027808484
  %344 = add nuw nsw i64 %326, 3986602516
  %345 = add i64 %296, 387276957
  %346 = add nuw nsw i64 %326, 2835769497
  %347 = add i64 %296, 3041712726
  %348 = add nuw nsw i64 %326, 1684936478
  %349 = add i64 %296, 1401181199
  %350 = add nuw nsw i64 %326, 534103459
  %351 = add i64 %296, 4055616968
  %352 = add nuw nsw i64 %326, 3678237736
  %353 = add i32 %325, -1879881855
  %354 = add i32 %327, -1767562579
  br label %355

355:                                              ; preds = %308, %466
  %356 = phi i64 [ %309, %308 ], [ %471, %466 ]
  br i1 %333, label %466, label %357

357:                                              ; preds = %355
  %358 = add i64 %356, %293
  %359 = add i64 %358, %322
  %360 = lshr i64 %359, 2
  %361 = lshr i64 %359, 34
  %362 = and i64 %360, 4294967295
  %363 = mul nuw i64 %362, 3528531795
  %364 = xor i64 %363, %296
  %365 = lshr i64 %364, 32
  %366 = xor i64 %337, %361
  %367 = mul nuw i64 %366, 3528531795
  %368 = mul nuw i64 %365, 3449720151
  %369 = lshr i64 %368, 32
  %370 = lshr i64 %367, 32
  %371 = xor i64 %370, %336
  %372 = xor i64 %371, %363
  %373 = xor i64 %340, %369
  %374 = mul nuw i64 %373, 3528531795
  %375 = and i64 %372, 4294967295
  %376 = mul nuw i64 %375, 3449720151
  %377 = lshr i64 %376, 32
  %378 = xor i64 %377, %338
  %379 = xor i64 %378, %368
  %380 = lshr i64 %374, 32
  %381 = xor i64 %380, %339
  %382 = xor i64 %381, %367
  %383 = and i64 %379, 4294967295
  %384 = mul nuw i64 %383, 3528531795
  %385 = and i64 %382, 4294967295
  %386 = mul nuw i64 %385, 3449720151
  %387 = lshr i64 %386, 32
  %388 = xor i64 %387, %341
  %389 = xor i64 %388, %376
  %390 = lshr i64 %384, 32
  %391 = xor i64 %390, %342
  %392 = xor i64 %391, %374
  %393 = and i64 %389, 4294967295
  %394 = mul nuw i64 %393, 3528531795
  %395 = and i64 %392, 4294967295
  %396 = mul nuw i64 %395, 3449720151
  %397 = lshr i64 %396, 32
  %398 = xor i64 %397, %343
  %399 = xor i64 %398, %386
  %400 = lshr i64 %394, 32
  %401 = xor i64 %400, %344
  %402 = xor i64 %401, %384
  %403 = and i64 %399, 4294967295
  %404 = mul nuw i64 %403, 3528531795
  %405 = and i64 %402, 4294967295
  %406 = mul nuw i64 %405, 3449720151
  %407 = lshr i64 %406, 32
  %408 = xor i64 %407, %345
  %409 = xor i64 %408, %396
  %410 = lshr i64 %404, 32
  %411 = xor i64 %410, %346
  %412 = xor i64 %411, %394
  %413 = and i64 %409, 4294967295
  %414 = mul nuw i64 %413, 3528531795
  %415 = and i64 %412, 4294967295
  %416 = mul nuw i64 %415, 3449720151
  %417 = lshr i64 %416, 32
  %418 = xor i64 %417, %347
  %419 = xor i64 %418, %406
  %420 = lshr i64 %414, 32
  %421 = xor i64 %420, %348
  %422 = xor i64 %421, %404
  %423 = and i64 %419, 4294967295
  %424 = mul nuw i64 %423, 3528531795
  %425 = and i64 %422, 4294967295
  %426 = mul nuw i64 %425, 3449720151
  %427 = lshr i64 %426, 32
  %428 = xor i64 %427, %349
  %429 = xor i64 %428, %416
  %430 = lshr i64 %424, 32
  %431 = xor i64 %430, %350
  %432 = xor i64 %431, %414
  %433 = and i64 %429, 4294967295
  %434 = mul nuw i64 %433, 3528531795
  %435 = and i64 %432, 4294967295
  %436 = mul nuw i64 %435, 3449720151
  %437 = lshr i64 %436, 32
  %438 = xor i64 %437, %351
  %439 = xor i64 %438, %426
  %440 = lshr i64 %434, 32
  %441 = xor i64 %440, %352
  %442 = xor i64 %441, %424
  %443 = and i64 %439, 4294967295
  %444 = mul nuw i64 %443, 3528531795
  %445 = and i64 %442, 4294967295
  %446 = mul nuw i64 %445, 3449720151
  %447 = lshr i64 %446, 32
  %448 = xor i64 %447, %436
  %449 = trunc i64 %448 to i32
  %450 = xor i32 %353, %449
  %451 = and i64 %359, 3
  switch i64 %451, label %459 [
    i64 0, label %463
    i64 1, label %452
    i64 2, label %454
    i64 3, label %461
  ]

452:                                              ; preds = %357
  %453 = trunc i64 %446 to i32
  br label %463

454:                                              ; preds = %357
  %455 = lshr i64 %444, 32
  %456 = xor i64 %434, %455
  %457 = trunc i64 %456 to i32
  %458 = xor i32 %354, %457
  br label %463

459:                                              ; preds = %357
  unreachable

460:                                              ; preds = %812
  unreachable

461:                                              ; preds = %357
  %462 = trunc i64 %444 to i32
  br label %463

463:                                              ; preds = %357, %461, %454, %452
  %464 = phi i32 [ %462, %461 ], [ %458, %454 ], [ %453, %452 ], [ %450, %357 ]
  %465 = icmp uge i32 %464, %294
  br label %466

466:                                              ; preds = %355, %463
  %467 = phi i1 [ %465, %463 ], [ %334, %355 ]
  %468 = select i1 %467, float 1.000000e+00, float 0.000000e+00
  %469 = mul i64 %329, %356
  %470 = getelementptr float, ptr %332, i64 %469
  store float %468, ptr %470, align 4, !tbaa !39
  %471 = add nuw nsw i64 %356, 128
  %472 = icmp ult i64 %471, %306
  br i1 %472, label %355, label %473, !llvm.loop !40

473:                                              ; preds = %466, %303, %292, %299
  %474 = getelementptr inbounds i8, ptr %0, i64 56
  %475 = load i64, ptr %474, align 8, !tbaa !19
  %476 = mul i64 %475, %20
  %477 = zext nneg i32 %19 to i64
  %478 = getelementptr inbounds i8, ptr %0, i64 64
  %479 = load i64, ptr %478, align 8, !tbaa !19
  %480 = mul i64 %479, %477
  %481 = add i64 %480, %476
  %482 = zext nneg i32 %13 to i64
  %483 = getelementptr inbounds i8, ptr %0, i64 72
  %484 = load i64, ptr %483, align 8, !tbaa !19
  %485 = mul i64 %484, %482
  %486 = add i64 %481, %485
  %487 = icmp sgt i64 %267, %266
  br i1 %487, label %488, label %587

488:                                              ; preds = %473
  %489 = zext nneg i32 %3 to i64
  %490 = getelementptr inbounds i8, ptr %0, i64 88
  %491 = zext nneg i32 %24 to i64
  %492 = getelementptr inbounds i8, ptr %0, i64 96
  %493 = getelementptr inbounds i8, ptr %0, i64 104
  %494 = getelementptr inbounds i8, ptr %0, i64 348
  %495 = getelementptr inbounds i8, ptr %0, i64 80
  %496 = getelementptr inbounds i8, ptr %0, i64 356
  %497 = getelementptr inbounds i8, ptr %0, i64 8
  %498 = getelementptr inbounds i8, ptr %0, i64 112
  %499 = getelementptr inbounds i8, ptr %0, i64 360
  %500 = getelementptr inbounds i8, ptr %0, i64 584
  %501 = getelementptr inbounds i8, ptr %0, i64 592
  %502 = getelementptr inbounds i8, ptr %0, i64 600
  %503 = getelementptr inbounds i8, ptr %0, i64 608
  %504 = getelementptr inbounds i8, ptr %0, i64 616
  %505 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %489
  %506 = getelementptr inbounds i8, ptr %0, i64 344
  %507 = fcmp oeq float %295, 0.000000e+00
  %508 = icmp eq i32 %294, 0
  %509 = trunc i64 %296 to i32
  %510 = lshr i64 %296, 32
  %511 = trunc nuw i64 %510 to i32
  %512 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %489
  %513 = getelementptr inbounds i8, ptr %0, i64 352
  %514 = getelementptr inbounds i8, ptr %0, i64 120
  %515 = zext nneg i32 %28 to i64
  %516 = getelementptr inbounds i8, ptr %0, i64 128
  %517 = getelementptr inbounds i8, ptr %0, i64 136
  %518 = getelementptr inbounds i8, ptr %0, i64 16
  %519 = zext nneg i32 %6 to i64
  %520 = getelementptr inbounds i8, ptr %0, i64 144
  %521 = getelementptr inbounds i8, ptr %0, i64 364
  %522 = icmp ult i32 %3, 64
  %523 = or disjoint i32 %3, 64
  %524 = zext nneg i32 %523 to i64
  %525 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %524
  %526 = icmp ult i32 %3, 32
  %527 = or disjoint i32 %3, 32
  %528 = zext nneg i32 %527 to i64
  %529 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %528
  %530 = icmp ult i32 %3, 16
  %531 = or disjoint i32 %3, 16
  %532 = zext nneg i32 %531 to i64
  %533 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %532
  %534 = icmp ult i32 %3, 8
  %535 = or disjoint i32 %3, 8
  %536 = zext nneg i32 %535 to i64
  %537 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %536
  %538 = icmp ult i32 %3, 4
  %539 = or disjoint i32 %3, 4
  %540 = zext nneg i32 %539 to i64
  %541 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %540
  %542 = icmp ult i32 %3, 2
  %543 = or disjoint i32 %3, 2
  %544 = zext nneg i32 %543 to i64
  %545 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %544
  %546 = icmp eq i32 %3, 0
  %547 = select i1 %507, i1 true, i1 %508
  %548 = xor i1 %507, true
  %549 = add i64 %296, 2654435769
  %550 = add nuw nsw i64 %510, 3144134277
  %551 = and i64 %296, 4294967295
  %552 = add i64 %296, 1013904242
  %553 = add nuw nsw i64 %510, 1993301258
  %554 = and i64 %549, 4294967295
  %555 = add i64 %296, 3668340011
  %556 = add nuw nsw i64 %510, 842468239
  %557 = add i64 %296, 2027808484
  %558 = add nuw nsw i64 %510, 3986602516
  %559 = add i64 %296, 387276957
  %560 = add nuw nsw i64 %510, 2835769497
  %561 = add i64 %296, 3041712726
  %562 = add nuw nsw i64 %510, 1684936478
  %563 = add i64 %296, 1401181199
  %564 = add nuw nsw i64 %510, 534103459
  %565 = add i64 %296, 4055616968
  %566 = add nuw nsw i64 %510, 3678237736
  %567 = add i32 %509, -1879881855
  %568 = add i32 %511, -1767562579
  %569 = or disjoint i32 %3, 64
  %570 = zext nneg i32 %569 to i64
  %571 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %570
  %572 = or disjoint i32 %3, 32
  %573 = zext nneg i32 %572 to i64
  %574 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %573
  %575 = or disjoint i32 %3, 16
  %576 = zext nneg i32 %575 to i64
  %577 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %576
  %578 = or disjoint i32 %3, 8
  %579 = zext nneg i32 %578 to i64
  %580 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %579
  %581 = or disjoint i32 %3, 4
  %582 = zext nneg i32 %581 to i64
  %583 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %582
  %584 = or disjoint i32 %3, 2
  %585 = zext nneg i32 %584 to i64
  %586 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %585
  br label %594

587:                                              ; preds = %1025, %473
  %588 = phi float [ 0.000000e+00, %473 ], [ %1026, %1025 ]
  %589 = phi float [ 0.000000e+00, %473 ], [ %965, %1025 ]
  %590 = phi float [ 0xFFF0000000000000, %473 ], [ %795, %1025 ]
  %591 = getelementptr inbounds i8, ptr %0, i64 352
  %592 = load i32, ptr %591, align 8, !tbaa !42
  %593 = icmp ult i32 %6, %592
  br i1 %593, label %1029, label %1080

594:                                              ; preds = %488, %1025
  %595 = phi float [ 0xFFF0000000000000, %488 ], [ %795, %1025 ]
  %596 = phi float [ 0.000000e+00, %488 ], [ %965, %1025 ]
  %597 = phi float [ 0.000000e+00, %488 ], [ %1026, %1025 ]
  %598 = phi i64 [ %266, %488 ], [ %1027, %1025 ]
  %599 = add nuw i64 %598, %489
  %600 = icmp uge i64 %599, %268
  br i1 %600, label %701, label %601

601:                                              ; preds = %594
  %602 = load i64, ptr %490, align 8, !tbaa !19
  %603 = mul i64 %602, %20
  %604 = load i64, ptr %492, align 8, !tbaa !19
  %605 = mul i64 %604, %491
  %606 = add i64 %605, %603
  %607 = and i64 %599, 4294967295
  %608 = load i64, ptr %493, align 8, !tbaa !19
  %609 = mul i64 %608, %607
  %610 = add i64 %606, %609
  %611 = load i32, ptr %494, align 4, !tbaa !43
  %612 = icmp eq i32 %611, 0
  br i1 %612, label %626, label %613

613:                                              ; preds = %601
  %614 = load i64, ptr %0, align 8, !tbaa !19
  %615 = load i64, ptr %495, align 8, !tbaa !19
  %616 = load i32, ptr %496, align 4, !tbaa !20
  %617 = icmp eq i32 %616, 0
  %618 = inttoptr i64 %614 to ptr
  %619 = icmp eq i32 %616, 2
  %620 = load i64, ptr %497, align 8
  %621 = load i64, ptr %498, align 8
  %622 = load i32, ptr %499, align 8
  %623 = icmp eq i32 %622, 0
  %624 = inttoptr i64 %620 to ptr
  %625 = icmp eq i32 %622, 2
  br label %631

626:                                              ; preds = %665, %601
  %627 = phi float [ 0.000000e+00, %601 ], [ %667, %665 ]
  %628 = fmul float %277, %627
  %629 = load i64, ptr %2, align 8, !tbaa !56
  %630 = icmp eq i64 %629, 0
  br i1 %630, label %701, label %670

631:                                              ; preds = %613, %665
  %632 = phi float [ 0.000000e+00, %613 ], [ %667, %665 ]
  %633 = phi i32 [ 0, %613 ], [ %668, %665 ]
  %634 = zext i32 %633 to i64
  %635 = mul i64 %615, %634
  %636 = add i64 %486, %635
  br i1 %617, label %637, label %640

637:                                              ; preds = %631
  %638 = getelementptr inbounds float, ptr %618, i64 %636
  %639 = load float, ptr %638, align 4, !tbaa !39
  br label %649

640:                                              ; preds = %631
  %641 = getelementptr inbounds i16, ptr %618, i64 %636
  %642 = load i16, ptr %641, align 2, !tbaa !44
  br i1 %619, label %643, label %645

643:                                              ; preds = %640
  %644 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %642) #5, !srcloc !46
  br label %649

645:                                              ; preds = %640
  %646 = zext i16 %642 to i32
  %647 = shl nuw i32 %646, 16
  %648 = bitcast i32 %647 to float
  br label %649

649:                                              ; preds = %637, %643, %645
  %650 = phi float [ %639, %637 ], [ %644, %643 ], [ %648, %645 ]
  %651 = mul i64 %621, %634
  %652 = add i64 %610, %651
  br i1 %623, label %653, label %656

653:                                              ; preds = %649
  %654 = getelementptr inbounds float, ptr %624, i64 %652
  %655 = load float, ptr %654, align 4, !tbaa !39
  br label %665

656:                                              ; preds = %649
  %657 = getelementptr inbounds i16, ptr %624, i64 %652
  %658 = load i16, ptr %657, align 2, !tbaa !44
  br i1 %625, label %659, label %661

659:                                              ; preds = %656
  %660 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %658) #5, !srcloc !46
  br label %665

661:                                              ; preds = %656
  %662 = zext i16 %658 to i32
  %663 = shl nuw i32 %662, 16
  %664 = bitcast i32 %663 to float
  br label %665

665:                                              ; preds = %653, %659, %661
  %666 = phi float [ %655, %653 ], [ %660, %659 ], [ %664, %661 ]
  %667 = tail call float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %650, float %666, float %632) #5, !srcloc !47
  %668 = add nuw i32 %633, 1
  %669 = icmp eq i32 %668, %611
  br i1 %669, label %626, label %631, !llvm.loop !48

670:                                              ; preds = %626
  %671 = load i64, ptr %500, align 8, !tbaa !19
  %672 = mul i64 %671, %20
  %673 = load i64, ptr %501, align 8, !tbaa !19
  %674 = mul i64 %673, %477
  %675 = add i64 %674, %672
  %676 = load i64, ptr %502, align 8, !tbaa !19
  %677 = mul i64 %676, %482
  %678 = add i64 %675, %677
  %679 = load i64, ptr %503, align 8, !tbaa !19
  %680 = mul i64 %679, %599
  %681 = add i64 %678, %680
  %682 = load i32, ptr %504, align 8, !tbaa !58
  %683 = icmp eq i32 %682, 0
  %684 = inttoptr i64 %629 to ptr
  br i1 %683, label %685, label %688

685:                                              ; preds = %670
  %686 = getelementptr inbounds float, ptr %684, i64 %681
  %687 = load float, ptr %686, align 4, !tbaa !39
  br label %698

688:                                              ; preds = %670
  %689 = getelementptr inbounds i16, ptr %684, i64 %681
  %690 = load i16, ptr %689, align 2, !tbaa !44
  %691 = icmp eq i32 %682, 2
  br i1 %691, label %692, label %694

692:                                              ; preds = %688
  %693 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %690) #5, !srcloc !46
  br label %698

694:                                              ; preds = %688
  %695 = zext i16 %690 to i32
  %696 = shl nuw i32 %695, 16
  %697 = bitcast i32 %696 to float
  br label %698

698:                                              ; preds = %685, %692, %694
  %699 = phi float [ %687, %685 ], [ %693, %692 ], [ %697, %694 ]
  %700 = fadd float %628, %699
  br label %701

701:                                              ; preds = %698, %626, %594
  %702 = phi float [ 0xFFF0000000000000, %594 ], [ %700, %698 ], [ %628, %626 ]
  store float %702, ptr %505, align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  br i1 %522, label %703, label %714

703:                                              ; preds = %701
  %704 = load float, ptr %505, align 4, !tbaa !39
  %705 = fcmp uno float %704, 0.000000e+00
  br i1 %705, label %712, label %706

706:                                              ; preds = %703
  %707 = load float, ptr %525, align 4, !tbaa !39
  %708 = fcmp uno float %707, 0.000000e+00
  br i1 %708, label %712, label %709

709:                                              ; preds = %706
  %710 = fcmp ogt float %704, %707
  %711 = select i1 %710, float %704, float %707
  br label %712

712:                                              ; preds = %703, %706, %709
  %713 = phi float [ %711, %709 ], [ %704, %703 ], [ %707, %706 ]
  store float %713, ptr %505, align 4, !tbaa !39
  br label %714

714:                                              ; preds = %712, %701
  tail call void @llvm.nvvm.barrier0()
  br i1 %526, label %715, label %726

715:                                              ; preds = %714
  %716 = load float, ptr %505, align 4, !tbaa !39
  %717 = fcmp uno float %716, 0.000000e+00
  br i1 %717, label %724, label %718

718:                                              ; preds = %715
  %719 = load float, ptr %529, align 4, !tbaa !39
  %720 = fcmp uno float %719, 0.000000e+00
  br i1 %720, label %724, label %721

721:                                              ; preds = %718
  %722 = fcmp ogt float %716, %719
  %723 = select i1 %722, float %716, float %719
  br label %724

724:                                              ; preds = %721, %718, %715
  %725 = phi float [ %723, %721 ], [ %716, %715 ], [ %719, %718 ]
  store float %725, ptr %505, align 4, !tbaa !39
  br label %726

726:                                              ; preds = %724, %714
  tail call void @llvm.nvvm.barrier0()
  br i1 %530, label %727, label %738

727:                                              ; preds = %726
  %728 = load float, ptr %505, align 4, !tbaa !39
  %729 = fcmp uno float %728, 0.000000e+00
  br i1 %729, label %736, label %730

730:                                              ; preds = %727
  %731 = load float, ptr %533, align 4, !tbaa !39
  %732 = fcmp uno float %731, 0.000000e+00
  br i1 %732, label %736, label %733

733:                                              ; preds = %730
  %734 = fcmp ogt float %728, %731
  %735 = select i1 %734, float %728, float %731
  br label %736

736:                                              ; preds = %733, %730, %727
  %737 = phi float [ %735, %733 ], [ %728, %727 ], [ %731, %730 ]
  store float %737, ptr %505, align 4, !tbaa !39
  br label %738

738:                                              ; preds = %736, %726
  tail call void @llvm.nvvm.barrier0()
  br i1 %534, label %739, label %750

739:                                              ; preds = %738
  %740 = load float, ptr %505, align 4, !tbaa !39
  %741 = fcmp uno float %740, 0.000000e+00
  br i1 %741, label %748, label %742

742:                                              ; preds = %739
  %743 = load float, ptr %537, align 4, !tbaa !39
  %744 = fcmp uno float %743, 0.000000e+00
  br i1 %744, label %748, label %745

745:                                              ; preds = %742
  %746 = fcmp ogt float %740, %743
  %747 = select i1 %746, float %740, float %743
  br label %748

748:                                              ; preds = %745, %742, %739
  %749 = phi float [ %747, %745 ], [ %740, %739 ], [ %743, %742 ]
  store float %749, ptr %505, align 4, !tbaa !39
  br label %750

750:                                              ; preds = %748, %738
  tail call void @llvm.nvvm.barrier0()
  br i1 %538, label %751, label %762

751:                                              ; preds = %750
  %752 = load float, ptr %505, align 4, !tbaa !39
  %753 = fcmp uno float %752, 0.000000e+00
  br i1 %753, label %760, label %754

754:                                              ; preds = %751
  %755 = load float, ptr %541, align 4, !tbaa !39
  %756 = fcmp uno float %755, 0.000000e+00
  br i1 %756, label %760, label %757

757:                                              ; preds = %754
  %758 = fcmp ogt float %752, %755
  %759 = select i1 %758, float %752, float %755
  br label %760

760:                                              ; preds = %757, %754, %751
  %761 = phi float [ %759, %757 ], [ %752, %751 ], [ %755, %754 ]
  store float %761, ptr %505, align 4, !tbaa !39
  br label %762

762:                                              ; preds = %760, %750
  tail call void @llvm.nvvm.barrier0()
  br i1 %542, label %763, label %774

763:                                              ; preds = %762
  %764 = load float, ptr %505, align 4, !tbaa !39
  %765 = fcmp uno float %764, 0.000000e+00
  br i1 %765, label %772, label %766

766:                                              ; preds = %763
  %767 = load float, ptr %545, align 4, !tbaa !39
  %768 = fcmp uno float %767, 0.000000e+00
  br i1 %768, label %772, label %769

769:                                              ; preds = %766
  %770 = fcmp ogt float %764, %767
  %771 = select i1 %770, float %764, float %767
  br label %772

772:                                              ; preds = %769, %766, %763
  %773 = phi float [ %771, %769 ], [ %764, %763 ], [ %767, %766 ]
  store float %773, ptr %505, align 4, !tbaa !39
  br label %774

774:                                              ; preds = %772, %762
  tail call void @llvm.nvvm.barrier0()
  br i1 %546, label %775, label %786

775:                                              ; preds = %774
  %776 = load float, ptr %505, align 4, !tbaa !39
  %777 = fcmp uno float %776, 0.000000e+00
  br i1 %777, label %784, label %778

778:                                              ; preds = %775
  %779 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 4), align 4, !tbaa !39
  %780 = fcmp uno float %779, 0.000000e+00
  br i1 %780, label %784, label %781

781:                                              ; preds = %778
  %782 = fcmp ogt float %776, %779
  %783 = select i1 %782, float %776, float %779
  br label %784

784:                                              ; preds = %781, %778, %775
  %785 = phi float [ %783, %781 ], [ %776, %775 ], [ %779, %778 ]
  store float %785, ptr %505, align 4, !tbaa !39
  br label %786

786:                                              ; preds = %784, %774
  tail call void @llvm.nvvm.barrier0()
  %787 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  %788 = fcmp uno float %595, 0.000000e+00
  br i1 %788, label %794, label %789

789:                                              ; preds = %786
  %790 = fcmp uno float %787, 0.000000e+00
  br i1 %790, label %794, label %791

791:                                              ; preds = %789
  %792 = fcmp ogt float %595, %787
  %793 = select i1 %792, float %595, float %787
  br label %794

794:                                              ; preds = %786, %789, %791
  %795 = phi float [ %793, %791 ], [ %595, %786 ], [ %787, %789 ]
  %796 = fcmp oeq float %795, 0xFFF0000000000000
  %797 = fcmp oeq float %596, 0.000000e+00
  br i1 %797, label %802, label %798

798:                                              ; preds = %794
  %799 = fsub float %595, %795
  %800 = fmul float %799, 0x3FF7154760000000
  %801 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %800) #5, !srcloc !49
  br label %802

802:                                              ; preds = %798, %794
  %803 = phi float [ %801, %798 ], [ 0.000000e+00, %794 ]
  %804 = or i1 %600, %796
  br i1 %804, label %809, label %805

805:                                              ; preds = %802
  %806 = fsub float %702, %795
  %807 = fmul float %806, 0x3FF7154760000000
  %808 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %807) #5, !srcloc !49
  br label %809

809:                                              ; preds = %805, %802
  %810 = phi float [ %808, %805 ], [ 0.000000e+00, %802 ]
  br i1 %600, label %926, label %811

811:                                              ; preds = %809
  br i1 %547, label %922, label %812

812:                                              ; preds = %811
  %813 = load i32, ptr %506, align 8, !tbaa !21
  %814 = zext i32 %813 to i64
  %815 = mul nuw nsw i64 %814, %297
  %816 = add i64 %599, %293
  %817 = add i64 %816, %815
  %818 = lshr i64 %817, 2
  %819 = lshr i64 %817, 34
  %820 = and i64 %818, 4294967295
  %821 = mul nuw i64 %820, 3528531795
  %822 = xor i64 %821, %296
  %823 = lshr i64 %822, 32
  %824 = xor i64 %551, %819
  %825 = mul nuw i64 %824, 3528531795
  %826 = mul nuw i64 %823, 3449720151
  %827 = lshr i64 %826, 32
  %828 = lshr i64 %825, 32
  %829 = xor i64 %828, %550
  %830 = xor i64 %829, %821
  %831 = xor i64 %554, %827
  %832 = mul nuw i64 %831, 3528531795
  %833 = and i64 %830, 4294967295
  %834 = mul nuw i64 %833, 3449720151
  %835 = lshr i64 %834, 32
  %836 = xor i64 %835, %552
  %837 = xor i64 %836, %826
  %838 = lshr i64 %832, 32
  %839 = xor i64 %838, %553
  %840 = xor i64 %839, %825
  %841 = and i64 %837, 4294967295
  %842 = mul nuw i64 %841, 3528531795
  %843 = and i64 %840, 4294967295
  %844 = mul nuw i64 %843, 3449720151
  %845 = lshr i64 %844, 32
  %846 = xor i64 %845, %555
  %847 = xor i64 %846, %834
  %848 = lshr i64 %842, 32
  %849 = xor i64 %848, %556
  %850 = xor i64 %849, %832
  %851 = and i64 %847, 4294967295
  %852 = mul nuw i64 %851, 3528531795
  %853 = and i64 %850, 4294967295
  %854 = mul nuw i64 %853, 3449720151
  %855 = lshr i64 %854, 32
  %856 = xor i64 %855, %557
  %857 = xor i64 %856, %844
  %858 = lshr i64 %852, 32
  %859 = xor i64 %858, %558
  %860 = xor i64 %859, %842
  %861 = and i64 %857, 4294967295
  %862 = mul nuw i64 %861, 3528531795
  %863 = and i64 %860, 4294967295
  %864 = mul nuw i64 %863, 3449720151
  %865 = lshr i64 %864, 32
  %866 = xor i64 %865, %559
  %867 = xor i64 %866, %854
  %868 = lshr i64 %862, 32
  %869 = xor i64 %868, %560
  %870 = xor i64 %869, %852
  %871 = and i64 %867, 4294967295
  %872 = mul nuw i64 %871, 3528531795
  %873 = and i64 %870, 4294967295
  %874 = mul nuw i64 %873, 3449720151
  %875 = lshr i64 %874, 32
  %876 = xor i64 %875, %561
  %877 = xor i64 %876, %864
  %878 = lshr i64 %872, 32
  %879 = xor i64 %878, %562
  %880 = xor i64 %879, %862
  %881 = and i64 %877, 4294967295
  %882 = mul nuw i64 %881, 3528531795
  %883 = and i64 %880, 4294967295
  %884 = mul nuw i64 %883, 3449720151
  %885 = lshr i64 %884, 32
  %886 = xor i64 %885, %563
  %887 = xor i64 %886, %874
  %888 = lshr i64 %882, 32
  %889 = xor i64 %888, %564
  %890 = xor i64 %889, %872
  %891 = and i64 %887, 4294967295
  %892 = mul nuw i64 %891, 3528531795
  %893 = and i64 %890, 4294967295
  %894 = mul nuw i64 %893, 3449720151
  %895 = lshr i64 %894, 32
  %896 = xor i64 %895, %565
  %897 = xor i64 %896, %884
  %898 = lshr i64 %892, 32
  %899 = xor i64 %898, %566
  %900 = xor i64 %899, %882
  %901 = and i64 %897, 4294967295
  %902 = mul nuw i64 %901, 3528531795
  %903 = and i64 %900, 4294967295
  %904 = mul nuw i64 %903, 3449720151
  %905 = lshr i64 %904, 32
  %906 = xor i64 %905, %894
  %907 = trunc i64 %906 to i32
  %908 = xor i32 %567, %907
  %909 = and i64 %817, 3
  switch i64 %909, label %460 [
    i64 0, label %919
    i64 1, label %910
    i64 2, label %912
    i64 3, label %917
  ]

910:                                              ; preds = %812
  %911 = trunc i64 %904 to i32
  br label %919

912:                                              ; preds = %812
  %913 = lshr i64 %902, 32
  %914 = xor i64 %892, %913
  %915 = trunc i64 %914 to i32
  %916 = xor i32 %568, %915
  br label %919

917:                                              ; preds = %812
  %918 = trunc i64 %902 to i32
  br label %919

919:                                              ; preds = %812, %917, %912, %910
  %920 = phi i32 [ %918, %917 ], [ %916, %912 ], [ %911, %910 ], [ %908, %812 ]
  %921 = icmp uge i32 %920, %294
  br label %922

922:                                              ; preds = %811, %919
  %923 = phi i1 [ %921, %919 ], [ %548, %811 ]
  %924 = fmul float %295, %810
  %925 = select i1 %923, float %924, float 0.000000e+00
  br label %926

926:                                              ; preds = %922, %809
  %927 = phi float [ 0.000000e+00, %809 ], [ %925, %922 ]
  store float %927, ptr %512, align 4, !tbaa !39
  store float %810, ptr %505, align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  br i1 %522, label %928, label %932

928:                                              ; preds = %926
  %929 = load float, ptr %505, align 4, !tbaa !39
  %930 = load float, ptr %571, align 4, !tbaa !39
  %931 = fadd float %929, %930
  store float %931, ptr %505, align 4, !tbaa !39
  br label %932

932:                                              ; preds = %928, %926
  tail call void @llvm.nvvm.barrier0()
  br i1 %526, label %933, label %937

933:                                              ; preds = %932
  %934 = load float, ptr %505, align 4, !tbaa !39
  %935 = load float, ptr %574, align 4, !tbaa !39
  %936 = fadd float %934, %935
  store float %936, ptr %505, align 4, !tbaa !39
  br label %937

937:                                              ; preds = %933, %932
  tail call void @llvm.nvvm.barrier0()
  br i1 %530, label %938, label %942

938:                                              ; preds = %937
  %939 = load float, ptr %505, align 4, !tbaa !39
  %940 = load float, ptr %577, align 4, !tbaa !39
  %941 = fadd float %939, %940
  store float %941, ptr %505, align 4, !tbaa !39
  br label %942

942:                                              ; preds = %938, %937
  tail call void @llvm.nvvm.barrier0()
  br i1 %534, label %943, label %947

943:                                              ; preds = %942
  %944 = load float, ptr %505, align 4, !tbaa !39
  %945 = load float, ptr %580, align 4, !tbaa !39
  %946 = fadd float %944, %945
  store float %946, ptr %505, align 4, !tbaa !39
  br label %947

947:                                              ; preds = %943, %942
  tail call void @llvm.nvvm.barrier0()
  br i1 %538, label %948, label %952

948:                                              ; preds = %947
  %949 = load float, ptr %505, align 4, !tbaa !39
  %950 = load float, ptr %583, align 4, !tbaa !39
  %951 = fadd float %949, %950
  store float %951, ptr %505, align 4, !tbaa !39
  br label %952

952:                                              ; preds = %948, %947
  tail call void @llvm.nvvm.barrier0()
  br i1 %542, label %953, label %957

953:                                              ; preds = %952
  %954 = load float, ptr %505, align 4, !tbaa !39
  %955 = load float, ptr %586, align 4, !tbaa !39
  %956 = fadd float %954, %955
  store float %956, ptr %505, align 4, !tbaa !39
  br label %957

957:                                              ; preds = %953, %952
  tail call void @llvm.nvvm.barrier0()
  br i1 %546, label %958, label %962

958:                                              ; preds = %957
  %959 = load float, ptr %505, align 4, !tbaa !39
  %960 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 4), align 4, !tbaa !39
  %961 = fadd float %959, %960
  store float %961, ptr %505, align 4, !tbaa !39
  br label %962

962:                                              ; preds = %958, %957
  tail call void @llvm.nvvm.barrier0()
  %963 = fmul float %596, %803
  %964 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  %965 = fadd float %963, %964
  %966 = load i32, ptr %513, align 8, !tbaa !42
  %967 = icmp ult i32 %6, %966
  br i1 %967, label %968, label %1025

968:                                              ; preds = %962
  %969 = fmul float %597, %803
  %970 = load i64, ptr %278, align 8
  %971 = icmp eq i64 %970, 0
  %972 = load i64, ptr %2, align 8
  %973 = icmp eq i64 %972, 0
  %974 = select i1 %971, i1 %973, i1 false
  %975 = load i64, ptr %514, align 8
  %976 = mul i64 %975, %20
  %977 = load i64, ptr %516, align 8
  %978 = mul i64 %977, %515
  %979 = add i64 %978, %976
  %980 = load i64, ptr %517, align 8
  %981 = load i64, ptr %518, align 8
  %982 = load i64, ptr %520, align 8
  %983 = mul i64 %982, %519
  %984 = load i32, ptr %521, align 4
  %985 = icmp eq i32 %984, 0
  %986 = inttoptr i64 %981 to ptr
  %987 = icmp eq i32 %984, 2
  br label %988

988:                                              ; preds = %968, %1021
  %989 = phi float [ %969, %968 ], [ %1022, %1021 ]
  %990 = phi i32 [ 0, %968 ], [ %1023, %1021 ]
  %991 = zext nneg i32 %990 to i64
  %992 = add nuw nsw i64 %598, %991
  %993 = icmp sgt i64 %267, %992
  br i1 %993, label %994, label %1025

994:                                              ; preds = %988
  br i1 %974, label %999, label %995

995:                                              ; preds = %994
  %996 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %991
  %997 = load float, ptr %996, align 4, !tbaa !39
  %998 = fcmp oeq float %997, 0.000000e+00
  br i1 %998, label %1021, label %999

999:                                              ; preds = %994, %995
  %1000 = and i64 %992, 4294967295
  %1001 = mul i64 %980, %1000
  %1002 = add i64 %979, %1001
  %1003 = add i64 %1002, %983
  br i1 %985, label %1004, label %1007

1004:                                             ; preds = %999
  %1005 = getelementptr inbounds float, ptr %986, i64 %1003
  %1006 = load float, ptr %1005, align 4, !tbaa !39
  br label %1016

1007:                                             ; preds = %999
  %1008 = getelementptr inbounds i16, ptr %986, i64 %1003
  %1009 = load i16, ptr %1008, align 2, !tbaa !44
  br i1 %987, label %1010, label %1012

1010:                                             ; preds = %1007
  %1011 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %1009) #5, !srcloc !46
  br label %1016

1012:                                             ; preds = %1007
  %1013 = zext i16 %1009 to i32
  %1014 = shl nuw i32 %1013, 16
  %1015 = bitcast i32 %1014 to float
  br label %1016

1016:                                             ; preds = %1004, %1010, %1012
  %1017 = phi float [ %1006, %1004 ], [ %1011, %1010 ], [ %1015, %1012 ]
  %1018 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %991
  %1019 = load float, ptr %1018, align 4, !tbaa !39
  %1020 = tail call float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %1019, float %1017, float %989) #5, !srcloc !50
  br label %1021

1021:                                             ; preds = %1016, %995
  %1022 = phi float [ %989, %995 ], [ %1020, %1016 ]
  %1023 = add nuw nsw i32 %990, 1
  %1024 = icmp eq i32 %1023, 128
  br i1 %1024, label %1025, label %988, !llvm.loop !51

1025:                                             ; preds = %988, %1021, %962
  %1026 = phi float [ %597, %962 ], [ %989, %988 ], [ %1022, %1021 ]
  tail call void @llvm.nvvm.barrier0()
  %1027 = add nuw nsw i64 %598, 128
  %1028 = icmp sgt i64 %267, %1027
  br i1 %1028, label %594, label %587, !llvm.loop !52

1029:                                             ; preds = %587
  %1030 = getelementptr inbounds i8, ptr %0, i64 152
  %1031 = load i64, ptr %1030, align 8, !tbaa !19
  %1032 = mul i64 %1031, %20
  %1033 = getelementptr inbounds i8, ptr %0, i64 160
  %1034 = load i64, ptr %1033, align 8, !tbaa !19
  %1035 = mul i64 %1034, %477
  %1036 = add i64 %1035, %1032
  %1037 = getelementptr inbounds i8, ptr %0, i64 168
  %1038 = load i64, ptr %1037, align 8, !tbaa !19
  %1039 = mul i64 %1038, %482
  %1040 = add i64 %1036, %1039
  %1041 = fcmp une float %589, 0.000000e+00
  %1042 = select i1 %487, i1 %1041, i1 false
  %1043 = fdiv float %588, %589
  %1044 = select i1 %1042, float %1043, float 0.000000e+00
  %1045 = getelementptr inbounds i8, ptr %0, i64 24
  %1046 = load i64, ptr %1045, align 8, !tbaa !19
  %1047 = zext nneg i32 %6 to i64
  %1048 = getelementptr inbounds i8, ptr %0, i64 176
  %1049 = load i64, ptr %1048, align 8, !tbaa !19
  %1050 = mul i64 %1049, %1047
  %1051 = add i64 %1040, %1050
  %1052 = getelementptr inbounds i8, ptr %0, i64 368
  %1053 = load i32, ptr %1052, align 8, !tbaa !20
  switch i32 %1053, label %1059 [
    i32 0, label %1054
    i32 2, label %1057
  ]

1054:                                             ; preds = %1029
  %1055 = inttoptr i64 %1046 to ptr
  %1056 = getelementptr inbounds float, ptr %1055, i64 %1051
  store float %1044, ptr %1056, align 4, !tbaa !39
  br label %1080

1057:                                             ; preds = %1029
  %1058 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %1044) #5, !srcloc !53
  br label %1076

1059:                                             ; preds = %1029
  %1060 = bitcast float %1044 to i32
  %1061 = tail call float @llvm.fabs.f32(float %1043)
  %1062 = bitcast float %1061 to i32
  %1063 = icmp ugt i32 %1062, 2139095040
  %1064 = select i1 %1042, i1 %1063, i1 false
  br i1 %1064, label %1065, label %1069

1065:                                             ; preds = %1059
  %1066 = lshr i32 %1060, 16
  %1067 = trunc nuw i32 %1066 to i16
  %1068 = or i16 %1067, 64
  br label %1076

1069:                                             ; preds = %1059
  %1070 = add i32 %1060, 32767
  %1071 = lshr i32 %1060, 16
  %1072 = and i32 %1071, 1
  %1073 = add i32 %1070, %1072
  %1074 = lshr i32 %1073, 16
  %1075 = trunc nuw i32 %1074 to i16
  br label %1076

1076:                                             ; preds = %1069, %1065, %1057
  %1077 = phi i16 [ %1058, %1057 ], [ %1068, %1065 ], [ %1075, %1069 ]
  %1078 = inttoptr i64 %1046 to ptr
  %1079 = getelementptr inbounds i16, ptr %1078, i64 %1051
  store i16 %1077, ptr %1079, align 2, !tbaa !44
  br label %1080

1080:                                             ; preds = %1076, %1054, %587
  %1081 = icmp eq i32 %6, 0
  br i1 %1081, label %1082, label %1145

1082:                                             ; preds = %1080
  %1083 = getelementptr inbounds i8, ptr %0, i64 32
  %1084 = load i64, ptr %1083, align 8, !tbaa !19
  %1085 = icmp eq i64 %1084, 0
  br i1 %1085, label %1109, label %1086

1086:                                             ; preds = %1082
  %1087 = tail call noundef float asm "lg2.approx.f32 $0, $1;", "=f,f"(float %589) #5, !srcloc !54
  %1088 = getelementptr inbounds i8, ptr %0, i64 372
  %1089 = load i32, ptr %1088, align 4, !tbaa !55
  %1090 = icmp eq i32 %1089, 0
  %1091 = fmul float %590, 0x3FF7154760000000
  %1092 = fadd float %1091, %1087
  %1093 = fmul float %1087, 0x3FE62E4300000000
  %1094 = fadd float %590, %1093
  %1095 = select i1 %1090, float %1094, float %1092
  %1096 = inttoptr i64 %1084 to ptr
  %1097 = getelementptr inbounds i8, ptr %0, i64 184
  %1098 = load i64, ptr %1097, align 8, !tbaa !19
  %1099 = mul i64 %1098, %20
  %1100 = getelementptr inbounds i8, ptr %0, i64 192
  %1101 = load i64, ptr %1100, align 8, !tbaa !19
  %1102 = mul i64 %1101, %477
  %1103 = getelementptr inbounds i8, ptr %0, i64 200
  %1104 = load i64, ptr %1103, align 8, !tbaa !19
  %1105 = mul i64 %1104, %482
  %1106 = getelementptr float, ptr %1096, i64 %1099
  %1107 = getelementptr float, ptr %1106, i64 %1102
  %1108 = getelementptr float, ptr %1107, i64 %1105
  store float %1095, ptr %1108, align 4, !tbaa !39
  br label %1109

1109:                                             ; preds = %1086, %1082
  %1110 = getelementptr inbounds i8, ptr %0, i64 40
  %1111 = load i64, ptr %1110, align 8, !tbaa !19
  %1112 = icmp eq i64 %1111, 0
  br i1 %1112, label %1127, label %1113

1113:                                             ; preds = %1109
  %1114 = inttoptr i64 %1111 to ptr
  %1115 = getelementptr inbounds i8, ptr %0, i64 216
  %1116 = load i64, ptr %1115, align 8, !tbaa !19
  %1117 = mul i64 %1116, %20
  %1118 = getelementptr inbounds i8, ptr %0, i64 224
  %1119 = load i64, ptr %1118, align 8, !tbaa !19
  %1120 = mul i64 %1119, %477
  %1121 = getelementptr inbounds i8, ptr %0, i64 232
  %1122 = load i64, ptr %1121, align 8, !tbaa !19
  %1123 = mul i64 %1122, %482
  %1124 = getelementptr float, ptr %1114, i64 %1117
  %1125 = getelementptr float, ptr %1124, i64 %1120
  %1126 = getelementptr float, ptr %1125, i64 %1123
  store float %590, ptr %1126, align 4, !tbaa !39
  br label %1127

1127:                                             ; preds = %1113, %1109
  %1128 = getelementptr inbounds i8, ptr %0, i64 48
  %1129 = load i64, ptr %1128, align 8, !tbaa !19
  %1130 = icmp eq i64 %1129, 0
  br i1 %1130, label %1145, label %1131

1131:                                             ; preds = %1127
  %1132 = inttoptr i64 %1129 to ptr
  %1133 = getelementptr inbounds i8, ptr %0, i64 248
  %1134 = load i64, ptr %1133, align 8, !tbaa !19
  %1135 = mul i64 %1134, %20
  %1136 = getelementptr inbounds i8, ptr %0, i64 256
  %1137 = load i64, ptr %1136, align 8, !tbaa !19
  %1138 = mul i64 %1137, %477
  %1139 = getelementptr inbounds i8, ptr %0, i64 264
  %1140 = load i64, ptr %1139, align 8, !tbaa !19
  %1141 = mul i64 %1140, %482
  %1142 = getelementptr float, ptr %1132, i64 %1135
  %1143 = getelementptr float, ptr %1142, i64 %1138
  %1144 = getelementptr float, ptr %1143, i64 %1141
  store float %589, ptr %1144, align 4, !tbaa !39
  br label %1145

1145:                                             ; preds = %1080, %1127, %1131
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_forward_sink_v1(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_forward_sink_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 576
  %3 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %4 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %5 = shl nuw nsw i32 %4, 7
  %6 = add nuw nsw i32 %5, %3
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = getelementptr inbounds i8, ptr %0, i64 340
  %9 = load i32, ptr %8, align 4, !tbaa !8
  %10 = freeze i32 %9
  %11 = udiv i32 %7, %10
  %12 = mul i32 %11, %10
  %13 = sub i32 %7, %12
  %14 = getelementptr inbounds i8, ptr %0, i64 328
  %15 = load i32, ptr %14, align 8, !tbaa !16
  %16 = freeze i32 %15
  %17 = udiv i32 %11, %16
  %18 = mul i32 %17, %16
  %19 = sub i32 %11, %18
  %20 = zext nneg i32 %17 to i64
  %21 = getelementptr inbounds i8, ptr %0, i64 332
  %22 = load i32, ptr %21, align 4, !tbaa !17
  %23 = udiv i32 %15, %22
  %24 = udiv i32 %19, %23
  %25 = getelementptr inbounds i8, ptr %0, i64 336
  %26 = load i32, ptr %25, align 8, !tbaa !18
  %27 = udiv i32 %15, %26
  %28 = udiv i32 %19, %27
  %29 = getelementptr inbounds i8, ptr %0, i64 288
  %30 = load i64, ptr %29, align 8, !tbaa !19
  %31 = icmp eq i64 %30, 0
  br i1 %31, label %55, label %32

32:                                               ; preds = %1
  %33 = getelementptr inbounds i8, ptr %0, i64 320
  %34 = getelementptr inbounds i8, ptr %0, i64 304
  %35 = load i32, ptr %33, align 8, !tbaa !20
  %36 = load i64, ptr %34, align 8, !tbaa !19
  %37 = mul i64 %36, %20
  %38 = icmp eq i32 %35, 4
  %39 = inttoptr i64 %30 to ptr
  br i1 %38, label %40, label %44

40:                                               ; preds = %32
  %41 = getelementptr inbounds i32, ptr %39, i64 %37
  %42 = load i32, ptr %41, align 4, !tbaa !20
  %43 = sext i32 %42 to i64
  br label %47

44:                                               ; preds = %32
  %45 = getelementptr inbounds i64, ptr %39, i64 %37
  %46 = load i64, ptr %45, align 8, !tbaa !19
  br label %47

47:                                               ; preds = %44, %40
  %48 = phi i64 [ %43, %40 ], [ %46, %44 ]
  %49 = icmp slt i64 %48, 1
  %50 = zext i32 %9 to i64
  %51 = icmp slt i64 %48, %50
  %52 = trunc i64 %48 to i32
  %53 = select i1 %51, i32 %52, i32 %9
  %54 = select i1 %49, i32 0, i32 %53
  br label %55

55:                                               ; preds = %1, %47
  %56 = phi i32 [ %54, %47 ], [ %9, %1 ]
  %57 = icmp ugt i32 %56, %13
  br i1 %57, label %58, label %90

58:                                               ; preds = %55
  %59 = getelementptr inbounds i8, ptr %0, i64 344
  %60 = load i32, ptr %59, align 8, !tbaa !21
  %61 = getelementptr inbounds i8, ptr %0, i64 296
  %62 = load i64, ptr %61, align 8, !tbaa !19
  %63 = icmp eq i64 %62, 0
  br i1 %63, label %87, label %64

64:                                               ; preds = %58
  %65 = getelementptr inbounds i8, ptr %0, i64 324
  %66 = load i32, ptr %65, align 4, !tbaa !20
  %67 = getelementptr inbounds i8, ptr %0, i64 312
  %68 = load i64, ptr %67, align 8, !tbaa !19
  %69 = mul i64 %68, %20
  %70 = icmp eq i32 %66, 4
  %71 = inttoptr i64 %62 to ptr
  br i1 %70, label %72, label %76

72:                                               ; preds = %64
  %73 = getelementptr inbounds i32, ptr %71, i64 %69
  %74 = load i32, ptr %73, align 4, !tbaa !20
  %75 = sext i32 %74 to i64
  br label %79

76:                                               ; preds = %64
  %77 = getelementptr inbounds i64, ptr %71, i64 %69
  %78 = load i64, ptr %77, align 8, !tbaa !19
  br label %79

79:                                               ; preds = %76, %72
  %80 = phi i64 [ %75, %72 ], [ %78, %76 ]
  %81 = icmp slt i64 %80, 1
  %82 = zext i32 %60 to i64
  %83 = icmp slt i64 %80, %82
  %84 = trunc i64 %80 to i32
  %85 = select i1 %83, i32 %84, i32 %60
  %86 = select i1 %81, i32 0, i32 %85
  br label %87

87:                                               ; preds = %58, %79
  %88 = phi i32 [ %86, %79 ], [ %60, %58 ]
  %89 = zext i32 %88 to i64
  br label %90

90:                                               ; preds = %87, %55
  %91 = phi i64 [ %89, %87 ], [ 0, %55 ]
  %92 = getelementptr inbounds i8, ptr %0, i64 448
  %93 = getelementptr inbounds i8, ptr %0, i64 440
  %94 = load i32, ptr %93, align 8, !tbaa !22
  %95 = icmp eq i32 %94, 0
  br i1 %95, label %178, label %96

96:                                               ; preds = %90
  %97 = getelementptr inbounds i8, ptr %0, i64 444
  %98 = load i32, ptr %97, align 4, !tbaa !24
  %99 = icmp eq i32 %98, 0
  br i1 %99, label %170, label %100

100:                                              ; preds = %96
  %101 = getelementptr inbounds i8, ptr %0, i64 384
  %102 = getelementptr inbounds i8, ptr %0, i64 408
  %103 = load i64, ptr %101, align 8, !tbaa !25
  %104 = icmp eq i64 %103, 0
  br i1 %104, label %105, label %109

105:                                              ; preds = %100
  %106 = getelementptr inbounds i8, ptr %0, i64 404
  %107 = load i32, ptr %106, align 4, !tbaa !27
  %108 = tail call i32 @llvm.umin.i32(i32 %107, i32 %9)
  br label %132

109:                                              ; preds = %100
  %110 = getelementptr inbounds i8, ptr %0, i64 400
  %111 = load i32, ptr %110, align 8, !tbaa !28
  %112 = getelementptr inbounds i8, ptr %0, i64 392
  %113 = load i64, ptr %112, align 8, !tbaa !29
  %114 = mul i64 %113, %20
  %115 = icmp eq i32 %111, 4
  %116 = inttoptr i64 %103 to ptr
  br i1 %115, label %117, label %121

117:                                              ; preds = %109
  %118 = getelementptr inbounds i32, ptr %116, i64 %114
  %119 = load i32, ptr %118, align 4, !tbaa !20
  %120 = sext i32 %119 to i64
  br label %124

121:                                              ; preds = %109
  %122 = getelementptr inbounds i64, ptr %116, i64 %114
  %123 = load i64, ptr %122, align 8, !tbaa !19
  br label %124

124:                                              ; preds = %121, %117
  %125 = phi i64 [ %120, %117 ], [ %123, %121 ]
  %126 = icmp slt i64 %125, 1
  %127 = zext i32 %9 to i64
  %128 = icmp slt i64 %125, %127
  %129 = trunc i64 %125 to i32
  %130 = select i1 %128, i32 %129, i32 %9
  %131 = select i1 %126, i32 0, i32 %130
  br label %132

132:                                              ; preds = %105, %124
  %133 = phi i32 [ %131, %124 ], [ %108, %105 ]
  %134 = zext i32 %133 to i64
  %135 = load i64, ptr %102, align 8, !tbaa !25
  %136 = getelementptr inbounds i8, ptr %0, i64 344
  %137 = load i32, ptr %136, align 8, !tbaa !21
  %138 = icmp eq i64 %135, 0
  br i1 %138, label %139, label %143

139:                                              ; preds = %132
  %140 = getelementptr inbounds i8, ptr %0, i64 428
  %141 = load i32, ptr %140, align 4, !tbaa !27
  %142 = tail call i32 @llvm.umin.i32(i32 %141, i32 %137)
  br label %166

143:                                              ; preds = %132
  %144 = getelementptr inbounds i8, ptr %0, i64 424
  %145 = load i32, ptr %144, align 8, !tbaa !28
  %146 = getelementptr inbounds i8, ptr %0, i64 416
  %147 = load i64, ptr %146, align 8, !tbaa !29
  %148 = mul i64 %147, %20
  %149 = icmp eq i32 %145, 4
  %150 = inttoptr i64 %135 to ptr
  br i1 %149, label %151, label %155

151:                                              ; preds = %143
  %152 = getelementptr inbounds i32, ptr %150, i64 %148
  %153 = load i32, ptr %152, align 4, !tbaa !20
  %154 = sext i32 %153 to i64
  br label %158

155:                                              ; preds = %143
  %156 = getelementptr inbounds i64, ptr %150, i64 %148
  %157 = load i64, ptr %156, align 8, !tbaa !19
  br label %158

158:                                              ; preds = %155, %151
  %159 = phi i64 [ %154, %151 ], [ %157, %155 ]
  %160 = icmp slt i64 %159, 1
  %161 = zext i32 %137 to i64
  %162 = icmp slt i64 %159, %161
  %163 = trunc i64 %159 to i32
  %164 = select i1 %162, i32 %163, i32 %137
  %165 = select i1 %160, i32 0, i32 %164
  br label %166

166:                                              ; preds = %139, %158
  %167 = phi i32 [ %165, %158 ], [ %142, %139 ]
  %168 = zext i32 %167 to i64
  %169 = sub nsw i64 %168, %134
  br label %170

170:                                              ; preds = %96, %166
  %171 = phi i64 [ %169, %166 ], [ 0, %96 ]
  %172 = getelementptr inbounds i8, ptr %0, i64 432
  %173 = load i64, ptr %172, align 8, !tbaa !30
  %174 = add nuw nsw i32 %13, 1
  %175 = zext nneg i32 %174 to i64
  %176 = add nsw i64 %171, %175
  %177 = sub i64 %176, %173
  br label %178

178:                                              ; preds = %170, %90
  %179 = phi i64 [ %177, %170 ], [ 0, %90 ]
  %180 = getelementptr inbounds i8, ptr %0, i64 504
  %181 = load i32, ptr %180, align 8, !tbaa !22
  %182 = icmp eq i32 %181, 0
  br i1 %182, label %264, label %183

183:                                              ; preds = %178
  %184 = getelementptr inbounds i8, ptr %0, i64 508
  %185 = load i32, ptr %184, align 4, !tbaa !24
  %186 = icmp eq i32 %185, 0
  br i1 %186, label %256, label %187

187:                                              ; preds = %183
  %188 = getelementptr inbounds i8, ptr %0, i64 472
  %189 = load i64, ptr %92, align 8, !tbaa !25
  %190 = icmp eq i64 %189, 0
  br i1 %190, label %191, label %195

191:                                              ; preds = %187
  %192 = getelementptr inbounds i8, ptr %0, i64 468
  %193 = load i32, ptr %192, align 4, !tbaa !27
  %194 = tail call i32 @llvm.umin.i32(i32 %193, i32 %9)
  br label %218

195:                                              ; preds = %187
  %196 = getelementptr inbounds i8, ptr %0, i64 464
  %197 = load i32, ptr %196, align 8, !tbaa !28
  %198 = getelementptr inbounds i8, ptr %0, i64 456
  %199 = load i64, ptr %198, align 8, !tbaa !29
  %200 = mul i64 %199, %20
  %201 = icmp eq i32 %197, 4
  %202 = inttoptr i64 %189 to ptr
  br i1 %201, label %203, label %207

203:                                              ; preds = %195
  %204 = getelementptr inbounds i32, ptr %202, i64 %200
  %205 = load i32, ptr %204, align 4, !tbaa !20
  %206 = sext i32 %205 to i64
  br label %210

207:                                              ; preds = %195
  %208 = getelementptr inbounds i64, ptr %202, i64 %200
  %209 = load i64, ptr %208, align 8, !tbaa !19
  br label %210

210:                                              ; preds = %207, %203
  %211 = phi i64 [ %206, %203 ], [ %209, %207 ]
  %212 = icmp slt i64 %211, 1
  %213 = zext i32 %9 to i64
  %214 = icmp slt i64 %211, %213
  %215 = trunc i64 %211 to i32
  %216 = select i1 %214, i32 %215, i32 %9
  %217 = select i1 %212, i32 0, i32 %216
  br label %218

218:                                              ; preds = %191, %210
  %219 = phi i32 [ %217, %210 ], [ %194, %191 ]
  %220 = zext i32 %219 to i64
  %221 = load i64, ptr %188, align 8, !tbaa !25
  %222 = getelementptr inbounds i8, ptr %0, i64 344
  %223 = load i32, ptr %222, align 8, !tbaa !21
  %224 = icmp eq i64 %221, 0
  br i1 %224, label %225, label %229

225:                                              ; preds = %218
  %226 = getelementptr inbounds i8, ptr %0, i64 492
  %227 = load i32, ptr %226, align 4, !tbaa !27
  %228 = tail call i32 @llvm.umin.i32(i32 %227, i32 %223)
  br label %252

229:                                              ; preds = %218
  %230 = getelementptr inbounds i8, ptr %0, i64 488
  %231 = load i32, ptr %230, align 8, !tbaa !28
  %232 = getelementptr inbounds i8, ptr %0, i64 480
  %233 = load i64, ptr %232, align 8, !tbaa !29
  %234 = mul i64 %233, %20
  %235 = icmp eq i32 %231, 4
  %236 = inttoptr i64 %221 to ptr
  br i1 %235, label %237, label %241

237:                                              ; preds = %229
  %238 = getelementptr inbounds i32, ptr %236, i64 %234
  %239 = load i32, ptr %238, align 4, !tbaa !20
  %240 = sext i32 %239 to i64
  br label %244

241:                                              ; preds = %229
  %242 = getelementptr inbounds i64, ptr %236, i64 %234
  %243 = load i64, ptr %242, align 8, !tbaa !19
  br label %244

244:                                              ; preds = %241, %237
  %245 = phi i64 [ %240, %237 ], [ %243, %241 ]
  %246 = icmp slt i64 %245, 1
  %247 = zext i32 %223 to i64
  %248 = icmp slt i64 %245, %247
  %249 = trunc i64 %245 to i32
  %250 = select i1 %248, i32 %249, i32 %223
  %251 = select i1 %246, i32 0, i32 %250
  br label %252

252:                                              ; preds = %225, %244
  %253 = phi i32 [ %251, %244 ], [ %228, %225 ]
  %254 = zext i32 %253 to i64
  %255 = sub nsw i64 %254, %220
  br label %256

256:                                              ; preds = %183, %252
  %257 = phi i64 [ %255, %252 ], [ 0, %183 ]
  %258 = getelementptr inbounds i8, ptr %0, i64 496
  %259 = load i64, ptr %258, align 8, !tbaa !30
  %260 = add nuw nsw i32 %13, 1
  %261 = zext nneg i32 %260 to i64
  %262 = add nsw i64 %257, %261
  %263 = add i64 %262, %259
  br label %264

264:                                              ; preds = %178, %256
  %265 = phi i64 [ %263, %256 ], [ %91, %178 ]
  %266 = tail call i64 @llvm.smax.i64(i64 %179, i64 0)
  %267 = tail call i64 @llvm.smin.i64(i64 %265, i64 %91)
  %268 = tail call i64 @llvm.smax.i64(i64 %267, i64 0)
  %269 = getelementptr inbounds i8, ptr %0, i64 376
  %270 = load float, ptr %269, align 8, !tbaa !31
  %271 = getelementptr inbounds i8, ptr %0, i64 280
  %272 = load i64, ptr %271, align 8, !tbaa !32
  %273 = icmp eq i64 %272, 0
  br i1 %273, label %276, label %274

274:                                              ; preds = %264
  %275 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %272) #4, !srcloc !33
  br label %276

276:                                              ; preds = %264, %274
  %277 = phi float [ %275, %274 ], [ %270, %264 ]
  %278 = getelementptr inbounds i8, ptr %0, i64 512
  %279 = load i64, ptr %278, align 8, !tbaa !34
  %280 = icmp eq i64 %279, 0
  br i1 %280, label %292, label %281

281:                                              ; preds = %276
  %282 = inttoptr i64 %279 to ptr
  %283 = load i64, ptr %282, align 8, !tbaa !19
  %284 = getelementptr inbounds i8, ptr %0, i64 520
  %285 = load i64, ptr %284, align 8, !tbaa !35
  %286 = inttoptr i64 %285 to ptr
  %287 = load i64, ptr %286, align 8, !tbaa !19
  %288 = getelementptr inbounds i8, ptr %0, i64 568
  %289 = load i32, ptr %288, align 8, !tbaa !36
  %290 = getelementptr inbounds i8, ptr %0, i64 572
  %291 = load float, ptr %290, align 4, !tbaa !37
  br label %292

292:                                              ; preds = %276, %281
  %293 = phi i64 [ %287, %281 ], [ 0, %276 ]
  %294 = phi i32 [ %289, %281 ], [ 0, %276 ]
  %295 = phi float [ %291, %281 ], [ 1.000000e+00, %276 ]
  %296 = phi i64 [ %283, %281 ], [ 0, %276 ]
  %297 = zext nneg i32 %7 to i64
  %298 = icmp eq i32 %4, 0
  br i1 %298, label %299, label %473

299:                                              ; preds = %292
  %300 = getelementptr inbounds i8, ptr %0, i64 528
  %301 = load i64, ptr %300, align 8, !tbaa !38
  %302 = icmp eq i64 %301, 0
  br i1 %302, label %473, label %303

303:                                              ; preds = %299
  %304 = getelementptr inbounds i8, ptr %0, i64 344
  %305 = load i32, ptr %304, align 8, !tbaa !21
  %306 = zext i32 %305 to i64
  %307 = icmp ult i32 %3, %305
  br i1 %307, label %308, label %473

308:                                              ; preds = %303
  %309 = zext nneg i32 %3 to i64
  %310 = inttoptr i64 %301 to ptr
  %311 = getelementptr inbounds i8, ptr %0, i64 552
  %312 = load i64, ptr %311, align 8, !tbaa !19
  %313 = zext nneg i32 %13 to i64
  %314 = mul i64 %312, %313
  %315 = getelementptr inbounds i8, ptr %0, i64 544
  %316 = load i64, ptr %315, align 8, !tbaa !19
  %317 = zext nneg i32 %19 to i64
  %318 = mul i64 %316, %317
  %319 = getelementptr inbounds i8, ptr %0, i64 536
  %320 = load i64, ptr %319, align 8, !tbaa !19
  %321 = mul i64 %320, %20
  %322 = mul nuw nsw i64 %306, %297
  %323 = fcmp oeq float %295, 0.000000e+00
  %324 = icmp eq i32 %294, 0
  %325 = trunc i64 %296 to i32
  %326 = lshr i64 %296, 32
  %327 = trunc nuw i64 %326 to i32
  %328 = getelementptr inbounds i8, ptr %0, i64 560
  %329 = load i64, ptr %328, align 8
  %330 = getelementptr float, ptr %310, i64 %321
  %331 = getelementptr float, ptr %330, i64 %318
  %332 = getelementptr float, ptr %331, i64 %314
  %333 = select i1 %323, i1 true, i1 %324
  %334 = xor i1 %323, true
  %335 = add i64 %296, 2654435769
  %336 = add nuw nsw i64 %326, 3144134277
  %337 = and i64 %296, 4294967295
  %338 = add i64 %296, 1013904242
  %339 = add nuw nsw i64 %326, 1993301258
  %340 = and i64 %335, 4294967295
  %341 = add i64 %296, 3668340011
  %342 = add nuw nsw i64 %326, 842468239
  %343 = add i64 %296, 2027808484
  %344 = add nuw nsw i64 %326, 3986602516
  %345 = add i64 %296, 387276957
  %346 = add nuw nsw i64 %326, 2835769497
  %347 = add i64 %296, 3041712726
  %348 = add nuw nsw i64 %326, 1684936478
  %349 = add i64 %296, 1401181199
  %350 = add nuw nsw i64 %326, 534103459
  %351 = add i64 %296, 4055616968
  %352 = add nuw nsw i64 %326, 3678237736
  %353 = add i32 %325, -1879881855
  %354 = add i32 %327, -1767562579
  br label %355

355:                                              ; preds = %308, %466
  %356 = phi i64 [ %309, %308 ], [ %471, %466 ]
  br i1 %333, label %466, label %357

357:                                              ; preds = %355
  %358 = add i64 %356, %293
  %359 = add i64 %358, %322
  %360 = lshr i64 %359, 2
  %361 = lshr i64 %359, 34
  %362 = and i64 %360, 4294967295
  %363 = mul nuw i64 %362, 3528531795
  %364 = xor i64 %363, %296
  %365 = lshr i64 %364, 32
  %366 = xor i64 %337, %361
  %367 = mul nuw i64 %366, 3528531795
  %368 = mul nuw i64 %365, 3449720151
  %369 = lshr i64 %368, 32
  %370 = lshr i64 %367, 32
  %371 = xor i64 %370, %336
  %372 = xor i64 %371, %363
  %373 = xor i64 %340, %369
  %374 = mul nuw i64 %373, 3528531795
  %375 = and i64 %372, 4294967295
  %376 = mul nuw i64 %375, 3449720151
  %377 = lshr i64 %376, 32
  %378 = xor i64 %377, %338
  %379 = xor i64 %378, %368
  %380 = lshr i64 %374, 32
  %381 = xor i64 %380, %339
  %382 = xor i64 %381, %367
  %383 = and i64 %379, 4294967295
  %384 = mul nuw i64 %383, 3528531795
  %385 = and i64 %382, 4294967295
  %386 = mul nuw i64 %385, 3449720151
  %387 = lshr i64 %386, 32
  %388 = xor i64 %387, %341
  %389 = xor i64 %388, %376
  %390 = lshr i64 %384, 32
  %391 = xor i64 %390, %342
  %392 = xor i64 %391, %374
  %393 = and i64 %389, 4294967295
  %394 = mul nuw i64 %393, 3528531795
  %395 = and i64 %392, 4294967295
  %396 = mul nuw i64 %395, 3449720151
  %397 = lshr i64 %396, 32
  %398 = xor i64 %397, %343
  %399 = xor i64 %398, %386
  %400 = lshr i64 %394, 32
  %401 = xor i64 %400, %344
  %402 = xor i64 %401, %384
  %403 = and i64 %399, 4294967295
  %404 = mul nuw i64 %403, 3528531795
  %405 = and i64 %402, 4294967295
  %406 = mul nuw i64 %405, 3449720151
  %407 = lshr i64 %406, 32
  %408 = xor i64 %407, %345
  %409 = xor i64 %408, %396
  %410 = lshr i64 %404, 32
  %411 = xor i64 %410, %346
  %412 = xor i64 %411, %394
  %413 = and i64 %409, 4294967295
  %414 = mul nuw i64 %413, 3528531795
  %415 = and i64 %412, 4294967295
  %416 = mul nuw i64 %415, 3449720151
  %417 = lshr i64 %416, 32
  %418 = xor i64 %417, %347
  %419 = xor i64 %418, %406
  %420 = lshr i64 %414, 32
  %421 = xor i64 %420, %348
  %422 = xor i64 %421, %404
  %423 = and i64 %419, 4294967295
  %424 = mul nuw i64 %423, 3528531795
  %425 = and i64 %422, 4294967295
  %426 = mul nuw i64 %425, 3449720151
  %427 = lshr i64 %426, 32
  %428 = xor i64 %427, %349
  %429 = xor i64 %428, %416
  %430 = lshr i64 %424, 32
  %431 = xor i64 %430, %350
  %432 = xor i64 %431, %414
  %433 = and i64 %429, 4294967295
  %434 = mul nuw i64 %433, 3528531795
  %435 = and i64 %432, 4294967295
  %436 = mul nuw i64 %435, 3449720151
  %437 = lshr i64 %436, 32
  %438 = xor i64 %437, %351
  %439 = xor i64 %438, %426
  %440 = lshr i64 %434, 32
  %441 = xor i64 %440, %352
  %442 = xor i64 %441, %424
  %443 = and i64 %439, 4294967295
  %444 = mul nuw i64 %443, 3528531795
  %445 = and i64 %442, 4294967295
  %446 = mul nuw i64 %445, 3449720151
  %447 = lshr i64 %446, 32
  %448 = xor i64 %447, %436
  %449 = trunc i64 %448 to i32
  %450 = xor i32 %353, %449
  %451 = and i64 %359, 3
  switch i64 %451, label %459 [
    i64 0, label %463
    i64 1, label %452
    i64 2, label %454
    i64 3, label %461
  ]

452:                                              ; preds = %357
  %453 = trunc i64 %446 to i32
  br label %463

454:                                              ; preds = %357
  %455 = lshr i64 %444, 32
  %456 = xor i64 %434, %455
  %457 = trunc i64 %456 to i32
  %458 = xor i32 %354, %457
  br label %463

459:                                              ; preds = %357
  unreachable

460:                                              ; preds = %825
  unreachable

461:                                              ; preds = %357
  %462 = trunc i64 %444 to i32
  br label %463

463:                                              ; preds = %357, %461, %454, %452
  %464 = phi i32 [ %462, %461 ], [ %458, %454 ], [ %453, %452 ], [ %450, %357 ]
  %465 = icmp uge i32 %464, %294
  br label %466

466:                                              ; preds = %355, %463
  %467 = phi i1 [ %465, %463 ], [ %334, %355 ]
  %468 = select i1 %467, float 1.000000e+00, float 0.000000e+00
  %469 = mul i64 %329, %356
  %470 = getelementptr float, ptr %332, i64 %469
  store float %468, ptr %470, align 4, !tbaa !39
  %471 = add nuw nsw i64 %356, 128
  %472 = icmp ult i64 %471, %306
  br i1 %472, label %355, label %473, !llvm.loop !40

473:                                              ; preds = %466, %303, %292, %299
  %474 = getelementptr inbounds i8, ptr %0, i64 56
  %475 = load i64, ptr %474, align 8, !tbaa !19
  %476 = mul i64 %475, %20
  %477 = zext nneg i32 %19 to i64
  %478 = getelementptr inbounds i8, ptr %0, i64 64
  %479 = load i64, ptr %478, align 8, !tbaa !19
  %480 = mul i64 %479, %477
  %481 = add i64 %480, %476
  %482 = zext nneg i32 %13 to i64
  %483 = getelementptr inbounds i8, ptr %0, i64 72
  %484 = load i64, ptr %483, align 8, !tbaa !19
  %485 = mul i64 %484, %482
  %486 = add i64 %481, %485
  %487 = getelementptr inbounds i8, ptr %0, i64 624
  %488 = load i64, ptr %487, align 8, !tbaa !59
  %489 = icmp eq i64 %488, 0
  br i1 %489, label %497, label %490

490:                                              ; preds = %473
  %491 = getelementptr inbounds i8, ptr %0, i64 632
  %492 = inttoptr i64 %488 to ptr
  %493 = load i64, ptr %491, align 8, !tbaa !62
  %494 = mul i64 %493, %477
  %495 = getelementptr inbounds float, ptr %492, i64 %494
  %496 = load float, ptr %495, align 4, !tbaa !39
  br label %497

497:                                              ; preds = %490, %473
  %498 = phi float [ 1.000000e+00, %490 ], [ 0.000000e+00, %473 ]
  %499 = phi float [ %496, %490 ], [ 0xFFF0000000000000, %473 ]
  %500 = icmp sgt i64 %267, %266
  br i1 %500, label %501, label %600

501:                                              ; preds = %497
  %502 = zext nneg i32 %3 to i64
  %503 = getelementptr inbounds i8, ptr %0, i64 88
  %504 = zext nneg i32 %24 to i64
  %505 = getelementptr inbounds i8, ptr %0, i64 96
  %506 = getelementptr inbounds i8, ptr %0, i64 104
  %507 = getelementptr inbounds i8, ptr %0, i64 348
  %508 = getelementptr inbounds i8, ptr %0, i64 80
  %509 = getelementptr inbounds i8, ptr %0, i64 356
  %510 = getelementptr inbounds i8, ptr %0, i64 8
  %511 = getelementptr inbounds i8, ptr %0, i64 112
  %512 = getelementptr inbounds i8, ptr %0, i64 360
  %513 = getelementptr inbounds i8, ptr %0, i64 584
  %514 = getelementptr inbounds i8, ptr %0, i64 592
  %515 = getelementptr inbounds i8, ptr %0, i64 600
  %516 = getelementptr inbounds i8, ptr %0, i64 608
  %517 = getelementptr inbounds i8, ptr %0, i64 616
  %518 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %502
  %519 = getelementptr inbounds i8, ptr %0, i64 344
  %520 = fcmp oeq float %295, 0.000000e+00
  %521 = icmp eq i32 %294, 0
  %522 = trunc i64 %296 to i32
  %523 = lshr i64 %296, 32
  %524 = trunc nuw i64 %523 to i32
  %525 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %502
  %526 = getelementptr inbounds i8, ptr %0, i64 352
  %527 = getelementptr inbounds i8, ptr %0, i64 120
  %528 = zext nneg i32 %28 to i64
  %529 = getelementptr inbounds i8, ptr %0, i64 128
  %530 = getelementptr inbounds i8, ptr %0, i64 136
  %531 = getelementptr inbounds i8, ptr %0, i64 16
  %532 = zext nneg i32 %6 to i64
  %533 = getelementptr inbounds i8, ptr %0, i64 144
  %534 = getelementptr inbounds i8, ptr %0, i64 364
  %535 = icmp ult i32 %3, 64
  %536 = or disjoint i32 %3, 64
  %537 = zext nneg i32 %536 to i64
  %538 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %537
  %539 = icmp ult i32 %3, 32
  %540 = or disjoint i32 %3, 32
  %541 = zext nneg i32 %540 to i64
  %542 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %541
  %543 = icmp ult i32 %3, 16
  %544 = or disjoint i32 %3, 16
  %545 = zext nneg i32 %544 to i64
  %546 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %545
  %547 = icmp ult i32 %3, 8
  %548 = or disjoint i32 %3, 8
  %549 = zext nneg i32 %548 to i64
  %550 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %549
  %551 = icmp ult i32 %3, 4
  %552 = or disjoint i32 %3, 4
  %553 = zext nneg i32 %552 to i64
  %554 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %553
  %555 = icmp ult i32 %3, 2
  %556 = or disjoint i32 %3, 2
  %557 = zext nneg i32 %556 to i64
  %558 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %557
  %559 = icmp eq i32 %3, 0
  %560 = select i1 %520, i1 true, i1 %521
  %561 = xor i1 %520, true
  %562 = add i64 %296, 2654435769
  %563 = add nuw nsw i64 %523, 3144134277
  %564 = and i64 %296, 4294967295
  %565 = add i64 %296, 1013904242
  %566 = add nuw nsw i64 %523, 1993301258
  %567 = and i64 %562, 4294967295
  %568 = add i64 %296, 3668340011
  %569 = add nuw nsw i64 %523, 842468239
  %570 = add i64 %296, 2027808484
  %571 = add nuw nsw i64 %523, 3986602516
  %572 = add i64 %296, 387276957
  %573 = add nuw nsw i64 %523, 2835769497
  %574 = add i64 %296, 3041712726
  %575 = add nuw nsw i64 %523, 1684936478
  %576 = add i64 %296, 1401181199
  %577 = add nuw nsw i64 %523, 534103459
  %578 = add i64 %296, 4055616968
  %579 = add nuw nsw i64 %523, 3678237736
  %580 = add i32 %522, -1879881855
  %581 = add i32 %524, -1767562579
  %582 = or disjoint i32 %3, 64
  %583 = zext nneg i32 %582 to i64
  %584 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %583
  %585 = or disjoint i32 %3, 32
  %586 = zext nneg i32 %585 to i64
  %587 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %586
  %588 = or disjoint i32 %3, 16
  %589 = zext nneg i32 %588 to i64
  %590 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %589
  %591 = or disjoint i32 %3, 8
  %592 = zext nneg i32 %591 to i64
  %593 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %592
  %594 = or disjoint i32 %3, 4
  %595 = zext nneg i32 %594 to i64
  %596 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %595
  %597 = or disjoint i32 %3, 2
  %598 = zext nneg i32 %597 to i64
  %599 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 %598
  br label %607

600:                                              ; preds = %1038, %497
  %601 = phi float [ 0.000000e+00, %497 ], [ %1039, %1038 ]
  %602 = phi float [ %498, %497 ], [ %978, %1038 ]
  %603 = phi float [ %499, %497 ], [ %808, %1038 ]
  %604 = getelementptr inbounds i8, ptr %0, i64 352
  %605 = load i32, ptr %604, align 8, !tbaa !42
  %606 = icmp ult i32 %6, %605
  br i1 %606, label %1042, label %1093

607:                                              ; preds = %501, %1038
  %608 = phi float [ %499, %501 ], [ %808, %1038 ]
  %609 = phi float [ %498, %501 ], [ %978, %1038 ]
  %610 = phi float [ 0.000000e+00, %501 ], [ %1039, %1038 ]
  %611 = phi i64 [ %266, %501 ], [ %1040, %1038 ]
  %612 = add nuw i64 %611, %502
  %613 = icmp uge i64 %612, %268
  br i1 %613, label %714, label %614

614:                                              ; preds = %607
  %615 = load i64, ptr %503, align 8, !tbaa !19
  %616 = mul i64 %615, %20
  %617 = load i64, ptr %505, align 8, !tbaa !19
  %618 = mul i64 %617, %504
  %619 = add i64 %618, %616
  %620 = and i64 %612, 4294967295
  %621 = load i64, ptr %506, align 8, !tbaa !19
  %622 = mul i64 %621, %620
  %623 = add i64 %619, %622
  %624 = load i32, ptr %507, align 4, !tbaa !43
  %625 = icmp eq i32 %624, 0
  br i1 %625, label %639, label %626

626:                                              ; preds = %614
  %627 = load i64, ptr %0, align 8, !tbaa !19
  %628 = load i64, ptr %508, align 8, !tbaa !19
  %629 = load i32, ptr %509, align 4, !tbaa !20
  %630 = icmp eq i32 %629, 0
  %631 = inttoptr i64 %627 to ptr
  %632 = icmp eq i32 %629, 2
  %633 = load i64, ptr %510, align 8
  %634 = load i64, ptr %511, align 8
  %635 = load i32, ptr %512, align 8
  %636 = icmp eq i32 %635, 0
  %637 = inttoptr i64 %633 to ptr
  %638 = icmp eq i32 %635, 2
  br label %644

639:                                              ; preds = %678, %614
  %640 = phi float [ 0.000000e+00, %614 ], [ %680, %678 ]
  %641 = fmul float %277, %640
  %642 = load i64, ptr %2, align 8, !tbaa !56
  %643 = icmp eq i64 %642, 0
  br i1 %643, label %714, label %683

644:                                              ; preds = %626, %678
  %645 = phi float [ 0.000000e+00, %626 ], [ %680, %678 ]
  %646 = phi i32 [ 0, %626 ], [ %681, %678 ]
  %647 = zext i32 %646 to i64
  %648 = mul i64 %628, %647
  %649 = add i64 %486, %648
  br i1 %630, label %650, label %653

650:                                              ; preds = %644
  %651 = getelementptr inbounds float, ptr %631, i64 %649
  %652 = load float, ptr %651, align 4, !tbaa !39
  br label %662

653:                                              ; preds = %644
  %654 = getelementptr inbounds i16, ptr %631, i64 %649
  %655 = load i16, ptr %654, align 2, !tbaa !44
  br i1 %632, label %656, label %658

656:                                              ; preds = %653
  %657 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %655) #5, !srcloc !46
  br label %662

658:                                              ; preds = %653
  %659 = zext i16 %655 to i32
  %660 = shl nuw i32 %659, 16
  %661 = bitcast i32 %660 to float
  br label %662

662:                                              ; preds = %650, %656, %658
  %663 = phi float [ %652, %650 ], [ %657, %656 ], [ %661, %658 ]
  %664 = mul i64 %634, %647
  %665 = add i64 %623, %664
  br i1 %636, label %666, label %669

666:                                              ; preds = %662
  %667 = getelementptr inbounds float, ptr %637, i64 %665
  %668 = load float, ptr %667, align 4, !tbaa !39
  br label %678

669:                                              ; preds = %662
  %670 = getelementptr inbounds i16, ptr %637, i64 %665
  %671 = load i16, ptr %670, align 2, !tbaa !44
  br i1 %638, label %672, label %674

672:                                              ; preds = %669
  %673 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %671) #5, !srcloc !46
  br label %678

674:                                              ; preds = %669
  %675 = zext i16 %671 to i32
  %676 = shl nuw i32 %675, 16
  %677 = bitcast i32 %676 to float
  br label %678

678:                                              ; preds = %666, %672, %674
  %679 = phi float [ %668, %666 ], [ %673, %672 ], [ %677, %674 ]
  %680 = tail call float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %663, float %679, float %645) #5, !srcloc !47
  %681 = add nuw i32 %646, 1
  %682 = icmp eq i32 %681, %624
  br i1 %682, label %639, label %644, !llvm.loop !48

683:                                              ; preds = %639
  %684 = load i64, ptr %513, align 8, !tbaa !19
  %685 = mul i64 %684, %20
  %686 = load i64, ptr %514, align 8, !tbaa !19
  %687 = mul i64 %686, %477
  %688 = add i64 %687, %685
  %689 = load i64, ptr %515, align 8, !tbaa !19
  %690 = mul i64 %689, %482
  %691 = add i64 %688, %690
  %692 = load i64, ptr %516, align 8, !tbaa !19
  %693 = mul i64 %692, %612
  %694 = add i64 %691, %693
  %695 = load i32, ptr %517, align 8, !tbaa !58
  %696 = icmp eq i32 %695, 0
  %697 = inttoptr i64 %642 to ptr
  br i1 %696, label %698, label %701

698:                                              ; preds = %683
  %699 = getelementptr inbounds float, ptr %697, i64 %694
  %700 = load float, ptr %699, align 4, !tbaa !39
  br label %711

701:                                              ; preds = %683
  %702 = getelementptr inbounds i16, ptr %697, i64 %694
  %703 = load i16, ptr %702, align 2, !tbaa !44
  %704 = icmp eq i32 %695, 2
  br i1 %704, label %705, label %707

705:                                              ; preds = %701
  %706 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %703) #5, !srcloc !46
  br label %711

707:                                              ; preds = %701
  %708 = zext i16 %703 to i32
  %709 = shl nuw i32 %708, 16
  %710 = bitcast i32 %709 to float
  br label %711

711:                                              ; preds = %698, %705, %707
  %712 = phi float [ %700, %698 ], [ %706, %705 ], [ %710, %707 ]
  %713 = fadd float %641, %712
  br label %714

714:                                              ; preds = %711, %639, %607
  %715 = phi float [ 0xFFF0000000000000, %607 ], [ %713, %711 ], [ %641, %639 ]
  store float %715, ptr %518, align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  br i1 %535, label %716, label %727

716:                                              ; preds = %714
  %717 = load float, ptr %518, align 4, !tbaa !39
  %718 = fcmp uno float %717, 0.000000e+00
  br i1 %718, label %725, label %719

719:                                              ; preds = %716
  %720 = load float, ptr %538, align 4, !tbaa !39
  %721 = fcmp uno float %720, 0.000000e+00
  br i1 %721, label %725, label %722

722:                                              ; preds = %719
  %723 = fcmp ogt float %717, %720
  %724 = select i1 %723, float %717, float %720
  br label %725

725:                                              ; preds = %716, %719, %722
  %726 = phi float [ %724, %722 ], [ %717, %716 ], [ %720, %719 ]
  store float %726, ptr %518, align 4, !tbaa !39
  br label %727

727:                                              ; preds = %725, %714
  tail call void @llvm.nvvm.barrier0()
  br i1 %539, label %728, label %739

728:                                              ; preds = %727
  %729 = load float, ptr %518, align 4, !tbaa !39
  %730 = fcmp uno float %729, 0.000000e+00
  br i1 %730, label %737, label %731

731:                                              ; preds = %728
  %732 = load float, ptr %542, align 4, !tbaa !39
  %733 = fcmp uno float %732, 0.000000e+00
  br i1 %733, label %737, label %734

734:                                              ; preds = %731
  %735 = fcmp ogt float %729, %732
  %736 = select i1 %735, float %729, float %732
  br label %737

737:                                              ; preds = %734, %731, %728
  %738 = phi float [ %736, %734 ], [ %729, %728 ], [ %732, %731 ]
  store float %738, ptr %518, align 4, !tbaa !39
  br label %739

739:                                              ; preds = %737, %727
  tail call void @llvm.nvvm.barrier0()
  br i1 %543, label %740, label %751

740:                                              ; preds = %739
  %741 = load float, ptr %518, align 4, !tbaa !39
  %742 = fcmp uno float %741, 0.000000e+00
  br i1 %742, label %749, label %743

743:                                              ; preds = %740
  %744 = load float, ptr %546, align 4, !tbaa !39
  %745 = fcmp uno float %744, 0.000000e+00
  br i1 %745, label %749, label %746

746:                                              ; preds = %743
  %747 = fcmp ogt float %741, %744
  %748 = select i1 %747, float %741, float %744
  br label %749

749:                                              ; preds = %746, %743, %740
  %750 = phi float [ %748, %746 ], [ %741, %740 ], [ %744, %743 ]
  store float %750, ptr %518, align 4, !tbaa !39
  br label %751

751:                                              ; preds = %749, %739
  tail call void @llvm.nvvm.barrier0()
  br i1 %547, label %752, label %763

752:                                              ; preds = %751
  %753 = load float, ptr %518, align 4, !tbaa !39
  %754 = fcmp uno float %753, 0.000000e+00
  br i1 %754, label %761, label %755

755:                                              ; preds = %752
  %756 = load float, ptr %550, align 4, !tbaa !39
  %757 = fcmp uno float %756, 0.000000e+00
  br i1 %757, label %761, label %758

758:                                              ; preds = %755
  %759 = fcmp ogt float %753, %756
  %760 = select i1 %759, float %753, float %756
  br label %761

761:                                              ; preds = %758, %755, %752
  %762 = phi float [ %760, %758 ], [ %753, %752 ], [ %756, %755 ]
  store float %762, ptr %518, align 4, !tbaa !39
  br label %763

763:                                              ; preds = %761, %751
  tail call void @llvm.nvvm.barrier0()
  br i1 %551, label %764, label %775

764:                                              ; preds = %763
  %765 = load float, ptr %518, align 4, !tbaa !39
  %766 = fcmp uno float %765, 0.000000e+00
  br i1 %766, label %773, label %767

767:                                              ; preds = %764
  %768 = load float, ptr %554, align 4, !tbaa !39
  %769 = fcmp uno float %768, 0.000000e+00
  br i1 %769, label %773, label %770

770:                                              ; preds = %767
  %771 = fcmp ogt float %765, %768
  %772 = select i1 %771, float %765, float %768
  br label %773

773:                                              ; preds = %770, %767, %764
  %774 = phi float [ %772, %770 ], [ %765, %764 ], [ %768, %767 ]
  store float %774, ptr %518, align 4, !tbaa !39
  br label %775

775:                                              ; preds = %773, %763
  tail call void @llvm.nvvm.barrier0()
  br i1 %555, label %776, label %787

776:                                              ; preds = %775
  %777 = load float, ptr %518, align 4, !tbaa !39
  %778 = fcmp uno float %777, 0.000000e+00
  br i1 %778, label %785, label %779

779:                                              ; preds = %776
  %780 = load float, ptr %558, align 4, !tbaa !39
  %781 = fcmp uno float %780, 0.000000e+00
  br i1 %781, label %785, label %782

782:                                              ; preds = %779
  %783 = fcmp ogt float %777, %780
  %784 = select i1 %783, float %777, float %780
  br label %785

785:                                              ; preds = %782, %779, %776
  %786 = phi float [ %784, %782 ], [ %777, %776 ], [ %780, %779 ]
  store float %786, ptr %518, align 4, !tbaa !39
  br label %787

787:                                              ; preds = %785, %775
  tail call void @llvm.nvvm.barrier0()
  br i1 %559, label %788, label %799

788:                                              ; preds = %787
  %789 = load float, ptr %518, align 4, !tbaa !39
  %790 = fcmp uno float %789, 0.000000e+00
  br i1 %790, label %797, label %791

791:                                              ; preds = %788
  %792 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 4), align 4, !tbaa !39
  %793 = fcmp uno float %792, 0.000000e+00
  br i1 %793, label %797, label %794

794:                                              ; preds = %791
  %795 = fcmp ogt float %789, %792
  %796 = select i1 %795, float %789, float %792
  br label %797

797:                                              ; preds = %794, %791, %788
  %798 = phi float [ %796, %794 ], [ %789, %788 ], [ %792, %791 ]
  store float %798, ptr %518, align 4, !tbaa !39
  br label %799

799:                                              ; preds = %797, %787
  tail call void @llvm.nvvm.barrier0()
  %800 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  %801 = fcmp uno float %608, 0.000000e+00
  br i1 %801, label %807, label %802

802:                                              ; preds = %799
  %803 = fcmp uno float %800, 0.000000e+00
  br i1 %803, label %807, label %804

804:                                              ; preds = %802
  %805 = fcmp ogt float %608, %800
  %806 = select i1 %805, float %608, float %800
  br label %807

807:                                              ; preds = %799, %802, %804
  %808 = phi float [ %806, %804 ], [ %608, %799 ], [ %800, %802 ]
  %809 = fcmp oeq float %808, 0xFFF0000000000000
  %810 = fcmp oeq float %609, 0.000000e+00
  br i1 %810, label %815, label %811

811:                                              ; preds = %807
  %812 = fsub float %608, %808
  %813 = fmul float %812, 0x3FF7154760000000
  %814 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %813) #5, !srcloc !49
  br label %815

815:                                              ; preds = %811, %807
  %816 = phi float [ %814, %811 ], [ 0.000000e+00, %807 ]
  %817 = or i1 %613, %809
  br i1 %817, label %822, label %818

818:                                              ; preds = %815
  %819 = fsub float %715, %808
  %820 = fmul float %819, 0x3FF7154760000000
  %821 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %820) #5, !srcloc !49
  br label %822

822:                                              ; preds = %818, %815
  %823 = phi float [ %821, %818 ], [ 0.000000e+00, %815 ]
  br i1 %613, label %939, label %824

824:                                              ; preds = %822
  br i1 %560, label %935, label %825

825:                                              ; preds = %824
  %826 = load i32, ptr %519, align 8, !tbaa !21
  %827 = zext i32 %826 to i64
  %828 = mul nuw nsw i64 %827, %297
  %829 = add i64 %612, %293
  %830 = add i64 %829, %828
  %831 = lshr i64 %830, 2
  %832 = lshr i64 %830, 34
  %833 = and i64 %831, 4294967295
  %834 = mul nuw i64 %833, 3528531795
  %835 = xor i64 %834, %296
  %836 = lshr i64 %835, 32
  %837 = xor i64 %564, %832
  %838 = mul nuw i64 %837, 3528531795
  %839 = mul nuw i64 %836, 3449720151
  %840 = lshr i64 %839, 32
  %841 = lshr i64 %838, 32
  %842 = xor i64 %841, %563
  %843 = xor i64 %842, %834
  %844 = xor i64 %567, %840
  %845 = mul nuw i64 %844, 3528531795
  %846 = and i64 %843, 4294967295
  %847 = mul nuw i64 %846, 3449720151
  %848 = lshr i64 %847, 32
  %849 = xor i64 %848, %565
  %850 = xor i64 %849, %839
  %851 = lshr i64 %845, 32
  %852 = xor i64 %851, %566
  %853 = xor i64 %852, %838
  %854 = and i64 %850, 4294967295
  %855 = mul nuw i64 %854, 3528531795
  %856 = and i64 %853, 4294967295
  %857 = mul nuw i64 %856, 3449720151
  %858 = lshr i64 %857, 32
  %859 = xor i64 %858, %568
  %860 = xor i64 %859, %847
  %861 = lshr i64 %855, 32
  %862 = xor i64 %861, %569
  %863 = xor i64 %862, %845
  %864 = and i64 %860, 4294967295
  %865 = mul nuw i64 %864, 3528531795
  %866 = and i64 %863, 4294967295
  %867 = mul nuw i64 %866, 3449720151
  %868 = lshr i64 %867, 32
  %869 = xor i64 %868, %570
  %870 = xor i64 %869, %857
  %871 = lshr i64 %865, 32
  %872 = xor i64 %871, %571
  %873 = xor i64 %872, %855
  %874 = and i64 %870, 4294967295
  %875 = mul nuw i64 %874, 3528531795
  %876 = and i64 %873, 4294967295
  %877 = mul nuw i64 %876, 3449720151
  %878 = lshr i64 %877, 32
  %879 = xor i64 %878, %572
  %880 = xor i64 %879, %867
  %881 = lshr i64 %875, 32
  %882 = xor i64 %881, %573
  %883 = xor i64 %882, %865
  %884 = and i64 %880, 4294967295
  %885 = mul nuw i64 %884, 3528531795
  %886 = and i64 %883, 4294967295
  %887 = mul nuw i64 %886, 3449720151
  %888 = lshr i64 %887, 32
  %889 = xor i64 %888, %574
  %890 = xor i64 %889, %877
  %891 = lshr i64 %885, 32
  %892 = xor i64 %891, %575
  %893 = xor i64 %892, %875
  %894 = and i64 %890, 4294967295
  %895 = mul nuw i64 %894, 3528531795
  %896 = and i64 %893, 4294967295
  %897 = mul nuw i64 %896, 3449720151
  %898 = lshr i64 %897, 32
  %899 = xor i64 %898, %576
  %900 = xor i64 %899, %887
  %901 = lshr i64 %895, 32
  %902 = xor i64 %901, %577
  %903 = xor i64 %902, %885
  %904 = and i64 %900, 4294967295
  %905 = mul nuw i64 %904, 3528531795
  %906 = and i64 %903, 4294967295
  %907 = mul nuw i64 %906, 3449720151
  %908 = lshr i64 %907, 32
  %909 = xor i64 %908, %578
  %910 = xor i64 %909, %897
  %911 = lshr i64 %905, 32
  %912 = xor i64 %911, %579
  %913 = xor i64 %912, %895
  %914 = and i64 %910, 4294967295
  %915 = mul nuw i64 %914, 3528531795
  %916 = and i64 %913, 4294967295
  %917 = mul nuw i64 %916, 3449720151
  %918 = lshr i64 %917, 32
  %919 = xor i64 %918, %907
  %920 = trunc i64 %919 to i32
  %921 = xor i32 %580, %920
  %922 = and i64 %830, 3
  switch i64 %922, label %460 [
    i64 0, label %932
    i64 1, label %923
    i64 2, label %925
    i64 3, label %930
  ]

923:                                              ; preds = %825
  %924 = trunc i64 %917 to i32
  br label %932

925:                                              ; preds = %825
  %926 = lshr i64 %915, 32
  %927 = xor i64 %905, %926
  %928 = trunc i64 %927 to i32
  %929 = xor i32 %581, %928
  br label %932

930:                                              ; preds = %825
  %931 = trunc i64 %915 to i32
  br label %932

932:                                              ; preds = %825, %930, %925, %923
  %933 = phi i32 [ %931, %930 ], [ %929, %925 ], [ %924, %923 ], [ %921, %825 ]
  %934 = icmp uge i32 %933, %294
  br label %935

935:                                              ; preds = %824, %932
  %936 = phi i1 [ %934, %932 ], [ %561, %824 ]
  %937 = fmul float %295, %823
  %938 = select i1 %936, float %937, float 0.000000e+00
  br label %939

939:                                              ; preds = %935, %822
  %940 = phi float [ 0.000000e+00, %822 ], [ %938, %935 ]
  store float %940, ptr %525, align 4, !tbaa !39
  store float %823, ptr %518, align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  br i1 %535, label %941, label %945

941:                                              ; preds = %939
  %942 = load float, ptr %518, align 4, !tbaa !39
  %943 = load float, ptr %584, align 4, !tbaa !39
  %944 = fadd float %942, %943
  store float %944, ptr %518, align 4, !tbaa !39
  br label %945

945:                                              ; preds = %941, %939
  tail call void @llvm.nvvm.barrier0()
  br i1 %539, label %946, label %950

946:                                              ; preds = %945
  %947 = load float, ptr %518, align 4, !tbaa !39
  %948 = load float, ptr %587, align 4, !tbaa !39
  %949 = fadd float %947, %948
  store float %949, ptr %518, align 4, !tbaa !39
  br label %950

950:                                              ; preds = %946, %945
  tail call void @llvm.nvvm.barrier0()
  br i1 %543, label %951, label %955

951:                                              ; preds = %950
  %952 = load float, ptr %518, align 4, !tbaa !39
  %953 = load float, ptr %590, align 4, !tbaa !39
  %954 = fadd float %952, %953
  store float %954, ptr %518, align 4, !tbaa !39
  br label %955

955:                                              ; preds = %951, %950
  tail call void @llvm.nvvm.barrier0()
  br i1 %547, label %956, label %960

956:                                              ; preds = %955
  %957 = load float, ptr %518, align 4, !tbaa !39
  %958 = load float, ptr %593, align 4, !tbaa !39
  %959 = fadd float %957, %958
  store float %959, ptr %518, align 4, !tbaa !39
  br label %960

960:                                              ; preds = %956, %955
  tail call void @llvm.nvvm.barrier0()
  br i1 %551, label %961, label %965

961:                                              ; preds = %960
  %962 = load float, ptr %518, align 4, !tbaa !39
  %963 = load float, ptr %596, align 4, !tbaa !39
  %964 = fadd float %962, %963
  store float %964, ptr %518, align 4, !tbaa !39
  br label %965

965:                                              ; preds = %961, %960
  tail call void @llvm.nvvm.barrier0()
  br i1 %555, label %966, label %970

966:                                              ; preds = %965
  %967 = load float, ptr %518, align 4, !tbaa !39
  %968 = load float, ptr %599, align 4, !tbaa !39
  %969 = fadd float %967, %968
  store float %969, ptr %518, align 4, !tbaa !39
  br label %970

970:                                              ; preds = %966, %965
  tail call void @llvm.nvvm.barrier0()
  br i1 %559, label %971, label %975

971:                                              ; preds = %970
  %972 = load float, ptr %518, align 4, !tbaa !39
  %973 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), i64 4), align 4, !tbaa !39
  %974 = fadd float %972, %973
  store float %974, ptr %518, align 4, !tbaa !39
  br label %975

975:                                              ; preds = %971, %970
  tail call void @llvm.nvvm.barrier0()
  %976 = fmul float %609, %816
  %977 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE7scratch to ptr), align 4, !tbaa !39
  tail call void @llvm.nvvm.barrier0()
  %978 = fadd float %976, %977
  %979 = load i32, ptr %526, align 8, !tbaa !42
  %980 = icmp ult i32 %6, %979
  br i1 %980, label %981, label %1038

981:                                              ; preds = %975
  %982 = fmul float %610, %816
  %983 = load i64, ptr %278, align 8
  %984 = icmp eq i64 %983, 0
  %985 = load i64, ptr %2, align 8
  %986 = icmp eq i64 %985, 0
  %987 = select i1 %984, i1 %986, i1 false
  %988 = load i64, ptr %527, align 8
  %989 = mul i64 %988, %20
  %990 = load i64, ptr %529, align 8
  %991 = mul i64 %990, %528
  %992 = add i64 %991, %989
  %993 = load i64, ptr %530, align 8
  %994 = load i64, ptr %531, align 8
  %995 = load i64, ptr %533, align 8
  %996 = mul i64 %995, %532
  %997 = load i32, ptr %534, align 4
  %998 = icmp eq i32 %997, 0
  %999 = inttoptr i64 %994 to ptr
  %1000 = icmp eq i32 %997, 2
  br label %1001

1001:                                             ; preds = %981, %1034
  %1002 = phi float [ %982, %981 ], [ %1035, %1034 ]
  %1003 = phi i32 [ 0, %981 ], [ %1036, %1034 ]
  %1004 = zext nneg i32 %1003 to i64
  %1005 = add nuw nsw i64 %611, %1004
  %1006 = icmp sgt i64 %267, %1005
  br i1 %1006, label %1007, label %1038

1007:                                             ; preds = %1001
  br i1 %987, label %1012, label %1008

1008:                                             ; preds = %1007
  %1009 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %1004
  %1010 = load float, ptr %1009, align 4, !tbaa !39
  %1011 = fcmp oeq float %1010, 0.000000e+00
  br i1 %1011, label %1034, label %1012

1012:                                             ; preds = %1007, %1008
  %1013 = and i64 %1005, 4294967295
  %1014 = mul i64 %993, %1013
  %1015 = add i64 %992, %1014
  %1016 = add i64 %1015, %996
  br i1 %998, label %1017, label %1020

1017:                                             ; preds = %1012
  %1018 = getelementptr inbounds float, ptr %999, i64 %1016
  %1019 = load float, ptr %1018, align 4, !tbaa !39
  br label %1029

1020:                                             ; preds = %1012
  %1021 = getelementptr inbounds i16, ptr %999, i64 %1016
  %1022 = load i16, ptr %1021, align 2, !tbaa !44
  br i1 %1000, label %1023, label %1025

1023:                                             ; preds = %1020
  %1024 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %1022) #5, !srcloc !46
  br label %1029

1025:                                             ; preds = %1020
  %1026 = zext i16 %1022 to i32
  %1027 = shl nuw i32 %1026, 16
  %1028 = bitcast i32 %1027 to float
  br label %1029

1029:                                             ; preds = %1017, %1023, %1025
  %1030 = phi float [ %1019, %1017 ], [ %1024, %1023 ], [ %1028, %1025 ]
  %1031 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZL17sdpa_forward_implRK29nvk_cudnn_sdpa_forward_paramsPK26nvk_cudnn_sdpa_bias_tensorPK34nvk_cudnn_sdpa_forward_sink_paramsE13probabilities to ptr), i64 0, i64 %1004
  %1032 = load float, ptr %1031, align 4, !tbaa !39
  %1033 = tail call float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %1032, float %1030, float %1002) #5, !srcloc !50
  br label %1034

1034:                                             ; preds = %1029, %1008
  %1035 = phi float [ %1002, %1008 ], [ %1033, %1029 ]
  %1036 = add nuw nsw i32 %1003, 1
  %1037 = icmp eq i32 %1036, 128
  br i1 %1037, label %1038, label %1001, !llvm.loop !51

1038:                                             ; preds = %1001, %1034, %975
  %1039 = phi float [ %610, %975 ], [ %1002, %1001 ], [ %1035, %1034 ]
  tail call void @llvm.nvvm.barrier0()
  %1040 = add nuw nsw i64 %611, 128
  %1041 = icmp sgt i64 %267, %1040
  br i1 %1041, label %607, label %600, !llvm.loop !52

1042:                                             ; preds = %600
  %1043 = getelementptr inbounds i8, ptr %0, i64 152
  %1044 = load i64, ptr %1043, align 8, !tbaa !19
  %1045 = mul i64 %1044, %20
  %1046 = getelementptr inbounds i8, ptr %0, i64 160
  %1047 = load i64, ptr %1046, align 8, !tbaa !19
  %1048 = mul i64 %1047, %477
  %1049 = add i64 %1048, %1045
  %1050 = getelementptr inbounds i8, ptr %0, i64 168
  %1051 = load i64, ptr %1050, align 8, !tbaa !19
  %1052 = mul i64 %1051, %482
  %1053 = add i64 %1049, %1052
  %1054 = fcmp une float %602, 0.000000e+00
  %1055 = select i1 %500, i1 %1054, i1 false
  %1056 = fdiv float %601, %602
  %1057 = select i1 %1055, float %1056, float 0.000000e+00
  %1058 = getelementptr inbounds i8, ptr %0, i64 24
  %1059 = load i64, ptr %1058, align 8, !tbaa !19
  %1060 = zext nneg i32 %6 to i64
  %1061 = getelementptr inbounds i8, ptr %0, i64 176
  %1062 = load i64, ptr %1061, align 8, !tbaa !19
  %1063 = mul i64 %1062, %1060
  %1064 = add i64 %1053, %1063
  %1065 = getelementptr inbounds i8, ptr %0, i64 368
  %1066 = load i32, ptr %1065, align 8, !tbaa !20
  switch i32 %1066, label %1072 [
    i32 0, label %1067
    i32 2, label %1070
  ]

1067:                                             ; preds = %1042
  %1068 = inttoptr i64 %1059 to ptr
  %1069 = getelementptr inbounds float, ptr %1068, i64 %1064
  store float %1057, ptr %1069, align 4, !tbaa !39
  br label %1093

1070:                                             ; preds = %1042
  %1071 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %1057) #5, !srcloc !53
  br label %1089

1072:                                             ; preds = %1042
  %1073 = bitcast float %1057 to i32
  %1074 = tail call float @llvm.fabs.f32(float %1056)
  %1075 = bitcast float %1074 to i32
  %1076 = icmp ugt i32 %1075, 2139095040
  %1077 = select i1 %1055, i1 %1076, i1 false
  br i1 %1077, label %1078, label %1082

1078:                                             ; preds = %1072
  %1079 = lshr i32 %1073, 16
  %1080 = trunc nuw i32 %1079 to i16
  %1081 = or i16 %1080, 64
  br label %1089

1082:                                             ; preds = %1072
  %1083 = add i32 %1073, 32767
  %1084 = lshr i32 %1073, 16
  %1085 = and i32 %1084, 1
  %1086 = add i32 %1083, %1085
  %1087 = lshr i32 %1086, 16
  %1088 = trunc nuw i32 %1087 to i16
  br label %1089

1089:                                             ; preds = %1082, %1078, %1070
  %1090 = phi i16 [ %1071, %1070 ], [ %1081, %1078 ], [ %1088, %1082 ]
  %1091 = inttoptr i64 %1059 to ptr
  %1092 = getelementptr inbounds i16, ptr %1091, i64 %1064
  store i16 %1090, ptr %1092, align 2, !tbaa !44
  br label %1093

1093:                                             ; preds = %1089, %1067, %600
  %1094 = icmp eq i32 %6, 0
  br i1 %1094, label %1095, label %1158

1095:                                             ; preds = %1093
  %1096 = getelementptr inbounds i8, ptr %0, i64 32
  %1097 = load i64, ptr %1096, align 8, !tbaa !19
  %1098 = icmp eq i64 %1097, 0
  br i1 %1098, label %1122, label %1099

1099:                                             ; preds = %1095
  %1100 = tail call noundef float asm "lg2.approx.f32 $0, $1;", "=f,f"(float %602) #5, !srcloc !54
  %1101 = getelementptr inbounds i8, ptr %0, i64 372
  %1102 = load i32, ptr %1101, align 4, !tbaa !55
  %1103 = icmp eq i32 %1102, 0
  %1104 = fmul float %603, 0x3FF7154760000000
  %1105 = fadd float %1104, %1100
  %1106 = fmul float %1100, 0x3FE62E4300000000
  %1107 = fadd float %603, %1106
  %1108 = select i1 %1103, float %1107, float %1105
  %1109 = inttoptr i64 %1097 to ptr
  %1110 = getelementptr inbounds i8, ptr %0, i64 184
  %1111 = load i64, ptr %1110, align 8, !tbaa !19
  %1112 = mul i64 %1111, %20
  %1113 = getelementptr inbounds i8, ptr %0, i64 192
  %1114 = load i64, ptr %1113, align 8, !tbaa !19
  %1115 = mul i64 %1114, %477
  %1116 = getelementptr inbounds i8, ptr %0, i64 200
  %1117 = load i64, ptr %1116, align 8, !tbaa !19
  %1118 = mul i64 %1117, %482
  %1119 = getelementptr float, ptr %1109, i64 %1112
  %1120 = getelementptr float, ptr %1119, i64 %1115
  %1121 = getelementptr float, ptr %1120, i64 %1118
  store float %1108, ptr %1121, align 4, !tbaa !39
  br label %1122

1122:                                             ; preds = %1099, %1095
  %1123 = getelementptr inbounds i8, ptr %0, i64 40
  %1124 = load i64, ptr %1123, align 8, !tbaa !19
  %1125 = icmp eq i64 %1124, 0
  br i1 %1125, label %1140, label %1126

1126:                                             ; preds = %1122
  %1127 = inttoptr i64 %1124 to ptr
  %1128 = getelementptr inbounds i8, ptr %0, i64 216
  %1129 = load i64, ptr %1128, align 8, !tbaa !19
  %1130 = mul i64 %1129, %20
  %1131 = getelementptr inbounds i8, ptr %0, i64 224
  %1132 = load i64, ptr %1131, align 8, !tbaa !19
  %1133 = mul i64 %1132, %477
  %1134 = getelementptr inbounds i8, ptr %0, i64 232
  %1135 = load i64, ptr %1134, align 8, !tbaa !19
  %1136 = mul i64 %1135, %482
  %1137 = getelementptr float, ptr %1127, i64 %1130
  %1138 = getelementptr float, ptr %1137, i64 %1133
  %1139 = getelementptr float, ptr %1138, i64 %1136
  store float %603, ptr %1139, align 4, !tbaa !39
  br label %1140

1140:                                             ; preds = %1126, %1122
  %1141 = getelementptr inbounds i8, ptr %0, i64 48
  %1142 = load i64, ptr %1141, align 8, !tbaa !19
  %1143 = icmp eq i64 %1142, 0
  br i1 %1143, label %1158, label %1144

1144:                                             ; preds = %1140
  %1145 = inttoptr i64 %1142 to ptr
  %1146 = getelementptr inbounds i8, ptr %0, i64 248
  %1147 = load i64, ptr %1146, align 8, !tbaa !19
  %1148 = mul i64 %1147, %20
  %1149 = getelementptr inbounds i8, ptr %0, i64 256
  %1150 = load i64, ptr %1149, align 8, !tbaa !19
  %1151 = mul i64 %1150, %477
  %1152 = getelementptr inbounds i8, ptr %0, i64 264
  %1153 = load i64, ptr %1152, align 8, !tbaa !19
  %1154 = mul i64 %1153, %482
  %1155 = getelementptr float, ptr %1145, i64 %1148
  %1156 = getelementptr float, ptr %1155, i64 %1151
  %1157 = getelementptr float, ptr %1156, i64 %1154
  store float %602, ptr %1157, align 4, !tbaa !39
  br label %1158

1158:                                             ; preds = %1093, %1140, %1144
  ret void
}

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier0() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #2

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smax.i64(i64, i64) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umin.i32(i32, i32) #3

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { convergent nocallback nounwind }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind }
attributes #5 = { convergent nounwind memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3}
!nvvm.annotations = !{!4, !5, !6}
!llvm.ident = !{!7}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!3 = !{i32 7, !"frame-pointer", i32 2}
!4 = !{ptr @nvk_cudnn_sdpa_forward, !"kernel", i32 1}
!5 = !{ptr @nvk_cudnn_sdpa_forward_bias_v1, !"kernel", i32 1}
!6 = !{ptr @nvk_cudnn_sdpa_forward_sink_v1, !"kernel", i32 1}
!7 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!8 = !{!9, !13, i64 340}
!9 = !{!"_ZTS29nvk_cudnn_sdpa_forward_params", !10, i64 0, !10, i64 56, !12, i64 280, !10, i64 288, !10, i64 304, !10, i64 320, !13, i64 328, !13, i64 332, !13, i64 336, !13, i64 340, !13, i64 344, !13, i64 348, !13, i64 352, !10, i64 356, !13, i64 372, !14, i64 376, !13, i64 380, !10, i64 384, !15, i64 512}
!10 = !{!"omnipotent char", !11, i64 0}
!11 = !{!"Simple C++ TBAA"}
!12 = !{!"long long", !10, i64 0}
!13 = !{!"int", !10, i64 0}
!14 = !{!"float", !10, i64 0}
!15 = !{!"_ZTS22nvk_cudnn_sdpa_dropout", !12, i64 0, !12, i64 8, !12, i64 16, !10, i64 24, !13, i64 56, !14, i64 60}
!16 = !{!9, !13, i64 328}
!17 = !{!9, !13, i64 332}
!18 = !{!9, !13, i64 336}
!19 = !{!12, !12, i64 0}
!20 = !{!13, !13, i64 0}
!21 = !{!9, !13, i64 344}
!22 = !{!23, !13, i64 56}
!23 = !{!"_ZTS19nvk_cudnn_sdpa_band", !10, i64 0, !12, i64 48, !13, i64 56, !13, i64 60}
!24 = !{!23, !13, i64 60}
!25 = !{!26, !12, i64 0}
!26 = !{!"_ZTS21nvk_cudnn_sdpa_length", !12, i64 0, !12, i64 8, !13, i64 16, !13, i64 20}
!27 = !{!26, !13, i64 20}
!28 = !{!26, !13, i64 16}
!29 = !{!26, !12, i64 8}
!30 = !{!23, !12, i64 48}
!31 = !{!9, !14, i64 376}
!32 = !{!9, !12, i64 280}
!33 = !{i64 58687}
!34 = !{!15, !12, i64 0}
!35 = !{!15, !12, i64 8}
!36 = !{!15, !13, i64 56}
!37 = !{!15, !14, i64 60}
!38 = !{!9, !12, i64 528}
!39 = !{!14, !14, i64 0}
!40 = distinct !{!40, !41}
!41 = !{!"llvm.loop.mustprogress"}
!42 = !{!9, !13, i64 352}
!43 = !{!9, !13, i64 348}
!44 = !{!45, !45, i64 0}
!45 = !{!"short", !10, i64 0}
!46 = !{i64 54907}
!47 = !{i64 3115}
!48 = distinct !{!48, !41}
!49 = !{i64 57579}
!50 = !{i64 4705}
!51 = distinct !{!51, !41}
!52 = distinct !{!52, !41}
!53 = !{i64 55520}
!54 = !{i64 440}
!55 = !{!9, !13, i64 372}
!56 = !{!57, !12, i64 0}
!57 = !{!"_ZTS26nvk_cudnn_sdpa_bias_tensor", !12, i64 0, !10, i64 8, !13, i64 40, !13, i64 44}
!58 = !{!57, !13, i64 40}
!59 = !{!60, !12, i64 624}
!60 = !{!"_ZTS34nvk_cudnn_sdpa_forward_sink_params", !61, i64 0, !12, i64 624, !12, i64 632}
!61 = !{!"_ZTS34nvk_cudnn_sdpa_forward_bias_params", !9, i64 0, !57, i64 576}
!62 = !{!60, !12, i64 632}
