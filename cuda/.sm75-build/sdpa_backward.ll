; ModuleID = 'sdpa_backward.cu'
source_filename = "sdpa_backward.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_sdpa_backward_params = type { %struct.nvk_cudnn_sdpa_forward_params, [4 x i64], [4 x [4 x i64]], [4 x i32], [2 x i64], [2 x [4 x i64]] }
%struct.nvk_cudnn_sdpa_forward_params = type { [7 x i64], [7 x [4 x i64]], i64, [2 x i64], [2 x i64], [2 x i32], i32, i32, i32, i32, i32, i32, i32, [4 x i32], i32, float, i32, [2 x %struct.nvk_cudnn_sdpa_band], %struct.nvk_cudnn_sdpa_dropout }
%struct.nvk_cudnn_sdpa_band = type { [2 x %struct.nvk_cudnn_sdpa_length], i64, i32, i32 }
%struct.nvk_cudnn_sdpa_length = type { i64, i64, i32, i32 }
%struct.nvk_cudnn_sdpa_dropout = type { i64, i64, i64, [4 x i64], i32, float }
%struct.nvk_cudnn_sdpa_backward_bias_params = type { %struct.nvk_cudnn_sdpa_backward_params, %struct.nvk_cudnn_sdpa_bias_tensor, %struct.nvk_cudnn_sdpa_bias_tensor, i32, [4 x i32], i32 }
%struct.nvk_cudnn_sdpa_bias_tensor = type { i64, [4 x i64], i32, i32 }
%struct.nvk_cudnn_sdpa_backward_sink_params = type { %struct.nvk_cudnn_sdpa_backward_bias_params, i64, i64, i64, i64, float, i32 }

@_ZZ25nvk_cudnn_sdpa_backward_qE7weights = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ25nvk_cudnn_sdpa_backward_qE5delta = internal unnamed_addr addrspace(3) global float undef, align 4
@_ZZ33nvk_cudnn_sdpa_backward_q_bias_v1E7weights = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ33nvk_cudnn_sdpa_backward_q_bias_v1E5delta = internal unnamed_addr addrspace(3) global float undef, align 4
@_ZZ25nvk_cudnn_sdpa_backward_kE7weights = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ25nvk_cudnn_sdpa_backward_vE7weights = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ33nvk_cudnn_sdpa_backward_k_bias_v1E7weights = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ33nvk_cudnn_sdpa_backward_v_bias_v1E7weights = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_q(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %3 = getelementptr inbounds i8, ptr %0, i64 340
  %4 = load i32, ptr %3, align 4, !tbaa !13
  %5 = freeze i32 %4
  %6 = udiv i32 %2, %5
  %7 = mul i32 %6, %5
  %8 = sub i32 %2, %7
  %9 = getelementptr inbounds i8, ptr %0, i64 328
  %10 = load i32, ptr %9, align 8, !tbaa !21
  %11 = freeze i32 %10
  %12 = udiv i32 %6, %11
  %13 = mul i32 %12, %11
  %14 = sub i32 %6, %13
  %15 = zext nneg i32 %12 to i64
  %16 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %17 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %18 = shl nuw nsw i32 %17, 7
  %19 = add nuw nsw i32 %18, %16
  %20 = getelementptr inbounds i8, ptr %0, i64 332
  %21 = load i32, ptr %20, align 4, !tbaa !22
  %22 = udiv i32 %10, %21
  %23 = udiv i32 %14, %22
  %24 = getelementptr inbounds i8, ptr %0, i64 288
  %25 = load i64, ptr %24, align 8, !tbaa !23
  %26 = icmp eq i64 %25, 0
  br i1 %26, label %50, label %27

27:                                               ; preds = %1
  %28 = getelementptr inbounds i8, ptr %0, i64 320
  %29 = getelementptr inbounds i8, ptr %0, i64 304
  %30 = load i32, ptr %28, align 8, !tbaa !24
  %31 = load i64, ptr %29, align 8, !tbaa !23
  %32 = mul i64 %31, %15
  %33 = icmp eq i32 %30, 4
  %34 = inttoptr i64 %25 to ptr
  br i1 %33, label %35, label %39

35:                                               ; preds = %27
  %36 = getelementptr inbounds i32, ptr %34, i64 %32
  %37 = load i32, ptr %36, align 4, !tbaa !24
  %38 = sext i32 %37 to i64
  br label %42

39:                                               ; preds = %27
  %40 = getelementptr inbounds i64, ptr %34, i64 %32
  %41 = load i64, ptr %40, align 8, !tbaa !23
  br label %42

42:                                               ; preds = %39, %35
  %43 = phi i64 [ %38, %35 ], [ %41, %39 ]
  %44 = icmp slt i64 %43, 1
  %45 = zext i32 %4 to i64
  %46 = icmp slt i64 %43, %45
  %47 = trunc i64 %43 to i32
  %48 = select i1 %46, i32 %47, i32 %4
  %49 = select i1 %44, i32 0, i32 %48
  br label %50

50:                                               ; preds = %1, %42
  %51 = phi i32 [ %49, %42 ], [ %4, %1 ]
  %52 = icmp ugt i32 %51, %8
  br i1 %52, label %53, label %85

53:                                               ; preds = %50
  %54 = getelementptr inbounds i8, ptr %0, i64 344
  %55 = load i32, ptr %54, align 8, !tbaa !25
  %56 = getelementptr inbounds i8, ptr %0, i64 296
  %57 = load i64, ptr %56, align 8, !tbaa !23
  %58 = icmp eq i64 %57, 0
  br i1 %58, label %82, label %59

59:                                               ; preds = %53
  %60 = getelementptr inbounds i8, ptr %0, i64 324
  %61 = load i32, ptr %60, align 4, !tbaa !24
  %62 = getelementptr inbounds i8, ptr %0, i64 312
  %63 = load i64, ptr %62, align 8, !tbaa !23
  %64 = mul i64 %63, %15
  %65 = icmp eq i32 %61, 4
  %66 = inttoptr i64 %57 to ptr
  br i1 %65, label %67, label %71

67:                                               ; preds = %59
  %68 = getelementptr inbounds i32, ptr %66, i64 %64
  %69 = load i32, ptr %68, align 4, !tbaa !24
  %70 = sext i32 %69 to i64
  br label %74

71:                                               ; preds = %59
  %72 = getelementptr inbounds i64, ptr %66, i64 %64
  %73 = load i64, ptr %72, align 8, !tbaa !23
  br label %74

74:                                               ; preds = %71, %67
  %75 = phi i64 [ %70, %67 ], [ %73, %71 ]
  %76 = icmp slt i64 %75, 1
  %77 = zext i32 %55 to i64
  %78 = icmp slt i64 %75, %77
  %79 = trunc i64 %75 to i32
  %80 = select i1 %78, i32 %79, i32 %55
  %81 = select i1 %76, i32 0, i32 %80
  br label %82

82:                                               ; preds = %53, %74
  %83 = phi i32 [ %81, %74 ], [ %55, %53 ]
  %84 = zext i32 %83 to i64
  br label %85

85:                                               ; preds = %82, %50
  %86 = phi i64 [ %84, %82 ], [ 0, %50 ]
  %87 = getelementptr inbounds i8, ptr %0, i64 448
  %88 = getelementptr inbounds i8, ptr %0, i64 440
  %89 = load i32, ptr %88, align 8, !tbaa !26
  %90 = icmp eq i32 %89, 0
  br i1 %90, label %173, label %91

91:                                               ; preds = %85
  %92 = getelementptr inbounds i8, ptr %0, i64 444
  %93 = load i32, ptr %92, align 4, !tbaa !28
  %94 = icmp eq i32 %93, 0
  br i1 %94, label %165, label %95

95:                                               ; preds = %91
  %96 = getelementptr inbounds i8, ptr %0, i64 384
  %97 = getelementptr inbounds i8, ptr %0, i64 408
  %98 = load i64, ptr %96, align 8, !tbaa !29
  %99 = icmp eq i64 %98, 0
  br i1 %99, label %100, label %104

100:                                              ; preds = %95
  %101 = getelementptr inbounds i8, ptr %0, i64 404
  %102 = load i32, ptr %101, align 4, !tbaa !31
  %103 = tail call i32 @llvm.umin.i32(i32 %102, i32 %4)
  br label %127

104:                                              ; preds = %95
  %105 = getelementptr inbounds i8, ptr %0, i64 400
  %106 = load i32, ptr %105, align 8, !tbaa !32
  %107 = getelementptr inbounds i8, ptr %0, i64 392
  %108 = load i64, ptr %107, align 8, !tbaa !33
  %109 = mul i64 %108, %15
  %110 = icmp eq i32 %106, 4
  %111 = inttoptr i64 %98 to ptr
  br i1 %110, label %112, label %116

112:                                              ; preds = %104
  %113 = getelementptr inbounds i32, ptr %111, i64 %109
  %114 = load i32, ptr %113, align 4, !tbaa !24
  %115 = sext i32 %114 to i64
  br label %119

116:                                              ; preds = %104
  %117 = getelementptr inbounds i64, ptr %111, i64 %109
  %118 = load i64, ptr %117, align 8, !tbaa !23
  br label %119

119:                                              ; preds = %116, %112
  %120 = phi i64 [ %115, %112 ], [ %118, %116 ]
  %121 = icmp slt i64 %120, 1
  %122 = zext i32 %4 to i64
  %123 = icmp slt i64 %120, %122
  %124 = trunc i64 %120 to i32
  %125 = select i1 %123, i32 %124, i32 %4
  %126 = select i1 %121, i32 0, i32 %125
  br label %127

127:                                              ; preds = %100, %119
  %128 = phi i32 [ %126, %119 ], [ %103, %100 ]
  %129 = zext i32 %128 to i64
  %130 = load i64, ptr %97, align 8, !tbaa !29
  %131 = getelementptr inbounds i8, ptr %0, i64 344
  %132 = load i32, ptr %131, align 8, !tbaa !25
  %133 = icmp eq i64 %130, 0
  br i1 %133, label %134, label %138

134:                                              ; preds = %127
  %135 = getelementptr inbounds i8, ptr %0, i64 428
  %136 = load i32, ptr %135, align 4, !tbaa !31
  %137 = tail call i32 @llvm.umin.i32(i32 %136, i32 %132)
  br label %161

138:                                              ; preds = %127
  %139 = getelementptr inbounds i8, ptr %0, i64 424
  %140 = load i32, ptr %139, align 8, !tbaa !32
  %141 = getelementptr inbounds i8, ptr %0, i64 416
  %142 = load i64, ptr %141, align 8, !tbaa !33
  %143 = mul i64 %142, %15
  %144 = icmp eq i32 %140, 4
  %145 = inttoptr i64 %130 to ptr
  br i1 %144, label %146, label %150

146:                                              ; preds = %138
  %147 = getelementptr inbounds i32, ptr %145, i64 %143
  %148 = load i32, ptr %147, align 4, !tbaa !24
  %149 = sext i32 %148 to i64
  br label %153

150:                                              ; preds = %138
  %151 = getelementptr inbounds i64, ptr %145, i64 %143
  %152 = load i64, ptr %151, align 8, !tbaa !23
  br label %153

153:                                              ; preds = %150, %146
  %154 = phi i64 [ %149, %146 ], [ %152, %150 ]
  %155 = icmp slt i64 %154, 1
  %156 = zext i32 %132 to i64
  %157 = icmp slt i64 %154, %156
  %158 = trunc i64 %154 to i32
  %159 = select i1 %157, i32 %158, i32 %132
  %160 = select i1 %155, i32 0, i32 %159
  br label %161

161:                                              ; preds = %134, %153
  %162 = phi i32 [ %160, %153 ], [ %137, %134 ]
  %163 = zext i32 %162 to i64
  %164 = sub nsw i64 %163, %129
  br label %165

165:                                              ; preds = %91, %161
  %166 = phi i64 [ %164, %161 ], [ 0, %91 ]
  %167 = getelementptr inbounds i8, ptr %0, i64 432
  %168 = load i64, ptr %167, align 8, !tbaa !34
  %169 = add nuw nsw i32 %8, 1
  %170 = zext nneg i32 %169 to i64
  %171 = add nsw i64 %166, %170
  %172 = sub i64 %171, %168
  br label %173

173:                                              ; preds = %165, %85
  %174 = phi i64 [ %172, %165 ], [ 0, %85 ]
  %175 = getelementptr inbounds i8, ptr %0, i64 504
  %176 = load i32, ptr %175, align 8, !tbaa !26
  %177 = icmp eq i32 %176, 0
  br i1 %177, label %259, label %178

178:                                              ; preds = %173
  %179 = getelementptr inbounds i8, ptr %0, i64 508
  %180 = load i32, ptr %179, align 4, !tbaa !28
  %181 = icmp eq i32 %180, 0
  br i1 %181, label %251, label %182

182:                                              ; preds = %178
  %183 = getelementptr inbounds i8, ptr %0, i64 472
  %184 = load i64, ptr %87, align 8, !tbaa !29
  %185 = icmp eq i64 %184, 0
  br i1 %185, label %186, label %190

186:                                              ; preds = %182
  %187 = getelementptr inbounds i8, ptr %0, i64 468
  %188 = load i32, ptr %187, align 4, !tbaa !31
  %189 = tail call i32 @llvm.umin.i32(i32 %188, i32 %4)
  br label %213

190:                                              ; preds = %182
  %191 = getelementptr inbounds i8, ptr %0, i64 464
  %192 = load i32, ptr %191, align 8, !tbaa !32
  %193 = getelementptr inbounds i8, ptr %0, i64 456
  %194 = load i64, ptr %193, align 8, !tbaa !33
  %195 = mul i64 %194, %15
  %196 = icmp eq i32 %192, 4
  %197 = inttoptr i64 %184 to ptr
  br i1 %196, label %198, label %202

198:                                              ; preds = %190
  %199 = getelementptr inbounds i32, ptr %197, i64 %195
  %200 = load i32, ptr %199, align 4, !tbaa !24
  %201 = sext i32 %200 to i64
  br label %205

202:                                              ; preds = %190
  %203 = getelementptr inbounds i64, ptr %197, i64 %195
  %204 = load i64, ptr %203, align 8, !tbaa !23
  br label %205

205:                                              ; preds = %202, %198
  %206 = phi i64 [ %201, %198 ], [ %204, %202 ]
  %207 = icmp slt i64 %206, 1
  %208 = zext i32 %4 to i64
  %209 = icmp slt i64 %206, %208
  %210 = trunc i64 %206 to i32
  %211 = select i1 %209, i32 %210, i32 %4
  %212 = select i1 %207, i32 0, i32 %211
  br label %213

213:                                              ; preds = %186, %205
  %214 = phi i32 [ %212, %205 ], [ %189, %186 ]
  %215 = zext i32 %214 to i64
  %216 = load i64, ptr %183, align 8, !tbaa !29
  %217 = getelementptr inbounds i8, ptr %0, i64 344
  %218 = load i32, ptr %217, align 8, !tbaa !25
  %219 = icmp eq i64 %216, 0
  br i1 %219, label %220, label %224

220:                                              ; preds = %213
  %221 = getelementptr inbounds i8, ptr %0, i64 492
  %222 = load i32, ptr %221, align 4, !tbaa !31
  %223 = tail call i32 @llvm.umin.i32(i32 %222, i32 %218)
  br label %247

224:                                              ; preds = %213
  %225 = getelementptr inbounds i8, ptr %0, i64 488
  %226 = load i32, ptr %225, align 8, !tbaa !32
  %227 = getelementptr inbounds i8, ptr %0, i64 480
  %228 = load i64, ptr %227, align 8, !tbaa !33
  %229 = mul i64 %228, %15
  %230 = icmp eq i32 %226, 4
  %231 = inttoptr i64 %216 to ptr
  br i1 %230, label %232, label %236

232:                                              ; preds = %224
  %233 = getelementptr inbounds i32, ptr %231, i64 %229
  %234 = load i32, ptr %233, align 4, !tbaa !24
  %235 = sext i32 %234 to i64
  br label %239

236:                                              ; preds = %224
  %237 = getelementptr inbounds i64, ptr %231, i64 %229
  %238 = load i64, ptr %237, align 8, !tbaa !23
  br label %239

239:                                              ; preds = %236, %232
  %240 = phi i64 [ %235, %232 ], [ %238, %236 ]
  %241 = icmp slt i64 %240, 1
  %242 = zext i32 %218 to i64
  %243 = icmp slt i64 %240, %242
  %244 = trunc i64 %240 to i32
  %245 = select i1 %243, i32 %244, i32 %218
  %246 = select i1 %241, i32 0, i32 %245
  br label %247

247:                                              ; preds = %220, %239
  %248 = phi i32 [ %246, %239 ], [ %223, %220 ]
  %249 = zext i32 %248 to i64
  %250 = sub nsw i64 %249, %215
  br label %251

251:                                              ; preds = %178, %247
  %252 = phi i64 [ %250, %247 ], [ 0, %178 ]
  %253 = getelementptr inbounds i8, ptr %0, i64 496
  %254 = load i64, ptr %253, align 8, !tbaa !34
  %255 = add nuw nsw i32 %8, 1
  %256 = zext nneg i32 %255 to i64
  %257 = add nsw i64 %252, %256
  %258 = add i64 %257, %254
  br label %259

259:                                              ; preds = %173, %251
  %260 = phi i64 [ %258, %251 ], [ %86, %173 ]
  %261 = tail call i64 @llvm.smax.i64(i64 %174, i64 0)
  %262 = tail call i64 @llvm.smin.i64(i64 %260, i64 %86)
  %263 = tail call i64 @llvm.smax.i64(i64 %262, i64 0)
  %264 = getelementptr inbounds i8, ptr %0, i64 376
  %265 = load float, ptr %264, align 8, !tbaa !35
  %266 = getelementptr inbounds i8, ptr %0, i64 280
  %267 = load i64, ptr %266, align 8, !tbaa !36
  %268 = icmp eq i64 %267, 0
  br i1 %268, label %271, label %269

269:                                              ; preds = %259
  %270 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %267) #4, !srcloc !37
  br label %271

271:                                              ; preds = %259, %269
  %272 = phi float [ %270, %269 ], [ %265, %259 ]
  %273 = getelementptr inbounds i8, ptr %0, i64 512
  %274 = load i64, ptr %273, align 8, !tbaa !38
  %275 = icmp eq i64 %274, 0
  br i1 %275, label %287, label %276

276:                                              ; preds = %271
  %277 = inttoptr i64 %274 to ptr
  %278 = load i64, ptr %277, align 8, !tbaa !23
  %279 = getelementptr inbounds i8, ptr %0, i64 520
  %280 = load i64, ptr %279, align 8, !tbaa !39
  %281 = inttoptr i64 %280 to ptr
  %282 = load i64, ptr %281, align 8, !tbaa !23
  %283 = getelementptr inbounds i8, ptr %0, i64 568
  %284 = load i32, ptr %283, align 8, !tbaa !40
  %285 = getelementptr inbounds i8, ptr %0, i64 572
  %286 = load float, ptr %285, align 4, !tbaa !41
  br label %287

287:                                              ; preds = %271, %276
  %288 = phi i64 [ %282, %276 ], [ 0, %271 ]
  %289 = phi i32 [ %284, %276 ], [ 0, %271 ]
  %290 = phi float [ %286, %276 ], [ 1.000000e+00, %271 ]
  %291 = phi i64 [ %278, %276 ], [ 0, %271 ]
  %292 = zext nneg i32 %2 to i64
  %293 = icmp eq i32 %17, 0
  br i1 %293, label %294, label %468

294:                                              ; preds = %287
  %295 = getelementptr inbounds i8, ptr %0, i64 528
  %296 = load i64, ptr %295, align 8, !tbaa !42
  %297 = icmp eq i64 %296, 0
  br i1 %297, label %468, label %298

298:                                              ; preds = %294
  %299 = getelementptr inbounds i8, ptr %0, i64 344
  %300 = load i32, ptr %299, align 8, !tbaa !25
  %301 = zext i32 %300 to i64
  %302 = icmp ult i32 %16, %300
  br i1 %302, label %303, label %468

303:                                              ; preds = %298
  %304 = zext nneg i32 %16 to i64
  %305 = inttoptr i64 %296 to ptr
  %306 = getelementptr inbounds i8, ptr %0, i64 552
  %307 = load i64, ptr %306, align 8, !tbaa !23
  %308 = zext nneg i32 %8 to i64
  %309 = mul i64 %307, %308
  %310 = getelementptr inbounds i8, ptr %0, i64 544
  %311 = load i64, ptr %310, align 8, !tbaa !23
  %312 = zext nneg i32 %14 to i64
  %313 = mul i64 %311, %312
  %314 = getelementptr inbounds i8, ptr %0, i64 536
  %315 = load i64, ptr %314, align 8, !tbaa !23
  %316 = mul i64 %315, %15
  %317 = mul nuw nsw i64 %301, %292
  %318 = fcmp oeq float %290, 0.000000e+00
  %319 = icmp eq i32 %289, 0
  %320 = trunc i64 %291 to i32
  %321 = lshr i64 %291, 32
  %322 = trunc nuw i64 %321 to i32
  %323 = getelementptr inbounds i8, ptr %0, i64 560
  %324 = load i64, ptr %323, align 8
  %325 = getelementptr float, ptr %305, i64 %316
  %326 = getelementptr float, ptr %325, i64 %313
  %327 = getelementptr float, ptr %326, i64 %309
  %328 = select i1 %318, i1 true, i1 %319
  %329 = xor i1 %318, true
  %330 = add i64 %291, 2654435769
  %331 = add nuw nsw i64 %321, 3144134277
  %332 = and i64 %291, 4294967295
  %333 = add i64 %291, 1013904242
  %334 = add nuw nsw i64 %321, 1993301258
  %335 = and i64 %330, 4294967295
  %336 = add i64 %291, 3668340011
  %337 = add nuw nsw i64 %321, 842468239
  %338 = add i64 %291, 2027808484
  %339 = add nuw nsw i64 %321, 3986602516
  %340 = add i64 %291, 387276957
  %341 = add nuw nsw i64 %321, 2835769497
  %342 = add i64 %291, 3041712726
  %343 = add nuw nsw i64 %321, 1684936478
  %344 = add i64 %291, 1401181199
  %345 = add nuw nsw i64 %321, 534103459
  %346 = add i64 %291, 4055616968
  %347 = add nuw nsw i64 %321, 3678237736
  %348 = add i32 %320, -1879881855
  %349 = add i32 %322, -1767562579
  br label %350

350:                                              ; preds = %303, %461
  %351 = phi i64 [ %304, %303 ], [ %466, %461 ]
  br i1 %328, label %461, label %352

352:                                              ; preds = %350
  %353 = add i64 %351, %288
  %354 = add i64 %353, %317
  %355 = lshr i64 %354, 2
  %356 = lshr i64 %354, 34
  %357 = and i64 %355, 4294967295
  %358 = mul nuw i64 %357, 3528531795
  %359 = xor i64 %358, %291
  %360 = lshr i64 %359, 32
  %361 = xor i64 %332, %356
  %362 = mul nuw i64 %361, 3528531795
  %363 = mul nuw i64 %360, 3449720151
  %364 = lshr i64 %363, 32
  %365 = lshr i64 %362, 32
  %366 = xor i64 %365, %331
  %367 = xor i64 %366, %358
  %368 = xor i64 %335, %364
  %369 = mul nuw i64 %368, 3528531795
  %370 = and i64 %367, 4294967295
  %371 = mul nuw i64 %370, 3449720151
  %372 = lshr i64 %371, 32
  %373 = xor i64 %372, %333
  %374 = xor i64 %373, %363
  %375 = lshr i64 %369, 32
  %376 = xor i64 %375, %334
  %377 = xor i64 %376, %362
  %378 = and i64 %374, 4294967295
  %379 = mul nuw i64 %378, 3528531795
  %380 = and i64 %377, 4294967295
  %381 = mul nuw i64 %380, 3449720151
  %382 = lshr i64 %381, 32
  %383 = xor i64 %382, %336
  %384 = xor i64 %383, %371
  %385 = lshr i64 %379, 32
  %386 = xor i64 %385, %337
  %387 = xor i64 %386, %369
  %388 = and i64 %384, 4294967295
  %389 = mul nuw i64 %388, 3528531795
  %390 = and i64 %387, 4294967295
  %391 = mul nuw i64 %390, 3449720151
  %392 = lshr i64 %391, 32
  %393 = xor i64 %392, %338
  %394 = xor i64 %393, %381
  %395 = lshr i64 %389, 32
  %396 = xor i64 %395, %339
  %397 = xor i64 %396, %379
  %398 = and i64 %394, 4294967295
  %399 = mul nuw i64 %398, 3528531795
  %400 = and i64 %397, 4294967295
  %401 = mul nuw i64 %400, 3449720151
  %402 = lshr i64 %401, 32
  %403 = xor i64 %402, %340
  %404 = xor i64 %403, %391
  %405 = lshr i64 %399, 32
  %406 = xor i64 %405, %341
  %407 = xor i64 %406, %389
  %408 = and i64 %404, 4294967295
  %409 = mul nuw i64 %408, 3528531795
  %410 = and i64 %407, 4294967295
  %411 = mul nuw i64 %410, 3449720151
  %412 = lshr i64 %411, 32
  %413 = xor i64 %412, %342
  %414 = xor i64 %413, %401
  %415 = lshr i64 %409, 32
  %416 = xor i64 %415, %343
  %417 = xor i64 %416, %399
  %418 = and i64 %414, 4294967295
  %419 = mul nuw i64 %418, 3528531795
  %420 = and i64 %417, 4294967295
  %421 = mul nuw i64 %420, 3449720151
  %422 = lshr i64 %421, 32
  %423 = xor i64 %422, %344
  %424 = xor i64 %423, %411
  %425 = lshr i64 %419, 32
  %426 = xor i64 %425, %345
  %427 = xor i64 %426, %409
  %428 = and i64 %424, 4294967295
  %429 = mul nuw i64 %428, 3528531795
  %430 = and i64 %427, 4294967295
  %431 = mul nuw i64 %430, 3449720151
  %432 = lshr i64 %431, 32
  %433 = xor i64 %432, %346
  %434 = xor i64 %433, %421
  %435 = lshr i64 %429, 32
  %436 = xor i64 %435, %347
  %437 = xor i64 %436, %419
  %438 = and i64 %434, 4294967295
  %439 = mul nuw i64 %438, 3528531795
  %440 = and i64 %437, 4294967295
  %441 = mul nuw i64 %440, 3449720151
  %442 = lshr i64 %441, 32
  %443 = xor i64 %442, %431
  %444 = trunc i64 %443 to i32
  %445 = xor i32 %348, %444
  %446 = and i64 %354, 3
  switch i64 %446, label %454 [
    i64 0, label %458
    i64 1, label %447
    i64 2, label %449
    i64 3, label %456
  ]

447:                                              ; preds = %352
  %448 = trunc i64 %441 to i32
  br label %458

449:                                              ; preds = %352
  %450 = lshr i64 %439, 32
  %451 = xor i64 %429, %450
  %452 = trunc i64 %451 to i32
  %453 = xor i32 %349, %452
  br label %458

454:                                              ; preds = %352
  unreachable

455:                                              ; preds = %756
  unreachable

456:                                              ; preds = %352
  %457 = trunc i64 %439 to i32
  br label %458

458:                                              ; preds = %352, %456, %449, %447
  %459 = phi i32 [ %457, %456 ], [ %453, %449 ], [ %448, %447 ], [ %445, %352 ]
  %460 = icmp uge i32 %459, %289
  br label %461

461:                                              ; preds = %350, %458
  %462 = phi i1 [ %460, %458 ], [ %329, %350 ]
  %463 = select i1 %462, float 1.000000e+00, float 0.000000e+00
  %464 = mul i64 %324, %351
  %465 = getelementptr float, ptr %327, i64 %464
  store float %463, ptr %465, align 4, !tbaa !43
  %466 = add nuw nsw i64 %351, 128
  %467 = icmp ult i64 %466, %301
  br i1 %467, label %350, label %468, !llvm.loop !44

468:                                              ; preds = %461, %298, %287, %294
  %469 = getelementptr inbounds i8, ptr %0, i64 608
  %470 = getelementptr inbounds i8, ptr %0, i64 704
  %471 = load i64, ptr %470, align 8, !tbaa !23
  %472 = mul i64 %471, %15
  %473 = zext nneg i32 %14 to i64
  %474 = getelementptr inbounds i8, ptr %0, i64 712
  %475 = load i64, ptr %474, align 8, !tbaa !23
  %476 = mul i64 %475, %473
  %477 = add i64 %476, %472
  %478 = zext nneg i32 %8 to i64
  %479 = getelementptr inbounds i8, ptr %0, i64 720
  %480 = load i64, ptr %479, align 8, !tbaa !23
  %481 = mul i64 %480, %478
  %482 = add i64 %477, %481
  %483 = icmp eq i32 %16, 0
  br i1 %483, label %484, label %590

484:                                              ; preds = %468
  %485 = icmp sgt i64 %262, %261
  br i1 %485, label %492, label %486

486:                                              ; preds = %484
  %487 = icmp ne i32 %17, 0
  %488 = getelementptr inbounds i8, ptr %0, i64 752
  %489 = load i64, ptr %488, align 8
  %490 = icmp eq i64 %489, 0
  %491 = select i1 %487, i1 true, i1 %490
  br i1 %491, label %590, label %492

492:                                              ; preds = %486, %484
  %493 = getelementptr inbounds i8, ptr %0, i64 152
  %494 = load i64, ptr %493, align 8, !tbaa !23
  %495 = mul i64 %494, %15
  %496 = getelementptr inbounds i8, ptr %0, i64 160
  %497 = load i64, ptr %496, align 8, !tbaa !23
  %498 = mul i64 %497, %473
  %499 = add i64 %498, %495
  %500 = getelementptr inbounds i8, ptr %0, i64 168
  %501 = load i64, ptr %500, align 8, !tbaa !23
  %502 = mul i64 %501, %478
  %503 = add i64 %499, %502
  %504 = getelementptr inbounds i8, ptr %0, i64 352
  %505 = load i32, ptr %504, align 8, !tbaa !46
  %506 = icmp eq i32 %505, 0
  br i1 %506, label %565, label %507

507:                                              ; preds = %492
  %508 = getelementptr inbounds i8, ptr %0, i64 600
  %509 = load i64, ptr %508, align 8, !tbaa !23
  %510 = getelementptr inbounds i8, ptr %0, i64 728
  %511 = load i64, ptr %510, align 8, !tbaa !23
  %512 = getelementptr inbounds i8, ptr %0, i64 748
  %513 = load i32, ptr %512, align 4, !tbaa !24
  %514 = icmp eq i32 %513, 0
  %515 = inttoptr i64 %509 to ptr
  %516 = icmp eq i32 %513, 2
  %517 = getelementptr inbounds i8, ptr %0, i64 24
  %518 = load i64, ptr %517, align 8
  %519 = getelementptr inbounds i8, ptr %0, i64 176
  %520 = load i64, ptr %519, align 8
  %521 = getelementptr inbounds i8, ptr %0, i64 368
  %522 = load i32, ptr %521, align 8
  %523 = icmp eq i32 %522, 0
  %524 = inttoptr i64 %518 to ptr
  %525 = icmp eq i32 %522, 2
  br label %526

526:                                              ; preds = %507, %560
  %527 = phi float [ 0.000000e+00, %507 ], [ %562, %560 ]
  %528 = phi i32 [ 0, %507 ], [ %563, %560 ]
  %529 = zext i32 %528 to i64
  %530 = mul i64 %511, %529
  %531 = add i64 %530, %482
  br i1 %514, label %532, label %535

532:                                              ; preds = %526
  %533 = getelementptr inbounds float, ptr %515, i64 %531
  %534 = load float, ptr %533, align 4, !tbaa !43
  br label %544

535:                                              ; preds = %526
  %536 = getelementptr inbounds i16, ptr %515, i64 %531
  %537 = load i16, ptr %536, align 2, !tbaa !48
  br i1 %516, label %538, label %540

538:                                              ; preds = %535
  %539 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %537) #5, !srcloc !50
  br label %544

540:                                              ; preds = %535
  %541 = zext i16 %537 to i32
  %542 = shl nuw i32 %541, 16
  %543 = bitcast i32 %542 to float
  br label %544

544:                                              ; preds = %532, %538, %540
  %545 = phi float [ %534, %532 ], [ %539, %538 ], [ %543, %540 ]
  %546 = mul i64 %520, %529
  %547 = add i64 %503, %546
  br i1 %523, label %548, label %551

548:                                              ; preds = %544
  %549 = getelementptr inbounds float, ptr %524, i64 %547
  %550 = load float, ptr %549, align 4, !tbaa !43
  br label %560

551:                                              ; preds = %544
  %552 = getelementptr inbounds i16, ptr %524, i64 %547
  %553 = load i16, ptr %552, align 2, !tbaa !48
  br i1 %525, label %554, label %556

554:                                              ; preds = %551
  %555 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %553) #5, !srcloc !50
  br label %560

556:                                              ; preds = %551
  %557 = zext i16 %553 to i32
  %558 = shl nuw i32 %557, 16
  %559 = bitcast i32 %558 to float
  br label %560

560:                                              ; preds = %548, %554, %556
  %561 = phi float [ %550, %548 ], [ %555, %554 ], [ %559, %556 ]
  %562 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %545, float %561, float %527) #5, !srcloc !51
  %563 = add nuw i32 %528, 1
  %564 = icmp eq i32 %563, %505
  br i1 %564, label %565, label %526, !llvm.loop !52

565:                                              ; preds = %560, %492
  %566 = phi float [ 0.000000e+00, %492 ], [ %562, %560 ]
  store float %566, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_qE5delta to ptr), align 4, !tbaa !43
  %567 = icmp ne i32 %17, 0
  %568 = getelementptr inbounds i8, ptr %0, i64 752
  %569 = load i64, ptr %568, align 8
  %570 = icmp eq i64 %569, 0
  %571 = select i1 %567, i1 true, i1 %570
  br i1 %571, label %590, label %572

572:                                              ; preds = %565
  %573 = uitofp i32 %289 to float
  %574 = fmul float %573, 0x3DF0000000000000
  %575 = fsub float 1.000000e+00, %574
  %576 = fmul float %575, %566
  %577 = getelementptr inbounds i8, ptr %0, i64 768
  %578 = load i64, ptr %577, align 8, !tbaa !23
  %579 = mul i64 %578, %15
  %580 = getelementptr inbounds i8, ptr %0, i64 776
  %581 = load i64, ptr %580, align 8, !tbaa !23
  %582 = mul i64 %581, %473
  %583 = getelementptr inbounds i8, ptr %0, i64 784
  %584 = load i64, ptr %583, align 8, !tbaa !23
  %585 = mul i64 %584, %478
  %586 = inttoptr i64 %569 to ptr
  %587 = getelementptr float, ptr %586, i64 %579
  %588 = getelementptr float, ptr %587, i64 %582
  %589 = getelementptr float, ptr %588, i64 %585
  store float %576, ptr %589, align 4, !tbaa !43
  br label %590

590:                                              ; preds = %572, %565, %486, %468
  %591 = icmp sgt i64 %262, %261
  br i1 %591, label %592, label %998

592:                                              ; preds = %590
  tail call void @llvm.nvvm.barrier0()
  %593 = zext nneg i32 %16 to i64
  %594 = getelementptr inbounds i8, ptr %0, i64 56
  %595 = getelementptr inbounds i8, ptr %0, i64 64
  %596 = getelementptr inbounds i8, ptr %0, i64 72
  %597 = getelementptr inbounds i8, ptr %0, i64 88
  %598 = getelementptr inbounds i8, ptr %0, i64 96
  %599 = getelementptr inbounds i8, ptr %0, i64 104
  %600 = getelementptr inbounds i8, ptr %0, i64 348
  %601 = getelementptr inbounds i8, ptr %0, i64 80
  %602 = getelementptr inbounds i8, ptr %0, i64 356
  %603 = getelementptr inbounds i8, ptr %0, i64 8
  %604 = getelementptr inbounds i8, ptr %0, i64 112
  %605 = getelementptr inbounds i8, ptr %0, i64 360
  %606 = getelementptr inbounds i8, ptr %0, i64 184
  %607 = getelementptr inbounds i8, ptr %0, i64 192
  %608 = getelementptr inbounds i8, ptr %0, i64 200
  %609 = getelementptr inbounds i8, ptr %0, i64 32
  %610 = getelementptr inbounds i8, ptr %0, i64 344
  %611 = fcmp oeq float %290, 0.000000e+00
  %612 = icmp eq i32 %289, 0
  %613 = trunc i64 %291 to i32
  %614 = lshr i64 %291, 32
  %615 = trunc nuw i64 %614 to i32
  %616 = getelementptr inbounds i8, ptr %0, i64 336
  %617 = getelementptr inbounds i8, ptr %0, i64 120
  %618 = getelementptr inbounds i8, ptr %0, i64 128
  %619 = getelementptr inbounds i8, ptr %0, i64 136
  %620 = getelementptr inbounds i8, ptr %0, i64 352
  %621 = getelementptr inbounds i8, ptr %0, i64 600
  %622 = getelementptr inbounds i8, ptr %0, i64 728
  %623 = getelementptr inbounds i8, ptr %0, i64 748
  %624 = getelementptr inbounds i8, ptr %0, i64 16
  %625 = getelementptr inbounds i8, ptr %0, i64 144
  %626 = getelementptr inbounds i8, ptr %0, i64 364
  %627 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_qE7weights to ptr), i64 %593
  %628 = zext nneg i32 %23 to i64
  %629 = zext nneg i32 %19 to i64
  %630 = select i1 %611, i1 true, i1 %612
  %631 = xor i1 %611, true
  %632 = add i64 %291, 2654435769
  %633 = add nuw nsw i64 %614, 3144134277
  %634 = and i64 %291, 4294967295
  %635 = add i64 %291, 1013904242
  %636 = add nuw nsw i64 %614, 1993301258
  %637 = and i64 %632, 4294967295
  %638 = add i64 %291, 3668340011
  %639 = add nuw nsw i64 %614, 842468239
  %640 = add i64 %291, 2027808484
  %641 = add nuw nsw i64 %614, 3986602516
  %642 = add i64 %291, 387276957
  %643 = add nuw nsw i64 %614, 2835769497
  %644 = add i64 %291, 3041712726
  %645 = add nuw nsw i64 %614, 1684936478
  %646 = add i64 %291, 1401181199
  %647 = add nuw nsw i64 %614, 534103459
  %648 = add i64 %291, 4055616968
  %649 = add nuw nsw i64 %614, 3678237736
  %650 = add i32 %613, -1879881855
  %651 = add i32 %615, -1767562579
  br label %652

652:                                              ; preds = %592, %994
  %653 = phi float [ 0.000000e+00, %592 ], [ %995, %994 ]
  %654 = phi i64 [ %261, %592 ], [ %996, %994 ]
  %655 = add nuw i64 %654, %593
  %656 = icmp ult i64 %655, %263
  br i1 %656, label %657, label %946

657:                                              ; preds = %652
  %658 = load i32, ptr %9, align 8, !tbaa !21
  %659 = load i32, ptr %20, align 4, !tbaa !22
  %660 = udiv i32 %658, %659
  %661 = udiv i32 %14, %660
  %662 = load i64, ptr %594, align 8, !tbaa !23
  %663 = mul i64 %662, %15
  %664 = load i64, ptr %595, align 8, !tbaa !23
  %665 = mul i64 %664, %473
  %666 = add i64 %665, %663
  %667 = load i64, ptr %596, align 8, !tbaa !23
  %668 = mul i64 %667, %478
  %669 = add i64 %666, %668
  %670 = load i64, ptr %597, align 8, !tbaa !23
  %671 = mul i64 %670, %15
  %672 = zext nneg i32 %661 to i64
  %673 = load i64, ptr %598, align 8, !tbaa !23
  %674 = mul i64 %673, %672
  %675 = add i64 %674, %671
  %676 = and i64 %655, 4294967295
  %677 = load i64, ptr %599, align 8, !tbaa !23
  %678 = mul i64 %677, %676
  %679 = add i64 %675, %678
  %680 = load i32, ptr %600, align 4, !tbaa !53
  %681 = icmp eq i32 %680, 0
  br i1 %681, label %695, label %682

682:                                              ; preds = %657
  %683 = load i64, ptr %0, align 8, !tbaa !23
  %684 = load i64, ptr %601, align 8, !tbaa !23
  %685 = load i32, ptr %602, align 4, !tbaa !24
  %686 = icmp eq i32 %685, 0
  %687 = inttoptr i64 %683 to ptr
  %688 = icmp eq i32 %685, 2
  %689 = load i64, ptr %603, align 8
  %690 = load i64, ptr %604, align 8
  %691 = load i32, ptr %605, align 8
  %692 = icmp eq i32 %691, 0
  %693 = inttoptr i64 %689 to ptr
  %694 = icmp eq i32 %691, 2
  br label %710

695:                                              ; preds = %744, %657
  %696 = phi float [ 0.000000e+00, %657 ], [ %746, %744 ]
  %697 = load i64, ptr %606, align 8, !tbaa !23
  %698 = mul i64 %697, %15
  %699 = load i64, ptr %607, align 8, !tbaa !23
  %700 = mul i64 %699, %473
  %701 = load i64, ptr %608, align 8, !tbaa !23
  %702 = mul i64 %701, %478
  %703 = load i64, ptr %609, align 8, !tbaa !23
  %704 = inttoptr i64 %703 to ptr
  %705 = getelementptr float, ptr %704, i64 %698
  %706 = getelementptr float, ptr %705, i64 %700
  %707 = getelementptr float, ptr %706, i64 %702
  %708 = load float, ptr %707, align 4, !tbaa !43
  %709 = fcmp oeq float %708, 0xFFF0000000000000
  br i1 %709, label %754, label %749

710:                                              ; preds = %682, %744
  %711 = phi float [ 0.000000e+00, %682 ], [ %746, %744 ]
  %712 = phi i32 [ 0, %682 ], [ %747, %744 ]
  %713 = zext i32 %712 to i64
  %714 = mul i64 %684, %713
  %715 = add i64 %669, %714
  br i1 %686, label %716, label %719

716:                                              ; preds = %710
  %717 = getelementptr inbounds float, ptr %687, i64 %715
  %718 = load float, ptr %717, align 4, !tbaa !43
  br label %728

719:                                              ; preds = %710
  %720 = getelementptr inbounds i16, ptr %687, i64 %715
  %721 = load i16, ptr %720, align 2, !tbaa !48
  br i1 %688, label %722, label %724

722:                                              ; preds = %719
  %723 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %721) #5, !srcloc !50
  br label %728

724:                                              ; preds = %719
  %725 = zext i16 %721 to i32
  %726 = shl nuw i32 %725, 16
  %727 = bitcast i32 %726 to float
  br label %728

728:                                              ; preds = %716, %722, %724
  %729 = phi float [ %718, %716 ], [ %723, %722 ], [ %727, %724 ]
  %730 = mul i64 %690, %713
  %731 = add i64 %679, %730
  br i1 %692, label %732, label %735

732:                                              ; preds = %728
  %733 = getelementptr inbounds float, ptr %693, i64 %731
  %734 = load float, ptr %733, align 4, !tbaa !43
  br label %744

735:                                              ; preds = %728
  %736 = getelementptr inbounds i16, ptr %693, i64 %731
  %737 = load i16, ptr %736, align 2, !tbaa !48
  br i1 %694, label %738, label %740

738:                                              ; preds = %735
  %739 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %737) #5, !srcloc !50
  br label %744

740:                                              ; preds = %735
  %741 = zext i16 %737 to i32
  %742 = shl nuw i32 %741, 16
  %743 = bitcast i32 %742 to float
  br label %744

744:                                              ; preds = %732, %738, %740
  %745 = phi float [ %734, %732 ], [ %739, %738 ], [ %743, %740 ]
  %746 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %729, float %745, float %711) #5, !srcloc !51
  %747 = add nuw i32 %712, 1
  %748 = icmp eq i32 %747, %680
  br i1 %748, label %695, label %710, !llvm.loop !54

749:                                              ; preds = %695
  %750 = fmul float %272, %696
  %751 = fsub float %750, %708
  %752 = fmul float %751, 0x3FF7154760000000
  %753 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %752) #5, !srcloc !55
  br label %754

754:                                              ; preds = %695, %749
  %755 = phi float [ %753, %749 ], [ 0.000000e+00, %695 ]
  br i1 %630, label %866, label %756

756:                                              ; preds = %754
  %757 = load i32, ptr %610, align 8, !tbaa !25
  %758 = zext i32 %757 to i64
  %759 = mul nuw nsw i64 %758, %292
  %760 = add i64 %655, %288
  %761 = add i64 %760, %759
  %762 = lshr i64 %761, 2
  %763 = lshr i64 %761, 34
  %764 = and i64 %762, 4294967295
  %765 = mul nuw i64 %764, 3528531795
  %766 = xor i64 %765, %291
  %767 = lshr i64 %766, 32
  %768 = xor i64 %634, %763
  %769 = mul nuw i64 %768, 3528531795
  %770 = mul nuw i64 %767, 3449720151
  %771 = lshr i64 %770, 32
  %772 = lshr i64 %769, 32
  %773 = xor i64 %772, %633
  %774 = xor i64 %773, %765
  %775 = xor i64 %637, %771
  %776 = mul nuw i64 %775, 3528531795
  %777 = and i64 %774, 4294967295
  %778 = mul nuw i64 %777, 3449720151
  %779 = lshr i64 %778, 32
  %780 = xor i64 %779, %635
  %781 = xor i64 %780, %770
  %782 = lshr i64 %776, 32
  %783 = xor i64 %782, %636
  %784 = xor i64 %783, %769
  %785 = and i64 %781, 4294967295
  %786 = mul nuw i64 %785, 3528531795
  %787 = and i64 %784, 4294967295
  %788 = mul nuw i64 %787, 3449720151
  %789 = lshr i64 %788, 32
  %790 = xor i64 %789, %638
  %791 = xor i64 %790, %778
  %792 = lshr i64 %786, 32
  %793 = xor i64 %792, %639
  %794 = xor i64 %793, %776
  %795 = and i64 %791, 4294967295
  %796 = mul nuw i64 %795, 3528531795
  %797 = and i64 %794, 4294967295
  %798 = mul nuw i64 %797, 3449720151
  %799 = lshr i64 %798, 32
  %800 = xor i64 %799, %640
  %801 = xor i64 %800, %788
  %802 = lshr i64 %796, 32
  %803 = xor i64 %802, %641
  %804 = xor i64 %803, %786
  %805 = and i64 %801, 4294967295
  %806 = mul nuw i64 %805, 3528531795
  %807 = and i64 %804, 4294967295
  %808 = mul nuw i64 %807, 3449720151
  %809 = lshr i64 %808, 32
  %810 = xor i64 %809, %642
  %811 = xor i64 %810, %798
  %812 = lshr i64 %806, 32
  %813 = xor i64 %812, %643
  %814 = xor i64 %813, %796
  %815 = and i64 %811, 4294967295
  %816 = mul nuw i64 %815, 3528531795
  %817 = and i64 %814, 4294967295
  %818 = mul nuw i64 %817, 3449720151
  %819 = lshr i64 %818, 32
  %820 = xor i64 %819, %644
  %821 = xor i64 %820, %808
  %822 = lshr i64 %816, 32
  %823 = xor i64 %822, %645
  %824 = xor i64 %823, %806
  %825 = and i64 %821, 4294967295
  %826 = mul nuw i64 %825, 3528531795
  %827 = and i64 %824, 4294967295
  %828 = mul nuw i64 %827, 3449720151
  %829 = lshr i64 %828, 32
  %830 = xor i64 %829, %646
  %831 = xor i64 %830, %818
  %832 = lshr i64 %826, 32
  %833 = xor i64 %832, %647
  %834 = xor i64 %833, %816
  %835 = and i64 %831, 4294967295
  %836 = mul nuw i64 %835, 3528531795
  %837 = and i64 %834, 4294967295
  %838 = mul nuw i64 %837, 3449720151
  %839 = lshr i64 %838, 32
  %840 = xor i64 %839, %648
  %841 = xor i64 %840, %828
  %842 = lshr i64 %836, 32
  %843 = xor i64 %842, %649
  %844 = xor i64 %843, %826
  %845 = and i64 %841, 4294967295
  %846 = mul nuw i64 %845, 3528531795
  %847 = and i64 %844, 4294967295
  %848 = mul nuw i64 %847, 3449720151
  %849 = lshr i64 %848, 32
  %850 = xor i64 %849, %838
  %851 = trunc i64 %850 to i32
  %852 = xor i32 %650, %851
  %853 = and i64 %761, 3
  switch i64 %853, label %455 [
    i64 0, label %863
    i64 1, label %854
    i64 2, label %856
    i64 3, label %861
  ]

854:                                              ; preds = %756
  %855 = trunc i64 %848 to i32
  br label %863

856:                                              ; preds = %756
  %857 = lshr i64 %846, 32
  %858 = xor i64 %836, %857
  %859 = trunc i64 %858 to i32
  %860 = xor i32 %651, %859
  br label %863

861:                                              ; preds = %756
  %862 = trunc i64 %846 to i32
  br label %863

863:                                              ; preds = %756, %861, %856, %854
  %864 = phi i32 [ %862, %861 ], [ %860, %856 ], [ %855, %854 ], [ %852, %756 ]
  %865 = icmp uge i32 %864, %289
  br label %866

866:                                              ; preds = %754, %863
  %867 = phi i1 [ %865, %863 ], [ %631, %754 ]
  %868 = select i1 %867, float %290, float 0.000000e+00
  %869 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_qE5delta to ptr), align 4, !tbaa !43
  %870 = load i32, ptr %616, align 8, !tbaa !56
  %871 = udiv i32 %658, %870
  %872 = udiv i32 %14, %871
  %873 = load i64, ptr %617, align 8, !tbaa !23
  %874 = mul i64 %873, %15
  %875 = zext nneg i32 %872 to i64
  %876 = load i64, ptr %618, align 8, !tbaa !23
  %877 = mul i64 %876, %875
  %878 = add i64 %877, %874
  %879 = load i64, ptr %619, align 8, !tbaa !23
  %880 = mul i64 %879, %676
  %881 = add i64 %878, %880
  %882 = fcmp oeq float %868, 0.000000e+00
  br i1 %882, label %941, label %883

883:                                              ; preds = %866
  %884 = load i32, ptr %620, align 8, !tbaa !46
  %885 = icmp eq i32 %884, 0
  br i1 %885, label %938, label %886

886:                                              ; preds = %883
  %887 = load i64, ptr %621, align 8, !tbaa !23
  %888 = load i64, ptr %622, align 8, !tbaa !23
  %889 = load i32, ptr %623, align 4, !tbaa !24
  %890 = icmp eq i32 %889, 0
  %891 = inttoptr i64 %887 to ptr
  %892 = icmp eq i32 %889, 2
  %893 = load i64, ptr %624, align 8
  %894 = load i64, ptr %625, align 8
  %895 = load i32, ptr %626, align 4
  %896 = icmp eq i32 %895, 0
  %897 = inttoptr i64 %893 to ptr
  %898 = icmp eq i32 %895, 2
  br label %899

899:                                              ; preds = %886, %933
  %900 = phi float [ 0.000000e+00, %886 ], [ %935, %933 ]
  %901 = phi i32 [ 0, %886 ], [ %936, %933 ]
  %902 = zext i32 %901 to i64
  %903 = mul i64 %888, %902
  %904 = add i64 %903, %482
  br i1 %890, label %905, label %908

905:                                              ; preds = %899
  %906 = getelementptr inbounds float, ptr %891, i64 %904
  %907 = load float, ptr %906, align 4, !tbaa !43
  br label %917

908:                                              ; preds = %899
  %909 = getelementptr inbounds i16, ptr %891, i64 %904
  %910 = load i16, ptr %909, align 2, !tbaa !48
  br i1 %892, label %911, label %913

911:                                              ; preds = %908
  %912 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %910) #5, !srcloc !50
  br label %917

913:                                              ; preds = %908
  %914 = zext i16 %910 to i32
  %915 = shl nuw i32 %914, 16
  %916 = bitcast i32 %915 to float
  br label %917

917:                                              ; preds = %905, %911, %913
  %918 = phi float [ %907, %905 ], [ %912, %911 ], [ %916, %913 ]
  %919 = mul i64 %894, %902
  %920 = add i64 %881, %919
  br i1 %896, label %921, label %924

921:                                              ; preds = %917
  %922 = getelementptr inbounds float, ptr %897, i64 %920
  %923 = load float, ptr %922, align 4, !tbaa !43
  br label %933

924:                                              ; preds = %917
  %925 = getelementptr inbounds i16, ptr %897, i64 %920
  %926 = load i16, ptr %925, align 2, !tbaa !48
  br i1 %898, label %927, label %929

927:                                              ; preds = %924
  %928 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %926) #5, !srcloc !50
  br label %933

929:                                              ; preds = %924
  %930 = zext i16 %926 to i32
  %931 = shl nuw i32 %930, 16
  %932 = bitcast i32 %931 to float
  br label %933

933:                                              ; preds = %921, %927, %929
  %934 = phi float [ %923, %921 ], [ %928, %927 ], [ %932, %929 ]
  %935 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %918, float %934, float %900) #5, !srcloc !51
  %936 = add nuw i32 %901, 1
  %937 = icmp eq i32 %936, %884
  br i1 %937, label %938, label %899, !llvm.loop !52

938:                                              ; preds = %933, %883
  %939 = phi float [ 0.000000e+00, %883 ], [ %935, %933 ]
  %940 = fmul float %868, %939
  br label %941

941:                                              ; preds = %866, %938
  %942 = phi float [ %940, %938 ], [ 0.000000e+00, %866 ]
  %943 = fmul float %272, %755
  %944 = fsub float %942, %869
  %945 = fmul float %943, %944
  br label %946

946:                                              ; preds = %941, %652
  %947 = phi float [ %945, %941 ], [ 0.000000e+00, %652 ]
  store float %947, ptr %627, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  %948 = load i32, ptr %600, align 4, !tbaa !53
  %949 = icmp ult i32 %19, %948
  br i1 %949, label %950, label %994

950:                                              ; preds = %946
  %951 = load i64, ptr %597, align 8
  %952 = mul i64 %951, %15
  %953 = load i64, ptr %598, align 8
  %954 = mul i64 %953, %628
  %955 = add i64 %954, %952
  %956 = load i64, ptr %599, align 8
  %957 = load i64, ptr %603, align 8
  %958 = load i64, ptr %604, align 8
  %959 = mul i64 %958, %629
  %960 = load i32, ptr %605, align 8
  %961 = icmp eq i32 %960, 0
  %962 = inttoptr i64 %957 to ptr
  %963 = icmp eq i32 %960, 2
  br label %964

964:                                              ; preds = %950, %989
  %965 = phi float [ %653, %950 ], [ %991, %989 ]
  %966 = phi i32 [ 0, %950 ], [ %992, %989 ]
  %967 = zext nneg i32 %966 to i64
  %968 = add nuw nsw i64 %654, %967
  %969 = icmp sgt i64 %262, %968
  br i1 %969, label %970, label %994

970:                                              ; preds = %964
  %971 = and i64 %968, 4294967295
  %972 = mul i64 %956, %971
  %973 = add i64 %955, %972
  %974 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_qE7weights to ptr), i64 %967
  %975 = load float, ptr %974, align 4, !tbaa !43
  %976 = add i64 %973, %959
  br i1 %961, label %977, label %980

977:                                              ; preds = %970
  %978 = getelementptr inbounds float, ptr %962, i64 %976
  %979 = load float, ptr %978, align 4, !tbaa !43
  br label %989

980:                                              ; preds = %970
  %981 = getelementptr inbounds i16, ptr %962, i64 %976
  %982 = load i16, ptr %981, align 2, !tbaa !48
  br i1 %963, label %983, label %985

983:                                              ; preds = %980
  %984 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %982) #5, !srcloc !50
  br label %989

985:                                              ; preds = %980
  %986 = zext i16 %982 to i32
  %987 = shl nuw i32 %986, 16
  %988 = bitcast i32 %987 to float
  br label %989

989:                                              ; preds = %977, %983, %985
  %990 = phi float [ %979, %977 ], [ %984, %983 ], [ %988, %985 ]
  %991 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %975, float %990, float %965) #5, !srcloc !51
  %992 = add nuw nsw i32 %966, 1
  %993 = icmp eq i32 %992, 128
  br i1 %993, label %994, label %964, !llvm.loop !57

994:                                              ; preds = %964, %989, %946
  %995 = phi float [ %653, %946 ], [ %965, %964 ], [ %991, %989 ]
  tail call void @llvm.nvvm.barrier0()
  %996 = add nuw nsw i64 %654, 128
  %997 = icmp sgt i64 %262, %996
  br i1 %997, label %652, label %998, !llvm.loop !58

998:                                              ; preds = %994, %590
  %999 = phi float [ 0.000000e+00, %590 ], [ %995, %994 ]
  %1000 = getelementptr inbounds i8, ptr %0, i64 348
  %1001 = load i32, ptr %1000, align 4, !tbaa !53
  %1002 = icmp ult i32 %19, %1001
  br i1 %1002, label %1003, label %1073

1003:                                             ; preds = %998
  %1004 = getelementptr inbounds i8, ptr %0, i64 760
  %1005 = load i64, ptr %1004, align 8, !tbaa !23
  %1006 = icmp eq i64 %1005, 0
  br i1 %1006, label %1007, label %1009

1007:                                             ; preds = %1003
  %1008 = zext nneg i32 %19 to i64
  br label %1028

1009:                                             ; preds = %1003
  %1010 = getelementptr inbounds i8, ptr %0, i64 800
  %1011 = load i64, ptr %1010, align 8, !tbaa !23
  %1012 = mul i64 %1011, %15
  %1013 = getelementptr inbounds i8, ptr %0, i64 808
  %1014 = load i64, ptr %1013, align 8, !tbaa !23
  %1015 = mul i64 %1014, %473
  %1016 = getelementptr inbounds i8, ptr %0, i64 816
  %1017 = load i64, ptr %1016, align 8, !tbaa !23
  %1018 = mul i64 %1017, %478
  %1019 = zext nneg i32 %19 to i64
  %1020 = getelementptr inbounds i8, ptr %0, i64 824
  %1021 = load i64, ptr %1020, align 8, !tbaa !23
  %1022 = mul i64 %1021, %1019
  %1023 = inttoptr i64 %1005 to ptr
  %1024 = getelementptr float, ptr %1023, i64 %1012
  %1025 = getelementptr float, ptr %1024, i64 %1015
  %1026 = getelementptr float, ptr %1025, i64 %1018
  %1027 = getelementptr float, ptr %1026, i64 %1022
  store float %999, ptr %1027, align 4, !tbaa !43
  br label %1028

1028:                                             ; preds = %1007, %1009
  %1029 = phi i64 [ %1008, %1007 ], [ %1019, %1009 ]
  %1030 = load i64, ptr %469, align 8, !tbaa !23
  %1031 = mul i64 %1030, %15
  %1032 = getelementptr inbounds i8, ptr %0, i64 616
  %1033 = load i64, ptr %1032, align 8, !tbaa !23
  %1034 = mul i64 %1033, %473
  %1035 = add i64 %1034, %1031
  %1036 = getelementptr inbounds i8, ptr %0, i64 624
  %1037 = load i64, ptr %1036, align 8, !tbaa !23
  %1038 = mul i64 %1037, %478
  %1039 = add i64 %1035, %1038
  %1040 = getelementptr inbounds i8, ptr %0, i64 576
  %1041 = load i64, ptr %1040, align 8, !tbaa !23
  %1042 = getelementptr inbounds i8, ptr %0, i64 632
  %1043 = load i64, ptr %1042, align 8, !tbaa !23
  %1044 = mul i64 %1043, %1029
  %1045 = add i64 %1039, %1044
  %1046 = getelementptr inbounds i8, ptr %0, i64 736
  %1047 = load i32, ptr %1046, align 8, !tbaa !24
  switch i32 %1047, label %1053 [
    i32 0, label %1048
    i32 2, label %1051
  ]

1048:                                             ; preds = %1028
  %1049 = inttoptr i64 %1041 to ptr
  %1050 = getelementptr inbounds float, ptr %1049, i64 %1045
  store float %999, ptr %1050, align 4, !tbaa !43
  br label %1073

1051:                                             ; preds = %1028
  %1052 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %999) #5, !srcloc !59
  br label %1069

1053:                                             ; preds = %1028
  %1054 = bitcast float %999 to i32
  %1055 = tail call float @llvm.fabs.f32(float %999)
  %1056 = bitcast float %1055 to i32
  %1057 = icmp ugt i32 %1056, 2139095040
  br i1 %1057, label %1058, label %1062

1058:                                             ; preds = %1053
  %1059 = lshr i32 %1054, 16
  %1060 = trunc nuw i32 %1059 to i16
  %1061 = or i16 %1060, 64
  br label %1069

1062:                                             ; preds = %1053
  %1063 = add i32 %1054, 32767
  %1064 = lshr i32 %1054, 16
  %1065 = and i32 %1064, 1
  %1066 = add i32 %1063, %1065
  %1067 = lshr i32 %1066, 16
  %1068 = trunc nuw i32 %1067 to i16
  br label %1069

1069:                                             ; preds = %1062, %1058, %1051
  %1070 = phi i16 [ %1052, %1051 ], [ %1061, %1058 ], [ %1068, %1062 ]
  %1071 = inttoptr i64 %1041 to ptr
  %1072 = getelementptr inbounds i16, ptr %1071, i64 %1045
  store i16 %1070, ptr %1072, align 2, !tbaa !48
  br label %1073

1073:                                             ; preds = %1069, %1048, %998
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_q_bias_v1(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_bias_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 832
  %3 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = getelementptr inbounds i8, ptr %0, i64 340
  %5 = load i32, ptr %4, align 4, !tbaa !13
  %6 = freeze i32 %5
  %7 = udiv i32 %3, %6
  %8 = mul i32 %7, %6
  %9 = sub i32 %3, %8
  %10 = getelementptr inbounds i8, ptr %0, i64 328
  %11 = load i32, ptr %10, align 8, !tbaa !21
  %12 = freeze i32 %11
  %13 = udiv i32 %7, %12
  %14 = mul i32 %13, %12
  %15 = sub i32 %7, %14
  %16 = zext nneg i32 %13 to i64
  %17 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %18 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %19 = shl nuw nsw i32 %18, 7
  %20 = add nuw nsw i32 %19, %17
  %21 = getelementptr inbounds i8, ptr %0, i64 332
  %22 = load i32, ptr %21, align 4, !tbaa !22
  %23 = udiv i32 %11, %22
  %24 = udiv i32 %15, %23
  %25 = getelementptr inbounds i8, ptr %0, i64 288
  %26 = load i64, ptr %25, align 8, !tbaa !23
  %27 = icmp eq i64 %26, 0
  br i1 %27, label %51, label %28

28:                                               ; preds = %1
  %29 = getelementptr inbounds i8, ptr %0, i64 320
  %30 = getelementptr inbounds i8, ptr %0, i64 304
  %31 = load i32, ptr %29, align 8, !tbaa !24
  %32 = load i64, ptr %30, align 8, !tbaa !23
  %33 = mul i64 %32, %16
  %34 = icmp eq i32 %31, 4
  %35 = inttoptr i64 %26 to ptr
  br i1 %34, label %36, label %40

36:                                               ; preds = %28
  %37 = getelementptr inbounds i32, ptr %35, i64 %33
  %38 = load i32, ptr %37, align 4, !tbaa !24
  %39 = sext i32 %38 to i64
  br label %43

40:                                               ; preds = %28
  %41 = getelementptr inbounds i64, ptr %35, i64 %33
  %42 = load i64, ptr %41, align 8, !tbaa !23
  br label %43

43:                                               ; preds = %40, %36
  %44 = phi i64 [ %39, %36 ], [ %42, %40 ]
  %45 = icmp slt i64 %44, 1
  %46 = zext i32 %5 to i64
  %47 = icmp slt i64 %44, %46
  %48 = trunc i64 %44 to i32
  %49 = select i1 %47, i32 %48, i32 %5
  %50 = select i1 %45, i32 0, i32 %49
  br label %51

51:                                               ; preds = %1, %43
  %52 = phi i32 [ %50, %43 ], [ %5, %1 ]
  %53 = icmp ugt i32 %52, %9
  br i1 %53, label %54, label %86

54:                                               ; preds = %51
  %55 = getelementptr inbounds i8, ptr %0, i64 344
  %56 = load i32, ptr %55, align 8, !tbaa !25
  %57 = getelementptr inbounds i8, ptr %0, i64 296
  %58 = load i64, ptr %57, align 8, !tbaa !23
  %59 = icmp eq i64 %58, 0
  br i1 %59, label %83, label %60

60:                                               ; preds = %54
  %61 = getelementptr inbounds i8, ptr %0, i64 324
  %62 = load i32, ptr %61, align 4, !tbaa !24
  %63 = getelementptr inbounds i8, ptr %0, i64 312
  %64 = load i64, ptr %63, align 8, !tbaa !23
  %65 = mul i64 %64, %16
  %66 = icmp eq i32 %62, 4
  %67 = inttoptr i64 %58 to ptr
  br i1 %66, label %68, label %72

68:                                               ; preds = %60
  %69 = getelementptr inbounds i32, ptr %67, i64 %65
  %70 = load i32, ptr %69, align 4, !tbaa !24
  %71 = sext i32 %70 to i64
  br label %75

72:                                               ; preds = %60
  %73 = getelementptr inbounds i64, ptr %67, i64 %65
  %74 = load i64, ptr %73, align 8, !tbaa !23
  br label %75

75:                                               ; preds = %72, %68
  %76 = phi i64 [ %71, %68 ], [ %74, %72 ]
  %77 = icmp slt i64 %76, 1
  %78 = zext i32 %56 to i64
  %79 = icmp slt i64 %76, %78
  %80 = trunc i64 %76 to i32
  %81 = select i1 %79, i32 %80, i32 %56
  %82 = select i1 %77, i32 0, i32 %81
  br label %83

83:                                               ; preds = %54, %75
  %84 = phi i32 [ %82, %75 ], [ %56, %54 ]
  %85 = zext i32 %84 to i64
  br label %86

86:                                               ; preds = %83, %51
  %87 = phi i64 [ %85, %83 ], [ 0, %51 ]
  %88 = getelementptr inbounds i8, ptr %0, i64 448
  %89 = getelementptr inbounds i8, ptr %0, i64 440
  %90 = load i32, ptr %89, align 8, !tbaa !26
  %91 = icmp eq i32 %90, 0
  br i1 %91, label %174, label %92

92:                                               ; preds = %86
  %93 = getelementptr inbounds i8, ptr %0, i64 444
  %94 = load i32, ptr %93, align 4, !tbaa !28
  %95 = icmp eq i32 %94, 0
  br i1 %95, label %166, label %96

96:                                               ; preds = %92
  %97 = getelementptr inbounds i8, ptr %0, i64 384
  %98 = getelementptr inbounds i8, ptr %0, i64 408
  %99 = load i64, ptr %97, align 8, !tbaa !29
  %100 = icmp eq i64 %99, 0
  br i1 %100, label %101, label %105

101:                                              ; preds = %96
  %102 = getelementptr inbounds i8, ptr %0, i64 404
  %103 = load i32, ptr %102, align 4, !tbaa !31
  %104 = tail call i32 @llvm.umin.i32(i32 %103, i32 %5)
  br label %128

105:                                              ; preds = %96
  %106 = getelementptr inbounds i8, ptr %0, i64 400
  %107 = load i32, ptr %106, align 8, !tbaa !32
  %108 = getelementptr inbounds i8, ptr %0, i64 392
  %109 = load i64, ptr %108, align 8, !tbaa !33
  %110 = mul i64 %109, %16
  %111 = icmp eq i32 %107, 4
  %112 = inttoptr i64 %99 to ptr
  br i1 %111, label %113, label %117

113:                                              ; preds = %105
  %114 = getelementptr inbounds i32, ptr %112, i64 %110
  %115 = load i32, ptr %114, align 4, !tbaa !24
  %116 = sext i32 %115 to i64
  br label %120

117:                                              ; preds = %105
  %118 = getelementptr inbounds i64, ptr %112, i64 %110
  %119 = load i64, ptr %118, align 8, !tbaa !23
  br label %120

120:                                              ; preds = %117, %113
  %121 = phi i64 [ %116, %113 ], [ %119, %117 ]
  %122 = icmp slt i64 %121, 1
  %123 = zext i32 %5 to i64
  %124 = icmp slt i64 %121, %123
  %125 = trunc i64 %121 to i32
  %126 = select i1 %124, i32 %125, i32 %5
  %127 = select i1 %122, i32 0, i32 %126
  br label %128

128:                                              ; preds = %101, %120
  %129 = phi i32 [ %127, %120 ], [ %104, %101 ]
  %130 = zext i32 %129 to i64
  %131 = load i64, ptr %98, align 8, !tbaa !29
  %132 = getelementptr inbounds i8, ptr %0, i64 344
  %133 = load i32, ptr %132, align 8, !tbaa !25
  %134 = icmp eq i64 %131, 0
  br i1 %134, label %135, label %139

135:                                              ; preds = %128
  %136 = getelementptr inbounds i8, ptr %0, i64 428
  %137 = load i32, ptr %136, align 4, !tbaa !31
  %138 = tail call i32 @llvm.umin.i32(i32 %137, i32 %133)
  br label %162

139:                                              ; preds = %128
  %140 = getelementptr inbounds i8, ptr %0, i64 424
  %141 = load i32, ptr %140, align 8, !tbaa !32
  %142 = getelementptr inbounds i8, ptr %0, i64 416
  %143 = load i64, ptr %142, align 8, !tbaa !33
  %144 = mul i64 %143, %16
  %145 = icmp eq i32 %141, 4
  %146 = inttoptr i64 %131 to ptr
  br i1 %145, label %147, label %151

147:                                              ; preds = %139
  %148 = getelementptr inbounds i32, ptr %146, i64 %144
  %149 = load i32, ptr %148, align 4, !tbaa !24
  %150 = sext i32 %149 to i64
  br label %154

151:                                              ; preds = %139
  %152 = getelementptr inbounds i64, ptr %146, i64 %144
  %153 = load i64, ptr %152, align 8, !tbaa !23
  br label %154

154:                                              ; preds = %151, %147
  %155 = phi i64 [ %150, %147 ], [ %153, %151 ]
  %156 = icmp slt i64 %155, 1
  %157 = zext i32 %133 to i64
  %158 = icmp slt i64 %155, %157
  %159 = trunc i64 %155 to i32
  %160 = select i1 %158, i32 %159, i32 %133
  %161 = select i1 %156, i32 0, i32 %160
  br label %162

162:                                              ; preds = %135, %154
  %163 = phi i32 [ %161, %154 ], [ %138, %135 ]
  %164 = zext i32 %163 to i64
  %165 = sub nsw i64 %164, %130
  br label %166

166:                                              ; preds = %92, %162
  %167 = phi i64 [ %165, %162 ], [ 0, %92 ]
  %168 = getelementptr inbounds i8, ptr %0, i64 432
  %169 = load i64, ptr %168, align 8, !tbaa !34
  %170 = add nuw nsw i32 %9, 1
  %171 = zext nneg i32 %170 to i64
  %172 = add nsw i64 %167, %171
  %173 = sub i64 %172, %169
  br label %174

174:                                              ; preds = %166, %86
  %175 = phi i64 [ %173, %166 ], [ 0, %86 ]
  %176 = getelementptr inbounds i8, ptr %0, i64 504
  %177 = load i32, ptr %176, align 8, !tbaa !26
  %178 = icmp eq i32 %177, 0
  br i1 %178, label %260, label %179

179:                                              ; preds = %174
  %180 = getelementptr inbounds i8, ptr %0, i64 508
  %181 = load i32, ptr %180, align 4, !tbaa !28
  %182 = icmp eq i32 %181, 0
  br i1 %182, label %252, label %183

183:                                              ; preds = %179
  %184 = getelementptr inbounds i8, ptr %0, i64 472
  %185 = load i64, ptr %88, align 8, !tbaa !29
  %186 = icmp eq i64 %185, 0
  br i1 %186, label %187, label %191

187:                                              ; preds = %183
  %188 = getelementptr inbounds i8, ptr %0, i64 468
  %189 = load i32, ptr %188, align 4, !tbaa !31
  %190 = tail call i32 @llvm.umin.i32(i32 %189, i32 %5)
  br label %214

191:                                              ; preds = %183
  %192 = getelementptr inbounds i8, ptr %0, i64 464
  %193 = load i32, ptr %192, align 8, !tbaa !32
  %194 = getelementptr inbounds i8, ptr %0, i64 456
  %195 = load i64, ptr %194, align 8, !tbaa !33
  %196 = mul i64 %195, %16
  %197 = icmp eq i32 %193, 4
  %198 = inttoptr i64 %185 to ptr
  br i1 %197, label %199, label %203

199:                                              ; preds = %191
  %200 = getelementptr inbounds i32, ptr %198, i64 %196
  %201 = load i32, ptr %200, align 4, !tbaa !24
  %202 = sext i32 %201 to i64
  br label %206

203:                                              ; preds = %191
  %204 = getelementptr inbounds i64, ptr %198, i64 %196
  %205 = load i64, ptr %204, align 8, !tbaa !23
  br label %206

206:                                              ; preds = %203, %199
  %207 = phi i64 [ %202, %199 ], [ %205, %203 ]
  %208 = icmp slt i64 %207, 1
  %209 = zext i32 %5 to i64
  %210 = icmp slt i64 %207, %209
  %211 = trunc i64 %207 to i32
  %212 = select i1 %210, i32 %211, i32 %5
  %213 = select i1 %208, i32 0, i32 %212
  br label %214

214:                                              ; preds = %187, %206
  %215 = phi i32 [ %213, %206 ], [ %190, %187 ]
  %216 = zext i32 %215 to i64
  %217 = load i64, ptr %184, align 8, !tbaa !29
  %218 = getelementptr inbounds i8, ptr %0, i64 344
  %219 = load i32, ptr %218, align 8, !tbaa !25
  %220 = icmp eq i64 %217, 0
  br i1 %220, label %221, label %225

221:                                              ; preds = %214
  %222 = getelementptr inbounds i8, ptr %0, i64 492
  %223 = load i32, ptr %222, align 4, !tbaa !31
  %224 = tail call i32 @llvm.umin.i32(i32 %223, i32 %219)
  br label %248

225:                                              ; preds = %214
  %226 = getelementptr inbounds i8, ptr %0, i64 488
  %227 = load i32, ptr %226, align 8, !tbaa !32
  %228 = getelementptr inbounds i8, ptr %0, i64 480
  %229 = load i64, ptr %228, align 8, !tbaa !33
  %230 = mul i64 %229, %16
  %231 = icmp eq i32 %227, 4
  %232 = inttoptr i64 %217 to ptr
  br i1 %231, label %233, label %237

233:                                              ; preds = %225
  %234 = getelementptr inbounds i32, ptr %232, i64 %230
  %235 = load i32, ptr %234, align 4, !tbaa !24
  %236 = sext i32 %235 to i64
  br label %240

237:                                              ; preds = %225
  %238 = getelementptr inbounds i64, ptr %232, i64 %230
  %239 = load i64, ptr %238, align 8, !tbaa !23
  br label %240

240:                                              ; preds = %237, %233
  %241 = phi i64 [ %236, %233 ], [ %239, %237 ]
  %242 = icmp slt i64 %241, 1
  %243 = zext i32 %219 to i64
  %244 = icmp slt i64 %241, %243
  %245 = trunc i64 %241 to i32
  %246 = select i1 %244, i32 %245, i32 %219
  %247 = select i1 %242, i32 0, i32 %246
  br label %248

248:                                              ; preds = %221, %240
  %249 = phi i32 [ %247, %240 ], [ %224, %221 ]
  %250 = zext i32 %249 to i64
  %251 = sub nsw i64 %250, %216
  br label %252

252:                                              ; preds = %179, %248
  %253 = phi i64 [ %251, %248 ], [ 0, %179 ]
  %254 = getelementptr inbounds i8, ptr %0, i64 496
  %255 = load i64, ptr %254, align 8, !tbaa !34
  %256 = add nuw nsw i32 %9, 1
  %257 = zext nneg i32 %256 to i64
  %258 = add nsw i64 %253, %257
  %259 = add i64 %258, %255
  br label %260

260:                                              ; preds = %174, %252
  %261 = phi i64 [ %259, %252 ], [ %87, %174 ]
  %262 = tail call i64 @llvm.smax.i64(i64 %175, i64 0)
  %263 = tail call i64 @llvm.smin.i64(i64 %261, i64 %87)
  %264 = tail call i64 @llvm.smax.i64(i64 %263, i64 0)
  %265 = getelementptr inbounds i8, ptr %0, i64 376
  %266 = load float, ptr %265, align 8, !tbaa !35
  %267 = getelementptr inbounds i8, ptr %0, i64 280
  %268 = load i64, ptr %267, align 8, !tbaa !36
  %269 = icmp eq i64 %268, 0
  br i1 %269, label %272, label %270

270:                                              ; preds = %260
  %271 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %268) #4, !srcloc !37
  br label %272

272:                                              ; preds = %260, %270
  %273 = phi float [ %271, %270 ], [ %266, %260 ]
  %274 = getelementptr inbounds i8, ptr %0, i64 512
  %275 = load i64, ptr %274, align 8, !tbaa !38
  %276 = icmp eq i64 %275, 0
  br i1 %276, label %288, label %277

277:                                              ; preds = %272
  %278 = inttoptr i64 %275 to ptr
  %279 = load i64, ptr %278, align 8, !tbaa !23
  %280 = getelementptr inbounds i8, ptr %0, i64 520
  %281 = load i64, ptr %280, align 8, !tbaa !39
  %282 = inttoptr i64 %281 to ptr
  %283 = load i64, ptr %282, align 8, !tbaa !23
  %284 = getelementptr inbounds i8, ptr %0, i64 568
  %285 = load i32, ptr %284, align 8, !tbaa !40
  %286 = getelementptr inbounds i8, ptr %0, i64 572
  %287 = load float, ptr %286, align 4, !tbaa !41
  br label %288

288:                                              ; preds = %272, %277
  %289 = phi i64 [ %283, %277 ], [ 0, %272 ]
  %290 = phi i32 [ %285, %277 ], [ 0, %272 ]
  %291 = phi float [ %287, %277 ], [ 1.000000e+00, %272 ]
  %292 = phi i64 [ %279, %277 ], [ 0, %272 ]
  %293 = zext nneg i32 %3 to i64
  %294 = icmp eq i32 %18, 0
  br i1 %294, label %295, label %469

295:                                              ; preds = %288
  %296 = getelementptr inbounds i8, ptr %0, i64 528
  %297 = load i64, ptr %296, align 8, !tbaa !42
  %298 = icmp eq i64 %297, 0
  br i1 %298, label %469, label %299

299:                                              ; preds = %295
  %300 = getelementptr inbounds i8, ptr %0, i64 344
  %301 = load i32, ptr %300, align 8, !tbaa !25
  %302 = zext i32 %301 to i64
  %303 = icmp ult i32 %17, %301
  br i1 %303, label %304, label %469

304:                                              ; preds = %299
  %305 = zext nneg i32 %17 to i64
  %306 = inttoptr i64 %297 to ptr
  %307 = getelementptr inbounds i8, ptr %0, i64 552
  %308 = load i64, ptr %307, align 8, !tbaa !23
  %309 = zext nneg i32 %9 to i64
  %310 = mul i64 %308, %309
  %311 = getelementptr inbounds i8, ptr %0, i64 544
  %312 = load i64, ptr %311, align 8, !tbaa !23
  %313 = zext nneg i32 %15 to i64
  %314 = mul i64 %312, %313
  %315 = getelementptr inbounds i8, ptr %0, i64 536
  %316 = load i64, ptr %315, align 8, !tbaa !23
  %317 = mul i64 %316, %16
  %318 = mul nuw nsw i64 %302, %293
  %319 = fcmp oeq float %291, 0.000000e+00
  %320 = icmp eq i32 %290, 0
  %321 = trunc i64 %292 to i32
  %322 = lshr i64 %292, 32
  %323 = trunc nuw i64 %322 to i32
  %324 = getelementptr inbounds i8, ptr %0, i64 560
  %325 = load i64, ptr %324, align 8
  %326 = getelementptr float, ptr %306, i64 %317
  %327 = getelementptr float, ptr %326, i64 %314
  %328 = getelementptr float, ptr %327, i64 %310
  %329 = select i1 %319, i1 true, i1 %320
  %330 = xor i1 %319, true
  %331 = add i64 %292, 2654435769
  %332 = add nuw nsw i64 %322, 3144134277
  %333 = and i64 %292, 4294967295
  %334 = add i64 %292, 1013904242
  %335 = add nuw nsw i64 %322, 1993301258
  %336 = and i64 %331, 4294967295
  %337 = add i64 %292, 3668340011
  %338 = add nuw nsw i64 %322, 842468239
  %339 = add i64 %292, 2027808484
  %340 = add nuw nsw i64 %322, 3986602516
  %341 = add i64 %292, 387276957
  %342 = add nuw nsw i64 %322, 2835769497
  %343 = add i64 %292, 3041712726
  %344 = add nuw nsw i64 %322, 1684936478
  %345 = add i64 %292, 1401181199
  %346 = add nuw nsw i64 %322, 534103459
  %347 = add i64 %292, 4055616968
  %348 = add nuw nsw i64 %322, 3678237736
  %349 = add i32 %321, -1879881855
  %350 = add i32 %323, -1767562579
  br label %351

351:                                              ; preds = %304, %462
  %352 = phi i64 [ %305, %304 ], [ %467, %462 ]
  br i1 %329, label %462, label %353

353:                                              ; preds = %351
  %354 = add i64 %352, %289
  %355 = add i64 %354, %318
  %356 = lshr i64 %355, 2
  %357 = lshr i64 %355, 34
  %358 = and i64 %356, 4294967295
  %359 = mul nuw i64 %358, 3528531795
  %360 = xor i64 %359, %292
  %361 = lshr i64 %360, 32
  %362 = xor i64 %333, %357
  %363 = mul nuw i64 %362, 3528531795
  %364 = mul nuw i64 %361, 3449720151
  %365 = lshr i64 %364, 32
  %366 = lshr i64 %363, 32
  %367 = xor i64 %366, %332
  %368 = xor i64 %367, %359
  %369 = xor i64 %336, %365
  %370 = mul nuw i64 %369, 3528531795
  %371 = and i64 %368, 4294967295
  %372 = mul nuw i64 %371, 3449720151
  %373 = lshr i64 %372, 32
  %374 = xor i64 %373, %334
  %375 = xor i64 %374, %364
  %376 = lshr i64 %370, 32
  %377 = xor i64 %376, %335
  %378 = xor i64 %377, %363
  %379 = and i64 %375, 4294967295
  %380 = mul nuw i64 %379, 3528531795
  %381 = and i64 %378, 4294967295
  %382 = mul nuw i64 %381, 3449720151
  %383 = lshr i64 %382, 32
  %384 = xor i64 %383, %337
  %385 = xor i64 %384, %372
  %386 = lshr i64 %380, 32
  %387 = xor i64 %386, %338
  %388 = xor i64 %387, %370
  %389 = and i64 %385, 4294967295
  %390 = mul nuw i64 %389, 3528531795
  %391 = and i64 %388, 4294967295
  %392 = mul nuw i64 %391, 3449720151
  %393 = lshr i64 %392, 32
  %394 = xor i64 %393, %339
  %395 = xor i64 %394, %382
  %396 = lshr i64 %390, 32
  %397 = xor i64 %396, %340
  %398 = xor i64 %397, %380
  %399 = and i64 %395, 4294967295
  %400 = mul nuw i64 %399, 3528531795
  %401 = and i64 %398, 4294967295
  %402 = mul nuw i64 %401, 3449720151
  %403 = lshr i64 %402, 32
  %404 = xor i64 %403, %341
  %405 = xor i64 %404, %392
  %406 = lshr i64 %400, 32
  %407 = xor i64 %406, %342
  %408 = xor i64 %407, %390
  %409 = and i64 %405, 4294967295
  %410 = mul nuw i64 %409, 3528531795
  %411 = and i64 %408, 4294967295
  %412 = mul nuw i64 %411, 3449720151
  %413 = lshr i64 %412, 32
  %414 = xor i64 %413, %343
  %415 = xor i64 %414, %402
  %416 = lshr i64 %410, 32
  %417 = xor i64 %416, %344
  %418 = xor i64 %417, %400
  %419 = and i64 %415, 4294967295
  %420 = mul nuw i64 %419, 3528531795
  %421 = and i64 %418, 4294967295
  %422 = mul nuw i64 %421, 3449720151
  %423 = lshr i64 %422, 32
  %424 = xor i64 %423, %345
  %425 = xor i64 %424, %412
  %426 = lshr i64 %420, 32
  %427 = xor i64 %426, %346
  %428 = xor i64 %427, %410
  %429 = and i64 %425, 4294967295
  %430 = mul nuw i64 %429, 3528531795
  %431 = and i64 %428, 4294967295
  %432 = mul nuw i64 %431, 3449720151
  %433 = lshr i64 %432, 32
  %434 = xor i64 %433, %347
  %435 = xor i64 %434, %422
  %436 = lshr i64 %430, 32
  %437 = xor i64 %436, %348
  %438 = xor i64 %437, %420
  %439 = and i64 %435, 4294967295
  %440 = mul nuw i64 %439, 3528531795
  %441 = and i64 %438, 4294967295
  %442 = mul nuw i64 %441, 3449720151
  %443 = lshr i64 %442, 32
  %444 = xor i64 %443, %432
  %445 = trunc i64 %444 to i32
  %446 = xor i32 %349, %445
  %447 = and i64 %355, 3
  switch i64 %447, label %455 [
    i64 0, label %459
    i64 1, label %448
    i64 2, label %450
    i64 3, label %457
  ]

448:                                              ; preds = %353
  %449 = trunc i64 %442 to i32
  br label %459

450:                                              ; preds = %353
  %451 = lshr i64 %440, 32
  %452 = xor i64 %430, %451
  %453 = trunc i64 %452 to i32
  %454 = xor i32 %350, %453
  br label %459

455:                                              ; preds = %353
  unreachable

456:                                              ; preds = %797
  unreachable

457:                                              ; preds = %353
  %458 = trunc i64 %440 to i32
  br label %459

459:                                              ; preds = %353, %457, %450, %448
  %460 = phi i32 [ %458, %457 ], [ %454, %450 ], [ %449, %448 ], [ %446, %353 ]
  %461 = icmp uge i32 %460, %290
  br label %462

462:                                              ; preds = %351, %459
  %463 = phi i1 [ %461, %459 ], [ %330, %351 ]
  %464 = select i1 %463, float 1.000000e+00, float 0.000000e+00
  %465 = mul i64 %325, %352
  %466 = getelementptr float, ptr %328, i64 %465
  store float %464, ptr %466, align 4, !tbaa !43
  %467 = add nuw nsw i64 %352, 128
  %468 = icmp ult i64 %467, %302
  br i1 %468, label %351, label %469, !llvm.loop !44

469:                                              ; preds = %462, %299, %288, %295
  %470 = getelementptr inbounds i8, ptr %0, i64 608
  %471 = getelementptr inbounds i8, ptr %0, i64 704
  %472 = load i64, ptr %471, align 8, !tbaa !23
  %473 = mul i64 %472, %16
  %474 = zext nneg i32 %15 to i64
  %475 = getelementptr inbounds i8, ptr %0, i64 712
  %476 = load i64, ptr %475, align 8, !tbaa !23
  %477 = mul i64 %476, %474
  %478 = add i64 %477, %473
  %479 = zext nneg i32 %9 to i64
  %480 = getelementptr inbounds i8, ptr %0, i64 720
  %481 = load i64, ptr %480, align 8, !tbaa !23
  %482 = mul i64 %481, %479
  %483 = add i64 %478, %482
  %484 = icmp eq i32 %17, 0
  br i1 %484, label %485, label %591

485:                                              ; preds = %469
  %486 = icmp sgt i64 %263, %262
  br i1 %486, label %493, label %487

487:                                              ; preds = %485
  %488 = icmp ne i32 %18, 0
  %489 = getelementptr inbounds i8, ptr %0, i64 752
  %490 = load i64, ptr %489, align 8
  %491 = icmp eq i64 %490, 0
  %492 = select i1 %488, i1 true, i1 %491
  br i1 %492, label %591, label %493

493:                                              ; preds = %487, %485
  %494 = getelementptr inbounds i8, ptr %0, i64 152
  %495 = load i64, ptr %494, align 8, !tbaa !23
  %496 = mul i64 %495, %16
  %497 = getelementptr inbounds i8, ptr %0, i64 160
  %498 = load i64, ptr %497, align 8, !tbaa !23
  %499 = mul i64 %498, %474
  %500 = add i64 %499, %496
  %501 = getelementptr inbounds i8, ptr %0, i64 168
  %502 = load i64, ptr %501, align 8, !tbaa !23
  %503 = mul i64 %502, %479
  %504 = add i64 %500, %503
  %505 = getelementptr inbounds i8, ptr %0, i64 352
  %506 = load i32, ptr %505, align 8, !tbaa !46
  %507 = icmp eq i32 %506, 0
  br i1 %507, label %566, label %508

508:                                              ; preds = %493
  %509 = getelementptr inbounds i8, ptr %0, i64 600
  %510 = load i64, ptr %509, align 8, !tbaa !23
  %511 = getelementptr inbounds i8, ptr %0, i64 728
  %512 = load i64, ptr %511, align 8, !tbaa !23
  %513 = getelementptr inbounds i8, ptr %0, i64 748
  %514 = load i32, ptr %513, align 4, !tbaa !24
  %515 = icmp eq i32 %514, 0
  %516 = inttoptr i64 %510 to ptr
  %517 = icmp eq i32 %514, 2
  %518 = getelementptr inbounds i8, ptr %0, i64 24
  %519 = load i64, ptr %518, align 8
  %520 = getelementptr inbounds i8, ptr %0, i64 176
  %521 = load i64, ptr %520, align 8
  %522 = getelementptr inbounds i8, ptr %0, i64 368
  %523 = load i32, ptr %522, align 8
  %524 = icmp eq i32 %523, 0
  %525 = inttoptr i64 %519 to ptr
  %526 = icmp eq i32 %523, 2
  br label %527

527:                                              ; preds = %508, %561
  %528 = phi float [ 0.000000e+00, %508 ], [ %563, %561 ]
  %529 = phi i32 [ 0, %508 ], [ %564, %561 ]
  %530 = zext i32 %529 to i64
  %531 = mul i64 %512, %530
  %532 = add i64 %531, %483
  br i1 %515, label %533, label %536

533:                                              ; preds = %527
  %534 = getelementptr inbounds float, ptr %516, i64 %532
  %535 = load float, ptr %534, align 4, !tbaa !43
  br label %545

536:                                              ; preds = %527
  %537 = getelementptr inbounds i16, ptr %516, i64 %532
  %538 = load i16, ptr %537, align 2, !tbaa !48
  br i1 %517, label %539, label %541

539:                                              ; preds = %536
  %540 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %538) #5, !srcloc !50
  br label %545

541:                                              ; preds = %536
  %542 = zext i16 %538 to i32
  %543 = shl nuw i32 %542, 16
  %544 = bitcast i32 %543 to float
  br label %545

545:                                              ; preds = %533, %539, %541
  %546 = phi float [ %535, %533 ], [ %540, %539 ], [ %544, %541 ]
  %547 = mul i64 %521, %530
  %548 = add i64 %504, %547
  br i1 %524, label %549, label %552

549:                                              ; preds = %545
  %550 = getelementptr inbounds float, ptr %525, i64 %548
  %551 = load float, ptr %550, align 4, !tbaa !43
  br label %561

552:                                              ; preds = %545
  %553 = getelementptr inbounds i16, ptr %525, i64 %548
  %554 = load i16, ptr %553, align 2, !tbaa !48
  br i1 %526, label %555, label %557

555:                                              ; preds = %552
  %556 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %554) #5, !srcloc !50
  br label %561

557:                                              ; preds = %552
  %558 = zext i16 %554 to i32
  %559 = shl nuw i32 %558, 16
  %560 = bitcast i32 %559 to float
  br label %561

561:                                              ; preds = %549, %555, %557
  %562 = phi float [ %551, %549 ], [ %556, %555 ], [ %560, %557 ]
  %563 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %546, float %562, float %528) #5, !srcloc !51
  %564 = add nuw i32 %529, 1
  %565 = icmp eq i32 %564, %506
  br i1 %565, label %566, label %527, !llvm.loop !52

566:                                              ; preds = %561, %493
  %567 = phi float [ 0.000000e+00, %493 ], [ %563, %561 ]
  store float %567, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_q_bias_v1E5delta to ptr), align 4, !tbaa !43
  %568 = icmp ne i32 %18, 0
  %569 = getelementptr inbounds i8, ptr %0, i64 752
  %570 = load i64, ptr %569, align 8
  %571 = icmp eq i64 %570, 0
  %572 = select i1 %568, i1 true, i1 %571
  br i1 %572, label %591, label %573

573:                                              ; preds = %566
  %574 = uitofp i32 %290 to float
  %575 = fmul float %574, 0x3DF0000000000000
  %576 = fsub float 1.000000e+00, %575
  %577 = fmul float %576, %567
  %578 = getelementptr inbounds i8, ptr %0, i64 768
  %579 = load i64, ptr %578, align 8, !tbaa !23
  %580 = mul i64 %579, %16
  %581 = getelementptr inbounds i8, ptr %0, i64 776
  %582 = load i64, ptr %581, align 8, !tbaa !23
  %583 = mul i64 %582, %474
  %584 = getelementptr inbounds i8, ptr %0, i64 784
  %585 = load i64, ptr %584, align 8, !tbaa !23
  %586 = mul i64 %585, %479
  %587 = inttoptr i64 %570 to ptr
  %588 = getelementptr float, ptr %587, i64 %580
  %589 = getelementptr float, ptr %588, i64 %583
  %590 = getelementptr float, ptr %589, i64 %586
  store float %577, ptr %590, align 4, !tbaa !43
  br label %591

591:                                              ; preds = %573, %566, %487, %469
  %592 = icmp sgt i64 %263, %262
  br i1 %592, label %593, label %1039

593:                                              ; preds = %591
  tail call void @llvm.nvvm.barrier0()
  %594 = zext nneg i32 %17 to i64
  %595 = getelementptr inbounds i8, ptr %0, i64 56
  %596 = getelementptr inbounds i8, ptr %0, i64 64
  %597 = getelementptr inbounds i8, ptr %0, i64 72
  %598 = getelementptr inbounds i8, ptr %0, i64 88
  %599 = getelementptr inbounds i8, ptr %0, i64 96
  %600 = getelementptr inbounds i8, ptr %0, i64 104
  %601 = getelementptr inbounds i8, ptr %0, i64 348
  %602 = getelementptr inbounds i8, ptr %0, i64 80
  %603 = getelementptr inbounds i8, ptr %0, i64 356
  %604 = getelementptr inbounds i8, ptr %0, i64 8
  %605 = getelementptr inbounds i8, ptr %0, i64 112
  %606 = getelementptr inbounds i8, ptr %0, i64 360
  %607 = getelementptr inbounds i8, ptr %0, i64 184
  %608 = getelementptr inbounds i8, ptr %0, i64 192
  %609 = getelementptr inbounds i8, ptr %0, i64 200
  %610 = getelementptr inbounds i8, ptr %0, i64 32
  %611 = getelementptr inbounds i8, ptr %0, i64 840
  %612 = getelementptr inbounds i8, ptr %0, i64 848
  %613 = getelementptr inbounds i8, ptr %0, i64 856
  %614 = getelementptr inbounds i8, ptr %0, i64 864
  %615 = getelementptr inbounds i8, ptr %0, i64 872
  %616 = getelementptr inbounds i8, ptr %0, i64 344
  %617 = fcmp oeq float %291, 0.000000e+00
  %618 = icmp eq i32 %290, 0
  %619 = trunc i64 %292 to i32
  %620 = lshr i64 %292, 32
  %621 = trunc nuw i64 %620 to i32
  %622 = getelementptr inbounds i8, ptr %0, i64 336
  %623 = getelementptr inbounds i8, ptr %0, i64 120
  %624 = getelementptr inbounds i8, ptr %0, i64 128
  %625 = getelementptr inbounds i8, ptr %0, i64 136
  %626 = getelementptr inbounds i8, ptr %0, i64 352
  %627 = getelementptr inbounds i8, ptr %0, i64 600
  %628 = getelementptr inbounds i8, ptr %0, i64 728
  %629 = getelementptr inbounds i8, ptr %0, i64 748
  %630 = getelementptr inbounds i8, ptr %0, i64 16
  %631 = getelementptr inbounds i8, ptr %0, i64 144
  %632 = getelementptr inbounds i8, ptr %0, i64 364
  %633 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_q_bias_v1E7weights to ptr), i64 %594
  %634 = zext nneg i32 %24 to i64
  %635 = zext nneg i32 %20 to i64
  %636 = select i1 %617, i1 true, i1 %618
  %637 = xor i1 %617, true
  %638 = add i64 %292, 2654435769
  %639 = add nuw nsw i64 %620, 3144134277
  %640 = and i64 %292, 4294967295
  %641 = add i64 %292, 1013904242
  %642 = add nuw nsw i64 %620, 1993301258
  %643 = and i64 %638, 4294967295
  %644 = add i64 %292, 3668340011
  %645 = add nuw nsw i64 %620, 842468239
  %646 = add i64 %292, 2027808484
  %647 = add nuw nsw i64 %620, 3986602516
  %648 = add i64 %292, 387276957
  %649 = add nuw nsw i64 %620, 2835769497
  %650 = add i64 %292, 3041712726
  %651 = add nuw nsw i64 %620, 1684936478
  %652 = add i64 %292, 1401181199
  %653 = add nuw nsw i64 %620, 534103459
  %654 = add i64 %292, 4055616968
  %655 = add nuw nsw i64 %620, 3678237736
  %656 = add i32 %619, -1879881855
  %657 = add i32 %621, -1767562579
  br label %658

658:                                              ; preds = %593, %1035
  %659 = phi float [ 0.000000e+00, %593 ], [ %1036, %1035 ]
  %660 = phi i64 [ %262, %593 ], [ %1037, %1035 ]
  %661 = add nuw i64 %660, %594
  %662 = icmp ult i64 %661, %264
  br i1 %662, label %663, label %987

663:                                              ; preds = %658
  %664 = load i32, ptr %10, align 8, !tbaa !21
  %665 = load i32, ptr %21, align 4, !tbaa !22
  %666 = udiv i32 %664, %665
  %667 = udiv i32 %15, %666
  %668 = load i64, ptr %595, align 8, !tbaa !23
  %669 = mul i64 %668, %16
  %670 = load i64, ptr %596, align 8, !tbaa !23
  %671 = mul i64 %670, %474
  %672 = add i64 %671, %669
  %673 = load i64, ptr %597, align 8, !tbaa !23
  %674 = mul i64 %673, %479
  %675 = add i64 %672, %674
  %676 = load i64, ptr %598, align 8, !tbaa !23
  %677 = mul i64 %676, %16
  %678 = zext nneg i32 %667 to i64
  %679 = load i64, ptr %599, align 8, !tbaa !23
  %680 = mul i64 %679, %678
  %681 = add i64 %680, %677
  %682 = and i64 %661, 4294967295
  %683 = load i64, ptr %600, align 8, !tbaa !23
  %684 = mul i64 %683, %682
  %685 = add i64 %681, %684
  %686 = load i32, ptr %601, align 4, !tbaa !53
  %687 = icmp eq i32 %686, 0
  br i1 %687, label %701, label %688

688:                                              ; preds = %663
  %689 = load i64, ptr %0, align 8, !tbaa !23
  %690 = load i64, ptr %602, align 8, !tbaa !23
  %691 = load i32, ptr %603, align 4, !tbaa !24
  %692 = icmp eq i32 %691, 0
  %693 = inttoptr i64 %689 to ptr
  %694 = icmp eq i32 %691, 2
  %695 = load i64, ptr %604, align 8
  %696 = load i64, ptr %605, align 8
  %697 = load i32, ptr %606, align 8
  %698 = icmp eq i32 %697, 0
  %699 = inttoptr i64 %695 to ptr
  %700 = icmp eq i32 %697, 2
  br label %716

701:                                              ; preds = %750, %663
  %702 = phi float [ 0.000000e+00, %663 ], [ %752, %750 ]
  %703 = load i64, ptr %607, align 8, !tbaa !23
  %704 = mul i64 %703, %16
  %705 = load i64, ptr %608, align 8, !tbaa !23
  %706 = mul i64 %705, %474
  %707 = load i64, ptr %609, align 8, !tbaa !23
  %708 = mul i64 %707, %479
  %709 = load i64, ptr %610, align 8, !tbaa !23
  %710 = inttoptr i64 %709 to ptr
  %711 = getelementptr float, ptr %710, i64 %704
  %712 = getelementptr float, ptr %711, i64 %706
  %713 = getelementptr float, ptr %712, i64 %708
  %714 = load float, ptr %713, align 4, !tbaa !43
  %715 = fcmp oeq float %714, 0xFFF0000000000000
  br i1 %715, label %795, label %755

716:                                              ; preds = %688, %750
  %717 = phi float [ 0.000000e+00, %688 ], [ %752, %750 ]
  %718 = phi i32 [ 0, %688 ], [ %753, %750 ]
  %719 = zext i32 %718 to i64
  %720 = mul i64 %690, %719
  %721 = add i64 %675, %720
  br i1 %692, label %722, label %725

722:                                              ; preds = %716
  %723 = getelementptr inbounds float, ptr %693, i64 %721
  %724 = load float, ptr %723, align 4, !tbaa !43
  br label %734

725:                                              ; preds = %716
  %726 = getelementptr inbounds i16, ptr %693, i64 %721
  %727 = load i16, ptr %726, align 2, !tbaa !48
  br i1 %694, label %728, label %730

728:                                              ; preds = %725
  %729 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %727) #5, !srcloc !50
  br label %734

730:                                              ; preds = %725
  %731 = zext i16 %727 to i32
  %732 = shl nuw i32 %731, 16
  %733 = bitcast i32 %732 to float
  br label %734

734:                                              ; preds = %722, %728, %730
  %735 = phi float [ %724, %722 ], [ %729, %728 ], [ %733, %730 ]
  %736 = mul i64 %696, %719
  %737 = add i64 %685, %736
  br i1 %698, label %738, label %741

738:                                              ; preds = %734
  %739 = getelementptr inbounds float, ptr %699, i64 %737
  %740 = load float, ptr %739, align 4, !tbaa !43
  br label %750

741:                                              ; preds = %734
  %742 = getelementptr inbounds i16, ptr %699, i64 %737
  %743 = load i16, ptr %742, align 2, !tbaa !48
  br i1 %700, label %744, label %746

744:                                              ; preds = %741
  %745 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %743) #5, !srcloc !50
  br label %750

746:                                              ; preds = %741
  %747 = zext i16 %743 to i32
  %748 = shl nuw i32 %747, 16
  %749 = bitcast i32 %748 to float
  br label %750

750:                                              ; preds = %738, %744, %746
  %751 = phi float [ %740, %738 ], [ %745, %744 ], [ %749, %746 ]
  %752 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %735, float %751, float %717) #5, !srcloc !51
  %753 = add nuw i32 %718, 1
  %754 = icmp eq i32 %753, %686
  br i1 %754, label %701, label %716, !llvm.loop !54

755:                                              ; preds = %701
  %756 = fmul float %273, %702
  %757 = load i64, ptr %2, align 8, !tbaa !60
  %758 = icmp eq i64 %757, 0
  br i1 %758, label %790, label %759

759:                                              ; preds = %755
  %760 = load i64, ptr %611, align 8, !tbaa !23
  %761 = mul i64 %760, %16
  %762 = load i64, ptr %612, align 8, !tbaa !23
  %763 = mul i64 %762, %474
  %764 = add i64 %763, %761
  %765 = load i64, ptr %613, align 8, !tbaa !23
  %766 = mul i64 %765, %479
  %767 = add i64 %764, %766
  %768 = load i64, ptr %614, align 8, !tbaa !23
  %769 = mul i64 %768, %682
  %770 = add i64 %767, %769
  %771 = load i32, ptr %615, align 8, !tbaa !62
  %772 = icmp eq i32 %771, 0
  %773 = inttoptr i64 %757 to ptr
  br i1 %772, label %774, label %777

774:                                              ; preds = %759
  %775 = getelementptr inbounds float, ptr %773, i64 %770
  %776 = load float, ptr %775, align 4, !tbaa !43
  br label %787

777:                                              ; preds = %759
  %778 = getelementptr inbounds i16, ptr %773, i64 %770
  %779 = load i16, ptr %778, align 2, !tbaa !48
  %780 = icmp eq i32 %771, 2
  br i1 %780, label %781, label %783

781:                                              ; preds = %777
  %782 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %779) #5, !srcloc !50
  br label %787

783:                                              ; preds = %777
  %784 = zext i16 %779 to i32
  %785 = shl nuw i32 %784, 16
  %786 = bitcast i32 %785 to float
  br label %787

787:                                              ; preds = %774, %781, %783
  %788 = phi float [ %776, %774 ], [ %782, %781 ], [ %786, %783 ]
  %789 = fadd float %756, %788
  br label %790

790:                                              ; preds = %787, %755
  %791 = phi float [ %789, %787 ], [ %756, %755 ]
  %792 = fsub float %791, %714
  %793 = fmul float %792, 0x3FF7154760000000
  %794 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %793) #5, !srcloc !55
  br label %795

795:                                              ; preds = %701, %790
  %796 = phi float [ %794, %790 ], [ 0.000000e+00, %701 ]
  br i1 %636, label %907, label %797

797:                                              ; preds = %795
  %798 = load i32, ptr %616, align 8, !tbaa !25
  %799 = zext i32 %798 to i64
  %800 = mul nuw nsw i64 %799, %293
  %801 = add i64 %661, %289
  %802 = add i64 %801, %800
  %803 = lshr i64 %802, 2
  %804 = lshr i64 %802, 34
  %805 = and i64 %803, 4294967295
  %806 = mul nuw i64 %805, 3528531795
  %807 = xor i64 %806, %292
  %808 = lshr i64 %807, 32
  %809 = xor i64 %640, %804
  %810 = mul nuw i64 %809, 3528531795
  %811 = mul nuw i64 %808, 3449720151
  %812 = lshr i64 %811, 32
  %813 = lshr i64 %810, 32
  %814 = xor i64 %813, %639
  %815 = xor i64 %814, %806
  %816 = xor i64 %643, %812
  %817 = mul nuw i64 %816, 3528531795
  %818 = and i64 %815, 4294967295
  %819 = mul nuw i64 %818, 3449720151
  %820 = lshr i64 %819, 32
  %821 = xor i64 %820, %641
  %822 = xor i64 %821, %811
  %823 = lshr i64 %817, 32
  %824 = xor i64 %823, %642
  %825 = xor i64 %824, %810
  %826 = and i64 %822, 4294967295
  %827 = mul nuw i64 %826, 3528531795
  %828 = and i64 %825, 4294967295
  %829 = mul nuw i64 %828, 3449720151
  %830 = lshr i64 %829, 32
  %831 = xor i64 %830, %644
  %832 = xor i64 %831, %819
  %833 = lshr i64 %827, 32
  %834 = xor i64 %833, %645
  %835 = xor i64 %834, %817
  %836 = and i64 %832, 4294967295
  %837 = mul nuw i64 %836, 3528531795
  %838 = and i64 %835, 4294967295
  %839 = mul nuw i64 %838, 3449720151
  %840 = lshr i64 %839, 32
  %841 = xor i64 %840, %646
  %842 = xor i64 %841, %829
  %843 = lshr i64 %837, 32
  %844 = xor i64 %843, %647
  %845 = xor i64 %844, %827
  %846 = and i64 %842, 4294967295
  %847 = mul nuw i64 %846, 3528531795
  %848 = and i64 %845, 4294967295
  %849 = mul nuw i64 %848, 3449720151
  %850 = lshr i64 %849, 32
  %851 = xor i64 %850, %648
  %852 = xor i64 %851, %839
  %853 = lshr i64 %847, 32
  %854 = xor i64 %853, %649
  %855 = xor i64 %854, %837
  %856 = and i64 %852, 4294967295
  %857 = mul nuw i64 %856, 3528531795
  %858 = and i64 %855, 4294967295
  %859 = mul nuw i64 %858, 3449720151
  %860 = lshr i64 %859, 32
  %861 = xor i64 %860, %650
  %862 = xor i64 %861, %849
  %863 = lshr i64 %857, 32
  %864 = xor i64 %863, %651
  %865 = xor i64 %864, %847
  %866 = and i64 %862, 4294967295
  %867 = mul nuw i64 %866, 3528531795
  %868 = and i64 %865, 4294967295
  %869 = mul nuw i64 %868, 3449720151
  %870 = lshr i64 %869, 32
  %871 = xor i64 %870, %652
  %872 = xor i64 %871, %859
  %873 = lshr i64 %867, 32
  %874 = xor i64 %873, %653
  %875 = xor i64 %874, %857
  %876 = and i64 %872, 4294967295
  %877 = mul nuw i64 %876, 3528531795
  %878 = and i64 %875, 4294967295
  %879 = mul nuw i64 %878, 3449720151
  %880 = lshr i64 %879, 32
  %881 = xor i64 %880, %654
  %882 = xor i64 %881, %869
  %883 = lshr i64 %877, 32
  %884 = xor i64 %883, %655
  %885 = xor i64 %884, %867
  %886 = and i64 %882, 4294967295
  %887 = mul nuw i64 %886, 3528531795
  %888 = and i64 %885, 4294967295
  %889 = mul nuw i64 %888, 3449720151
  %890 = lshr i64 %889, 32
  %891 = xor i64 %890, %879
  %892 = trunc i64 %891 to i32
  %893 = xor i32 %656, %892
  %894 = and i64 %802, 3
  switch i64 %894, label %456 [
    i64 0, label %904
    i64 1, label %895
    i64 2, label %897
    i64 3, label %902
  ]

895:                                              ; preds = %797
  %896 = trunc i64 %889 to i32
  br label %904

897:                                              ; preds = %797
  %898 = lshr i64 %887, 32
  %899 = xor i64 %877, %898
  %900 = trunc i64 %899 to i32
  %901 = xor i32 %657, %900
  br label %904

902:                                              ; preds = %797
  %903 = trunc i64 %887 to i32
  br label %904

904:                                              ; preds = %797, %902, %897, %895
  %905 = phi i32 [ %903, %902 ], [ %901, %897 ], [ %896, %895 ], [ %893, %797 ]
  %906 = icmp uge i32 %905, %290
  br label %907

907:                                              ; preds = %795, %904
  %908 = phi i1 [ %906, %904 ], [ %637, %795 ]
  %909 = select i1 %908, float %291, float 0.000000e+00
  %910 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_q_bias_v1E5delta to ptr), align 4, !tbaa !43
  %911 = load i32, ptr %622, align 8, !tbaa !56
  %912 = udiv i32 %664, %911
  %913 = udiv i32 %15, %912
  %914 = load i64, ptr %623, align 8, !tbaa !23
  %915 = mul i64 %914, %16
  %916 = zext nneg i32 %913 to i64
  %917 = load i64, ptr %624, align 8, !tbaa !23
  %918 = mul i64 %917, %916
  %919 = add i64 %918, %915
  %920 = load i64, ptr %625, align 8, !tbaa !23
  %921 = mul i64 %920, %682
  %922 = add i64 %919, %921
  %923 = fcmp oeq float %909, 0.000000e+00
  br i1 %923, label %982, label %924

924:                                              ; preds = %907
  %925 = load i32, ptr %626, align 8, !tbaa !46
  %926 = icmp eq i32 %925, 0
  br i1 %926, label %979, label %927

927:                                              ; preds = %924
  %928 = load i64, ptr %627, align 8, !tbaa !23
  %929 = load i64, ptr %628, align 8, !tbaa !23
  %930 = load i32, ptr %629, align 4, !tbaa !24
  %931 = icmp eq i32 %930, 0
  %932 = inttoptr i64 %928 to ptr
  %933 = icmp eq i32 %930, 2
  %934 = load i64, ptr %630, align 8
  %935 = load i64, ptr %631, align 8
  %936 = load i32, ptr %632, align 4
  %937 = icmp eq i32 %936, 0
  %938 = inttoptr i64 %934 to ptr
  %939 = icmp eq i32 %936, 2
  br label %940

940:                                              ; preds = %927, %974
  %941 = phi float [ 0.000000e+00, %927 ], [ %976, %974 ]
  %942 = phi i32 [ 0, %927 ], [ %977, %974 ]
  %943 = zext i32 %942 to i64
  %944 = mul i64 %929, %943
  %945 = add i64 %944, %483
  br i1 %931, label %946, label %949

946:                                              ; preds = %940
  %947 = getelementptr inbounds float, ptr %932, i64 %945
  %948 = load float, ptr %947, align 4, !tbaa !43
  br label %958

949:                                              ; preds = %940
  %950 = getelementptr inbounds i16, ptr %932, i64 %945
  %951 = load i16, ptr %950, align 2, !tbaa !48
  br i1 %933, label %952, label %954

952:                                              ; preds = %949
  %953 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %951) #5, !srcloc !50
  br label %958

954:                                              ; preds = %949
  %955 = zext i16 %951 to i32
  %956 = shl nuw i32 %955, 16
  %957 = bitcast i32 %956 to float
  br label %958

958:                                              ; preds = %946, %952, %954
  %959 = phi float [ %948, %946 ], [ %953, %952 ], [ %957, %954 ]
  %960 = mul i64 %935, %943
  %961 = add i64 %922, %960
  br i1 %937, label %962, label %965

962:                                              ; preds = %958
  %963 = getelementptr inbounds float, ptr %938, i64 %961
  %964 = load float, ptr %963, align 4, !tbaa !43
  br label %974

965:                                              ; preds = %958
  %966 = getelementptr inbounds i16, ptr %938, i64 %961
  %967 = load i16, ptr %966, align 2, !tbaa !48
  br i1 %939, label %968, label %970

968:                                              ; preds = %965
  %969 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %967) #5, !srcloc !50
  br label %974

970:                                              ; preds = %965
  %971 = zext i16 %967 to i32
  %972 = shl nuw i32 %971, 16
  %973 = bitcast i32 %972 to float
  br label %974

974:                                              ; preds = %962, %968, %970
  %975 = phi float [ %964, %962 ], [ %969, %968 ], [ %973, %970 ]
  %976 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %959, float %975, float %941) #5, !srcloc !51
  %977 = add nuw i32 %942, 1
  %978 = icmp eq i32 %977, %925
  br i1 %978, label %979, label %940, !llvm.loop !52

979:                                              ; preds = %974, %924
  %980 = phi float [ 0.000000e+00, %924 ], [ %976, %974 ]
  %981 = fmul float %909, %980
  br label %982

982:                                              ; preds = %907, %979
  %983 = phi float [ %981, %979 ], [ 0.000000e+00, %907 ]
  %984 = fmul float %273, %796
  %985 = fsub float %983, %910
  %986 = fmul float %984, %985
  br label %987

987:                                              ; preds = %982, %658
  %988 = phi float [ %986, %982 ], [ 0.000000e+00, %658 ]
  store float %988, ptr %633, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  %989 = load i32, ptr %601, align 4, !tbaa !53
  %990 = icmp ult i32 %20, %989
  br i1 %990, label %991, label %1035

991:                                              ; preds = %987
  %992 = load i64, ptr %598, align 8
  %993 = mul i64 %992, %16
  %994 = load i64, ptr %599, align 8
  %995 = mul i64 %994, %634
  %996 = add i64 %995, %993
  %997 = load i64, ptr %600, align 8
  %998 = load i64, ptr %604, align 8
  %999 = load i64, ptr %605, align 8
  %1000 = mul i64 %999, %635
  %1001 = load i32, ptr %606, align 8
  %1002 = icmp eq i32 %1001, 0
  %1003 = inttoptr i64 %998 to ptr
  %1004 = icmp eq i32 %1001, 2
  br label %1005

1005:                                             ; preds = %991, %1030
  %1006 = phi float [ %659, %991 ], [ %1032, %1030 ]
  %1007 = phi i32 [ 0, %991 ], [ %1033, %1030 ]
  %1008 = zext nneg i32 %1007 to i64
  %1009 = add nuw nsw i64 %660, %1008
  %1010 = icmp sgt i64 %263, %1009
  br i1 %1010, label %1011, label %1035

1011:                                             ; preds = %1005
  %1012 = and i64 %1009, 4294967295
  %1013 = mul i64 %997, %1012
  %1014 = add i64 %996, %1013
  %1015 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_q_bias_v1E7weights to ptr), i64 %1008
  %1016 = load float, ptr %1015, align 4, !tbaa !43
  %1017 = add i64 %1014, %1000
  br i1 %1002, label %1018, label %1021

1018:                                             ; preds = %1011
  %1019 = getelementptr inbounds float, ptr %1003, i64 %1017
  %1020 = load float, ptr %1019, align 4, !tbaa !43
  br label %1030

1021:                                             ; preds = %1011
  %1022 = getelementptr inbounds i16, ptr %1003, i64 %1017
  %1023 = load i16, ptr %1022, align 2, !tbaa !48
  br i1 %1004, label %1024, label %1026

1024:                                             ; preds = %1021
  %1025 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %1023) #5, !srcloc !50
  br label %1030

1026:                                             ; preds = %1021
  %1027 = zext i16 %1023 to i32
  %1028 = shl nuw i32 %1027, 16
  %1029 = bitcast i32 %1028 to float
  br label %1030

1030:                                             ; preds = %1018, %1024, %1026
  %1031 = phi float [ %1020, %1018 ], [ %1025, %1024 ], [ %1029, %1026 ]
  %1032 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %1016, float %1031, float %1006) #5, !srcloc !51
  %1033 = add nuw nsw i32 %1007, 1
  %1034 = icmp eq i32 %1033, 128
  br i1 %1034, label %1035, label %1005, !llvm.loop !57

1035:                                             ; preds = %1005, %1030, %987
  %1036 = phi float [ %659, %987 ], [ %1006, %1005 ], [ %1032, %1030 ]
  tail call void @llvm.nvvm.barrier0()
  %1037 = add nuw nsw i64 %660, 128
  %1038 = icmp sgt i64 %263, %1037
  br i1 %1038, label %658, label %1039, !llvm.loop !58

1039:                                             ; preds = %1035, %591
  %1040 = phi float [ 0.000000e+00, %591 ], [ %1036, %1035 ]
  %1041 = getelementptr inbounds i8, ptr %0, i64 348
  %1042 = load i32, ptr %1041, align 4, !tbaa !53
  %1043 = icmp ult i32 %20, %1042
  br i1 %1043, label %1044, label %1114

1044:                                             ; preds = %1039
  %1045 = getelementptr inbounds i8, ptr %0, i64 760
  %1046 = load i64, ptr %1045, align 8, !tbaa !23
  %1047 = icmp eq i64 %1046, 0
  br i1 %1047, label %1048, label %1050

1048:                                             ; preds = %1044
  %1049 = zext nneg i32 %20 to i64
  br label %1069

1050:                                             ; preds = %1044
  %1051 = getelementptr inbounds i8, ptr %0, i64 800
  %1052 = load i64, ptr %1051, align 8, !tbaa !23
  %1053 = mul i64 %1052, %16
  %1054 = getelementptr inbounds i8, ptr %0, i64 808
  %1055 = load i64, ptr %1054, align 8, !tbaa !23
  %1056 = mul i64 %1055, %474
  %1057 = getelementptr inbounds i8, ptr %0, i64 816
  %1058 = load i64, ptr %1057, align 8, !tbaa !23
  %1059 = mul i64 %1058, %479
  %1060 = zext nneg i32 %20 to i64
  %1061 = getelementptr inbounds i8, ptr %0, i64 824
  %1062 = load i64, ptr %1061, align 8, !tbaa !23
  %1063 = mul i64 %1062, %1060
  %1064 = inttoptr i64 %1046 to ptr
  %1065 = getelementptr float, ptr %1064, i64 %1053
  %1066 = getelementptr float, ptr %1065, i64 %1056
  %1067 = getelementptr float, ptr %1066, i64 %1059
  %1068 = getelementptr float, ptr %1067, i64 %1063
  store float %1040, ptr %1068, align 4, !tbaa !43
  br label %1069

1069:                                             ; preds = %1048, %1050
  %1070 = phi i64 [ %1049, %1048 ], [ %1060, %1050 ]
  %1071 = load i64, ptr %470, align 8, !tbaa !23
  %1072 = mul i64 %1071, %16
  %1073 = getelementptr inbounds i8, ptr %0, i64 616
  %1074 = load i64, ptr %1073, align 8, !tbaa !23
  %1075 = mul i64 %1074, %474
  %1076 = add i64 %1075, %1072
  %1077 = getelementptr inbounds i8, ptr %0, i64 624
  %1078 = load i64, ptr %1077, align 8, !tbaa !23
  %1079 = mul i64 %1078, %479
  %1080 = add i64 %1076, %1079
  %1081 = getelementptr inbounds i8, ptr %0, i64 576
  %1082 = load i64, ptr %1081, align 8, !tbaa !23
  %1083 = getelementptr inbounds i8, ptr %0, i64 632
  %1084 = load i64, ptr %1083, align 8, !tbaa !23
  %1085 = mul i64 %1084, %1070
  %1086 = add i64 %1080, %1085
  %1087 = getelementptr inbounds i8, ptr %0, i64 736
  %1088 = load i32, ptr %1087, align 8, !tbaa !24
  switch i32 %1088, label %1094 [
    i32 0, label %1089
    i32 2, label %1092
  ]

1089:                                             ; preds = %1069
  %1090 = inttoptr i64 %1082 to ptr
  %1091 = getelementptr inbounds float, ptr %1090, i64 %1086
  store float %1040, ptr %1091, align 4, !tbaa !43
  br label %1114

1092:                                             ; preds = %1069
  %1093 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %1040) #5, !srcloc !59
  br label %1110

1094:                                             ; preds = %1069
  %1095 = bitcast float %1040 to i32
  %1096 = tail call float @llvm.fabs.f32(float %1040)
  %1097 = bitcast float %1096 to i32
  %1098 = icmp ugt i32 %1097, 2139095040
  br i1 %1098, label %1099, label %1103

1099:                                             ; preds = %1094
  %1100 = lshr i32 %1095, 16
  %1101 = trunc nuw i32 %1100 to i16
  %1102 = or i16 %1101, 64
  br label %1110

1103:                                             ; preds = %1094
  %1104 = add i32 %1095, 32767
  %1105 = lshr i32 %1095, 16
  %1106 = and i32 %1105, 1
  %1107 = add i32 %1104, %1106
  %1108 = lshr i32 %1107, 16
  %1109 = trunc nuw i32 %1108 to i16
  br label %1110

1110:                                             ; preds = %1103, %1099, %1092
  %1111 = phi i16 [ %1093, %1092 ], [ %1102, %1099 ], [ %1109, %1103 ]
  %1112 = inttoptr i64 %1082 to ptr
  %1113 = getelementptr inbounds i16, ptr %1112, i64 %1086
  store i16 %1111, ptr %1113, align 2, !tbaa !48
  br label %1114

1114:                                             ; preds = %1110, %1089, %1039
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_k(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 332
  %3 = load i32, ptr %2, align 4, !tbaa !22
  %4 = getelementptr inbounds i8, ptr %0, i64 348
  %5 = load i32, ptr %4, align 4, !tbaa !53
  %6 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %7 = getelementptr inbounds i8, ptr %0, i64 344
  %8 = load i32, ptr %7, align 8, !tbaa !25
  %9 = freeze i32 %8
  %10 = udiv i32 %6, %9
  %11 = mul i32 %10, %9
  %12 = sub i32 %6, %11
  %13 = freeze i32 %3
  %14 = udiv i32 %10, %13
  %15 = mul i32 %14, %13
  %16 = sub i32 %10, %15
  %17 = zext nneg i32 %14 to i64
  %18 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %19 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %20 = shl nuw nsw i32 %19, 7
  %21 = add nuw nsw i32 %20, %18
  %22 = getelementptr inbounds i8, ptr %0, i64 328
  %23 = load i32, ptr %22, align 8, !tbaa !21
  %24 = udiv i32 %23, %3
  %25 = getelementptr inbounds i8, ptr %0, i64 340
  %26 = load i32, ptr %25, align 4, !tbaa !13
  %27 = getelementptr inbounds i8, ptr %0, i64 288
  %28 = load i64, ptr %27, align 8, !tbaa !23
  %29 = getelementptr inbounds i8, ptr %0, i64 304
  %30 = getelementptr inbounds i8, ptr %0, i64 320
  %31 = icmp eq i64 %28, 0
  br i1 %31, label %53, label %32

32:                                               ; preds = %1
  %33 = load i32, ptr %30, align 8, !tbaa !24
  %34 = load i64, ptr %29, align 8, !tbaa !23
  %35 = mul i64 %34, %17
  %36 = icmp eq i32 %33, 4
  %37 = inttoptr i64 %28 to ptr
  br i1 %36, label %38, label %42

38:                                               ; preds = %32
  %39 = getelementptr inbounds i32, ptr %37, i64 %35
  %40 = load i32, ptr %39, align 4, !tbaa !24
  %41 = sext i32 %40 to i64
  br label %45

42:                                               ; preds = %32
  %43 = getelementptr inbounds i64, ptr %37, i64 %35
  %44 = load i64, ptr %43, align 8, !tbaa !23
  br label %45

45:                                               ; preds = %42, %38
  %46 = phi i64 [ %41, %38 ], [ %44, %42 ]
  %47 = icmp slt i64 %46, 1
  %48 = zext i32 %26 to i64
  %49 = icmp slt i64 %46, %48
  %50 = trunc i64 %46 to i32
  %51 = select i1 %49, i32 %50, i32 %26
  %52 = select i1 %47, i32 0, i32 %51
  br label %53

53:                                               ; preds = %1, %45
  %54 = phi i32 [ %52, %45 ], [ %26, %1 ]
  %55 = getelementptr inbounds i8, ptr %0, i64 376
  %56 = load float, ptr %55, align 8, !tbaa !35
  %57 = getelementptr inbounds i8, ptr %0, i64 280
  %58 = load i64, ptr %57, align 8, !tbaa !36
  %59 = icmp eq i64 %58, 0
  br i1 %59, label %62, label %60

60:                                               ; preds = %53
  %61 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %58) #4, !srcloc !37
  br label %62

62:                                               ; preds = %53, %60
  %63 = phi float [ %61, %60 ], [ %56, %53 ]
  %64 = getelementptr inbounds i8, ptr %0, i64 512
  %65 = load i64, ptr %64, align 8, !tbaa !38
  %66 = icmp eq i64 %65, 0
  br i1 %66, label %78, label %67

67:                                               ; preds = %62
  %68 = inttoptr i64 %65 to ptr
  %69 = load i64, ptr %68, align 8, !tbaa !23
  %70 = getelementptr inbounds i8, ptr %0, i64 520
  %71 = load i64, ptr %70, align 8, !tbaa !39
  %72 = inttoptr i64 %71 to ptr
  %73 = load i64, ptr %72, align 8, !tbaa !23
  %74 = getelementptr inbounds i8, ptr %0, i64 568
  %75 = load i32, ptr %74, align 8, !tbaa !40
  %76 = getelementptr inbounds i8, ptr %0, i64 572
  %77 = load float, ptr %76, align 4, !tbaa !41
  br label %78

78:                                               ; preds = %62, %67
  %79 = phi i64 [ %73, %67 ], [ 0, %62 ]
  %80 = phi i32 [ %75, %67 ], [ 0, %62 ]
  %81 = phi float [ %77, %67 ], [ 1.000000e+00, %62 ]
  %82 = phi i64 [ %69, %67 ], [ 0, %62 ]
  %83 = load i32, ptr %7, align 8, !tbaa !25
  %84 = getelementptr inbounds i8, ptr %0, i64 296
  %85 = load i64, ptr %84, align 8, !tbaa !23
  %86 = getelementptr inbounds i8, ptr %0, i64 312
  %87 = getelementptr inbounds i8, ptr %0, i64 324
  %88 = icmp eq i64 %85, 0
  br i1 %88, label %110, label %89

89:                                               ; preds = %78
  %90 = load i32, ptr %87, align 4, !tbaa !24
  %91 = load i64, ptr %86, align 8, !tbaa !23
  %92 = mul i64 %91, %17
  %93 = icmp eq i32 %90, 4
  %94 = inttoptr i64 %85 to ptr
  br i1 %93, label %95, label %99

95:                                               ; preds = %89
  %96 = getelementptr inbounds i32, ptr %94, i64 %92
  %97 = load i32, ptr %96, align 4, !tbaa !24
  %98 = sext i32 %97 to i64
  br label %102

99:                                               ; preds = %89
  %100 = getelementptr inbounds i64, ptr %94, i64 %92
  %101 = load i64, ptr %100, align 8, !tbaa !23
  br label %102

102:                                              ; preds = %99, %95
  %103 = phi i64 [ %98, %95 ], [ %101, %99 ]
  %104 = icmp slt i64 %103, 1
  %105 = zext i32 %83 to i64
  %106 = icmp slt i64 %103, %105
  %107 = trunc i64 %103 to i32
  %108 = select i1 %106, i32 %107, i32 %83
  %109 = select i1 %104, i32 0, i32 %108
  br label %110

110:                                              ; preds = %78, %102
  %111 = phi i32 [ %109, %102 ], [ %83, %78 ]
  %112 = icmp ult i32 %12, %111
  br i1 %112, label %113, label %856

113:                                              ; preds = %110
  %114 = mul i32 %24, %16
  %115 = add nuw nsw i32 %16, 1
  %116 = mul i32 %24, %115
  %117 = icmp ult i32 %114, %116
  br i1 %117, label %118, label %856

118:                                              ; preds = %113
  %119 = zext i32 %54 to i64
  %120 = icmp eq i32 %54, 0
  %121 = zext nneg i32 %18 to i64
  %122 = getelementptr inbounds i8, ptr %0, i64 448
  %123 = getelementptr inbounds i8, ptr %0, i64 440
  %124 = getelementptr inbounds i8, ptr %0, i64 444
  %125 = getelementptr inbounds i8, ptr %0, i64 384
  %126 = getelementptr inbounds i8, ptr %0, i64 408
  %127 = getelementptr inbounds i8, ptr %0, i64 400
  %128 = getelementptr inbounds i8, ptr %0, i64 392
  %129 = getelementptr inbounds i8, ptr %0, i64 404
  %130 = getelementptr inbounds i8, ptr %0, i64 424
  %131 = getelementptr inbounds i8, ptr %0, i64 416
  %132 = getelementptr inbounds i8, ptr %0, i64 428
  %133 = getelementptr inbounds i8, ptr %0, i64 432
  %134 = getelementptr inbounds i8, ptr %0, i64 504
  %135 = getelementptr inbounds i8, ptr %0, i64 508
  %136 = getelementptr inbounds i8, ptr %0, i64 472
  %137 = getelementptr inbounds i8, ptr %0, i64 464
  %138 = getelementptr inbounds i8, ptr %0, i64 456
  %139 = getelementptr inbounds i8, ptr %0, i64 468
  %140 = getelementptr inbounds i8, ptr %0, i64 488
  %141 = getelementptr inbounds i8, ptr %0, i64 480
  %142 = getelementptr inbounds i8, ptr %0, i64 492
  %143 = getelementptr inbounds i8, ptr %0, i64 496
  %144 = zext nneg i32 %12 to i64
  %145 = fcmp oeq float %81, 0.000000e+00
  %146 = icmp eq i32 %80, 0
  %147 = add i64 %79, %144
  %148 = trunc i64 %82 to i32
  %149 = lshr i64 %82, 32
  %150 = trunc nuw i64 %149 to i32
  %151 = getelementptr inbounds i8, ptr %0, i64 56
  %152 = getelementptr inbounds i8, ptr %0, i64 64
  %153 = getelementptr inbounds i8, ptr %0, i64 72
  %154 = getelementptr inbounds i8, ptr %0, i64 88
  %155 = getelementptr inbounds i8, ptr %0, i64 96
  %156 = getelementptr inbounds i8, ptr %0, i64 104
  %157 = getelementptr inbounds i8, ptr %0, i64 80
  %158 = getelementptr inbounds i8, ptr %0, i64 356
  %159 = getelementptr inbounds i8, ptr %0, i64 8
  %160 = getelementptr inbounds i8, ptr %0, i64 112
  %161 = getelementptr inbounds i8, ptr %0, i64 360
  %162 = getelementptr inbounds i8, ptr %0, i64 184
  %163 = getelementptr inbounds i8, ptr %0, i64 192
  %164 = getelementptr inbounds i8, ptr %0, i64 200
  %165 = getelementptr inbounds i8, ptr %0, i64 32
  %166 = getelementptr inbounds i8, ptr %0, i64 704
  %167 = getelementptr inbounds i8, ptr %0, i64 712
  %168 = getelementptr inbounds i8, ptr %0, i64 720
  %169 = getelementptr inbounds i8, ptr %0, i64 152
  %170 = getelementptr inbounds i8, ptr %0, i64 160
  %171 = getelementptr inbounds i8, ptr %0, i64 168
  %172 = getelementptr inbounds i8, ptr %0, i64 352
  %173 = getelementptr inbounds i8, ptr %0, i64 600
  %174 = getelementptr inbounds i8, ptr %0, i64 728
  %175 = getelementptr inbounds i8, ptr %0, i64 748
  %176 = getelementptr inbounds i8, ptr %0, i64 24
  %177 = getelementptr inbounds i8, ptr %0, i64 176
  %178 = getelementptr inbounds i8, ptr %0, i64 368
  %179 = getelementptr inbounds i8, ptr %0, i64 336
  %180 = getelementptr inbounds i8, ptr %0, i64 120
  %181 = getelementptr inbounds i8, ptr %0, i64 128
  %182 = getelementptr inbounds i8, ptr %0, i64 136
  %183 = getelementptr inbounds i8, ptr %0, i64 16
  %184 = getelementptr inbounds i8, ptr %0, i64 144
  %185 = getelementptr inbounds i8, ptr %0, i64 364
  %186 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_kE7weights to ptr), i64 %121
  %187 = icmp ult i32 %21, %5
  %188 = zext nneg i32 %21 to i64
  %189 = select i1 %145, i1 true, i1 %146
  %190 = xor i1 %145, true
  %191 = add i64 %82, 2654435769
  %192 = add nuw nsw i64 %149, 3144134277
  %193 = and i64 %82, 4294967295
  %194 = add i64 %82, 1013904242
  %195 = add nuw nsw i64 %149, 1993301258
  %196 = and i64 %191, 4294967295
  %197 = add i64 %82, 3668340011
  %198 = add nuw nsw i64 %149, 842468239
  %199 = add i64 %82, 2027808484
  %200 = add nuw nsw i64 %149, 3986602516
  %201 = add i64 %82, 387276957
  %202 = add nuw nsw i64 %149, 2835769497
  %203 = add i64 %82, 3041712726
  %204 = add nuw nsw i64 %149, 1684936478
  %205 = add i64 %82, 1401181199
  %206 = add nuw nsw i64 %149, 534103459
  %207 = add i64 %82, 4055616968
  %208 = add nuw nsw i64 %149, 3678237736
  %209 = add i32 %148, -1879881855
  %210 = add i32 %150, -1767562579
  br label %211

211:                                              ; preds = %118, %216
  %212 = phi float [ 0.000000e+00, %118 ], [ %217, %216 ]
  %213 = phi i32 [ %114, %118 ], [ %218, %216 ]
  br i1 %120, label %216, label %214

214:                                              ; preds = %211
  %215 = zext i32 %213 to i64
  br label %220

216:                                              ; preds = %852, %211
  %217 = phi float [ %212, %211 ], [ %853, %852 ]
  %218 = add nuw i32 %213, 1
  %219 = icmp ult i32 %218, %116
  br i1 %219, label %211, label %856, !llvm.loop !63

220:                                              ; preds = %214, %852
  %221 = phi float [ %212, %214 ], [ %853, %852 ]
  %222 = phi i64 [ 0, %214 ], [ %854, %852 ]
  %223 = add nuw nsw i64 %222, %121
  %224 = icmp ult i64 %223, %119
  br i1 %224, label %225, label %802

225:                                              ; preds = %220
  %226 = trunc nuw i64 %223 to i32
  %227 = load i32, ptr %25, align 4, !tbaa !13
  %228 = load i64, ptr %27, align 8, !tbaa !23
  %229 = icmp eq i64 %228, 0
  br i1 %229, label %251, label %230

230:                                              ; preds = %225
  %231 = load i32, ptr %30, align 8, !tbaa !24
  %232 = load i64, ptr %29, align 8, !tbaa !23
  %233 = mul i64 %232, %17
  %234 = icmp eq i32 %231, 4
  %235 = inttoptr i64 %228 to ptr
  br i1 %234, label %236, label %240

236:                                              ; preds = %230
  %237 = getelementptr inbounds i32, ptr %235, i64 %233
  %238 = load i32, ptr %237, align 4, !tbaa !24
  %239 = sext i32 %238 to i64
  br label %243

240:                                              ; preds = %230
  %241 = getelementptr inbounds i64, ptr %235, i64 %233
  %242 = load i64, ptr %241, align 8, !tbaa !23
  br label %243

243:                                              ; preds = %240, %236
  %244 = phi i64 [ %239, %236 ], [ %242, %240 ]
  %245 = icmp slt i64 %244, 1
  %246 = zext i32 %227 to i64
  %247 = icmp slt i64 %244, %246
  %248 = trunc i64 %244 to i32
  %249 = select i1 %247, i32 %248, i32 %227
  %250 = select i1 %245, i32 0, i32 %249
  br label %251

251:                                              ; preds = %225, %243
  %252 = phi i32 [ %250, %243 ], [ %227, %225 ]
  %253 = icmp ugt i32 %252, %226
  br i1 %253, label %254, label %282

254:                                              ; preds = %251
  %255 = load i32, ptr %7, align 8, !tbaa !25
  %256 = load i64, ptr %84, align 8, !tbaa !23
  %257 = icmp eq i64 %256, 0
  br i1 %257, label %279, label %258

258:                                              ; preds = %254
  %259 = load i32, ptr %87, align 4, !tbaa !24
  %260 = load i64, ptr %86, align 8, !tbaa !23
  %261 = mul i64 %260, %17
  %262 = icmp eq i32 %259, 4
  %263 = inttoptr i64 %256 to ptr
  br i1 %262, label %264, label %268

264:                                              ; preds = %258
  %265 = getelementptr inbounds i32, ptr %263, i64 %261
  %266 = load i32, ptr %265, align 4, !tbaa !24
  %267 = sext i32 %266 to i64
  br label %271

268:                                              ; preds = %258
  %269 = getelementptr inbounds i64, ptr %263, i64 %261
  %270 = load i64, ptr %269, align 8, !tbaa !23
  br label %271

271:                                              ; preds = %268, %264
  %272 = phi i64 [ %267, %264 ], [ %270, %268 ]
  %273 = icmp slt i64 %272, 1
  %274 = zext i32 %255 to i64
  %275 = icmp slt i64 %272, %274
  %276 = trunc i64 %272 to i32
  %277 = select i1 %275, i32 %276, i32 %255
  %278 = select i1 %273, i32 0, i32 %277
  br label %279

279:                                              ; preds = %254, %271
  %280 = phi i32 [ %278, %271 ], [ %255, %254 ]
  %281 = zext i32 %280 to i64
  br label %282

282:                                              ; preds = %279, %251
  %283 = phi i64 [ %281, %279 ], [ 0, %251 ]
  %284 = load i32, ptr %123, align 8, !tbaa !26
  %285 = icmp eq i32 %284, 0
  br i1 %285, label %357, label %286

286:                                              ; preds = %282
  %287 = and i64 %223, 4294967295
  %288 = load i32, ptr %124, align 4, !tbaa !28
  %289 = icmp eq i32 %288, 0
  br i1 %289, label %351, label %290

290:                                              ; preds = %286
  %291 = load i64, ptr %125, align 8, !tbaa !29
  %292 = icmp eq i64 %291, 0
  br i1 %292, label %293, label %296

293:                                              ; preds = %290
  %294 = load i32, ptr %129, align 4, !tbaa !31
  %295 = tail call i32 @llvm.umin.i32(i32 %294, i32 %227)
  br label %317

296:                                              ; preds = %290
  %297 = load i32, ptr %127, align 8, !tbaa !32
  %298 = load i64, ptr %128, align 8, !tbaa !33
  %299 = mul i64 %298, %17
  %300 = icmp eq i32 %297, 4
  %301 = inttoptr i64 %291 to ptr
  br i1 %300, label %302, label %306

302:                                              ; preds = %296
  %303 = getelementptr inbounds i32, ptr %301, i64 %299
  %304 = load i32, ptr %303, align 4, !tbaa !24
  %305 = sext i32 %304 to i64
  br label %309

306:                                              ; preds = %296
  %307 = getelementptr inbounds i64, ptr %301, i64 %299
  %308 = load i64, ptr %307, align 8, !tbaa !23
  br label %309

309:                                              ; preds = %306, %302
  %310 = phi i64 [ %305, %302 ], [ %308, %306 ]
  %311 = icmp slt i64 %310, 1
  %312 = zext i32 %227 to i64
  %313 = icmp slt i64 %310, %312
  %314 = trunc i64 %310 to i32
  %315 = select i1 %313, i32 %314, i32 %227
  %316 = select i1 %311, i32 0, i32 %315
  br label %317

317:                                              ; preds = %293, %309
  %318 = phi i32 [ %316, %309 ], [ %295, %293 ]
  %319 = zext i32 %318 to i64
  %320 = load i64, ptr %126, align 8, !tbaa !29
  %321 = load i32, ptr %7, align 8, !tbaa !25
  %322 = icmp eq i64 %320, 0
  br i1 %322, label %323, label %326

323:                                              ; preds = %317
  %324 = load i32, ptr %132, align 4, !tbaa !31
  %325 = tail call i32 @llvm.umin.i32(i32 %324, i32 %321)
  br label %347

326:                                              ; preds = %317
  %327 = load i32, ptr %130, align 8, !tbaa !32
  %328 = load i64, ptr %131, align 8, !tbaa !33
  %329 = mul i64 %328, %17
  %330 = icmp eq i32 %327, 4
  %331 = inttoptr i64 %320 to ptr
  br i1 %330, label %332, label %336

332:                                              ; preds = %326
  %333 = getelementptr inbounds i32, ptr %331, i64 %329
  %334 = load i32, ptr %333, align 4, !tbaa !24
  %335 = sext i32 %334 to i64
  br label %339

336:                                              ; preds = %326
  %337 = getelementptr inbounds i64, ptr %331, i64 %329
  %338 = load i64, ptr %337, align 8, !tbaa !23
  br label %339

339:                                              ; preds = %336, %332
  %340 = phi i64 [ %335, %332 ], [ %338, %336 ]
  %341 = icmp slt i64 %340, 1
  %342 = zext i32 %321 to i64
  %343 = icmp slt i64 %340, %342
  %344 = trunc i64 %340 to i32
  %345 = select i1 %343, i32 %344, i32 %321
  %346 = select i1 %341, i32 0, i32 %345
  br label %347

347:                                              ; preds = %323, %339
  %348 = phi i32 [ %346, %339 ], [ %325, %323 ]
  %349 = zext i32 %348 to i64
  %350 = sub nsw i64 %349, %319
  br label %351

351:                                              ; preds = %286, %347
  %352 = phi i64 [ %350, %347 ], [ 0, %286 ]
  %353 = load i64, ptr %133, align 8, !tbaa !34
  %354 = add nuw nsw i64 %287, 1
  %355 = add nsw i64 %354, %352
  %356 = sub i64 %355, %353
  br label %357

357:                                              ; preds = %351, %282
  %358 = phi i64 [ %356, %351 ], [ 0, %282 ]
  %359 = load i32, ptr %134, align 8, !tbaa !26
  %360 = icmp eq i32 %359, 0
  br i1 %360, label %432, label %361

361:                                              ; preds = %357
  %362 = and i64 %223, 4294967295
  %363 = load i32, ptr %135, align 4, !tbaa !28
  %364 = icmp eq i32 %363, 0
  br i1 %364, label %426, label %365

365:                                              ; preds = %361
  %366 = load i64, ptr %122, align 8, !tbaa !29
  %367 = icmp eq i64 %366, 0
  br i1 %367, label %368, label %371

368:                                              ; preds = %365
  %369 = load i32, ptr %139, align 4, !tbaa !31
  %370 = tail call i32 @llvm.umin.i32(i32 %369, i32 %227)
  br label %392

371:                                              ; preds = %365
  %372 = load i32, ptr %137, align 8, !tbaa !32
  %373 = load i64, ptr %138, align 8, !tbaa !33
  %374 = mul i64 %373, %17
  %375 = icmp eq i32 %372, 4
  %376 = inttoptr i64 %366 to ptr
  br i1 %375, label %377, label %381

377:                                              ; preds = %371
  %378 = getelementptr inbounds i32, ptr %376, i64 %374
  %379 = load i32, ptr %378, align 4, !tbaa !24
  %380 = sext i32 %379 to i64
  br label %384

381:                                              ; preds = %371
  %382 = getelementptr inbounds i64, ptr %376, i64 %374
  %383 = load i64, ptr %382, align 8, !tbaa !23
  br label %384

384:                                              ; preds = %381, %377
  %385 = phi i64 [ %380, %377 ], [ %383, %381 ]
  %386 = icmp slt i64 %385, 1
  %387 = zext i32 %227 to i64
  %388 = icmp slt i64 %385, %387
  %389 = trunc i64 %385 to i32
  %390 = select i1 %388, i32 %389, i32 %227
  %391 = select i1 %386, i32 0, i32 %390
  br label %392

392:                                              ; preds = %368, %384
  %393 = phi i32 [ %391, %384 ], [ %370, %368 ]
  %394 = zext i32 %393 to i64
  %395 = load i64, ptr %136, align 8, !tbaa !29
  %396 = load i32, ptr %7, align 8, !tbaa !25
  %397 = icmp eq i64 %395, 0
  br i1 %397, label %398, label %401

398:                                              ; preds = %392
  %399 = load i32, ptr %142, align 4, !tbaa !31
  %400 = tail call i32 @llvm.umin.i32(i32 %399, i32 %396)
  br label %422

401:                                              ; preds = %392
  %402 = load i32, ptr %140, align 8, !tbaa !32
  %403 = load i64, ptr %141, align 8, !tbaa !33
  %404 = mul i64 %403, %17
  %405 = icmp eq i32 %402, 4
  %406 = inttoptr i64 %395 to ptr
  br i1 %405, label %407, label %411

407:                                              ; preds = %401
  %408 = getelementptr inbounds i32, ptr %406, i64 %404
  %409 = load i32, ptr %408, align 4, !tbaa !24
  %410 = sext i32 %409 to i64
  br label %414

411:                                              ; preds = %401
  %412 = getelementptr inbounds i64, ptr %406, i64 %404
  %413 = load i64, ptr %412, align 8, !tbaa !23
  br label %414

414:                                              ; preds = %411, %407
  %415 = phi i64 [ %410, %407 ], [ %413, %411 ]
  %416 = icmp slt i64 %415, 1
  %417 = zext i32 %396 to i64
  %418 = icmp slt i64 %415, %417
  %419 = trunc i64 %415 to i32
  %420 = select i1 %418, i32 %419, i32 %396
  %421 = select i1 %416, i32 0, i32 %420
  br label %422

422:                                              ; preds = %398, %414
  %423 = phi i32 [ %421, %414 ], [ %400, %398 ]
  %424 = zext i32 %423 to i64
  %425 = sub nsw i64 %424, %394
  br label %426

426:                                              ; preds = %361, %422
  %427 = phi i64 [ %425, %422 ], [ 0, %361 ]
  %428 = load i64, ptr %143, align 8, !tbaa !34
  %429 = add nuw nsw i64 %362, 1
  %430 = add nsw i64 %429, %427
  %431 = add i64 %430, %428
  br label %432

432:                                              ; preds = %357, %426
  %433 = phi i64 [ %431, %426 ], [ %283, %357 ]
  %434 = tail call i64 @llvm.smin.i64(i64 %433, i64 %283)
  %435 = icmp sle i64 %358, %144
  %436 = icmp sgt i64 %434, %144
  %437 = select i1 %435, i1 %436, i1 false
  br i1 %437, label %438, label %802

438:                                              ; preds = %432
  %439 = load i32, ptr %22, align 8, !tbaa !21
  br i1 %189, label %556, label %440

440:                                              ; preds = %438
  %441 = zext i32 %439 to i64
  %442 = mul nuw nsw i64 %441, %17
  %443 = add nuw nsw i64 %442, %215
  %444 = zext i32 %227 to i64
  %445 = mul i64 %443, %444
  %446 = add i64 %445, %223
  %447 = load i32, ptr %7, align 8, !tbaa !25
  %448 = zext i32 %447 to i64
  %449 = mul i64 %446, %448
  %450 = add i64 %147, %449
  %451 = lshr i64 %450, 2
  %452 = lshr i64 %450, 34
  %453 = and i64 %451, 4294967295
  %454 = mul nuw i64 %453, 3528531795
  %455 = xor i64 %454, %82
  %456 = lshr i64 %455, 32
  %457 = xor i64 %193, %452
  %458 = mul nuw i64 %457, 3528531795
  %459 = mul nuw i64 %456, 3449720151
  %460 = lshr i64 %459, 32
  %461 = lshr i64 %458, 32
  %462 = xor i64 %461, %192
  %463 = xor i64 %462, %454
  %464 = xor i64 %196, %460
  %465 = mul nuw i64 %464, 3528531795
  %466 = and i64 %463, 4294967295
  %467 = mul nuw i64 %466, 3449720151
  %468 = lshr i64 %467, 32
  %469 = xor i64 %468, %194
  %470 = xor i64 %469, %459
  %471 = lshr i64 %465, 32
  %472 = xor i64 %471, %195
  %473 = xor i64 %472, %458
  %474 = and i64 %470, 4294967295
  %475 = mul nuw i64 %474, 3528531795
  %476 = and i64 %473, 4294967295
  %477 = mul nuw i64 %476, 3449720151
  %478 = lshr i64 %477, 32
  %479 = xor i64 %478, %197
  %480 = xor i64 %479, %467
  %481 = lshr i64 %475, 32
  %482 = xor i64 %481, %198
  %483 = xor i64 %482, %465
  %484 = and i64 %480, 4294967295
  %485 = mul nuw i64 %484, 3528531795
  %486 = and i64 %483, 4294967295
  %487 = mul nuw i64 %486, 3449720151
  %488 = lshr i64 %487, 32
  %489 = xor i64 %488, %199
  %490 = xor i64 %489, %477
  %491 = lshr i64 %485, 32
  %492 = xor i64 %491, %200
  %493 = xor i64 %492, %475
  %494 = and i64 %490, 4294967295
  %495 = mul nuw i64 %494, 3528531795
  %496 = and i64 %493, 4294967295
  %497 = mul nuw i64 %496, 3449720151
  %498 = lshr i64 %497, 32
  %499 = xor i64 %498, %201
  %500 = xor i64 %499, %487
  %501 = lshr i64 %495, 32
  %502 = xor i64 %501, %202
  %503 = xor i64 %502, %485
  %504 = and i64 %500, 4294967295
  %505 = mul nuw i64 %504, 3528531795
  %506 = and i64 %503, 4294967295
  %507 = mul nuw i64 %506, 3449720151
  %508 = lshr i64 %507, 32
  %509 = xor i64 %508, %203
  %510 = xor i64 %509, %497
  %511 = lshr i64 %505, 32
  %512 = xor i64 %511, %204
  %513 = xor i64 %512, %495
  %514 = and i64 %510, 4294967295
  %515 = mul nuw i64 %514, 3528531795
  %516 = and i64 %513, 4294967295
  %517 = mul nuw i64 %516, 3449720151
  %518 = lshr i64 %517, 32
  %519 = xor i64 %518, %205
  %520 = xor i64 %519, %507
  %521 = lshr i64 %515, 32
  %522 = xor i64 %521, %206
  %523 = xor i64 %522, %505
  %524 = and i64 %520, 4294967295
  %525 = mul nuw i64 %524, 3528531795
  %526 = and i64 %523, 4294967295
  %527 = mul nuw i64 %526, 3449720151
  %528 = lshr i64 %527, 32
  %529 = xor i64 %528, %207
  %530 = xor i64 %529, %517
  %531 = lshr i64 %525, 32
  %532 = xor i64 %531, %208
  %533 = xor i64 %532, %515
  %534 = and i64 %530, 4294967295
  %535 = mul nuw i64 %534, 3528531795
  %536 = and i64 %533, 4294967295
  %537 = mul nuw i64 %536, 3449720151
  %538 = lshr i64 %537, 32
  %539 = xor i64 %538, %527
  %540 = trunc i64 %539 to i32
  %541 = xor i32 %209, %540
  %542 = and i64 %450, 3
  switch i64 %542, label %550 [
    i64 0, label %553
    i64 1, label %543
    i64 2, label %545
    i64 3, label %551
  ]

543:                                              ; preds = %440
  %544 = trunc i64 %537 to i32
  br label %553

545:                                              ; preds = %440
  %546 = lshr i64 %535, 32
  %547 = xor i64 %525, %546
  %548 = trunc i64 %547 to i32
  %549 = xor i32 %210, %548
  br label %553

550:                                              ; preds = %440
  unreachable

551:                                              ; preds = %440
  %552 = trunc i64 %535 to i32
  br label %553

553:                                              ; preds = %440, %551, %545, %543
  %554 = phi i32 [ %552, %551 ], [ %549, %545 ], [ %544, %543 ], [ %541, %440 ]
  %555 = icmp uge i32 %554, %80
  br label %556

556:                                              ; preds = %438, %553
  %557 = phi i1 [ %555, %553 ], [ %190, %438 ]
  %558 = select i1 %557, float %81, float 0.000000e+00
  %559 = load i32, ptr %2, align 4, !tbaa !22
  %560 = udiv i32 %439, %559
  %561 = udiv i32 %213, %560
  %562 = load i64, ptr %151, align 8, !tbaa !23
  %563 = mul i64 %562, %17
  %564 = load i64, ptr %152, align 8, !tbaa !23
  %565 = mul i64 %564, %215
  %566 = add i64 %565, %563
  %567 = and i64 %223, 4294967295
  %568 = load i64, ptr %153, align 8, !tbaa !23
  %569 = mul i64 %568, %567
  %570 = add i64 %566, %569
  %571 = load i64, ptr %154, align 8, !tbaa !23
  %572 = mul i64 %571, %17
  %573 = zext i32 %561 to i64
  %574 = load i64, ptr %155, align 8, !tbaa !23
  %575 = mul i64 %574, %573
  %576 = add i64 %575, %572
  %577 = load i64, ptr %156, align 8, !tbaa !23
  %578 = mul i64 %577, %144
  %579 = add i64 %576, %578
  %580 = load i32, ptr %4, align 4, !tbaa !53
  %581 = icmp eq i32 %580, 0
  br i1 %581, label %595, label %582

582:                                              ; preds = %556
  %583 = load i64, ptr %0, align 8, !tbaa !23
  %584 = load i64, ptr %157, align 8, !tbaa !23
  %585 = load i32, ptr %158, align 4, !tbaa !24
  %586 = icmp eq i32 %585, 0
  %587 = inttoptr i64 %583 to ptr
  %588 = icmp eq i32 %585, 2
  %589 = load i64, ptr %159, align 8
  %590 = load i64, ptr %160, align 8
  %591 = load i32, ptr %161, align 8
  %592 = icmp eq i32 %591, 0
  %593 = inttoptr i64 %589 to ptr
  %594 = icmp eq i32 %591, 2
  br label %610

595:                                              ; preds = %644, %556
  %596 = phi float [ 0.000000e+00, %556 ], [ %646, %644 ]
  %597 = load i64, ptr %162, align 8, !tbaa !23
  %598 = mul i64 %597, %17
  %599 = load i64, ptr %163, align 8, !tbaa !23
  %600 = mul i64 %599, %215
  %601 = load i64, ptr %164, align 8, !tbaa !23
  %602 = mul i64 %601, %567
  %603 = load i64, ptr %165, align 8, !tbaa !23
  %604 = inttoptr i64 %603 to ptr
  %605 = getelementptr float, ptr %604, i64 %598
  %606 = getelementptr float, ptr %605, i64 %600
  %607 = getelementptr float, ptr %606, i64 %602
  %608 = load float, ptr %607, align 4, !tbaa !43
  %609 = fcmp oeq float %608, 0xFFF0000000000000
  br i1 %609, label %654, label %649

610:                                              ; preds = %582, %644
  %611 = phi float [ 0.000000e+00, %582 ], [ %646, %644 ]
  %612 = phi i32 [ 0, %582 ], [ %647, %644 ]
  %613 = zext i32 %612 to i64
  %614 = mul i64 %584, %613
  %615 = add i64 %570, %614
  br i1 %586, label %616, label %619

616:                                              ; preds = %610
  %617 = getelementptr inbounds float, ptr %587, i64 %615
  %618 = load float, ptr %617, align 4, !tbaa !43
  br label %628

619:                                              ; preds = %610
  %620 = getelementptr inbounds i16, ptr %587, i64 %615
  %621 = load i16, ptr %620, align 2, !tbaa !48
  br i1 %588, label %622, label %624

622:                                              ; preds = %619
  %623 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %621) #5, !srcloc !50
  br label %628

624:                                              ; preds = %619
  %625 = zext i16 %621 to i32
  %626 = shl nuw i32 %625, 16
  %627 = bitcast i32 %626 to float
  br label %628

628:                                              ; preds = %616, %622, %624
  %629 = phi float [ %618, %616 ], [ %623, %622 ], [ %627, %624 ]
  %630 = mul i64 %590, %613
  %631 = add i64 %579, %630
  br i1 %592, label %632, label %635

632:                                              ; preds = %628
  %633 = getelementptr inbounds float, ptr %593, i64 %631
  %634 = load float, ptr %633, align 4, !tbaa !43
  br label %644

635:                                              ; preds = %628
  %636 = getelementptr inbounds i16, ptr %593, i64 %631
  %637 = load i16, ptr %636, align 2, !tbaa !48
  br i1 %594, label %638, label %640

638:                                              ; preds = %635
  %639 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %637) #5, !srcloc !50
  br label %644

640:                                              ; preds = %635
  %641 = zext i16 %637 to i32
  %642 = shl nuw i32 %641, 16
  %643 = bitcast i32 %642 to float
  br label %644

644:                                              ; preds = %632, %638, %640
  %645 = phi float [ %634, %632 ], [ %639, %638 ], [ %643, %640 ]
  %646 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %629, float %645, float %611) #5, !srcloc !51
  %647 = add nuw i32 %612, 1
  %648 = icmp eq i32 %647, %580
  br i1 %648, label %595, label %610, !llvm.loop !54

649:                                              ; preds = %595
  %650 = fmul float %63, %596
  %651 = fsub float %650, %608
  %652 = fmul float %651, 0x3FF7154760000000
  %653 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %652) #5, !srcloc !55
  br label %654

654:                                              ; preds = %595, %649
  %655 = phi float [ %653, %649 ], [ 0.000000e+00, %595 ]
  %656 = load i64, ptr %166, align 8, !tbaa !23
  %657 = mul i64 %656, %17
  %658 = load i64, ptr %167, align 8, !tbaa !23
  %659 = mul i64 %658, %215
  %660 = add i64 %659, %657
  %661 = load i64, ptr %168, align 8, !tbaa !23
  %662 = mul i64 %661, %567
  %663 = add i64 %660, %662
  %664 = load i64, ptr %169, align 8, !tbaa !23
  %665 = mul i64 %664, %17
  %666 = load i64, ptr %170, align 8, !tbaa !23
  %667 = mul i64 %666, %215
  %668 = add i64 %667, %665
  %669 = load i64, ptr %171, align 8, !tbaa !23
  %670 = mul i64 %669, %567
  %671 = add i64 %668, %670
  %672 = load i32, ptr %172, align 8, !tbaa !46
  %673 = icmp eq i32 %672, 0
  br i1 %673, label %726, label %674

674:                                              ; preds = %654
  %675 = load i64, ptr %173, align 8, !tbaa !23
  %676 = load i64, ptr %174, align 8, !tbaa !23
  %677 = load i32, ptr %175, align 4, !tbaa !24
  %678 = icmp eq i32 %677, 0
  %679 = inttoptr i64 %675 to ptr
  %680 = icmp eq i32 %677, 2
  %681 = load i64, ptr %176, align 8
  %682 = load i64, ptr %177, align 8
  %683 = load i32, ptr %178, align 8
  %684 = icmp eq i32 %683, 0
  %685 = inttoptr i64 %681 to ptr
  %686 = icmp eq i32 %683, 2
  br label %687

687:                                              ; preds = %674, %721
  %688 = phi float [ 0.000000e+00, %674 ], [ %723, %721 ]
  %689 = phi i32 [ 0, %674 ], [ %724, %721 ]
  %690 = zext i32 %689 to i64
  %691 = mul i64 %676, %690
  %692 = add i64 %691, %663
  br i1 %678, label %693, label %696

693:                                              ; preds = %687
  %694 = getelementptr inbounds float, ptr %679, i64 %692
  %695 = load float, ptr %694, align 4, !tbaa !43
  br label %705

696:                                              ; preds = %687
  %697 = getelementptr inbounds i16, ptr %679, i64 %692
  %698 = load i16, ptr %697, align 2, !tbaa !48
  br i1 %680, label %699, label %701

699:                                              ; preds = %696
  %700 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %698) #5, !srcloc !50
  br label %705

701:                                              ; preds = %696
  %702 = zext i16 %698 to i32
  %703 = shl nuw i32 %702, 16
  %704 = bitcast i32 %703 to float
  br label %705

705:                                              ; preds = %693, %699, %701
  %706 = phi float [ %695, %693 ], [ %700, %699 ], [ %704, %701 ]
  %707 = mul i64 %682, %690
  %708 = add i64 %671, %707
  br i1 %684, label %709, label %712

709:                                              ; preds = %705
  %710 = getelementptr inbounds float, ptr %685, i64 %708
  %711 = load float, ptr %710, align 4, !tbaa !43
  br label %721

712:                                              ; preds = %705
  %713 = getelementptr inbounds i16, ptr %685, i64 %708
  %714 = load i16, ptr %713, align 2, !tbaa !48
  br i1 %686, label %715, label %717

715:                                              ; preds = %712
  %716 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %714) #5, !srcloc !50
  br label %721

717:                                              ; preds = %712
  %718 = zext i16 %714 to i32
  %719 = shl nuw i32 %718, 16
  %720 = bitcast i32 %719 to float
  br label %721

721:                                              ; preds = %709, %715, %717
  %722 = phi float [ %711, %709 ], [ %716, %715 ], [ %720, %717 ]
  %723 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %706, float %722, float %688) #5, !srcloc !51
  %724 = add nuw i32 %689, 1
  %725 = icmp eq i32 %724, %672
  br i1 %725, label %726, label %687, !llvm.loop !52

726:                                              ; preds = %721, %654
  %727 = phi float [ 0.000000e+00, %654 ], [ %723, %721 ]
  %728 = load i32, ptr %179, align 8, !tbaa !56
  %729 = udiv i32 %439, %728
  %730 = udiv i32 %213, %729
  %731 = load i64, ptr %180, align 8, !tbaa !23
  %732 = mul i64 %731, %17
  %733 = zext i32 %730 to i64
  %734 = load i64, ptr %181, align 8, !tbaa !23
  %735 = mul i64 %734, %733
  %736 = add i64 %735, %732
  %737 = load i64, ptr %182, align 8, !tbaa !23
  %738 = mul i64 %737, %144
  %739 = add i64 %736, %738
  %740 = fcmp oeq float %558, 0.000000e+00
  br i1 %740, label %797, label %741

741:                                              ; preds = %726
  br i1 %673, label %794, label %742

742:                                              ; preds = %741
  %743 = load i64, ptr %173, align 8, !tbaa !23
  %744 = load i64, ptr %174, align 8, !tbaa !23
  %745 = load i32, ptr %175, align 4, !tbaa !24
  %746 = icmp eq i32 %745, 0
  %747 = inttoptr i64 %743 to ptr
  %748 = icmp eq i32 %745, 2
  %749 = load i64, ptr %183, align 8
  %750 = load i64, ptr %184, align 8
  %751 = load i32, ptr %185, align 4
  %752 = icmp eq i32 %751, 0
  %753 = inttoptr i64 %749 to ptr
  %754 = icmp eq i32 %751, 2
  br label %755

755:                                              ; preds = %742, %789
  %756 = phi float [ 0.000000e+00, %742 ], [ %791, %789 ]
  %757 = phi i32 [ 0, %742 ], [ %792, %789 ]
  %758 = zext i32 %757 to i64
  %759 = mul i64 %744, %758
  %760 = add i64 %759, %663
  br i1 %746, label %761, label %764

761:                                              ; preds = %755
  %762 = getelementptr inbounds float, ptr %747, i64 %760
  %763 = load float, ptr %762, align 4, !tbaa !43
  br label %773

764:                                              ; preds = %755
  %765 = getelementptr inbounds i16, ptr %747, i64 %760
  %766 = load i16, ptr %765, align 2, !tbaa !48
  br i1 %748, label %767, label %769

767:                                              ; preds = %764
  %768 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %766) #5, !srcloc !50
  br label %773

769:                                              ; preds = %764
  %770 = zext i16 %766 to i32
  %771 = shl nuw i32 %770, 16
  %772 = bitcast i32 %771 to float
  br label %773

773:                                              ; preds = %761, %767, %769
  %774 = phi float [ %763, %761 ], [ %768, %767 ], [ %772, %769 ]
  %775 = mul i64 %750, %758
  %776 = add i64 %739, %775
  br i1 %752, label %777, label %780

777:                                              ; preds = %773
  %778 = getelementptr inbounds float, ptr %753, i64 %776
  %779 = load float, ptr %778, align 4, !tbaa !43
  br label %789

780:                                              ; preds = %773
  %781 = getelementptr inbounds i16, ptr %753, i64 %776
  %782 = load i16, ptr %781, align 2, !tbaa !48
  br i1 %754, label %783, label %785

783:                                              ; preds = %780
  %784 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %782) #5, !srcloc !50
  br label %789

785:                                              ; preds = %780
  %786 = zext i16 %782 to i32
  %787 = shl nuw i32 %786, 16
  %788 = bitcast i32 %787 to float
  br label %789

789:                                              ; preds = %777, %783, %785
  %790 = phi float [ %779, %777 ], [ %784, %783 ], [ %788, %785 ]
  %791 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %774, float %790, float %756) #5, !srcloc !51
  %792 = add nuw i32 %757, 1
  %793 = icmp eq i32 %792, %672
  br i1 %793, label %794, label %755, !llvm.loop !52

794:                                              ; preds = %789, %741
  %795 = phi float [ 0.000000e+00, %741 ], [ %791, %789 ]
  %796 = fmul float %558, %795
  br label %797

797:                                              ; preds = %726, %794
  %798 = phi float [ %796, %794 ], [ 0.000000e+00, %726 ]
  %799 = fmul float %63, %655
  %800 = fsub float %798, %727
  %801 = fmul float %799, %800
  br label %802

802:                                              ; preds = %797, %432, %220
  %803 = phi float [ 0.000000e+00, %220 ], [ %801, %797 ], [ 0.000000e+00, %432 ]
  store float %803, ptr %186, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  br i1 %187, label %804, label %852

804:                                              ; preds = %802
  %805 = load i64, ptr %151, align 8
  %806 = mul i64 %805, %17
  %807 = load i64, ptr %152, align 8
  %808 = mul i64 %807, %215
  %809 = add i64 %808, %806
  %810 = load i64, ptr %153, align 8
  %811 = load i64, ptr %0, align 8
  %812 = load i64, ptr %157, align 8
  %813 = mul i64 %812, %188
  %814 = load i32, ptr %158, align 4
  %815 = icmp eq i32 %814, 0
  %816 = inttoptr i64 %811 to ptr
  %817 = icmp eq i32 %814, 2
  br label %818

818:                                              ; preds = %804, %848
  %819 = phi float [ %221, %804 ], [ %849, %848 ]
  %820 = phi i32 [ 0, %804 ], [ %850, %848 ]
  %821 = zext nneg i32 %820 to i64
  %822 = or disjoint i64 %222, %821
  %823 = icmp ult i64 %822, %119
  br i1 %823, label %824, label %852

824:                                              ; preds = %818
  %825 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_kE7weights to ptr), i64 %821
  %826 = load float, ptr %825, align 4, !tbaa !43
  %827 = fcmp oeq float %826, 0.000000e+00
  br i1 %827, label %848, label %828

828:                                              ; preds = %824
  %829 = and i64 %822, 4294967295
  %830 = mul i64 %810, %829
  %831 = add i64 %809, %830
  %832 = add i64 %831, %813
  br i1 %815, label %833, label %836

833:                                              ; preds = %828
  %834 = getelementptr inbounds float, ptr %816, i64 %832
  %835 = load float, ptr %834, align 4, !tbaa !43
  br label %845

836:                                              ; preds = %828
  %837 = getelementptr inbounds i16, ptr %816, i64 %832
  %838 = load i16, ptr %837, align 2, !tbaa !48
  br i1 %817, label %839, label %841

839:                                              ; preds = %836
  %840 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %838) #5, !srcloc !50
  br label %845

841:                                              ; preds = %836
  %842 = zext i16 %838 to i32
  %843 = shl nuw i32 %842, 16
  %844 = bitcast i32 %843 to float
  br label %845

845:                                              ; preds = %833, %839, %841
  %846 = phi float [ %835, %833 ], [ %840, %839 ], [ %844, %841 ]
  %847 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %826, float %846, float %819) #5, !srcloc !51
  br label %848

848:                                              ; preds = %845, %824
  %849 = phi float [ %819, %824 ], [ %847, %845 ]
  %850 = add nuw nsw i32 %820, 1
  %851 = icmp eq i32 %850, 128
  br i1 %851, label %852, label %818, !llvm.loop !64

852:                                              ; preds = %818, %848, %802
  %853 = phi float [ %221, %802 ], [ %819, %818 ], [ %849, %848 ]
  tail call void @llvm.nvvm.barrier0()
  %854 = add nuw nsw i64 %222, 128
  %855 = icmp ult i64 %854, %119
  br i1 %855, label %220, label %216, !llvm.loop !65

856:                                              ; preds = %216, %113, %110
  %857 = phi float [ 0.000000e+00, %110 ], [ 0.000000e+00, %113 ], [ %217, %216 ]
  %858 = icmp ult i32 %21, %5
  br i1 %858, label %859, label %907

859:                                              ; preds = %856
  %860 = getelementptr inbounds i8, ptr %0, i64 640
  %861 = load i64, ptr %860, align 8, !tbaa !23
  %862 = mul i64 %861, %17
  %863 = zext nneg i32 %16 to i64
  %864 = getelementptr inbounds i8, ptr %0, i64 648
  %865 = load i64, ptr %864, align 8, !tbaa !23
  %866 = mul i64 %865, %863
  %867 = add i64 %866, %862
  %868 = zext nneg i32 %12 to i64
  %869 = getelementptr inbounds i8, ptr %0, i64 656
  %870 = load i64, ptr %869, align 8, !tbaa !23
  %871 = mul i64 %870, %868
  %872 = add i64 %867, %871
  %873 = getelementptr inbounds i8, ptr %0, i64 584
  %874 = load i64, ptr %873, align 8, !tbaa !23
  %875 = zext nneg i32 %21 to i64
  %876 = getelementptr inbounds i8, ptr %0, i64 664
  %877 = load i64, ptr %876, align 8, !tbaa !23
  %878 = mul i64 %877, %875
  %879 = add i64 %872, %878
  %880 = getelementptr inbounds i8, ptr %0, i64 740
  %881 = load i32, ptr %880, align 4, !tbaa !24
  switch i32 %881, label %887 [
    i32 0, label %882
    i32 2, label %885
  ]

882:                                              ; preds = %859
  %883 = inttoptr i64 %874 to ptr
  %884 = getelementptr inbounds float, ptr %883, i64 %879
  store float %857, ptr %884, align 4, !tbaa !43
  br label %907

885:                                              ; preds = %859
  %886 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %857) #5, !srcloc !59
  br label %903

887:                                              ; preds = %859
  %888 = bitcast float %857 to i32
  %889 = tail call float @llvm.fabs.f32(float %857)
  %890 = bitcast float %889 to i32
  %891 = icmp ugt i32 %890, 2139095040
  br i1 %891, label %892, label %896

892:                                              ; preds = %887
  %893 = lshr i32 %888, 16
  %894 = trunc nuw i32 %893 to i16
  %895 = or i16 %894, 64
  br label %903

896:                                              ; preds = %887
  %897 = add i32 %888, 32767
  %898 = lshr i32 %888, 16
  %899 = and i32 %898, 1
  %900 = add i32 %897, %899
  %901 = lshr i32 %900, 16
  %902 = trunc nuw i32 %901 to i16
  br label %903

903:                                              ; preds = %896, %892, %885
  %904 = phi i16 [ %886, %885 ], [ %895, %892 ], [ %902, %896 ]
  %905 = inttoptr i64 %874 to ptr
  %906 = getelementptr inbounds i16, ptr %905, i64 %879
  store i16 %904, ptr %906, align 2, !tbaa !48
  br label %907

907:                                              ; preds = %903, %882, %856
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_v(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 336
  %3 = load i32, ptr %2, align 8, !tbaa !56
  %4 = getelementptr inbounds i8, ptr %0, i64 352
  %5 = load i32, ptr %4, align 8, !tbaa !66
  %6 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %7 = getelementptr inbounds i8, ptr %0, i64 344
  %8 = load i32, ptr %7, align 8, !tbaa !25
  %9 = freeze i32 %8
  %10 = udiv i32 %6, %9
  %11 = mul i32 %10, %9
  %12 = sub i32 %6, %11
  %13 = freeze i32 %3
  %14 = udiv i32 %10, %13
  %15 = mul i32 %14, %13
  %16 = sub i32 %10, %15
  %17 = zext nneg i32 %14 to i64
  %18 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %19 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %20 = shl nuw nsw i32 %19, 7
  %21 = add nuw nsw i32 %20, %18
  %22 = getelementptr inbounds i8, ptr %0, i64 328
  %23 = load i32, ptr %22, align 8, !tbaa !21
  %24 = udiv i32 %23, %3
  %25 = getelementptr inbounds i8, ptr %0, i64 340
  %26 = load i32, ptr %25, align 4, !tbaa !13
  %27 = getelementptr inbounds i8, ptr %0, i64 288
  %28 = load i64, ptr %27, align 8, !tbaa !23
  %29 = getelementptr inbounds i8, ptr %0, i64 304
  %30 = getelementptr inbounds i8, ptr %0, i64 320
  %31 = icmp eq i64 %28, 0
  br i1 %31, label %53, label %32

32:                                               ; preds = %1
  %33 = load i32, ptr %30, align 8, !tbaa !24
  %34 = load i64, ptr %29, align 8, !tbaa !23
  %35 = mul i64 %34, %17
  %36 = icmp eq i32 %33, 4
  %37 = inttoptr i64 %28 to ptr
  br i1 %36, label %38, label %42

38:                                               ; preds = %32
  %39 = getelementptr inbounds i32, ptr %37, i64 %35
  %40 = load i32, ptr %39, align 4, !tbaa !24
  %41 = sext i32 %40 to i64
  br label %45

42:                                               ; preds = %32
  %43 = getelementptr inbounds i64, ptr %37, i64 %35
  %44 = load i64, ptr %43, align 8, !tbaa !23
  br label %45

45:                                               ; preds = %42, %38
  %46 = phi i64 [ %41, %38 ], [ %44, %42 ]
  %47 = icmp slt i64 %46, 1
  %48 = zext i32 %26 to i64
  %49 = icmp slt i64 %46, %48
  %50 = trunc i64 %46 to i32
  %51 = select i1 %49, i32 %50, i32 %26
  %52 = select i1 %47, i32 0, i32 %51
  br label %53

53:                                               ; preds = %1, %45
  %54 = phi i32 [ %52, %45 ], [ %26, %1 ]
  %55 = getelementptr inbounds i8, ptr %0, i64 376
  %56 = load float, ptr %55, align 8, !tbaa !35
  %57 = getelementptr inbounds i8, ptr %0, i64 280
  %58 = load i64, ptr %57, align 8, !tbaa !36
  %59 = icmp eq i64 %58, 0
  br i1 %59, label %62, label %60

60:                                               ; preds = %53
  %61 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %58) #4, !srcloc !37
  br label %62

62:                                               ; preds = %53, %60
  %63 = phi float [ %61, %60 ], [ %56, %53 ]
  %64 = getelementptr inbounds i8, ptr %0, i64 512
  %65 = load i64, ptr %64, align 8, !tbaa !38
  %66 = icmp eq i64 %65, 0
  br i1 %66, label %78, label %67

67:                                               ; preds = %62
  %68 = inttoptr i64 %65 to ptr
  %69 = load i64, ptr %68, align 8, !tbaa !23
  %70 = getelementptr inbounds i8, ptr %0, i64 520
  %71 = load i64, ptr %70, align 8, !tbaa !39
  %72 = inttoptr i64 %71 to ptr
  %73 = load i64, ptr %72, align 8, !tbaa !23
  %74 = getelementptr inbounds i8, ptr %0, i64 568
  %75 = load i32, ptr %74, align 8, !tbaa !40
  %76 = getelementptr inbounds i8, ptr %0, i64 572
  %77 = load float, ptr %76, align 4, !tbaa !41
  br label %78

78:                                               ; preds = %62, %67
  %79 = phi i64 [ %73, %67 ], [ 0, %62 ]
  %80 = phi i32 [ %75, %67 ], [ 0, %62 ]
  %81 = phi float [ %77, %67 ], [ 1.000000e+00, %62 ]
  %82 = phi i64 [ %69, %67 ], [ 0, %62 ]
  %83 = load i32, ptr %7, align 8, !tbaa !25
  %84 = getelementptr inbounds i8, ptr %0, i64 296
  %85 = load i64, ptr %84, align 8, !tbaa !23
  %86 = getelementptr inbounds i8, ptr %0, i64 312
  %87 = getelementptr inbounds i8, ptr %0, i64 324
  %88 = icmp eq i64 %85, 0
  br i1 %88, label %110, label %89

89:                                               ; preds = %78
  %90 = load i32, ptr %87, align 4, !tbaa !24
  %91 = load i64, ptr %86, align 8, !tbaa !23
  %92 = mul i64 %91, %17
  %93 = icmp eq i32 %90, 4
  %94 = inttoptr i64 %85 to ptr
  br i1 %93, label %95, label %99

95:                                               ; preds = %89
  %96 = getelementptr inbounds i32, ptr %94, i64 %92
  %97 = load i32, ptr %96, align 4, !tbaa !24
  %98 = sext i32 %97 to i64
  br label %102

99:                                               ; preds = %89
  %100 = getelementptr inbounds i64, ptr %94, i64 %92
  %101 = load i64, ptr %100, align 8, !tbaa !23
  br label %102

102:                                              ; preds = %99, %95
  %103 = phi i64 [ %98, %95 ], [ %101, %99 ]
  %104 = icmp slt i64 %103, 1
  %105 = zext i32 %83 to i64
  %106 = icmp slt i64 %103, %105
  %107 = trunc i64 %103 to i32
  %108 = select i1 %106, i32 %107, i32 %83
  %109 = select i1 %104, i32 0, i32 %108
  br label %110

110:                                              ; preds = %78, %102
  %111 = phi i32 [ %109, %102 ], [ %83, %78 ]
  %112 = icmp ult i32 %12, %111
  br i1 %112, label %113, label %699

113:                                              ; preds = %110
  %114 = mul i32 %24, %16
  %115 = add nuw nsw i32 %16, 1
  %116 = mul i32 %24, %115
  %117 = icmp ult i32 %114, %116
  br i1 %117, label %118, label %699

118:                                              ; preds = %113
  %119 = zext i32 %54 to i64
  %120 = icmp eq i32 %54, 0
  %121 = zext nneg i32 %18 to i64
  %122 = getelementptr inbounds i8, ptr %0, i64 448
  %123 = getelementptr inbounds i8, ptr %0, i64 440
  %124 = getelementptr inbounds i8, ptr %0, i64 444
  %125 = getelementptr inbounds i8, ptr %0, i64 384
  %126 = getelementptr inbounds i8, ptr %0, i64 408
  %127 = getelementptr inbounds i8, ptr %0, i64 400
  %128 = getelementptr inbounds i8, ptr %0, i64 392
  %129 = getelementptr inbounds i8, ptr %0, i64 404
  %130 = getelementptr inbounds i8, ptr %0, i64 424
  %131 = getelementptr inbounds i8, ptr %0, i64 416
  %132 = getelementptr inbounds i8, ptr %0, i64 428
  %133 = getelementptr inbounds i8, ptr %0, i64 432
  %134 = getelementptr inbounds i8, ptr %0, i64 504
  %135 = getelementptr inbounds i8, ptr %0, i64 508
  %136 = getelementptr inbounds i8, ptr %0, i64 472
  %137 = getelementptr inbounds i8, ptr %0, i64 464
  %138 = getelementptr inbounds i8, ptr %0, i64 456
  %139 = getelementptr inbounds i8, ptr %0, i64 468
  %140 = getelementptr inbounds i8, ptr %0, i64 488
  %141 = getelementptr inbounds i8, ptr %0, i64 480
  %142 = getelementptr inbounds i8, ptr %0, i64 492
  %143 = getelementptr inbounds i8, ptr %0, i64 496
  %144 = zext nneg i32 %12 to i64
  %145 = fcmp oeq float %81, 0.000000e+00
  %146 = icmp eq i32 %80, 0
  %147 = add i64 %79, %144
  %148 = trunc i64 %82 to i32
  %149 = lshr i64 %82, 32
  %150 = trunc nuw i64 %149 to i32
  %151 = getelementptr inbounds i8, ptr %0, i64 332
  %152 = getelementptr inbounds i8, ptr %0, i64 56
  %153 = getelementptr inbounds i8, ptr %0, i64 64
  %154 = getelementptr inbounds i8, ptr %0, i64 72
  %155 = getelementptr inbounds i8, ptr %0, i64 88
  %156 = getelementptr inbounds i8, ptr %0, i64 96
  %157 = getelementptr inbounds i8, ptr %0, i64 104
  %158 = getelementptr inbounds i8, ptr %0, i64 348
  %159 = getelementptr inbounds i8, ptr %0, i64 80
  %160 = getelementptr inbounds i8, ptr %0, i64 356
  %161 = getelementptr inbounds i8, ptr %0, i64 8
  %162 = getelementptr inbounds i8, ptr %0, i64 112
  %163 = getelementptr inbounds i8, ptr %0, i64 360
  %164 = getelementptr inbounds i8, ptr %0, i64 184
  %165 = getelementptr inbounds i8, ptr %0, i64 192
  %166 = getelementptr inbounds i8, ptr %0, i64 200
  %167 = getelementptr inbounds i8, ptr %0, i64 32
  %168 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_vE7weights to ptr), i64 %121
  %169 = icmp ult i32 %21, %5
  %170 = getelementptr inbounds i8, ptr %0, i64 704
  %171 = getelementptr inbounds i8, ptr %0, i64 712
  %172 = getelementptr inbounds i8, ptr %0, i64 720
  %173 = getelementptr inbounds i8, ptr %0, i64 600
  %174 = zext nneg i32 %21 to i64
  %175 = getelementptr inbounds i8, ptr %0, i64 728
  %176 = getelementptr inbounds i8, ptr %0, i64 748
  %177 = select i1 %145, i1 true, i1 %146
  %178 = xor i1 %145, true
  %179 = add i64 %82, 2654435769
  %180 = add nuw nsw i64 %149, 3144134277
  %181 = and i64 %82, 4294967295
  %182 = add i64 %82, 1013904242
  %183 = add nuw nsw i64 %149, 1993301258
  %184 = and i64 %179, 4294967295
  %185 = add i64 %82, 3668340011
  %186 = add nuw nsw i64 %149, 842468239
  %187 = add i64 %82, 2027808484
  %188 = add nuw nsw i64 %149, 3986602516
  %189 = add i64 %82, 387276957
  %190 = add nuw nsw i64 %149, 2835769497
  %191 = add i64 %82, 3041712726
  %192 = add nuw nsw i64 %149, 1684936478
  %193 = add i64 %82, 1401181199
  %194 = add nuw nsw i64 %149, 534103459
  %195 = add i64 %82, 4055616968
  %196 = add nuw nsw i64 %149, 3678237736
  %197 = add i32 %148, -1879881855
  %198 = add i32 %150, -1767562579
  br label %199

199:                                              ; preds = %118, %204
  %200 = phi float [ 0.000000e+00, %118 ], [ %205, %204 ]
  %201 = phi i32 [ %114, %118 ], [ %206, %204 ]
  br i1 %120, label %204, label %202

202:                                              ; preds = %199
  %203 = zext i32 %201 to i64
  br label %208

204:                                              ; preds = %695, %199
  %205 = phi float [ %200, %199 ], [ %696, %695 ]
  %206 = add nuw i32 %201, 1
  %207 = icmp ult i32 %206, %116
  br i1 %207, label %199, label %699, !llvm.loop !67

208:                                              ; preds = %202, %695
  %209 = phi float [ %200, %202 ], [ %696, %695 ]
  %210 = phi i64 [ 0, %202 ], [ %697, %695 ]
  %211 = add nuw nsw i64 %210, %121
  %212 = icmp ult i64 %211, %119
  br i1 %212, label %213, label %645

213:                                              ; preds = %208
  %214 = trunc nuw i64 %211 to i32
  %215 = load i32, ptr %25, align 4, !tbaa !13
  %216 = load i64, ptr %27, align 8, !tbaa !23
  %217 = icmp eq i64 %216, 0
  br i1 %217, label %239, label %218

218:                                              ; preds = %213
  %219 = load i32, ptr %30, align 8, !tbaa !24
  %220 = load i64, ptr %29, align 8, !tbaa !23
  %221 = mul i64 %220, %17
  %222 = icmp eq i32 %219, 4
  %223 = inttoptr i64 %216 to ptr
  br i1 %222, label %224, label %228

224:                                              ; preds = %218
  %225 = getelementptr inbounds i32, ptr %223, i64 %221
  %226 = load i32, ptr %225, align 4, !tbaa !24
  %227 = sext i32 %226 to i64
  br label %231

228:                                              ; preds = %218
  %229 = getelementptr inbounds i64, ptr %223, i64 %221
  %230 = load i64, ptr %229, align 8, !tbaa !23
  br label %231

231:                                              ; preds = %228, %224
  %232 = phi i64 [ %227, %224 ], [ %230, %228 ]
  %233 = icmp slt i64 %232, 1
  %234 = zext i32 %215 to i64
  %235 = icmp slt i64 %232, %234
  %236 = trunc i64 %232 to i32
  %237 = select i1 %235, i32 %236, i32 %215
  %238 = select i1 %233, i32 0, i32 %237
  br label %239

239:                                              ; preds = %213, %231
  %240 = phi i32 [ %238, %231 ], [ %215, %213 ]
  %241 = icmp ugt i32 %240, %214
  br i1 %241, label %242, label %270

242:                                              ; preds = %239
  %243 = load i32, ptr %7, align 8, !tbaa !25
  %244 = load i64, ptr %84, align 8, !tbaa !23
  %245 = icmp eq i64 %244, 0
  br i1 %245, label %267, label %246

246:                                              ; preds = %242
  %247 = load i32, ptr %87, align 4, !tbaa !24
  %248 = load i64, ptr %86, align 8, !tbaa !23
  %249 = mul i64 %248, %17
  %250 = icmp eq i32 %247, 4
  %251 = inttoptr i64 %244 to ptr
  br i1 %250, label %252, label %256

252:                                              ; preds = %246
  %253 = getelementptr inbounds i32, ptr %251, i64 %249
  %254 = load i32, ptr %253, align 4, !tbaa !24
  %255 = sext i32 %254 to i64
  br label %259

256:                                              ; preds = %246
  %257 = getelementptr inbounds i64, ptr %251, i64 %249
  %258 = load i64, ptr %257, align 8, !tbaa !23
  br label %259

259:                                              ; preds = %256, %252
  %260 = phi i64 [ %255, %252 ], [ %258, %256 ]
  %261 = icmp slt i64 %260, 1
  %262 = zext i32 %243 to i64
  %263 = icmp slt i64 %260, %262
  %264 = trunc i64 %260 to i32
  %265 = select i1 %263, i32 %264, i32 %243
  %266 = select i1 %261, i32 0, i32 %265
  br label %267

267:                                              ; preds = %242, %259
  %268 = phi i32 [ %266, %259 ], [ %243, %242 ]
  %269 = zext i32 %268 to i64
  br label %270

270:                                              ; preds = %267, %239
  %271 = phi i64 [ %269, %267 ], [ 0, %239 ]
  %272 = load i32, ptr %123, align 8, !tbaa !26
  %273 = icmp eq i32 %272, 0
  br i1 %273, label %345, label %274

274:                                              ; preds = %270
  %275 = and i64 %211, 4294967295
  %276 = load i32, ptr %124, align 4, !tbaa !28
  %277 = icmp eq i32 %276, 0
  br i1 %277, label %339, label %278

278:                                              ; preds = %274
  %279 = load i64, ptr %125, align 8, !tbaa !29
  %280 = icmp eq i64 %279, 0
  br i1 %280, label %281, label %284

281:                                              ; preds = %278
  %282 = load i32, ptr %129, align 4, !tbaa !31
  %283 = tail call i32 @llvm.umin.i32(i32 %282, i32 %215)
  br label %305

284:                                              ; preds = %278
  %285 = load i32, ptr %127, align 8, !tbaa !32
  %286 = load i64, ptr %128, align 8, !tbaa !33
  %287 = mul i64 %286, %17
  %288 = icmp eq i32 %285, 4
  %289 = inttoptr i64 %279 to ptr
  br i1 %288, label %290, label %294

290:                                              ; preds = %284
  %291 = getelementptr inbounds i32, ptr %289, i64 %287
  %292 = load i32, ptr %291, align 4, !tbaa !24
  %293 = sext i32 %292 to i64
  br label %297

294:                                              ; preds = %284
  %295 = getelementptr inbounds i64, ptr %289, i64 %287
  %296 = load i64, ptr %295, align 8, !tbaa !23
  br label %297

297:                                              ; preds = %294, %290
  %298 = phi i64 [ %293, %290 ], [ %296, %294 ]
  %299 = icmp slt i64 %298, 1
  %300 = zext i32 %215 to i64
  %301 = icmp slt i64 %298, %300
  %302 = trunc i64 %298 to i32
  %303 = select i1 %301, i32 %302, i32 %215
  %304 = select i1 %299, i32 0, i32 %303
  br label %305

305:                                              ; preds = %281, %297
  %306 = phi i32 [ %304, %297 ], [ %283, %281 ]
  %307 = zext i32 %306 to i64
  %308 = load i64, ptr %126, align 8, !tbaa !29
  %309 = load i32, ptr %7, align 8, !tbaa !25
  %310 = icmp eq i64 %308, 0
  br i1 %310, label %311, label %314

311:                                              ; preds = %305
  %312 = load i32, ptr %132, align 4, !tbaa !31
  %313 = tail call i32 @llvm.umin.i32(i32 %312, i32 %309)
  br label %335

314:                                              ; preds = %305
  %315 = load i32, ptr %130, align 8, !tbaa !32
  %316 = load i64, ptr %131, align 8, !tbaa !33
  %317 = mul i64 %316, %17
  %318 = icmp eq i32 %315, 4
  %319 = inttoptr i64 %308 to ptr
  br i1 %318, label %320, label %324

320:                                              ; preds = %314
  %321 = getelementptr inbounds i32, ptr %319, i64 %317
  %322 = load i32, ptr %321, align 4, !tbaa !24
  %323 = sext i32 %322 to i64
  br label %327

324:                                              ; preds = %314
  %325 = getelementptr inbounds i64, ptr %319, i64 %317
  %326 = load i64, ptr %325, align 8, !tbaa !23
  br label %327

327:                                              ; preds = %324, %320
  %328 = phi i64 [ %323, %320 ], [ %326, %324 ]
  %329 = icmp slt i64 %328, 1
  %330 = zext i32 %309 to i64
  %331 = icmp slt i64 %328, %330
  %332 = trunc i64 %328 to i32
  %333 = select i1 %331, i32 %332, i32 %309
  %334 = select i1 %329, i32 0, i32 %333
  br label %335

335:                                              ; preds = %311, %327
  %336 = phi i32 [ %334, %327 ], [ %313, %311 ]
  %337 = zext i32 %336 to i64
  %338 = sub nsw i64 %337, %307
  br label %339

339:                                              ; preds = %274, %335
  %340 = phi i64 [ %338, %335 ], [ 0, %274 ]
  %341 = load i64, ptr %133, align 8, !tbaa !34
  %342 = add nuw nsw i64 %275, 1
  %343 = add nsw i64 %342, %340
  %344 = sub i64 %343, %341
  br label %345

345:                                              ; preds = %339, %270
  %346 = phi i64 [ %344, %339 ], [ 0, %270 ]
  %347 = load i32, ptr %134, align 8, !tbaa !26
  %348 = icmp eq i32 %347, 0
  br i1 %348, label %420, label %349

349:                                              ; preds = %345
  %350 = and i64 %211, 4294967295
  %351 = load i32, ptr %135, align 4, !tbaa !28
  %352 = icmp eq i32 %351, 0
  br i1 %352, label %414, label %353

353:                                              ; preds = %349
  %354 = load i64, ptr %122, align 8, !tbaa !29
  %355 = icmp eq i64 %354, 0
  br i1 %355, label %356, label %359

356:                                              ; preds = %353
  %357 = load i32, ptr %139, align 4, !tbaa !31
  %358 = tail call i32 @llvm.umin.i32(i32 %357, i32 %215)
  br label %380

359:                                              ; preds = %353
  %360 = load i32, ptr %137, align 8, !tbaa !32
  %361 = load i64, ptr %138, align 8, !tbaa !33
  %362 = mul i64 %361, %17
  %363 = icmp eq i32 %360, 4
  %364 = inttoptr i64 %354 to ptr
  br i1 %363, label %365, label %369

365:                                              ; preds = %359
  %366 = getelementptr inbounds i32, ptr %364, i64 %362
  %367 = load i32, ptr %366, align 4, !tbaa !24
  %368 = sext i32 %367 to i64
  br label %372

369:                                              ; preds = %359
  %370 = getelementptr inbounds i64, ptr %364, i64 %362
  %371 = load i64, ptr %370, align 8, !tbaa !23
  br label %372

372:                                              ; preds = %369, %365
  %373 = phi i64 [ %368, %365 ], [ %371, %369 ]
  %374 = icmp slt i64 %373, 1
  %375 = zext i32 %215 to i64
  %376 = icmp slt i64 %373, %375
  %377 = trunc i64 %373 to i32
  %378 = select i1 %376, i32 %377, i32 %215
  %379 = select i1 %374, i32 0, i32 %378
  br label %380

380:                                              ; preds = %356, %372
  %381 = phi i32 [ %379, %372 ], [ %358, %356 ]
  %382 = zext i32 %381 to i64
  %383 = load i64, ptr %136, align 8, !tbaa !29
  %384 = load i32, ptr %7, align 8, !tbaa !25
  %385 = icmp eq i64 %383, 0
  br i1 %385, label %386, label %389

386:                                              ; preds = %380
  %387 = load i32, ptr %142, align 4, !tbaa !31
  %388 = tail call i32 @llvm.umin.i32(i32 %387, i32 %384)
  br label %410

389:                                              ; preds = %380
  %390 = load i32, ptr %140, align 8, !tbaa !32
  %391 = load i64, ptr %141, align 8, !tbaa !33
  %392 = mul i64 %391, %17
  %393 = icmp eq i32 %390, 4
  %394 = inttoptr i64 %383 to ptr
  br i1 %393, label %395, label %399

395:                                              ; preds = %389
  %396 = getelementptr inbounds i32, ptr %394, i64 %392
  %397 = load i32, ptr %396, align 4, !tbaa !24
  %398 = sext i32 %397 to i64
  br label %402

399:                                              ; preds = %389
  %400 = getelementptr inbounds i64, ptr %394, i64 %392
  %401 = load i64, ptr %400, align 8, !tbaa !23
  br label %402

402:                                              ; preds = %399, %395
  %403 = phi i64 [ %398, %395 ], [ %401, %399 ]
  %404 = icmp slt i64 %403, 1
  %405 = zext i32 %384 to i64
  %406 = icmp slt i64 %403, %405
  %407 = trunc i64 %403 to i32
  %408 = select i1 %406, i32 %407, i32 %384
  %409 = select i1 %404, i32 0, i32 %408
  br label %410

410:                                              ; preds = %386, %402
  %411 = phi i32 [ %409, %402 ], [ %388, %386 ]
  %412 = zext i32 %411 to i64
  %413 = sub nsw i64 %412, %382
  br label %414

414:                                              ; preds = %349, %410
  %415 = phi i64 [ %413, %410 ], [ 0, %349 ]
  %416 = load i64, ptr %143, align 8, !tbaa !34
  %417 = add nuw nsw i64 %350, 1
  %418 = add nsw i64 %417, %415
  %419 = add i64 %418, %416
  br label %420

420:                                              ; preds = %345, %414
  %421 = phi i64 [ %419, %414 ], [ %271, %345 ]
  %422 = tail call i64 @llvm.smin.i64(i64 %421, i64 %271)
  %423 = icmp sle i64 %346, %144
  %424 = icmp sgt i64 %422, %144
  %425 = select i1 %423, i1 %424, i1 false
  br i1 %425, label %426, label %645

426:                                              ; preds = %420
  %427 = load i32, ptr %22, align 8, !tbaa !21
  br i1 %177, label %544, label %428

428:                                              ; preds = %426
  %429 = zext i32 %427 to i64
  %430 = mul nuw nsw i64 %429, %17
  %431 = add nuw nsw i64 %430, %203
  %432 = zext i32 %215 to i64
  %433 = mul i64 %431, %432
  %434 = add i64 %433, %211
  %435 = load i32, ptr %7, align 8, !tbaa !25
  %436 = zext i32 %435 to i64
  %437 = mul i64 %434, %436
  %438 = add i64 %147, %437
  %439 = lshr i64 %438, 2
  %440 = lshr i64 %438, 34
  %441 = and i64 %439, 4294967295
  %442 = mul nuw i64 %441, 3528531795
  %443 = xor i64 %442, %82
  %444 = lshr i64 %443, 32
  %445 = xor i64 %181, %440
  %446 = mul nuw i64 %445, 3528531795
  %447 = mul nuw i64 %444, 3449720151
  %448 = lshr i64 %447, 32
  %449 = lshr i64 %446, 32
  %450 = xor i64 %449, %180
  %451 = xor i64 %450, %442
  %452 = xor i64 %184, %448
  %453 = mul nuw i64 %452, 3528531795
  %454 = and i64 %451, 4294967295
  %455 = mul nuw i64 %454, 3449720151
  %456 = lshr i64 %455, 32
  %457 = xor i64 %456, %182
  %458 = xor i64 %457, %447
  %459 = lshr i64 %453, 32
  %460 = xor i64 %459, %183
  %461 = xor i64 %460, %446
  %462 = and i64 %458, 4294967295
  %463 = mul nuw i64 %462, 3528531795
  %464 = and i64 %461, 4294967295
  %465 = mul nuw i64 %464, 3449720151
  %466 = lshr i64 %465, 32
  %467 = xor i64 %466, %185
  %468 = xor i64 %467, %455
  %469 = lshr i64 %463, 32
  %470 = xor i64 %469, %186
  %471 = xor i64 %470, %453
  %472 = and i64 %468, 4294967295
  %473 = mul nuw i64 %472, 3528531795
  %474 = and i64 %471, 4294967295
  %475 = mul nuw i64 %474, 3449720151
  %476 = lshr i64 %475, 32
  %477 = xor i64 %476, %187
  %478 = xor i64 %477, %465
  %479 = lshr i64 %473, 32
  %480 = xor i64 %479, %188
  %481 = xor i64 %480, %463
  %482 = and i64 %478, 4294967295
  %483 = mul nuw i64 %482, 3528531795
  %484 = and i64 %481, 4294967295
  %485 = mul nuw i64 %484, 3449720151
  %486 = lshr i64 %485, 32
  %487 = xor i64 %486, %189
  %488 = xor i64 %487, %475
  %489 = lshr i64 %483, 32
  %490 = xor i64 %489, %190
  %491 = xor i64 %490, %473
  %492 = and i64 %488, 4294967295
  %493 = mul nuw i64 %492, 3528531795
  %494 = and i64 %491, 4294967295
  %495 = mul nuw i64 %494, 3449720151
  %496 = lshr i64 %495, 32
  %497 = xor i64 %496, %191
  %498 = xor i64 %497, %485
  %499 = lshr i64 %493, 32
  %500 = xor i64 %499, %192
  %501 = xor i64 %500, %483
  %502 = and i64 %498, 4294967295
  %503 = mul nuw i64 %502, 3528531795
  %504 = and i64 %501, 4294967295
  %505 = mul nuw i64 %504, 3449720151
  %506 = lshr i64 %505, 32
  %507 = xor i64 %506, %193
  %508 = xor i64 %507, %495
  %509 = lshr i64 %503, 32
  %510 = xor i64 %509, %194
  %511 = xor i64 %510, %493
  %512 = and i64 %508, 4294967295
  %513 = mul nuw i64 %512, 3528531795
  %514 = and i64 %511, 4294967295
  %515 = mul nuw i64 %514, 3449720151
  %516 = lshr i64 %515, 32
  %517 = xor i64 %516, %195
  %518 = xor i64 %517, %505
  %519 = lshr i64 %513, 32
  %520 = xor i64 %519, %196
  %521 = xor i64 %520, %503
  %522 = and i64 %518, 4294967295
  %523 = mul nuw i64 %522, 3528531795
  %524 = and i64 %521, 4294967295
  %525 = mul nuw i64 %524, 3449720151
  %526 = lshr i64 %525, 32
  %527 = xor i64 %526, %515
  %528 = trunc i64 %527 to i32
  %529 = xor i32 %197, %528
  %530 = and i64 %438, 3
  switch i64 %530, label %538 [
    i64 0, label %541
    i64 1, label %531
    i64 2, label %533
    i64 3, label %539
  ]

531:                                              ; preds = %428
  %532 = trunc i64 %525 to i32
  br label %541

533:                                              ; preds = %428
  %534 = lshr i64 %523, 32
  %535 = xor i64 %513, %534
  %536 = trunc i64 %535 to i32
  %537 = xor i32 %198, %536
  br label %541

538:                                              ; preds = %428
  unreachable

539:                                              ; preds = %428
  %540 = trunc i64 %523 to i32
  br label %541

541:                                              ; preds = %428, %539, %533, %531
  %542 = phi i32 [ %540, %539 ], [ %537, %533 ], [ %532, %531 ], [ %529, %428 ]
  %543 = icmp uge i32 %542, %80
  br label %544

544:                                              ; preds = %426, %541
  %545 = phi i1 [ %543, %541 ], [ %178, %426 ]
  %546 = select i1 %545, float %81, float 0.000000e+00
  %547 = load i32, ptr %151, align 4, !tbaa !22
  %548 = udiv i32 %427, %547
  %549 = udiv i32 %201, %548
  %550 = load i64, ptr %152, align 8, !tbaa !23
  %551 = mul i64 %550, %17
  %552 = load i64, ptr %153, align 8, !tbaa !23
  %553 = mul i64 %552, %203
  %554 = add i64 %553, %551
  %555 = and i64 %211, 4294967295
  %556 = load i64, ptr %154, align 8, !tbaa !23
  %557 = mul i64 %556, %555
  %558 = add i64 %554, %557
  %559 = load i64, ptr %155, align 8, !tbaa !23
  %560 = mul i64 %559, %17
  %561 = zext i32 %549 to i64
  %562 = load i64, ptr %156, align 8, !tbaa !23
  %563 = mul i64 %562, %561
  %564 = add i64 %563, %560
  %565 = load i64, ptr %157, align 8, !tbaa !23
  %566 = mul i64 %565, %144
  %567 = add i64 %564, %566
  %568 = load i32, ptr %158, align 4, !tbaa !53
  %569 = icmp eq i32 %568, 0
  br i1 %569, label %583, label %570

570:                                              ; preds = %544
  %571 = load i64, ptr %0, align 8, !tbaa !23
  %572 = load i64, ptr %159, align 8, !tbaa !23
  %573 = load i32, ptr %160, align 4, !tbaa !24
  %574 = icmp eq i32 %573, 0
  %575 = inttoptr i64 %571 to ptr
  %576 = icmp eq i32 %573, 2
  %577 = load i64, ptr %161, align 8
  %578 = load i64, ptr %162, align 8
  %579 = load i32, ptr %163, align 8
  %580 = icmp eq i32 %579, 0
  %581 = inttoptr i64 %577 to ptr
  %582 = icmp eq i32 %579, 2
  br label %598

583:                                              ; preds = %632, %544
  %584 = phi float [ 0.000000e+00, %544 ], [ %634, %632 ]
  %585 = load i64, ptr %164, align 8, !tbaa !23
  %586 = mul i64 %585, %17
  %587 = load i64, ptr %165, align 8, !tbaa !23
  %588 = mul i64 %587, %203
  %589 = load i64, ptr %166, align 8, !tbaa !23
  %590 = mul i64 %589, %555
  %591 = load i64, ptr %167, align 8, !tbaa !23
  %592 = inttoptr i64 %591 to ptr
  %593 = getelementptr float, ptr %592, i64 %586
  %594 = getelementptr float, ptr %593, i64 %588
  %595 = getelementptr float, ptr %594, i64 %590
  %596 = load float, ptr %595, align 4, !tbaa !43
  %597 = fcmp oeq float %596, 0xFFF0000000000000
  br i1 %597, label %642, label %637

598:                                              ; preds = %570, %632
  %599 = phi float [ 0.000000e+00, %570 ], [ %634, %632 ]
  %600 = phi i32 [ 0, %570 ], [ %635, %632 ]
  %601 = zext i32 %600 to i64
  %602 = mul i64 %572, %601
  %603 = add i64 %558, %602
  br i1 %574, label %604, label %607

604:                                              ; preds = %598
  %605 = getelementptr inbounds float, ptr %575, i64 %603
  %606 = load float, ptr %605, align 4, !tbaa !43
  br label %616

607:                                              ; preds = %598
  %608 = getelementptr inbounds i16, ptr %575, i64 %603
  %609 = load i16, ptr %608, align 2, !tbaa !48
  br i1 %576, label %610, label %612

610:                                              ; preds = %607
  %611 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %609) #5, !srcloc !50
  br label %616

612:                                              ; preds = %607
  %613 = zext i16 %609 to i32
  %614 = shl nuw i32 %613, 16
  %615 = bitcast i32 %614 to float
  br label %616

616:                                              ; preds = %604, %610, %612
  %617 = phi float [ %606, %604 ], [ %611, %610 ], [ %615, %612 ]
  %618 = mul i64 %578, %601
  %619 = add i64 %567, %618
  br i1 %580, label %620, label %623

620:                                              ; preds = %616
  %621 = getelementptr inbounds float, ptr %581, i64 %619
  %622 = load float, ptr %621, align 4, !tbaa !43
  br label %632

623:                                              ; preds = %616
  %624 = getelementptr inbounds i16, ptr %581, i64 %619
  %625 = load i16, ptr %624, align 2, !tbaa !48
  br i1 %582, label %626, label %628

626:                                              ; preds = %623
  %627 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %625) #5, !srcloc !50
  br label %632

628:                                              ; preds = %623
  %629 = zext i16 %625 to i32
  %630 = shl nuw i32 %629, 16
  %631 = bitcast i32 %630 to float
  br label %632

632:                                              ; preds = %620, %626, %628
  %633 = phi float [ %622, %620 ], [ %627, %626 ], [ %631, %628 ]
  %634 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %617, float %633, float %599) #5, !srcloc !51
  %635 = add nuw i32 %600, 1
  %636 = icmp eq i32 %635, %568
  br i1 %636, label %583, label %598, !llvm.loop !54

637:                                              ; preds = %583
  %638 = fmul float %63, %584
  %639 = fsub float %638, %596
  %640 = fmul float %639, 0x3FF7154760000000
  %641 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %640) #5, !srcloc !55
  br label %642

642:                                              ; preds = %583, %637
  %643 = phi float [ %641, %637 ], [ 0.000000e+00, %583 ]
  %644 = fmul float %546, %643
  br label %645

645:                                              ; preds = %642, %420, %208
  %646 = phi float [ 0.000000e+00, %208 ], [ %644, %642 ], [ 0.000000e+00, %420 ]
  store float %646, ptr %168, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  br i1 %169, label %647, label %695

647:                                              ; preds = %645
  %648 = load i64, ptr %170, align 8
  %649 = mul i64 %648, %17
  %650 = load i64, ptr %171, align 8
  %651 = mul i64 %650, %203
  %652 = add i64 %651, %649
  %653 = load i64, ptr %172, align 8
  %654 = load i64, ptr %173, align 8
  %655 = load i64, ptr %175, align 8
  %656 = mul i64 %655, %174
  %657 = load i32, ptr %176, align 4
  %658 = icmp eq i32 %657, 0
  %659 = inttoptr i64 %654 to ptr
  %660 = icmp eq i32 %657, 2
  br label %661

661:                                              ; preds = %647, %691
  %662 = phi float [ %209, %647 ], [ %692, %691 ]
  %663 = phi i32 [ 0, %647 ], [ %693, %691 ]
  %664 = zext nneg i32 %663 to i64
  %665 = or disjoint i64 %210, %664
  %666 = icmp ult i64 %665, %119
  br i1 %666, label %667, label %695

667:                                              ; preds = %661
  %668 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ25nvk_cudnn_sdpa_backward_vE7weights to ptr), i64 %664
  %669 = load float, ptr %668, align 4, !tbaa !43
  %670 = fcmp oeq float %669, 0.000000e+00
  br i1 %670, label %691, label %671

671:                                              ; preds = %667
  %672 = and i64 %665, 4294967295
  %673 = mul i64 %653, %672
  %674 = add i64 %652, %673
  %675 = add i64 %674, %656
  br i1 %658, label %676, label %679

676:                                              ; preds = %671
  %677 = getelementptr inbounds float, ptr %659, i64 %675
  %678 = load float, ptr %677, align 4, !tbaa !43
  br label %688

679:                                              ; preds = %671
  %680 = getelementptr inbounds i16, ptr %659, i64 %675
  %681 = load i16, ptr %680, align 2, !tbaa !48
  br i1 %660, label %682, label %684

682:                                              ; preds = %679
  %683 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %681) #5, !srcloc !50
  br label %688

684:                                              ; preds = %679
  %685 = zext i16 %681 to i32
  %686 = shl nuw i32 %685, 16
  %687 = bitcast i32 %686 to float
  br label %688

688:                                              ; preds = %676, %682, %684
  %689 = phi float [ %678, %676 ], [ %683, %682 ], [ %687, %684 ]
  %690 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %669, float %689, float %662) #5, !srcloc !51
  br label %691

691:                                              ; preds = %688, %667
  %692 = phi float [ %662, %667 ], [ %690, %688 ]
  %693 = add nuw nsw i32 %663, 1
  %694 = icmp eq i32 %693, 128
  br i1 %694, label %695, label %661, !llvm.loop !68

695:                                              ; preds = %661, %691, %645
  %696 = phi float [ %209, %645 ], [ %662, %661 ], [ %692, %691 ]
  tail call void @llvm.nvvm.barrier0()
  %697 = add nuw nsw i64 %210, 128
  %698 = icmp ult i64 %697, %119
  br i1 %698, label %208, label %204, !llvm.loop !69

699:                                              ; preds = %204, %113, %110
  %700 = phi float [ 0.000000e+00, %110 ], [ 0.000000e+00, %113 ], [ %205, %204 ]
  %701 = icmp ult i32 %21, %5
  br i1 %701, label %702, label %750

702:                                              ; preds = %699
  %703 = getelementptr inbounds i8, ptr %0, i64 672
  %704 = load i64, ptr %703, align 8, !tbaa !23
  %705 = mul i64 %704, %17
  %706 = zext nneg i32 %16 to i64
  %707 = getelementptr inbounds i8, ptr %0, i64 680
  %708 = load i64, ptr %707, align 8, !tbaa !23
  %709 = mul i64 %708, %706
  %710 = add i64 %709, %705
  %711 = zext nneg i32 %12 to i64
  %712 = getelementptr inbounds i8, ptr %0, i64 688
  %713 = load i64, ptr %712, align 8, !tbaa !23
  %714 = mul i64 %713, %711
  %715 = add i64 %710, %714
  %716 = getelementptr inbounds i8, ptr %0, i64 592
  %717 = load i64, ptr %716, align 8, !tbaa !23
  %718 = zext nneg i32 %21 to i64
  %719 = getelementptr inbounds i8, ptr %0, i64 696
  %720 = load i64, ptr %719, align 8, !tbaa !23
  %721 = mul i64 %720, %718
  %722 = add i64 %715, %721
  %723 = getelementptr inbounds i8, ptr %0, i64 744
  %724 = load i32, ptr %723, align 8, !tbaa !24
  switch i32 %724, label %730 [
    i32 0, label %725
    i32 2, label %728
  ]

725:                                              ; preds = %702
  %726 = inttoptr i64 %717 to ptr
  %727 = getelementptr inbounds float, ptr %726, i64 %722
  store float %700, ptr %727, align 4, !tbaa !43
  br label %750

728:                                              ; preds = %702
  %729 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %700) #5, !srcloc !59
  br label %746

730:                                              ; preds = %702
  %731 = bitcast float %700 to i32
  %732 = tail call float @llvm.fabs.f32(float %700)
  %733 = bitcast float %732 to i32
  %734 = icmp ugt i32 %733, 2139095040
  br i1 %734, label %735, label %739

735:                                              ; preds = %730
  %736 = lshr i32 %731, 16
  %737 = trunc nuw i32 %736 to i16
  %738 = or i16 %737, 64
  br label %746

739:                                              ; preds = %730
  %740 = add i32 %731, 32767
  %741 = lshr i32 %731, 16
  %742 = and i32 %741, 1
  %743 = add i32 %740, %742
  %744 = lshr i32 %743, 16
  %745 = trunc nuw i32 %744 to i16
  br label %746

746:                                              ; preds = %739, %735, %728
  %747 = phi i16 [ %729, %728 ], [ %738, %735 ], [ %745, %739 ]
  %748 = inttoptr i64 %717 to ptr
  %749 = getelementptr inbounds i16, ptr %748, i64 %722
  store i16 %747, ptr %749, align 2, !tbaa !48
  br label %750

750:                                              ; preds = %746, %725, %699
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_k_bias_v1(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_bias_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 832
  %3 = getelementptr inbounds i8, ptr %0, i64 332
  %4 = load i32, ptr %3, align 4, !tbaa !22
  %5 = getelementptr inbounds i8, ptr %0, i64 348
  %6 = load i32, ptr %5, align 4, !tbaa !53
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = getelementptr inbounds i8, ptr %0, i64 344
  %9 = load i32, ptr %8, align 8, !tbaa !25
  %10 = freeze i32 %9
  %11 = udiv i32 %7, %10
  %12 = mul i32 %11, %10
  %13 = sub i32 %7, %12
  %14 = freeze i32 %4
  %15 = udiv i32 %11, %14
  %16 = mul i32 %15, %14
  %17 = sub i32 %11, %16
  %18 = zext nneg i32 %15 to i64
  %19 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %20 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %21 = shl nuw nsw i32 %20, 7
  %22 = add nuw nsw i32 %21, %19
  %23 = getelementptr inbounds i8, ptr %0, i64 328
  %24 = load i32, ptr %23, align 8, !tbaa !21
  %25 = udiv i32 %24, %4
  %26 = getelementptr inbounds i8, ptr %0, i64 340
  %27 = load i32, ptr %26, align 4, !tbaa !13
  %28 = getelementptr inbounds i8, ptr %0, i64 288
  %29 = load i64, ptr %28, align 8, !tbaa !23
  %30 = getelementptr inbounds i8, ptr %0, i64 304
  %31 = getelementptr inbounds i8, ptr %0, i64 320
  %32 = icmp eq i64 %29, 0
  br i1 %32, label %54, label %33

33:                                               ; preds = %1
  %34 = load i32, ptr %31, align 8, !tbaa !24
  %35 = load i64, ptr %30, align 8, !tbaa !23
  %36 = mul i64 %35, %18
  %37 = icmp eq i32 %34, 4
  %38 = inttoptr i64 %29 to ptr
  br i1 %37, label %39, label %43

39:                                               ; preds = %33
  %40 = getelementptr inbounds i32, ptr %38, i64 %36
  %41 = load i32, ptr %40, align 4, !tbaa !24
  %42 = sext i32 %41 to i64
  br label %46

43:                                               ; preds = %33
  %44 = getelementptr inbounds i64, ptr %38, i64 %36
  %45 = load i64, ptr %44, align 8, !tbaa !23
  br label %46

46:                                               ; preds = %43, %39
  %47 = phi i64 [ %42, %39 ], [ %45, %43 ]
  %48 = icmp slt i64 %47, 1
  %49 = zext i32 %27 to i64
  %50 = icmp slt i64 %47, %49
  %51 = trunc i64 %47 to i32
  %52 = select i1 %50, i32 %51, i32 %27
  %53 = select i1 %48, i32 0, i32 %52
  br label %54

54:                                               ; preds = %1, %46
  %55 = phi i32 [ %53, %46 ], [ %27, %1 ]
  %56 = getelementptr inbounds i8, ptr %0, i64 376
  %57 = load float, ptr %56, align 8, !tbaa !35
  %58 = getelementptr inbounds i8, ptr %0, i64 280
  %59 = load i64, ptr %58, align 8, !tbaa !36
  %60 = icmp eq i64 %59, 0
  br i1 %60, label %63, label %61

61:                                               ; preds = %54
  %62 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %59) #4, !srcloc !37
  br label %63

63:                                               ; preds = %54, %61
  %64 = phi float [ %62, %61 ], [ %57, %54 ]
  %65 = getelementptr inbounds i8, ptr %0, i64 512
  %66 = load i64, ptr %65, align 8, !tbaa !38
  %67 = icmp eq i64 %66, 0
  br i1 %67, label %79, label %68

68:                                               ; preds = %63
  %69 = inttoptr i64 %66 to ptr
  %70 = load i64, ptr %69, align 8, !tbaa !23
  %71 = getelementptr inbounds i8, ptr %0, i64 520
  %72 = load i64, ptr %71, align 8, !tbaa !39
  %73 = inttoptr i64 %72 to ptr
  %74 = load i64, ptr %73, align 8, !tbaa !23
  %75 = getelementptr inbounds i8, ptr %0, i64 568
  %76 = load i32, ptr %75, align 8, !tbaa !40
  %77 = getelementptr inbounds i8, ptr %0, i64 572
  %78 = load float, ptr %77, align 4, !tbaa !41
  br label %79

79:                                               ; preds = %63, %68
  %80 = phi i64 [ %74, %68 ], [ 0, %63 ]
  %81 = phi i32 [ %76, %68 ], [ 0, %63 ]
  %82 = phi float [ %78, %68 ], [ 1.000000e+00, %63 ]
  %83 = phi i64 [ %70, %68 ], [ 0, %63 ]
  %84 = load i32, ptr %8, align 8, !tbaa !25
  %85 = getelementptr inbounds i8, ptr %0, i64 296
  %86 = load i64, ptr %85, align 8, !tbaa !23
  %87 = getelementptr inbounds i8, ptr %0, i64 312
  %88 = getelementptr inbounds i8, ptr %0, i64 324
  %89 = icmp eq i64 %86, 0
  br i1 %89, label %111, label %90

90:                                               ; preds = %79
  %91 = load i32, ptr %88, align 4, !tbaa !24
  %92 = load i64, ptr %87, align 8, !tbaa !23
  %93 = mul i64 %92, %18
  %94 = icmp eq i32 %91, 4
  %95 = inttoptr i64 %86 to ptr
  br i1 %94, label %96, label %100

96:                                               ; preds = %90
  %97 = getelementptr inbounds i32, ptr %95, i64 %93
  %98 = load i32, ptr %97, align 4, !tbaa !24
  %99 = sext i32 %98 to i64
  br label %103

100:                                              ; preds = %90
  %101 = getelementptr inbounds i64, ptr %95, i64 %93
  %102 = load i64, ptr %101, align 8, !tbaa !23
  br label %103

103:                                              ; preds = %100, %96
  %104 = phi i64 [ %99, %96 ], [ %102, %100 ]
  %105 = icmp slt i64 %104, 1
  %106 = zext i32 %84 to i64
  %107 = icmp slt i64 %104, %106
  %108 = trunc i64 %104 to i32
  %109 = select i1 %107, i32 %108, i32 %84
  %110 = select i1 %105, i32 0, i32 %109
  br label %111

111:                                              ; preds = %79, %103
  %112 = phi i32 [ %110, %103 ], [ %84, %79 ]
  %113 = icmp ult i32 %13, %112
  br i1 %113, label %114, label %897

114:                                              ; preds = %111
  %115 = mul i32 %25, %17
  %116 = add nuw nsw i32 %17, 1
  %117 = mul i32 %25, %116
  %118 = icmp ult i32 %115, %117
  br i1 %118, label %119, label %897

119:                                              ; preds = %114
  %120 = zext i32 %55 to i64
  %121 = icmp eq i32 %55, 0
  %122 = zext nneg i32 %19 to i64
  %123 = getelementptr inbounds i8, ptr %0, i64 448
  %124 = getelementptr inbounds i8, ptr %0, i64 440
  %125 = getelementptr inbounds i8, ptr %0, i64 444
  %126 = getelementptr inbounds i8, ptr %0, i64 384
  %127 = getelementptr inbounds i8, ptr %0, i64 408
  %128 = getelementptr inbounds i8, ptr %0, i64 400
  %129 = getelementptr inbounds i8, ptr %0, i64 392
  %130 = getelementptr inbounds i8, ptr %0, i64 404
  %131 = getelementptr inbounds i8, ptr %0, i64 424
  %132 = getelementptr inbounds i8, ptr %0, i64 416
  %133 = getelementptr inbounds i8, ptr %0, i64 428
  %134 = getelementptr inbounds i8, ptr %0, i64 432
  %135 = getelementptr inbounds i8, ptr %0, i64 504
  %136 = getelementptr inbounds i8, ptr %0, i64 508
  %137 = getelementptr inbounds i8, ptr %0, i64 472
  %138 = getelementptr inbounds i8, ptr %0, i64 464
  %139 = getelementptr inbounds i8, ptr %0, i64 456
  %140 = getelementptr inbounds i8, ptr %0, i64 468
  %141 = getelementptr inbounds i8, ptr %0, i64 488
  %142 = getelementptr inbounds i8, ptr %0, i64 480
  %143 = getelementptr inbounds i8, ptr %0, i64 492
  %144 = getelementptr inbounds i8, ptr %0, i64 496
  %145 = zext nneg i32 %13 to i64
  %146 = fcmp oeq float %82, 0.000000e+00
  %147 = icmp eq i32 %81, 0
  %148 = add i64 %80, %145
  %149 = trunc i64 %83 to i32
  %150 = lshr i64 %83, 32
  %151 = trunc nuw i64 %150 to i32
  %152 = getelementptr inbounds i8, ptr %0, i64 56
  %153 = getelementptr inbounds i8, ptr %0, i64 64
  %154 = getelementptr inbounds i8, ptr %0, i64 72
  %155 = getelementptr inbounds i8, ptr %0, i64 88
  %156 = getelementptr inbounds i8, ptr %0, i64 96
  %157 = getelementptr inbounds i8, ptr %0, i64 104
  %158 = getelementptr inbounds i8, ptr %0, i64 80
  %159 = getelementptr inbounds i8, ptr %0, i64 356
  %160 = getelementptr inbounds i8, ptr %0, i64 8
  %161 = getelementptr inbounds i8, ptr %0, i64 112
  %162 = getelementptr inbounds i8, ptr %0, i64 360
  %163 = getelementptr inbounds i8, ptr %0, i64 184
  %164 = getelementptr inbounds i8, ptr %0, i64 192
  %165 = getelementptr inbounds i8, ptr %0, i64 200
  %166 = getelementptr inbounds i8, ptr %0, i64 32
  %167 = getelementptr inbounds i8, ptr %0, i64 840
  %168 = getelementptr inbounds i8, ptr %0, i64 848
  %169 = getelementptr inbounds i8, ptr %0, i64 856
  %170 = getelementptr inbounds i8, ptr %0, i64 864
  %171 = getelementptr inbounds i8, ptr %0, i64 872
  %172 = getelementptr inbounds i8, ptr %0, i64 704
  %173 = getelementptr inbounds i8, ptr %0, i64 712
  %174 = getelementptr inbounds i8, ptr %0, i64 720
  %175 = getelementptr inbounds i8, ptr %0, i64 152
  %176 = getelementptr inbounds i8, ptr %0, i64 160
  %177 = getelementptr inbounds i8, ptr %0, i64 168
  %178 = getelementptr inbounds i8, ptr %0, i64 352
  %179 = getelementptr inbounds i8, ptr %0, i64 600
  %180 = getelementptr inbounds i8, ptr %0, i64 728
  %181 = getelementptr inbounds i8, ptr %0, i64 748
  %182 = getelementptr inbounds i8, ptr %0, i64 24
  %183 = getelementptr inbounds i8, ptr %0, i64 176
  %184 = getelementptr inbounds i8, ptr %0, i64 368
  %185 = getelementptr inbounds i8, ptr %0, i64 336
  %186 = getelementptr inbounds i8, ptr %0, i64 120
  %187 = getelementptr inbounds i8, ptr %0, i64 128
  %188 = getelementptr inbounds i8, ptr %0, i64 136
  %189 = getelementptr inbounds i8, ptr %0, i64 16
  %190 = getelementptr inbounds i8, ptr %0, i64 144
  %191 = getelementptr inbounds i8, ptr %0, i64 364
  %192 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_k_bias_v1E7weights to ptr), i64 %122
  %193 = icmp ult i32 %22, %6
  %194 = zext nneg i32 %22 to i64
  %195 = select i1 %146, i1 true, i1 %147
  %196 = xor i1 %146, true
  %197 = add i64 %83, 2654435769
  %198 = add nuw nsw i64 %150, 3144134277
  %199 = and i64 %83, 4294967295
  %200 = add i64 %83, 1013904242
  %201 = add nuw nsw i64 %150, 1993301258
  %202 = and i64 %197, 4294967295
  %203 = add i64 %83, 3668340011
  %204 = add nuw nsw i64 %150, 842468239
  %205 = add i64 %83, 2027808484
  %206 = add nuw nsw i64 %150, 3986602516
  %207 = add i64 %83, 387276957
  %208 = add nuw nsw i64 %150, 2835769497
  %209 = add i64 %83, 3041712726
  %210 = add nuw nsw i64 %150, 1684936478
  %211 = add i64 %83, 1401181199
  %212 = add nuw nsw i64 %150, 534103459
  %213 = add i64 %83, 4055616968
  %214 = add nuw nsw i64 %150, 3678237736
  %215 = add i32 %149, -1879881855
  %216 = add i32 %151, -1767562579
  br label %217

217:                                              ; preds = %119, %222
  %218 = phi float [ 0.000000e+00, %119 ], [ %223, %222 ]
  %219 = phi i32 [ %115, %119 ], [ %224, %222 ]
  br i1 %121, label %222, label %220

220:                                              ; preds = %217
  %221 = zext i32 %219 to i64
  br label %226

222:                                              ; preds = %893, %217
  %223 = phi float [ %218, %217 ], [ %894, %893 ]
  %224 = add nuw i32 %219, 1
  %225 = icmp ult i32 %224, %117
  br i1 %225, label %217, label %897, !llvm.loop !63

226:                                              ; preds = %220, %893
  %227 = phi float [ %218, %220 ], [ %894, %893 ]
  %228 = phi i64 [ 0, %220 ], [ %895, %893 ]
  %229 = add nuw nsw i64 %228, %122
  %230 = icmp ult i64 %229, %120
  br i1 %230, label %231, label %843

231:                                              ; preds = %226
  %232 = trunc nuw i64 %229 to i32
  %233 = load i32, ptr %26, align 4, !tbaa !13
  %234 = load i64, ptr %28, align 8, !tbaa !23
  %235 = icmp eq i64 %234, 0
  br i1 %235, label %257, label %236

236:                                              ; preds = %231
  %237 = load i32, ptr %31, align 8, !tbaa !24
  %238 = load i64, ptr %30, align 8, !tbaa !23
  %239 = mul i64 %238, %18
  %240 = icmp eq i32 %237, 4
  %241 = inttoptr i64 %234 to ptr
  br i1 %240, label %242, label %246

242:                                              ; preds = %236
  %243 = getelementptr inbounds i32, ptr %241, i64 %239
  %244 = load i32, ptr %243, align 4, !tbaa !24
  %245 = sext i32 %244 to i64
  br label %249

246:                                              ; preds = %236
  %247 = getelementptr inbounds i64, ptr %241, i64 %239
  %248 = load i64, ptr %247, align 8, !tbaa !23
  br label %249

249:                                              ; preds = %246, %242
  %250 = phi i64 [ %245, %242 ], [ %248, %246 ]
  %251 = icmp slt i64 %250, 1
  %252 = zext i32 %233 to i64
  %253 = icmp slt i64 %250, %252
  %254 = trunc i64 %250 to i32
  %255 = select i1 %253, i32 %254, i32 %233
  %256 = select i1 %251, i32 0, i32 %255
  br label %257

257:                                              ; preds = %231, %249
  %258 = phi i32 [ %256, %249 ], [ %233, %231 ]
  %259 = icmp ugt i32 %258, %232
  br i1 %259, label %260, label %288

260:                                              ; preds = %257
  %261 = load i32, ptr %8, align 8, !tbaa !25
  %262 = load i64, ptr %85, align 8, !tbaa !23
  %263 = icmp eq i64 %262, 0
  br i1 %263, label %285, label %264

264:                                              ; preds = %260
  %265 = load i32, ptr %88, align 4, !tbaa !24
  %266 = load i64, ptr %87, align 8, !tbaa !23
  %267 = mul i64 %266, %18
  %268 = icmp eq i32 %265, 4
  %269 = inttoptr i64 %262 to ptr
  br i1 %268, label %270, label %274

270:                                              ; preds = %264
  %271 = getelementptr inbounds i32, ptr %269, i64 %267
  %272 = load i32, ptr %271, align 4, !tbaa !24
  %273 = sext i32 %272 to i64
  br label %277

274:                                              ; preds = %264
  %275 = getelementptr inbounds i64, ptr %269, i64 %267
  %276 = load i64, ptr %275, align 8, !tbaa !23
  br label %277

277:                                              ; preds = %274, %270
  %278 = phi i64 [ %273, %270 ], [ %276, %274 ]
  %279 = icmp slt i64 %278, 1
  %280 = zext i32 %261 to i64
  %281 = icmp slt i64 %278, %280
  %282 = trunc i64 %278 to i32
  %283 = select i1 %281, i32 %282, i32 %261
  %284 = select i1 %279, i32 0, i32 %283
  br label %285

285:                                              ; preds = %260, %277
  %286 = phi i32 [ %284, %277 ], [ %261, %260 ]
  %287 = zext i32 %286 to i64
  br label %288

288:                                              ; preds = %285, %257
  %289 = phi i64 [ %287, %285 ], [ 0, %257 ]
  %290 = load i32, ptr %124, align 8, !tbaa !26
  %291 = icmp eq i32 %290, 0
  br i1 %291, label %363, label %292

292:                                              ; preds = %288
  %293 = and i64 %229, 4294967295
  %294 = load i32, ptr %125, align 4, !tbaa !28
  %295 = icmp eq i32 %294, 0
  br i1 %295, label %357, label %296

296:                                              ; preds = %292
  %297 = load i64, ptr %126, align 8, !tbaa !29
  %298 = icmp eq i64 %297, 0
  br i1 %298, label %299, label %302

299:                                              ; preds = %296
  %300 = load i32, ptr %130, align 4, !tbaa !31
  %301 = tail call i32 @llvm.umin.i32(i32 %300, i32 %233)
  br label %323

302:                                              ; preds = %296
  %303 = load i32, ptr %128, align 8, !tbaa !32
  %304 = load i64, ptr %129, align 8, !tbaa !33
  %305 = mul i64 %304, %18
  %306 = icmp eq i32 %303, 4
  %307 = inttoptr i64 %297 to ptr
  br i1 %306, label %308, label %312

308:                                              ; preds = %302
  %309 = getelementptr inbounds i32, ptr %307, i64 %305
  %310 = load i32, ptr %309, align 4, !tbaa !24
  %311 = sext i32 %310 to i64
  br label %315

312:                                              ; preds = %302
  %313 = getelementptr inbounds i64, ptr %307, i64 %305
  %314 = load i64, ptr %313, align 8, !tbaa !23
  br label %315

315:                                              ; preds = %312, %308
  %316 = phi i64 [ %311, %308 ], [ %314, %312 ]
  %317 = icmp slt i64 %316, 1
  %318 = zext i32 %233 to i64
  %319 = icmp slt i64 %316, %318
  %320 = trunc i64 %316 to i32
  %321 = select i1 %319, i32 %320, i32 %233
  %322 = select i1 %317, i32 0, i32 %321
  br label %323

323:                                              ; preds = %299, %315
  %324 = phi i32 [ %322, %315 ], [ %301, %299 ]
  %325 = zext i32 %324 to i64
  %326 = load i64, ptr %127, align 8, !tbaa !29
  %327 = load i32, ptr %8, align 8, !tbaa !25
  %328 = icmp eq i64 %326, 0
  br i1 %328, label %329, label %332

329:                                              ; preds = %323
  %330 = load i32, ptr %133, align 4, !tbaa !31
  %331 = tail call i32 @llvm.umin.i32(i32 %330, i32 %327)
  br label %353

332:                                              ; preds = %323
  %333 = load i32, ptr %131, align 8, !tbaa !32
  %334 = load i64, ptr %132, align 8, !tbaa !33
  %335 = mul i64 %334, %18
  %336 = icmp eq i32 %333, 4
  %337 = inttoptr i64 %326 to ptr
  br i1 %336, label %338, label %342

338:                                              ; preds = %332
  %339 = getelementptr inbounds i32, ptr %337, i64 %335
  %340 = load i32, ptr %339, align 4, !tbaa !24
  %341 = sext i32 %340 to i64
  br label %345

342:                                              ; preds = %332
  %343 = getelementptr inbounds i64, ptr %337, i64 %335
  %344 = load i64, ptr %343, align 8, !tbaa !23
  br label %345

345:                                              ; preds = %342, %338
  %346 = phi i64 [ %341, %338 ], [ %344, %342 ]
  %347 = icmp slt i64 %346, 1
  %348 = zext i32 %327 to i64
  %349 = icmp slt i64 %346, %348
  %350 = trunc i64 %346 to i32
  %351 = select i1 %349, i32 %350, i32 %327
  %352 = select i1 %347, i32 0, i32 %351
  br label %353

353:                                              ; preds = %329, %345
  %354 = phi i32 [ %352, %345 ], [ %331, %329 ]
  %355 = zext i32 %354 to i64
  %356 = sub nsw i64 %355, %325
  br label %357

357:                                              ; preds = %292, %353
  %358 = phi i64 [ %356, %353 ], [ 0, %292 ]
  %359 = load i64, ptr %134, align 8, !tbaa !34
  %360 = add nuw nsw i64 %293, 1
  %361 = add nsw i64 %360, %358
  %362 = sub i64 %361, %359
  br label %363

363:                                              ; preds = %357, %288
  %364 = phi i64 [ %362, %357 ], [ 0, %288 ]
  %365 = load i32, ptr %135, align 8, !tbaa !26
  %366 = icmp eq i32 %365, 0
  br i1 %366, label %438, label %367

367:                                              ; preds = %363
  %368 = and i64 %229, 4294967295
  %369 = load i32, ptr %136, align 4, !tbaa !28
  %370 = icmp eq i32 %369, 0
  br i1 %370, label %432, label %371

371:                                              ; preds = %367
  %372 = load i64, ptr %123, align 8, !tbaa !29
  %373 = icmp eq i64 %372, 0
  br i1 %373, label %374, label %377

374:                                              ; preds = %371
  %375 = load i32, ptr %140, align 4, !tbaa !31
  %376 = tail call i32 @llvm.umin.i32(i32 %375, i32 %233)
  br label %398

377:                                              ; preds = %371
  %378 = load i32, ptr %138, align 8, !tbaa !32
  %379 = load i64, ptr %139, align 8, !tbaa !33
  %380 = mul i64 %379, %18
  %381 = icmp eq i32 %378, 4
  %382 = inttoptr i64 %372 to ptr
  br i1 %381, label %383, label %387

383:                                              ; preds = %377
  %384 = getelementptr inbounds i32, ptr %382, i64 %380
  %385 = load i32, ptr %384, align 4, !tbaa !24
  %386 = sext i32 %385 to i64
  br label %390

387:                                              ; preds = %377
  %388 = getelementptr inbounds i64, ptr %382, i64 %380
  %389 = load i64, ptr %388, align 8, !tbaa !23
  br label %390

390:                                              ; preds = %387, %383
  %391 = phi i64 [ %386, %383 ], [ %389, %387 ]
  %392 = icmp slt i64 %391, 1
  %393 = zext i32 %233 to i64
  %394 = icmp slt i64 %391, %393
  %395 = trunc i64 %391 to i32
  %396 = select i1 %394, i32 %395, i32 %233
  %397 = select i1 %392, i32 0, i32 %396
  br label %398

398:                                              ; preds = %374, %390
  %399 = phi i32 [ %397, %390 ], [ %376, %374 ]
  %400 = zext i32 %399 to i64
  %401 = load i64, ptr %137, align 8, !tbaa !29
  %402 = load i32, ptr %8, align 8, !tbaa !25
  %403 = icmp eq i64 %401, 0
  br i1 %403, label %404, label %407

404:                                              ; preds = %398
  %405 = load i32, ptr %143, align 4, !tbaa !31
  %406 = tail call i32 @llvm.umin.i32(i32 %405, i32 %402)
  br label %428

407:                                              ; preds = %398
  %408 = load i32, ptr %141, align 8, !tbaa !32
  %409 = load i64, ptr %142, align 8, !tbaa !33
  %410 = mul i64 %409, %18
  %411 = icmp eq i32 %408, 4
  %412 = inttoptr i64 %401 to ptr
  br i1 %411, label %413, label %417

413:                                              ; preds = %407
  %414 = getelementptr inbounds i32, ptr %412, i64 %410
  %415 = load i32, ptr %414, align 4, !tbaa !24
  %416 = sext i32 %415 to i64
  br label %420

417:                                              ; preds = %407
  %418 = getelementptr inbounds i64, ptr %412, i64 %410
  %419 = load i64, ptr %418, align 8, !tbaa !23
  br label %420

420:                                              ; preds = %417, %413
  %421 = phi i64 [ %416, %413 ], [ %419, %417 ]
  %422 = icmp slt i64 %421, 1
  %423 = zext i32 %402 to i64
  %424 = icmp slt i64 %421, %423
  %425 = trunc i64 %421 to i32
  %426 = select i1 %424, i32 %425, i32 %402
  %427 = select i1 %422, i32 0, i32 %426
  br label %428

428:                                              ; preds = %404, %420
  %429 = phi i32 [ %427, %420 ], [ %406, %404 ]
  %430 = zext i32 %429 to i64
  %431 = sub nsw i64 %430, %400
  br label %432

432:                                              ; preds = %367, %428
  %433 = phi i64 [ %431, %428 ], [ 0, %367 ]
  %434 = load i64, ptr %144, align 8, !tbaa !34
  %435 = add nuw nsw i64 %368, 1
  %436 = add nsw i64 %435, %433
  %437 = add i64 %436, %434
  br label %438

438:                                              ; preds = %363, %432
  %439 = phi i64 [ %437, %432 ], [ %289, %363 ]
  %440 = tail call i64 @llvm.smin.i64(i64 %439, i64 %289)
  %441 = icmp sle i64 %364, %145
  %442 = icmp sgt i64 %440, %145
  %443 = select i1 %441, i1 %442, i1 false
  br i1 %443, label %444, label %843

444:                                              ; preds = %438
  %445 = load i32, ptr %23, align 8, !tbaa !21
  br i1 %195, label %562, label %446

446:                                              ; preds = %444
  %447 = zext i32 %445 to i64
  %448 = mul nuw nsw i64 %447, %18
  %449 = add nuw nsw i64 %448, %221
  %450 = zext i32 %233 to i64
  %451 = mul i64 %449, %450
  %452 = add i64 %451, %229
  %453 = load i32, ptr %8, align 8, !tbaa !25
  %454 = zext i32 %453 to i64
  %455 = mul i64 %452, %454
  %456 = add i64 %148, %455
  %457 = lshr i64 %456, 2
  %458 = lshr i64 %456, 34
  %459 = and i64 %457, 4294967295
  %460 = mul nuw i64 %459, 3528531795
  %461 = xor i64 %460, %83
  %462 = lshr i64 %461, 32
  %463 = xor i64 %199, %458
  %464 = mul nuw i64 %463, 3528531795
  %465 = mul nuw i64 %462, 3449720151
  %466 = lshr i64 %465, 32
  %467 = lshr i64 %464, 32
  %468 = xor i64 %467, %198
  %469 = xor i64 %468, %460
  %470 = xor i64 %202, %466
  %471 = mul nuw i64 %470, 3528531795
  %472 = and i64 %469, 4294967295
  %473 = mul nuw i64 %472, 3449720151
  %474 = lshr i64 %473, 32
  %475 = xor i64 %474, %200
  %476 = xor i64 %475, %465
  %477 = lshr i64 %471, 32
  %478 = xor i64 %477, %201
  %479 = xor i64 %478, %464
  %480 = and i64 %476, 4294967295
  %481 = mul nuw i64 %480, 3528531795
  %482 = and i64 %479, 4294967295
  %483 = mul nuw i64 %482, 3449720151
  %484 = lshr i64 %483, 32
  %485 = xor i64 %484, %203
  %486 = xor i64 %485, %473
  %487 = lshr i64 %481, 32
  %488 = xor i64 %487, %204
  %489 = xor i64 %488, %471
  %490 = and i64 %486, 4294967295
  %491 = mul nuw i64 %490, 3528531795
  %492 = and i64 %489, 4294967295
  %493 = mul nuw i64 %492, 3449720151
  %494 = lshr i64 %493, 32
  %495 = xor i64 %494, %205
  %496 = xor i64 %495, %483
  %497 = lshr i64 %491, 32
  %498 = xor i64 %497, %206
  %499 = xor i64 %498, %481
  %500 = and i64 %496, 4294967295
  %501 = mul nuw i64 %500, 3528531795
  %502 = and i64 %499, 4294967295
  %503 = mul nuw i64 %502, 3449720151
  %504 = lshr i64 %503, 32
  %505 = xor i64 %504, %207
  %506 = xor i64 %505, %493
  %507 = lshr i64 %501, 32
  %508 = xor i64 %507, %208
  %509 = xor i64 %508, %491
  %510 = and i64 %506, 4294967295
  %511 = mul nuw i64 %510, 3528531795
  %512 = and i64 %509, 4294967295
  %513 = mul nuw i64 %512, 3449720151
  %514 = lshr i64 %513, 32
  %515 = xor i64 %514, %209
  %516 = xor i64 %515, %503
  %517 = lshr i64 %511, 32
  %518 = xor i64 %517, %210
  %519 = xor i64 %518, %501
  %520 = and i64 %516, 4294967295
  %521 = mul nuw i64 %520, 3528531795
  %522 = and i64 %519, 4294967295
  %523 = mul nuw i64 %522, 3449720151
  %524 = lshr i64 %523, 32
  %525 = xor i64 %524, %211
  %526 = xor i64 %525, %513
  %527 = lshr i64 %521, 32
  %528 = xor i64 %527, %212
  %529 = xor i64 %528, %511
  %530 = and i64 %526, 4294967295
  %531 = mul nuw i64 %530, 3528531795
  %532 = and i64 %529, 4294967295
  %533 = mul nuw i64 %532, 3449720151
  %534 = lshr i64 %533, 32
  %535 = xor i64 %534, %213
  %536 = xor i64 %535, %523
  %537 = lshr i64 %531, 32
  %538 = xor i64 %537, %214
  %539 = xor i64 %538, %521
  %540 = and i64 %536, 4294967295
  %541 = mul nuw i64 %540, 3528531795
  %542 = and i64 %539, 4294967295
  %543 = mul nuw i64 %542, 3449720151
  %544 = lshr i64 %543, 32
  %545 = xor i64 %544, %533
  %546 = trunc i64 %545 to i32
  %547 = xor i32 %215, %546
  %548 = and i64 %456, 3
  switch i64 %548, label %556 [
    i64 0, label %559
    i64 1, label %549
    i64 2, label %551
    i64 3, label %557
  ]

549:                                              ; preds = %446
  %550 = trunc i64 %543 to i32
  br label %559

551:                                              ; preds = %446
  %552 = lshr i64 %541, 32
  %553 = xor i64 %531, %552
  %554 = trunc i64 %553 to i32
  %555 = xor i32 %216, %554
  br label %559

556:                                              ; preds = %446
  unreachable

557:                                              ; preds = %446
  %558 = trunc i64 %541 to i32
  br label %559

559:                                              ; preds = %446, %557, %551, %549
  %560 = phi i32 [ %558, %557 ], [ %555, %551 ], [ %550, %549 ], [ %547, %446 ]
  %561 = icmp uge i32 %560, %81
  br label %562

562:                                              ; preds = %444, %559
  %563 = phi i1 [ %561, %559 ], [ %196, %444 ]
  %564 = select i1 %563, float %82, float 0.000000e+00
  %565 = load i32, ptr %3, align 4, !tbaa !22
  %566 = udiv i32 %445, %565
  %567 = udiv i32 %219, %566
  %568 = load i64, ptr %152, align 8, !tbaa !23
  %569 = mul i64 %568, %18
  %570 = load i64, ptr %153, align 8, !tbaa !23
  %571 = mul i64 %570, %221
  %572 = add i64 %571, %569
  %573 = and i64 %229, 4294967295
  %574 = load i64, ptr %154, align 8, !tbaa !23
  %575 = mul i64 %574, %573
  %576 = add i64 %572, %575
  %577 = load i64, ptr %155, align 8, !tbaa !23
  %578 = mul i64 %577, %18
  %579 = zext i32 %567 to i64
  %580 = load i64, ptr %156, align 8, !tbaa !23
  %581 = mul i64 %580, %579
  %582 = add i64 %581, %578
  %583 = load i64, ptr %157, align 8, !tbaa !23
  %584 = mul i64 %583, %145
  %585 = add i64 %582, %584
  %586 = load i32, ptr %5, align 4, !tbaa !53
  %587 = icmp eq i32 %586, 0
  br i1 %587, label %601, label %588

588:                                              ; preds = %562
  %589 = load i64, ptr %0, align 8, !tbaa !23
  %590 = load i64, ptr %158, align 8, !tbaa !23
  %591 = load i32, ptr %159, align 4, !tbaa !24
  %592 = icmp eq i32 %591, 0
  %593 = inttoptr i64 %589 to ptr
  %594 = icmp eq i32 %591, 2
  %595 = load i64, ptr %160, align 8
  %596 = load i64, ptr %161, align 8
  %597 = load i32, ptr %162, align 8
  %598 = icmp eq i32 %597, 0
  %599 = inttoptr i64 %595 to ptr
  %600 = icmp eq i32 %597, 2
  br label %616

601:                                              ; preds = %650, %562
  %602 = phi float [ 0.000000e+00, %562 ], [ %652, %650 ]
  %603 = load i64, ptr %163, align 8, !tbaa !23
  %604 = mul i64 %603, %18
  %605 = load i64, ptr %164, align 8, !tbaa !23
  %606 = mul i64 %605, %221
  %607 = load i64, ptr %165, align 8, !tbaa !23
  %608 = mul i64 %607, %573
  %609 = load i64, ptr %166, align 8, !tbaa !23
  %610 = inttoptr i64 %609 to ptr
  %611 = getelementptr float, ptr %610, i64 %604
  %612 = getelementptr float, ptr %611, i64 %606
  %613 = getelementptr float, ptr %612, i64 %608
  %614 = load float, ptr %613, align 4, !tbaa !43
  %615 = fcmp oeq float %614, 0xFFF0000000000000
  br i1 %615, label %695, label %655

616:                                              ; preds = %588, %650
  %617 = phi float [ 0.000000e+00, %588 ], [ %652, %650 ]
  %618 = phi i32 [ 0, %588 ], [ %653, %650 ]
  %619 = zext i32 %618 to i64
  %620 = mul i64 %590, %619
  %621 = add i64 %576, %620
  br i1 %592, label %622, label %625

622:                                              ; preds = %616
  %623 = getelementptr inbounds float, ptr %593, i64 %621
  %624 = load float, ptr %623, align 4, !tbaa !43
  br label %634

625:                                              ; preds = %616
  %626 = getelementptr inbounds i16, ptr %593, i64 %621
  %627 = load i16, ptr %626, align 2, !tbaa !48
  br i1 %594, label %628, label %630

628:                                              ; preds = %625
  %629 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %627) #5, !srcloc !50
  br label %634

630:                                              ; preds = %625
  %631 = zext i16 %627 to i32
  %632 = shl nuw i32 %631, 16
  %633 = bitcast i32 %632 to float
  br label %634

634:                                              ; preds = %622, %628, %630
  %635 = phi float [ %624, %622 ], [ %629, %628 ], [ %633, %630 ]
  %636 = mul i64 %596, %619
  %637 = add i64 %585, %636
  br i1 %598, label %638, label %641

638:                                              ; preds = %634
  %639 = getelementptr inbounds float, ptr %599, i64 %637
  %640 = load float, ptr %639, align 4, !tbaa !43
  br label %650

641:                                              ; preds = %634
  %642 = getelementptr inbounds i16, ptr %599, i64 %637
  %643 = load i16, ptr %642, align 2, !tbaa !48
  br i1 %600, label %644, label %646

644:                                              ; preds = %641
  %645 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %643) #5, !srcloc !50
  br label %650

646:                                              ; preds = %641
  %647 = zext i16 %643 to i32
  %648 = shl nuw i32 %647, 16
  %649 = bitcast i32 %648 to float
  br label %650

650:                                              ; preds = %638, %644, %646
  %651 = phi float [ %640, %638 ], [ %645, %644 ], [ %649, %646 ]
  %652 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %635, float %651, float %617) #5, !srcloc !51
  %653 = add nuw i32 %618, 1
  %654 = icmp eq i32 %653, %586
  br i1 %654, label %601, label %616, !llvm.loop !54

655:                                              ; preds = %601
  %656 = fmul float %64, %602
  %657 = load i64, ptr %2, align 8, !tbaa !60
  %658 = icmp eq i64 %657, 0
  br i1 %658, label %690, label %659

659:                                              ; preds = %655
  %660 = load i64, ptr %167, align 8, !tbaa !23
  %661 = mul i64 %660, %18
  %662 = load i64, ptr %168, align 8, !tbaa !23
  %663 = mul i64 %662, %221
  %664 = add i64 %663, %661
  %665 = load i64, ptr %169, align 8, !tbaa !23
  %666 = mul i64 %665, %573
  %667 = add i64 %664, %666
  %668 = load i64, ptr %170, align 8, !tbaa !23
  %669 = mul i64 %668, %145
  %670 = add i64 %667, %669
  %671 = load i32, ptr %171, align 8, !tbaa !62
  %672 = icmp eq i32 %671, 0
  %673 = inttoptr i64 %657 to ptr
  br i1 %672, label %674, label %677

674:                                              ; preds = %659
  %675 = getelementptr inbounds float, ptr %673, i64 %670
  %676 = load float, ptr %675, align 4, !tbaa !43
  br label %687

677:                                              ; preds = %659
  %678 = getelementptr inbounds i16, ptr %673, i64 %670
  %679 = load i16, ptr %678, align 2, !tbaa !48
  %680 = icmp eq i32 %671, 2
  br i1 %680, label %681, label %683

681:                                              ; preds = %677
  %682 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %679) #5, !srcloc !50
  br label %687

683:                                              ; preds = %677
  %684 = zext i16 %679 to i32
  %685 = shl nuw i32 %684, 16
  %686 = bitcast i32 %685 to float
  br label %687

687:                                              ; preds = %674, %681, %683
  %688 = phi float [ %676, %674 ], [ %682, %681 ], [ %686, %683 ]
  %689 = fadd float %656, %688
  br label %690

690:                                              ; preds = %687, %655
  %691 = phi float [ %689, %687 ], [ %656, %655 ]
  %692 = fsub float %691, %614
  %693 = fmul float %692, 0x3FF7154760000000
  %694 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %693) #5, !srcloc !55
  br label %695

695:                                              ; preds = %601, %690
  %696 = phi float [ %694, %690 ], [ 0.000000e+00, %601 ]
  %697 = load i64, ptr %172, align 8, !tbaa !23
  %698 = mul i64 %697, %18
  %699 = load i64, ptr %173, align 8, !tbaa !23
  %700 = mul i64 %699, %221
  %701 = add i64 %700, %698
  %702 = load i64, ptr %174, align 8, !tbaa !23
  %703 = mul i64 %702, %573
  %704 = add i64 %701, %703
  %705 = load i64, ptr %175, align 8, !tbaa !23
  %706 = mul i64 %705, %18
  %707 = load i64, ptr %176, align 8, !tbaa !23
  %708 = mul i64 %707, %221
  %709 = add i64 %708, %706
  %710 = load i64, ptr %177, align 8, !tbaa !23
  %711 = mul i64 %710, %573
  %712 = add i64 %709, %711
  %713 = load i32, ptr %178, align 8, !tbaa !46
  %714 = icmp eq i32 %713, 0
  br i1 %714, label %767, label %715

715:                                              ; preds = %695
  %716 = load i64, ptr %179, align 8, !tbaa !23
  %717 = load i64, ptr %180, align 8, !tbaa !23
  %718 = load i32, ptr %181, align 4, !tbaa !24
  %719 = icmp eq i32 %718, 0
  %720 = inttoptr i64 %716 to ptr
  %721 = icmp eq i32 %718, 2
  %722 = load i64, ptr %182, align 8
  %723 = load i64, ptr %183, align 8
  %724 = load i32, ptr %184, align 8
  %725 = icmp eq i32 %724, 0
  %726 = inttoptr i64 %722 to ptr
  %727 = icmp eq i32 %724, 2
  br label %728

728:                                              ; preds = %715, %762
  %729 = phi float [ 0.000000e+00, %715 ], [ %764, %762 ]
  %730 = phi i32 [ 0, %715 ], [ %765, %762 ]
  %731 = zext i32 %730 to i64
  %732 = mul i64 %717, %731
  %733 = add i64 %732, %704
  br i1 %719, label %734, label %737

734:                                              ; preds = %728
  %735 = getelementptr inbounds float, ptr %720, i64 %733
  %736 = load float, ptr %735, align 4, !tbaa !43
  br label %746

737:                                              ; preds = %728
  %738 = getelementptr inbounds i16, ptr %720, i64 %733
  %739 = load i16, ptr %738, align 2, !tbaa !48
  br i1 %721, label %740, label %742

740:                                              ; preds = %737
  %741 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %739) #5, !srcloc !50
  br label %746

742:                                              ; preds = %737
  %743 = zext i16 %739 to i32
  %744 = shl nuw i32 %743, 16
  %745 = bitcast i32 %744 to float
  br label %746

746:                                              ; preds = %734, %740, %742
  %747 = phi float [ %736, %734 ], [ %741, %740 ], [ %745, %742 ]
  %748 = mul i64 %723, %731
  %749 = add i64 %712, %748
  br i1 %725, label %750, label %753

750:                                              ; preds = %746
  %751 = getelementptr inbounds float, ptr %726, i64 %749
  %752 = load float, ptr %751, align 4, !tbaa !43
  br label %762

753:                                              ; preds = %746
  %754 = getelementptr inbounds i16, ptr %726, i64 %749
  %755 = load i16, ptr %754, align 2, !tbaa !48
  br i1 %727, label %756, label %758

756:                                              ; preds = %753
  %757 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %755) #5, !srcloc !50
  br label %762

758:                                              ; preds = %753
  %759 = zext i16 %755 to i32
  %760 = shl nuw i32 %759, 16
  %761 = bitcast i32 %760 to float
  br label %762

762:                                              ; preds = %750, %756, %758
  %763 = phi float [ %752, %750 ], [ %757, %756 ], [ %761, %758 ]
  %764 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %747, float %763, float %729) #5, !srcloc !51
  %765 = add nuw i32 %730, 1
  %766 = icmp eq i32 %765, %713
  br i1 %766, label %767, label %728, !llvm.loop !52

767:                                              ; preds = %762, %695
  %768 = phi float [ 0.000000e+00, %695 ], [ %764, %762 ]
  %769 = load i32, ptr %185, align 8, !tbaa !56
  %770 = udiv i32 %445, %769
  %771 = udiv i32 %219, %770
  %772 = load i64, ptr %186, align 8, !tbaa !23
  %773 = mul i64 %772, %18
  %774 = zext i32 %771 to i64
  %775 = load i64, ptr %187, align 8, !tbaa !23
  %776 = mul i64 %775, %774
  %777 = add i64 %776, %773
  %778 = load i64, ptr %188, align 8, !tbaa !23
  %779 = mul i64 %778, %145
  %780 = add i64 %777, %779
  %781 = fcmp oeq float %564, 0.000000e+00
  br i1 %781, label %838, label %782

782:                                              ; preds = %767
  br i1 %714, label %835, label %783

783:                                              ; preds = %782
  %784 = load i64, ptr %179, align 8, !tbaa !23
  %785 = load i64, ptr %180, align 8, !tbaa !23
  %786 = load i32, ptr %181, align 4, !tbaa !24
  %787 = icmp eq i32 %786, 0
  %788 = inttoptr i64 %784 to ptr
  %789 = icmp eq i32 %786, 2
  %790 = load i64, ptr %189, align 8
  %791 = load i64, ptr %190, align 8
  %792 = load i32, ptr %191, align 4
  %793 = icmp eq i32 %792, 0
  %794 = inttoptr i64 %790 to ptr
  %795 = icmp eq i32 %792, 2
  br label %796

796:                                              ; preds = %783, %830
  %797 = phi float [ 0.000000e+00, %783 ], [ %832, %830 ]
  %798 = phi i32 [ 0, %783 ], [ %833, %830 ]
  %799 = zext i32 %798 to i64
  %800 = mul i64 %785, %799
  %801 = add i64 %800, %704
  br i1 %787, label %802, label %805

802:                                              ; preds = %796
  %803 = getelementptr inbounds float, ptr %788, i64 %801
  %804 = load float, ptr %803, align 4, !tbaa !43
  br label %814

805:                                              ; preds = %796
  %806 = getelementptr inbounds i16, ptr %788, i64 %801
  %807 = load i16, ptr %806, align 2, !tbaa !48
  br i1 %789, label %808, label %810

808:                                              ; preds = %805
  %809 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %807) #5, !srcloc !50
  br label %814

810:                                              ; preds = %805
  %811 = zext i16 %807 to i32
  %812 = shl nuw i32 %811, 16
  %813 = bitcast i32 %812 to float
  br label %814

814:                                              ; preds = %802, %808, %810
  %815 = phi float [ %804, %802 ], [ %809, %808 ], [ %813, %810 ]
  %816 = mul i64 %791, %799
  %817 = add i64 %780, %816
  br i1 %793, label %818, label %821

818:                                              ; preds = %814
  %819 = getelementptr inbounds float, ptr %794, i64 %817
  %820 = load float, ptr %819, align 4, !tbaa !43
  br label %830

821:                                              ; preds = %814
  %822 = getelementptr inbounds i16, ptr %794, i64 %817
  %823 = load i16, ptr %822, align 2, !tbaa !48
  br i1 %795, label %824, label %826

824:                                              ; preds = %821
  %825 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %823) #5, !srcloc !50
  br label %830

826:                                              ; preds = %821
  %827 = zext i16 %823 to i32
  %828 = shl nuw i32 %827, 16
  %829 = bitcast i32 %828 to float
  br label %830

830:                                              ; preds = %818, %824, %826
  %831 = phi float [ %820, %818 ], [ %825, %824 ], [ %829, %826 ]
  %832 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %815, float %831, float %797) #5, !srcloc !51
  %833 = add nuw i32 %798, 1
  %834 = icmp eq i32 %833, %713
  br i1 %834, label %835, label %796, !llvm.loop !52

835:                                              ; preds = %830, %782
  %836 = phi float [ 0.000000e+00, %782 ], [ %832, %830 ]
  %837 = fmul float %564, %836
  br label %838

838:                                              ; preds = %767, %835
  %839 = phi float [ %837, %835 ], [ 0.000000e+00, %767 ]
  %840 = fmul float %64, %696
  %841 = fsub float %839, %768
  %842 = fmul float %840, %841
  br label %843

843:                                              ; preds = %838, %438, %226
  %844 = phi float [ 0.000000e+00, %226 ], [ %842, %838 ], [ 0.000000e+00, %438 ]
  store float %844, ptr %192, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  br i1 %193, label %845, label %893

845:                                              ; preds = %843
  %846 = load i64, ptr %152, align 8
  %847 = mul i64 %846, %18
  %848 = load i64, ptr %153, align 8
  %849 = mul i64 %848, %221
  %850 = add i64 %849, %847
  %851 = load i64, ptr %154, align 8
  %852 = load i64, ptr %0, align 8
  %853 = load i64, ptr %158, align 8
  %854 = mul i64 %853, %194
  %855 = load i32, ptr %159, align 4
  %856 = icmp eq i32 %855, 0
  %857 = inttoptr i64 %852 to ptr
  %858 = icmp eq i32 %855, 2
  br label %859

859:                                              ; preds = %845, %889
  %860 = phi float [ %227, %845 ], [ %890, %889 ]
  %861 = phi i32 [ 0, %845 ], [ %891, %889 ]
  %862 = zext nneg i32 %861 to i64
  %863 = or disjoint i64 %228, %862
  %864 = icmp ult i64 %863, %120
  br i1 %864, label %865, label %893

865:                                              ; preds = %859
  %866 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_k_bias_v1E7weights to ptr), i64 %862
  %867 = load float, ptr %866, align 4, !tbaa !43
  %868 = fcmp oeq float %867, 0.000000e+00
  br i1 %868, label %889, label %869

869:                                              ; preds = %865
  %870 = and i64 %863, 4294967295
  %871 = mul i64 %851, %870
  %872 = add i64 %850, %871
  %873 = add i64 %872, %854
  br i1 %856, label %874, label %877

874:                                              ; preds = %869
  %875 = getelementptr inbounds float, ptr %857, i64 %873
  %876 = load float, ptr %875, align 4, !tbaa !43
  br label %886

877:                                              ; preds = %869
  %878 = getelementptr inbounds i16, ptr %857, i64 %873
  %879 = load i16, ptr %878, align 2, !tbaa !48
  br i1 %858, label %880, label %882

880:                                              ; preds = %877
  %881 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %879) #5, !srcloc !50
  br label %886

882:                                              ; preds = %877
  %883 = zext i16 %879 to i32
  %884 = shl nuw i32 %883, 16
  %885 = bitcast i32 %884 to float
  br label %886

886:                                              ; preds = %874, %880, %882
  %887 = phi float [ %876, %874 ], [ %881, %880 ], [ %885, %882 ]
  %888 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %867, float %887, float %860) #5, !srcloc !51
  br label %889

889:                                              ; preds = %886, %865
  %890 = phi float [ %860, %865 ], [ %888, %886 ]
  %891 = add nuw nsw i32 %861, 1
  %892 = icmp eq i32 %891, 128
  br i1 %892, label %893, label %859, !llvm.loop !64

893:                                              ; preds = %859, %889, %843
  %894 = phi float [ %227, %843 ], [ %860, %859 ], [ %890, %889 ]
  tail call void @llvm.nvvm.barrier0()
  %895 = add nuw nsw i64 %228, 128
  %896 = icmp ult i64 %895, %120
  br i1 %896, label %226, label %222, !llvm.loop !65

897:                                              ; preds = %222, %114, %111
  %898 = phi float [ 0.000000e+00, %111 ], [ 0.000000e+00, %114 ], [ %223, %222 ]
  %899 = icmp ult i32 %22, %6
  br i1 %899, label %900, label %948

900:                                              ; preds = %897
  %901 = getelementptr inbounds i8, ptr %0, i64 640
  %902 = load i64, ptr %901, align 8, !tbaa !23
  %903 = mul i64 %902, %18
  %904 = zext nneg i32 %17 to i64
  %905 = getelementptr inbounds i8, ptr %0, i64 648
  %906 = load i64, ptr %905, align 8, !tbaa !23
  %907 = mul i64 %906, %904
  %908 = add i64 %907, %903
  %909 = zext nneg i32 %13 to i64
  %910 = getelementptr inbounds i8, ptr %0, i64 656
  %911 = load i64, ptr %910, align 8, !tbaa !23
  %912 = mul i64 %911, %909
  %913 = add i64 %908, %912
  %914 = getelementptr inbounds i8, ptr %0, i64 584
  %915 = load i64, ptr %914, align 8, !tbaa !23
  %916 = zext nneg i32 %22 to i64
  %917 = getelementptr inbounds i8, ptr %0, i64 664
  %918 = load i64, ptr %917, align 8, !tbaa !23
  %919 = mul i64 %918, %916
  %920 = add i64 %913, %919
  %921 = getelementptr inbounds i8, ptr %0, i64 740
  %922 = load i32, ptr %921, align 4, !tbaa !24
  switch i32 %922, label %928 [
    i32 0, label %923
    i32 2, label %926
  ]

923:                                              ; preds = %900
  %924 = inttoptr i64 %915 to ptr
  %925 = getelementptr inbounds float, ptr %924, i64 %920
  store float %898, ptr %925, align 4, !tbaa !43
  br label %948

926:                                              ; preds = %900
  %927 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %898) #5, !srcloc !59
  br label %944

928:                                              ; preds = %900
  %929 = bitcast float %898 to i32
  %930 = tail call float @llvm.fabs.f32(float %898)
  %931 = bitcast float %930 to i32
  %932 = icmp ugt i32 %931, 2139095040
  br i1 %932, label %933, label %937

933:                                              ; preds = %928
  %934 = lshr i32 %929, 16
  %935 = trunc nuw i32 %934 to i16
  %936 = or i16 %935, 64
  br label %944

937:                                              ; preds = %928
  %938 = add i32 %929, 32767
  %939 = lshr i32 %929, 16
  %940 = and i32 %939, 1
  %941 = add i32 %938, %940
  %942 = lshr i32 %941, 16
  %943 = trunc nuw i32 %942 to i16
  br label %944

944:                                              ; preds = %937, %933, %926
  %945 = phi i16 [ %927, %926 ], [ %936, %933 ], [ %943, %937 ]
  %946 = inttoptr i64 %915 to ptr
  %947 = getelementptr inbounds i16, ptr %946, i64 %920
  store i16 %945, ptr %947, align 2, !tbaa !48
  br label %948

948:                                              ; preds = %944, %923, %897
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_v_bias_v1(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_bias_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 832
  %3 = getelementptr inbounds i8, ptr %0, i64 336
  %4 = load i32, ptr %3, align 8, !tbaa !56
  %5 = getelementptr inbounds i8, ptr %0, i64 352
  %6 = load i32, ptr %5, align 8, !tbaa !66
  %7 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = getelementptr inbounds i8, ptr %0, i64 344
  %9 = load i32, ptr %8, align 8, !tbaa !25
  %10 = freeze i32 %9
  %11 = udiv i32 %7, %10
  %12 = mul i32 %11, %10
  %13 = sub i32 %7, %12
  %14 = freeze i32 %4
  %15 = udiv i32 %11, %14
  %16 = mul i32 %15, %14
  %17 = sub i32 %11, %16
  %18 = zext nneg i32 %15 to i64
  %19 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %20 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %21 = shl nuw nsw i32 %20, 7
  %22 = add nuw nsw i32 %21, %19
  %23 = getelementptr inbounds i8, ptr %0, i64 328
  %24 = load i32, ptr %23, align 8, !tbaa !21
  %25 = udiv i32 %24, %4
  %26 = getelementptr inbounds i8, ptr %0, i64 340
  %27 = load i32, ptr %26, align 4, !tbaa !13
  %28 = getelementptr inbounds i8, ptr %0, i64 288
  %29 = load i64, ptr %28, align 8, !tbaa !23
  %30 = getelementptr inbounds i8, ptr %0, i64 304
  %31 = getelementptr inbounds i8, ptr %0, i64 320
  %32 = icmp eq i64 %29, 0
  br i1 %32, label %54, label %33

33:                                               ; preds = %1
  %34 = load i32, ptr %31, align 8, !tbaa !24
  %35 = load i64, ptr %30, align 8, !tbaa !23
  %36 = mul i64 %35, %18
  %37 = icmp eq i32 %34, 4
  %38 = inttoptr i64 %29 to ptr
  br i1 %37, label %39, label %43

39:                                               ; preds = %33
  %40 = getelementptr inbounds i32, ptr %38, i64 %36
  %41 = load i32, ptr %40, align 4, !tbaa !24
  %42 = sext i32 %41 to i64
  br label %46

43:                                               ; preds = %33
  %44 = getelementptr inbounds i64, ptr %38, i64 %36
  %45 = load i64, ptr %44, align 8, !tbaa !23
  br label %46

46:                                               ; preds = %43, %39
  %47 = phi i64 [ %42, %39 ], [ %45, %43 ]
  %48 = icmp slt i64 %47, 1
  %49 = zext i32 %27 to i64
  %50 = icmp slt i64 %47, %49
  %51 = trunc i64 %47 to i32
  %52 = select i1 %50, i32 %51, i32 %27
  %53 = select i1 %48, i32 0, i32 %52
  br label %54

54:                                               ; preds = %1, %46
  %55 = phi i32 [ %53, %46 ], [ %27, %1 ]
  %56 = getelementptr inbounds i8, ptr %0, i64 376
  %57 = load float, ptr %56, align 8, !tbaa !35
  %58 = getelementptr inbounds i8, ptr %0, i64 280
  %59 = load i64, ptr %58, align 8, !tbaa !36
  %60 = icmp eq i64 %59, 0
  br i1 %60, label %63, label %61

61:                                               ; preds = %54
  %62 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %59) #4, !srcloc !37
  br label %63

63:                                               ; preds = %54, %61
  %64 = phi float [ %62, %61 ], [ %57, %54 ]
  %65 = getelementptr inbounds i8, ptr %0, i64 512
  %66 = load i64, ptr %65, align 8, !tbaa !38
  %67 = icmp eq i64 %66, 0
  br i1 %67, label %79, label %68

68:                                               ; preds = %63
  %69 = inttoptr i64 %66 to ptr
  %70 = load i64, ptr %69, align 8, !tbaa !23
  %71 = getelementptr inbounds i8, ptr %0, i64 520
  %72 = load i64, ptr %71, align 8, !tbaa !39
  %73 = inttoptr i64 %72 to ptr
  %74 = load i64, ptr %73, align 8, !tbaa !23
  %75 = getelementptr inbounds i8, ptr %0, i64 568
  %76 = load i32, ptr %75, align 8, !tbaa !40
  %77 = getelementptr inbounds i8, ptr %0, i64 572
  %78 = load float, ptr %77, align 4, !tbaa !41
  br label %79

79:                                               ; preds = %63, %68
  %80 = phi i64 [ %74, %68 ], [ 0, %63 ]
  %81 = phi i32 [ %76, %68 ], [ 0, %63 ]
  %82 = phi float [ %78, %68 ], [ 1.000000e+00, %63 ]
  %83 = phi i64 [ %70, %68 ], [ 0, %63 ]
  %84 = load i32, ptr %8, align 8, !tbaa !25
  %85 = getelementptr inbounds i8, ptr %0, i64 296
  %86 = load i64, ptr %85, align 8, !tbaa !23
  %87 = getelementptr inbounds i8, ptr %0, i64 312
  %88 = getelementptr inbounds i8, ptr %0, i64 324
  %89 = icmp eq i64 %86, 0
  br i1 %89, label %111, label %90

90:                                               ; preds = %79
  %91 = load i32, ptr %88, align 4, !tbaa !24
  %92 = load i64, ptr %87, align 8, !tbaa !23
  %93 = mul i64 %92, %18
  %94 = icmp eq i32 %91, 4
  %95 = inttoptr i64 %86 to ptr
  br i1 %94, label %96, label %100

96:                                               ; preds = %90
  %97 = getelementptr inbounds i32, ptr %95, i64 %93
  %98 = load i32, ptr %97, align 4, !tbaa !24
  %99 = sext i32 %98 to i64
  br label %103

100:                                              ; preds = %90
  %101 = getelementptr inbounds i64, ptr %95, i64 %93
  %102 = load i64, ptr %101, align 8, !tbaa !23
  br label %103

103:                                              ; preds = %100, %96
  %104 = phi i64 [ %99, %96 ], [ %102, %100 ]
  %105 = icmp slt i64 %104, 1
  %106 = zext i32 %84 to i64
  %107 = icmp slt i64 %104, %106
  %108 = trunc i64 %104 to i32
  %109 = select i1 %107, i32 %108, i32 %84
  %110 = select i1 %105, i32 0, i32 %109
  br label %111

111:                                              ; preds = %79, %103
  %112 = phi i32 [ %110, %103 ], [ %84, %79 ]
  %113 = icmp ult i32 %13, %112
  br i1 %113, label %114, label %740

114:                                              ; preds = %111
  %115 = mul i32 %25, %17
  %116 = add nuw nsw i32 %17, 1
  %117 = mul i32 %25, %116
  %118 = icmp ult i32 %115, %117
  br i1 %118, label %119, label %740

119:                                              ; preds = %114
  %120 = zext i32 %55 to i64
  %121 = icmp eq i32 %55, 0
  %122 = zext nneg i32 %19 to i64
  %123 = getelementptr inbounds i8, ptr %0, i64 448
  %124 = getelementptr inbounds i8, ptr %0, i64 440
  %125 = getelementptr inbounds i8, ptr %0, i64 444
  %126 = getelementptr inbounds i8, ptr %0, i64 384
  %127 = getelementptr inbounds i8, ptr %0, i64 408
  %128 = getelementptr inbounds i8, ptr %0, i64 400
  %129 = getelementptr inbounds i8, ptr %0, i64 392
  %130 = getelementptr inbounds i8, ptr %0, i64 404
  %131 = getelementptr inbounds i8, ptr %0, i64 424
  %132 = getelementptr inbounds i8, ptr %0, i64 416
  %133 = getelementptr inbounds i8, ptr %0, i64 428
  %134 = getelementptr inbounds i8, ptr %0, i64 432
  %135 = getelementptr inbounds i8, ptr %0, i64 504
  %136 = getelementptr inbounds i8, ptr %0, i64 508
  %137 = getelementptr inbounds i8, ptr %0, i64 472
  %138 = getelementptr inbounds i8, ptr %0, i64 464
  %139 = getelementptr inbounds i8, ptr %0, i64 456
  %140 = getelementptr inbounds i8, ptr %0, i64 468
  %141 = getelementptr inbounds i8, ptr %0, i64 488
  %142 = getelementptr inbounds i8, ptr %0, i64 480
  %143 = getelementptr inbounds i8, ptr %0, i64 492
  %144 = getelementptr inbounds i8, ptr %0, i64 496
  %145 = zext nneg i32 %13 to i64
  %146 = fcmp oeq float %82, 0.000000e+00
  %147 = icmp eq i32 %81, 0
  %148 = add i64 %80, %145
  %149 = trunc i64 %83 to i32
  %150 = lshr i64 %83, 32
  %151 = trunc nuw i64 %150 to i32
  %152 = getelementptr inbounds i8, ptr %0, i64 332
  %153 = getelementptr inbounds i8, ptr %0, i64 56
  %154 = getelementptr inbounds i8, ptr %0, i64 64
  %155 = getelementptr inbounds i8, ptr %0, i64 72
  %156 = getelementptr inbounds i8, ptr %0, i64 88
  %157 = getelementptr inbounds i8, ptr %0, i64 96
  %158 = getelementptr inbounds i8, ptr %0, i64 104
  %159 = getelementptr inbounds i8, ptr %0, i64 348
  %160 = getelementptr inbounds i8, ptr %0, i64 80
  %161 = getelementptr inbounds i8, ptr %0, i64 356
  %162 = getelementptr inbounds i8, ptr %0, i64 8
  %163 = getelementptr inbounds i8, ptr %0, i64 112
  %164 = getelementptr inbounds i8, ptr %0, i64 360
  %165 = getelementptr inbounds i8, ptr %0, i64 184
  %166 = getelementptr inbounds i8, ptr %0, i64 192
  %167 = getelementptr inbounds i8, ptr %0, i64 200
  %168 = getelementptr inbounds i8, ptr %0, i64 32
  %169 = getelementptr inbounds i8, ptr %0, i64 840
  %170 = getelementptr inbounds i8, ptr %0, i64 848
  %171 = getelementptr inbounds i8, ptr %0, i64 856
  %172 = getelementptr inbounds i8, ptr %0, i64 864
  %173 = getelementptr inbounds i8, ptr %0, i64 872
  %174 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_v_bias_v1E7weights to ptr), i64 %122
  %175 = icmp ult i32 %22, %6
  %176 = getelementptr inbounds i8, ptr %0, i64 704
  %177 = getelementptr inbounds i8, ptr %0, i64 712
  %178 = getelementptr inbounds i8, ptr %0, i64 720
  %179 = getelementptr inbounds i8, ptr %0, i64 600
  %180 = zext nneg i32 %22 to i64
  %181 = getelementptr inbounds i8, ptr %0, i64 728
  %182 = getelementptr inbounds i8, ptr %0, i64 748
  %183 = select i1 %146, i1 true, i1 %147
  %184 = xor i1 %146, true
  %185 = add i64 %83, 2654435769
  %186 = add nuw nsw i64 %150, 3144134277
  %187 = and i64 %83, 4294967295
  %188 = add i64 %83, 1013904242
  %189 = add nuw nsw i64 %150, 1993301258
  %190 = and i64 %185, 4294967295
  %191 = add i64 %83, 3668340011
  %192 = add nuw nsw i64 %150, 842468239
  %193 = add i64 %83, 2027808484
  %194 = add nuw nsw i64 %150, 3986602516
  %195 = add i64 %83, 387276957
  %196 = add nuw nsw i64 %150, 2835769497
  %197 = add i64 %83, 3041712726
  %198 = add nuw nsw i64 %150, 1684936478
  %199 = add i64 %83, 1401181199
  %200 = add nuw nsw i64 %150, 534103459
  %201 = add i64 %83, 4055616968
  %202 = add nuw nsw i64 %150, 3678237736
  %203 = add i32 %149, -1879881855
  %204 = add i32 %151, -1767562579
  br label %205

205:                                              ; preds = %119, %210
  %206 = phi float [ 0.000000e+00, %119 ], [ %211, %210 ]
  %207 = phi i32 [ %115, %119 ], [ %212, %210 ]
  br i1 %121, label %210, label %208

208:                                              ; preds = %205
  %209 = zext i32 %207 to i64
  br label %214

210:                                              ; preds = %736, %205
  %211 = phi float [ %206, %205 ], [ %737, %736 ]
  %212 = add nuw i32 %207, 1
  %213 = icmp ult i32 %212, %117
  br i1 %213, label %205, label %740, !llvm.loop !67

214:                                              ; preds = %208, %736
  %215 = phi float [ %206, %208 ], [ %737, %736 ]
  %216 = phi i64 [ 0, %208 ], [ %738, %736 ]
  %217 = add nuw nsw i64 %216, %122
  %218 = icmp ult i64 %217, %120
  br i1 %218, label %219, label %686

219:                                              ; preds = %214
  %220 = trunc nuw i64 %217 to i32
  %221 = load i32, ptr %26, align 4, !tbaa !13
  %222 = load i64, ptr %28, align 8, !tbaa !23
  %223 = icmp eq i64 %222, 0
  br i1 %223, label %245, label %224

224:                                              ; preds = %219
  %225 = load i32, ptr %31, align 8, !tbaa !24
  %226 = load i64, ptr %30, align 8, !tbaa !23
  %227 = mul i64 %226, %18
  %228 = icmp eq i32 %225, 4
  %229 = inttoptr i64 %222 to ptr
  br i1 %228, label %230, label %234

230:                                              ; preds = %224
  %231 = getelementptr inbounds i32, ptr %229, i64 %227
  %232 = load i32, ptr %231, align 4, !tbaa !24
  %233 = sext i32 %232 to i64
  br label %237

234:                                              ; preds = %224
  %235 = getelementptr inbounds i64, ptr %229, i64 %227
  %236 = load i64, ptr %235, align 8, !tbaa !23
  br label %237

237:                                              ; preds = %234, %230
  %238 = phi i64 [ %233, %230 ], [ %236, %234 ]
  %239 = icmp slt i64 %238, 1
  %240 = zext i32 %221 to i64
  %241 = icmp slt i64 %238, %240
  %242 = trunc i64 %238 to i32
  %243 = select i1 %241, i32 %242, i32 %221
  %244 = select i1 %239, i32 0, i32 %243
  br label %245

245:                                              ; preds = %219, %237
  %246 = phi i32 [ %244, %237 ], [ %221, %219 ]
  %247 = icmp ugt i32 %246, %220
  br i1 %247, label %248, label %276

248:                                              ; preds = %245
  %249 = load i32, ptr %8, align 8, !tbaa !25
  %250 = load i64, ptr %85, align 8, !tbaa !23
  %251 = icmp eq i64 %250, 0
  br i1 %251, label %273, label %252

252:                                              ; preds = %248
  %253 = load i32, ptr %88, align 4, !tbaa !24
  %254 = load i64, ptr %87, align 8, !tbaa !23
  %255 = mul i64 %254, %18
  %256 = icmp eq i32 %253, 4
  %257 = inttoptr i64 %250 to ptr
  br i1 %256, label %258, label %262

258:                                              ; preds = %252
  %259 = getelementptr inbounds i32, ptr %257, i64 %255
  %260 = load i32, ptr %259, align 4, !tbaa !24
  %261 = sext i32 %260 to i64
  br label %265

262:                                              ; preds = %252
  %263 = getelementptr inbounds i64, ptr %257, i64 %255
  %264 = load i64, ptr %263, align 8, !tbaa !23
  br label %265

265:                                              ; preds = %262, %258
  %266 = phi i64 [ %261, %258 ], [ %264, %262 ]
  %267 = icmp slt i64 %266, 1
  %268 = zext i32 %249 to i64
  %269 = icmp slt i64 %266, %268
  %270 = trunc i64 %266 to i32
  %271 = select i1 %269, i32 %270, i32 %249
  %272 = select i1 %267, i32 0, i32 %271
  br label %273

273:                                              ; preds = %248, %265
  %274 = phi i32 [ %272, %265 ], [ %249, %248 ]
  %275 = zext i32 %274 to i64
  br label %276

276:                                              ; preds = %273, %245
  %277 = phi i64 [ %275, %273 ], [ 0, %245 ]
  %278 = load i32, ptr %124, align 8, !tbaa !26
  %279 = icmp eq i32 %278, 0
  br i1 %279, label %351, label %280

280:                                              ; preds = %276
  %281 = and i64 %217, 4294967295
  %282 = load i32, ptr %125, align 4, !tbaa !28
  %283 = icmp eq i32 %282, 0
  br i1 %283, label %345, label %284

284:                                              ; preds = %280
  %285 = load i64, ptr %126, align 8, !tbaa !29
  %286 = icmp eq i64 %285, 0
  br i1 %286, label %287, label %290

287:                                              ; preds = %284
  %288 = load i32, ptr %130, align 4, !tbaa !31
  %289 = tail call i32 @llvm.umin.i32(i32 %288, i32 %221)
  br label %311

290:                                              ; preds = %284
  %291 = load i32, ptr %128, align 8, !tbaa !32
  %292 = load i64, ptr %129, align 8, !tbaa !33
  %293 = mul i64 %292, %18
  %294 = icmp eq i32 %291, 4
  %295 = inttoptr i64 %285 to ptr
  br i1 %294, label %296, label %300

296:                                              ; preds = %290
  %297 = getelementptr inbounds i32, ptr %295, i64 %293
  %298 = load i32, ptr %297, align 4, !tbaa !24
  %299 = sext i32 %298 to i64
  br label %303

300:                                              ; preds = %290
  %301 = getelementptr inbounds i64, ptr %295, i64 %293
  %302 = load i64, ptr %301, align 8, !tbaa !23
  br label %303

303:                                              ; preds = %300, %296
  %304 = phi i64 [ %299, %296 ], [ %302, %300 ]
  %305 = icmp slt i64 %304, 1
  %306 = zext i32 %221 to i64
  %307 = icmp slt i64 %304, %306
  %308 = trunc i64 %304 to i32
  %309 = select i1 %307, i32 %308, i32 %221
  %310 = select i1 %305, i32 0, i32 %309
  br label %311

311:                                              ; preds = %287, %303
  %312 = phi i32 [ %310, %303 ], [ %289, %287 ]
  %313 = zext i32 %312 to i64
  %314 = load i64, ptr %127, align 8, !tbaa !29
  %315 = load i32, ptr %8, align 8, !tbaa !25
  %316 = icmp eq i64 %314, 0
  br i1 %316, label %317, label %320

317:                                              ; preds = %311
  %318 = load i32, ptr %133, align 4, !tbaa !31
  %319 = tail call i32 @llvm.umin.i32(i32 %318, i32 %315)
  br label %341

320:                                              ; preds = %311
  %321 = load i32, ptr %131, align 8, !tbaa !32
  %322 = load i64, ptr %132, align 8, !tbaa !33
  %323 = mul i64 %322, %18
  %324 = icmp eq i32 %321, 4
  %325 = inttoptr i64 %314 to ptr
  br i1 %324, label %326, label %330

326:                                              ; preds = %320
  %327 = getelementptr inbounds i32, ptr %325, i64 %323
  %328 = load i32, ptr %327, align 4, !tbaa !24
  %329 = sext i32 %328 to i64
  br label %333

330:                                              ; preds = %320
  %331 = getelementptr inbounds i64, ptr %325, i64 %323
  %332 = load i64, ptr %331, align 8, !tbaa !23
  br label %333

333:                                              ; preds = %330, %326
  %334 = phi i64 [ %329, %326 ], [ %332, %330 ]
  %335 = icmp slt i64 %334, 1
  %336 = zext i32 %315 to i64
  %337 = icmp slt i64 %334, %336
  %338 = trunc i64 %334 to i32
  %339 = select i1 %337, i32 %338, i32 %315
  %340 = select i1 %335, i32 0, i32 %339
  br label %341

341:                                              ; preds = %317, %333
  %342 = phi i32 [ %340, %333 ], [ %319, %317 ]
  %343 = zext i32 %342 to i64
  %344 = sub nsw i64 %343, %313
  br label %345

345:                                              ; preds = %280, %341
  %346 = phi i64 [ %344, %341 ], [ 0, %280 ]
  %347 = load i64, ptr %134, align 8, !tbaa !34
  %348 = add nuw nsw i64 %281, 1
  %349 = add nsw i64 %348, %346
  %350 = sub i64 %349, %347
  br label %351

351:                                              ; preds = %345, %276
  %352 = phi i64 [ %350, %345 ], [ 0, %276 ]
  %353 = load i32, ptr %135, align 8, !tbaa !26
  %354 = icmp eq i32 %353, 0
  br i1 %354, label %426, label %355

355:                                              ; preds = %351
  %356 = and i64 %217, 4294967295
  %357 = load i32, ptr %136, align 4, !tbaa !28
  %358 = icmp eq i32 %357, 0
  br i1 %358, label %420, label %359

359:                                              ; preds = %355
  %360 = load i64, ptr %123, align 8, !tbaa !29
  %361 = icmp eq i64 %360, 0
  br i1 %361, label %362, label %365

362:                                              ; preds = %359
  %363 = load i32, ptr %140, align 4, !tbaa !31
  %364 = tail call i32 @llvm.umin.i32(i32 %363, i32 %221)
  br label %386

365:                                              ; preds = %359
  %366 = load i32, ptr %138, align 8, !tbaa !32
  %367 = load i64, ptr %139, align 8, !tbaa !33
  %368 = mul i64 %367, %18
  %369 = icmp eq i32 %366, 4
  %370 = inttoptr i64 %360 to ptr
  br i1 %369, label %371, label %375

371:                                              ; preds = %365
  %372 = getelementptr inbounds i32, ptr %370, i64 %368
  %373 = load i32, ptr %372, align 4, !tbaa !24
  %374 = sext i32 %373 to i64
  br label %378

375:                                              ; preds = %365
  %376 = getelementptr inbounds i64, ptr %370, i64 %368
  %377 = load i64, ptr %376, align 8, !tbaa !23
  br label %378

378:                                              ; preds = %375, %371
  %379 = phi i64 [ %374, %371 ], [ %377, %375 ]
  %380 = icmp slt i64 %379, 1
  %381 = zext i32 %221 to i64
  %382 = icmp slt i64 %379, %381
  %383 = trunc i64 %379 to i32
  %384 = select i1 %382, i32 %383, i32 %221
  %385 = select i1 %380, i32 0, i32 %384
  br label %386

386:                                              ; preds = %362, %378
  %387 = phi i32 [ %385, %378 ], [ %364, %362 ]
  %388 = zext i32 %387 to i64
  %389 = load i64, ptr %137, align 8, !tbaa !29
  %390 = load i32, ptr %8, align 8, !tbaa !25
  %391 = icmp eq i64 %389, 0
  br i1 %391, label %392, label %395

392:                                              ; preds = %386
  %393 = load i32, ptr %143, align 4, !tbaa !31
  %394 = tail call i32 @llvm.umin.i32(i32 %393, i32 %390)
  br label %416

395:                                              ; preds = %386
  %396 = load i32, ptr %141, align 8, !tbaa !32
  %397 = load i64, ptr %142, align 8, !tbaa !33
  %398 = mul i64 %397, %18
  %399 = icmp eq i32 %396, 4
  %400 = inttoptr i64 %389 to ptr
  br i1 %399, label %401, label %405

401:                                              ; preds = %395
  %402 = getelementptr inbounds i32, ptr %400, i64 %398
  %403 = load i32, ptr %402, align 4, !tbaa !24
  %404 = sext i32 %403 to i64
  br label %408

405:                                              ; preds = %395
  %406 = getelementptr inbounds i64, ptr %400, i64 %398
  %407 = load i64, ptr %406, align 8, !tbaa !23
  br label %408

408:                                              ; preds = %405, %401
  %409 = phi i64 [ %404, %401 ], [ %407, %405 ]
  %410 = icmp slt i64 %409, 1
  %411 = zext i32 %390 to i64
  %412 = icmp slt i64 %409, %411
  %413 = trunc i64 %409 to i32
  %414 = select i1 %412, i32 %413, i32 %390
  %415 = select i1 %410, i32 0, i32 %414
  br label %416

416:                                              ; preds = %392, %408
  %417 = phi i32 [ %415, %408 ], [ %394, %392 ]
  %418 = zext i32 %417 to i64
  %419 = sub nsw i64 %418, %388
  br label %420

420:                                              ; preds = %355, %416
  %421 = phi i64 [ %419, %416 ], [ 0, %355 ]
  %422 = load i64, ptr %144, align 8, !tbaa !34
  %423 = add nuw nsw i64 %356, 1
  %424 = add nsw i64 %423, %421
  %425 = add i64 %424, %422
  br label %426

426:                                              ; preds = %351, %420
  %427 = phi i64 [ %425, %420 ], [ %277, %351 ]
  %428 = tail call i64 @llvm.smin.i64(i64 %427, i64 %277)
  %429 = icmp sle i64 %352, %145
  %430 = icmp sgt i64 %428, %145
  %431 = select i1 %429, i1 %430, i1 false
  br i1 %431, label %432, label %686

432:                                              ; preds = %426
  %433 = load i32, ptr %23, align 8, !tbaa !21
  br i1 %183, label %550, label %434

434:                                              ; preds = %432
  %435 = zext i32 %433 to i64
  %436 = mul nuw nsw i64 %435, %18
  %437 = add nuw nsw i64 %436, %209
  %438 = zext i32 %221 to i64
  %439 = mul i64 %437, %438
  %440 = add i64 %439, %217
  %441 = load i32, ptr %8, align 8, !tbaa !25
  %442 = zext i32 %441 to i64
  %443 = mul i64 %440, %442
  %444 = add i64 %148, %443
  %445 = lshr i64 %444, 2
  %446 = lshr i64 %444, 34
  %447 = and i64 %445, 4294967295
  %448 = mul nuw i64 %447, 3528531795
  %449 = xor i64 %448, %83
  %450 = lshr i64 %449, 32
  %451 = xor i64 %187, %446
  %452 = mul nuw i64 %451, 3528531795
  %453 = mul nuw i64 %450, 3449720151
  %454 = lshr i64 %453, 32
  %455 = lshr i64 %452, 32
  %456 = xor i64 %455, %186
  %457 = xor i64 %456, %448
  %458 = xor i64 %190, %454
  %459 = mul nuw i64 %458, 3528531795
  %460 = and i64 %457, 4294967295
  %461 = mul nuw i64 %460, 3449720151
  %462 = lshr i64 %461, 32
  %463 = xor i64 %462, %188
  %464 = xor i64 %463, %453
  %465 = lshr i64 %459, 32
  %466 = xor i64 %465, %189
  %467 = xor i64 %466, %452
  %468 = and i64 %464, 4294967295
  %469 = mul nuw i64 %468, 3528531795
  %470 = and i64 %467, 4294967295
  %471 = mul nuw i64 %470, 3449720151
  %472 = lshr i64 %471, 32
  %473 = xor i64 %472, %191
  %474 = xor i64 %473, %461
  %475 = lshr i64 %469, 32
  %476 = xor i64 %475, %192
  %477 = xor i64 %476, %459
  %478 = and i64 %474, 4294967295
  %479 = mul nuw i64 %478, 3528531795
  %480 = and i64 %477, 4294967295
  %481 = mul nuw i64 %480, 3449720151
  %482 = lshr i64 %481, 32
  %483 = xor i64 %482, %193
  %484 = xor i64 %483, %471
  %485 = lshr i64 %479, 32
  %486 = xor i64 %485, %194
  %487 = xor i64 %486, %469
  %488 = and i64 %484, 4294967295
  %489 = mul nuw i64 %488, 3528531795
  %490 = and i64 %487, 4294967295
  %491 = mul nuw i64 %490, 3449720151
  %492 = lshr i64 %491, 32
  %493 = xor i64 %492, %195
  %494 = xor i64 %493, %481
  %495 = lshr i64 %489, 32
  %496 = xor i64 %495, %196
  %497 = xor i64 %496, %479
  %498 = and i64 %494, 4294967295
  %499 = mul nuw i64 %498, 3528531795
  %500 = and i64 %497, 4294967295
  %501 = mul nuw i64 %500, 3449720151
  %502 = lshr i64 %501, 32
  %503 = xor i64 %502, %197
  %504 = xor i64 %503, %491
  %505 = lshr i64 %499, 32
  %506 = xor i64 %505, %198
  %507 = xor i64 %506, %489
  %508 = and i64 %504, 4294967295
  %509 = mul nuw i64 %508, 3528531795
  %510 = and i64 %507, 4294967295
  %511 = mul nuw i64 %510, 3449720151
  %512 = lshr i64 %511, 32
  %513 = xor i64 %512, %199
  %514 = xor i64 %513, %501
  %515 = lshr i64 %509, 32
  %516 = xor i64 %515, %200
  %517 = xor i64 %516, %499
  %518 = and i64 %514, 4294967295
  %519 = mul nuw i64 %518, 3528531795
  %520 = and i64 %517, 4294967295
  %521 = mul nuw i64 %520, 3449720151
  %522 = lshr i64 %521, 32
  %523 = xor i64 %522, %201
  %524 = xor i64 %523, %511
  %525 = lshr i64 %519, 32
  %526 = xor i64 %525, %202
  %527 = xor i64 %526, %509
  %528 = and i64 %524, 4294967295
  %529 = mul nuw i64 %528, 3528531795
  %530 = and i64 %527, 4294967295
  %531 = mul nuw i64 %530, 3449720151
  %532 = lshr i64 %531, 32
  %533 = xor i64 %532, %521
  %534 = trunc i64 %533 to i32
  %535 = xor i32 %203, %534
  %536 = and i64 %444, 3
  switch i64 %536, label %544 [
    i64 0, label %547
    i64 1, label %537
    i64 2, label %539
    i64 3, label %545
  ]

537:                                              ; preds = %434
  %538 = trunc i64 %531 to i32
  br label %547

539:                                              ; preds = %434
  %540 = lshr i64 %529, 32
  %541 = xor i64 %519, %540
  %542 = trunc i64 %541 to i32
  %543 = xor i32 %204, %542
  br label %547

544:                                              ; preds = %434
  unreachable

545:                                              ; preds = %434
  %546 = trunc i64 %529 to i32
  br label %547

547:                                              ; preds = %434, %545, %539, %537
  %548 = phi i32 [ %546, %545 ], [ %543, %539 ], [ %538, %537 ], [ %535, %434 ]
  %549 = icmp uge i32 %548, %81
  br label %550

550:                                              ; preds = %432, %547
  %551 = phi i1 [ %549, %547 ], [ %184, %432 ]
  %552 = select i1 %551, float %82, float 0.000000e+00
  %553 = load i32, ptr %152, align 4, !tbaa !22
  %554 = udiv i32 %433, %553
  %555 = udiv i32 %207, %554
  %556 = load i64, ptr %153, align 8, !tbaa !23
  %557 = mul i64 %556, %18
  %558 = load i64, ptr %154, align 8, !tbaa !23
  %559 = mul i64 %558, %209
  %560 = add i64 %559, %557
  %561 = and i64 %217, 4294967295
  %562 = load i64, ptr %155, align 8, !tbaa !23
  %563 = mul i64 %562, %561
  %564 = add i64 %560, %563
  %565 = load i64, ptr %156, align 8, !tbaa !23
  %566 = mul i64 %565, %18
  %567 = zext i32 %555 to i64
  %568 = load i64, ptr %157, align 8, !tbaa !23
  %569 = mul i64 %568, %567
  %570 = add i64 %569, %566
  %571 = load i64, ptr %158, align 8, !tbaa !23
  %572 = mul i64 %571, %145
  %573 = add i64 %570, %572
  %574 = load i32, ptr %159, align 4, !tbaa !53
  %575 = icmp eq i32 %574, 0
  br i1 %575, label %589, label %576

576:                                              ; preds = %550
  %577 = load i64, ptr %0, align 8, !tbaa !23
  %578 = load i64, ptr %160, align 8, !tbaa !23
  %579 = load i32, ptr %161, align 4, !tbaa !24
  %580 = icmp eq i32 %579, 0
  %581 = inttoptr i64 %577 to ptr
  %582 = icmp eq i32 %579, 2
  %583 = load i64, ptr %162, align 8
  %584 = load i64, ptr %163, align 8
  %585 = load i32, ptr %164, align 8
  %586 = icmp eq i32 %585, 0
  %587 = inttoptr i64 %583 to ptr
  %588 = icmp eq i32 %585, 2
  br label %604

589:                                              ; preds = %638, %550
  %590 = phi float [ 0.000000e+00, %550 ], [ %640, %638 ]
  %591 = load i64, ptr %165, align 8, !tbaa !23
  %592 = mul i64 %591, %18
  %593 = load i64, ptr %166, align 8, !tbaa !23
  %594 = mul i64 %593, %209
  %595 = load i64, ptr %167, align 8, !tbaa !23
  %596 = mul i64 %595, %561
  %597 = load i64, ptr %168, align 8, !tbaa !23
  %598 = inttoptr i64 %597 to ptr
  %599 = getelementptr float, ptr %598, i64 %592
  %600 = getelementptr float, ptr %599, i64 %594
  %601 = getelementptr float, ptr %600, i64 %596
  %602 = load float, ptr %601, align 4, !tbaa !43
  %603 = fcmp oeq float %602, 0xFFF0000000000000
  br i1 %603, label %683, label %643

604:                                              ; preds = %576, %638
  %605 = phi float [ 0.000000e+00, %576 ], [ %640, %638 ]
  %606 = phi i32 [ 0, %576 ], [ %641, %638 ]
  %607 = zext i32 %606 to i64
  %608 = mul i64 %578, %607
  %609 = add i64 %564, %608
  br i1 %580, label %610, label %613

610:                                              ; preds = %604
  %611 = getelementptr inbounds float, ptr %581, i64 %609
  %612 = load float, ptr %611, align 4, !tbaa !43
  br label %622

613:                                              ; preds = %604
  %614 = getelementptr inbounds i16, ptr %581, i64 %609
  %615 = load i16, ptr %614, align 2, !tbaa !48
  br i1 %582, label %616, label %618

616:                                              ; preds = %613
  %617 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %615) #5, !srcloc !50
  br label %622

618:                                              ; preds = %613
  %619 = zext i16 %615 to i32
  %620 = shl nuw i32 %619, 16
  %621 = bitcast i32 %620 to float
  br label %622

622:                                              ; preds = %610, %616, %618
  %623 = phi float [ %612, %610 ], [ %617, %616 ], [ %621, %618 ]
  %624 = mul i64 %584, %607
  %625 = add i64 %573, %624
  br i1 %586, label %626, label %629

626:                                              ; preds = %622
  %627 = getelementptr inbounds float, ptr %587, i64 %625
  %628 = load float, ptr %627, align 4, !tbaa !43
  br label %638

629:                                              ; preds = %622
  %630 = getelementptr inbounds i16, ptr %587, i64 %625
  %631 = load i16, ptr %630, align 2, !tbaa !48
  br i1 %588, label %632, label %634

632:                                              ; preds = %629
  %633 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %631) #5, !srcloc !50
  br label %638

634:                                              ; preds = %629
  %635 = zext i16 %631 to i32
  %636 = shl nuw i32 %635, 16
  %637 = bitcast i32 %636 to float
  br label %638

638:                                              ; preds = %626, %632, %634
  %639 = phi float [ %628, %626 ], [ %633, %632 ], [ %637, %634 ]
  %640 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %623, float %639, float %605) #5, !srcloc !51
  %641 = add nuw i32 %606, 1
  %642 = icmp eq i32 %641, %574
  br i1 %642, label %589, label %604, !llvm.loop !54

643:                                              ; preds = %589
  %644 = fmul float %64, %590
  %645 = load i64, ptr %2, align 8, !tbaa !60
  %646 = icmp eq i64 %645, 0
  br i1 %646, label %678, label %647

647:                                              ; preds = %643
  %648 = load i64, ptr %169, align 8, !tbaa !23
  %649 = mul i64 %648, %18
  %650 = load i64, ptr %170, align 8, !tbaa !23
  %651 = mul i64 %650, %209
  %652 = add i64 %651, %649
  %653 = load i64, ptr %171, align 8, !tbaa !23
  %654 = mul i64 %653, %561
  %655 = add i64 %652, %654
  %656 = load i64, ptr %172, align 8, !tbaa !23
  %657 = mul i64 %656, %145
  %658 = add i64 %655, %657
  %659 = load i32, ptr %173, align 8, !tbaa !62
  %660 = icmp eq i32 %659, 0
  %661 = inttoptr i64 %645 to ptr
  br i1 %660, label %662, label %665

662:                                              ; preds = %647
  %663 = getelementptr inbounds float, ptr %661, i64 %658
  %664 = load float, ptr %663, align 4, !tbaa !43
  br label %675

665:                                              ; preds = %647
  %666 = getelementptr inbounds i16, ptr %661, i64 %658
  %667 = load i16, ptr %666, align 2, !tbaa !48
  %668 = icmp eq i32 %659, 2
  br i1 %668, label %669, label %671

669:                                              ; preds = %665
  %670 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %667) #5, !srcloc !50
  br label %675

671:                                              ; preds = %665
  %672 = zext i16 %667 to i32
  %673 = shl nuw i32 %672, 16
  %674 = bitcast i32 %673 to float
  br label %675

675:                                              ; preds = %662, %669, %671
  %676 = phi float [ %664, %662 ], [ %670, %669 ], [ %674, %671 ]
  %677 = fadd float %644, %676
  br label %678

678:                                              ; preds = %675, %643
  %679 = phi float [ %677, %675 ], [ %644, %643 ]
  %680 = fsub float %679, %602
  %681 = fmul float %680, 0x3FF7154760000000
  %682 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %681) #5, !srcloc !55
  br label %683

683:                                              ; preds = %589, %678
  %684 = phi float [ %682, %678 ], [ 0.000000e+00, %589 ]
  %685 = fmul float %552, %684
  br label %686

686:                                              ; preds = %683, %426, %214
  %687 = phi float [ 0.000000e+00, %214 ], [ %685, %683 ], [ 0.000000e+00, %426 ]
  store float %687, ptr %174, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  br i1 %175, label %688, label %736

688:                                              ; preds = %686
  %689 = load i64, ptr %176, align 8
  %690 = mul i64 %689, %18
  %691 = load i64, ptr %177, align 8
  %692 = mul i64 %691, %209
  %693 = add i64 %692, %690
  %694 = load i64, ptr %178, align 8
  %695 = load i64, ptr %179, align 8
  %696 = load i64, ptr %181, align 8
  %697 = mul i64 %696, %180
  %698 = load i32, ptr %182, align 4
  %699 = icmp eq i32 %698, 0
  %700 = inttoptr i64 %695 to ptr
  %701 = icmp eq i32 %698, 2
  br label %702

702:                                              ; preds = %688, %732
  %703 = phi float [ %215, %688 ], [ %733, %732 ]
  %704 = phi i32 [ 0, %688 ], [ %734, %732 ]
  %705 = zext nneg i32 %704 to i64
  %706 = or disjoint i64 %216, %705
  %707 = icmp ult i64 %706, %120
  br i1 %707, label %708, label %736

708:                                              ; preds = %702
  %709 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ33nvk_cudnn_sdpa_backward_v_bias_v1E7weights to ptr), i64 %705
  %710 = load float, ptr %709, align 4, !tbaa !43
  %711 = fcmp oeq float %710, 0.000000e+00
  br i1 %711, label %732, label %712

712:                                              ; preds = %708
  %713 = and i64 %706, 4294967295
  %714 = mul i64 %694, %713
  %715 = add i64 %693, %714
  %716 = add i64 %715, %697
  br i1 %699, label %717, label %720

717:                                              ; preds = %712
  %718 = getelementptr inbounds float, ptr %700, i64 %716
  %719 = load float, ptr %718, align 4, !tbaa !43
  br label %729

720:                                              ; preds = %712
  %721 = getelementptr inbounds i16, ptr %700, i64 %716
  %722 = load i16, ptr %721, align 2, !tbaa !48
  br i1 %701, label %723, label %725

723:                                              ; preds = %720
  %724 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %722) #5, !srcloc !50
  br label %729

725:                                              ; preds = %720
  %726 = zext i16 %722 to i32
  %727 = shl nuw i32 %726, 16
  %728 = bitcast i32 %727 to float
  br label %729

729:                                              ; preds = %717, %723, %725
  %730 = phi float [ %719, %717 ], [ %724, %723 ], [ %728, %725 ]
  %731 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %710, float %730, float %703) #5, !srcloc !51
  br label %732

732:                                              ; preds = %729, %708
  %733 = phi float [ %703, %708 ], [ %731, %729 ]
  %734 = add nuw nsw i32 %704, 1
  %735 = icmp eq i32 %734, 128
  br i1 %735, label %736, label %702, !llvm.loop !68

736:                                              ; preds = %702, %732, %686
  %737 = phi float [ %215, %686 ], [ %703, %702 ], [ %733, %732 ]
  tail call void @llvm.nvvm.barrier0()
  %738 = add nuw nsw i64 %216, 128
  %739 = icmp ult i64 %738, %120
  br i1 %739, label %214, label %210, !llvm.loop !69

740:                                              ; preds = %210, %114, %111
  %741 = phi float [ 0.000000e+00, %111 ], [ 0.000000e+00, %114 ], [ %211, %210 ]
  %742 = icmp ult i32 %22, %6
  br i1 %742, label %743, label %791

743:                                              ; preds = %740
  %744 = getelementptr inbounds i8, ptr %0, i64 672
  %745 = load i64, ptr %744, align 8, !tbaa !23
  %746 = mul i64 %745, %18
  %747 = zext nneg i32 %17 to i64
  %748 = getelementptr inbounds i8, ptr %0, i64 680
  %749 = load i64, ptr %748, align 8, !tbaa !23
  %750 = mul i64 %749, %747
  %751 = add i64 %750, %746
  %752 = zext nneg i32 %13 to i64
  %753 = getelementptr inbounds i8, ptr %0, i64 688
  %754 = load i64, ptr %753, align 8, !tbaa !23
  %755 = mul i64 %754, %752
  %756 = add i64 %751, %755
  %757 = getelementptr inbounds i8, ptr %0, i64 592
  %758 = load i64, ptr %757, align 8, !tbaa !23
  %759 = zext nneg i32 %22 to i64
  %760 = getelementptr inbounds i8, ptr %0, i64 696
  %761 = load i64, ptr %760, align 8, !tbaa !23
  %762 = mul i64 %761, %759
  %763 = add i64 %756, %762
  %764 = getelementptr inbounds i8, ptr %0, i64 744
  %765 = load i32, ptr %764, align 8, !tbaa !24
  switch i32 %765, label %771 [
    i32 0, label %766
    i32 2, label %769
  ]

766:                                              ; preds = %743
  %767 = inttoptr i64 %758 to ptr
  %768 = getelementptr inbounds float, ptr %767, i64 %763
  store float %741, ptr %768, align 4, !tbaa !43
  br label %791

769:                                              ; preds = %743
  %770 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %741) #5, !srcloc !59
  br label %787

771:                                              ; preds = %743
  %772 = bitcast float %741 to i32
  %773 = tail call float @llvm.fabs.f32(float %741)
  %774 = bitcast float %773 to i32
  %775 = icmp ugt i32 %774, 2139095040
  br i1 %775, label %776, label %780

776:                                              ; preds = %771
  %777 = lshr i32 %772, 16
  %778 = trunc nuw i32 %777 to i16
  %779 = or i16 %778, 64
  br label %787

780:                                              ; preds = %771
  %781 = add i32 %772, 32767
  %782 = lshr i32 %772, 16
  %783 = and i32 %782, 1
  %784 = add i32 %781, %783
  %785 = lshr i32 %784, 16
  %786 = trunc nuw i32 %785 to i16
  br label %787

787:                                              ; preds = %780, %776, %769
  %788 = phi i16 [ %770, %769 ], [ %779, %776 ], [ %786, %780 ]
  %789 = inttoptr i64 %758 to ptr
  %790 = getelementptr inbounds i16, ptr %789, i64 %763
  store i16 %788, ptr %790, align 2, !tbaa !48
  br label %791

791:                                              ; preds = %787, %766, %740
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_dbias_v1(ptr noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_bias_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 932
  %3 = load i32, ptr %2, align 4, !tbaa !24
  %4 = getelementptr inbounds i8, ptr %0, i64 936
  %5 = load i32, ptr %4, align 8, !tbaa !24
  %6 = getelementptr inbounds i8, ptr %0, i64 940
  %7 = load i32, ptr %6, align 4, !tbaa !24
  %8 = getelementptr inbounds i8, ptr %0, i64 944
  %9 = load i32, ptr %8, align 8, !tbaa !24
  %10 = icmp ne i32 %3, 0
  %11 = icmp ne i32 %5, 0
  %12 = select i1 %10, i1 %11, i1 false
  %13 = icmp ne i32 %7, 0
  %14 = select i1 %12, i1 %13, i1 false
  %15 = icmp ne i32 %9, 0
  %16 = select i1 %14, i1 %15, i1 false
  br i1 %16, label %17, label %877

17:                                               ; preds = %1
  %18 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %21 = zext nneg i32 %20 to i64
  %22 = mul nuw nsw i64 %19, %21
  %23 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %24 = zext nneg i32 %23 to i64
  %25 = add nuw nsw i64 %22, %24
  %26 = zext i32 %3 to i64
  %27 = zext i32 %5 to i64
  %28 = mul nuw i64 %27, %26
  %29 = zext i32 %7 to i64
  %30 = mul i64 %28, %29
  %31 = zext i32 %9 to i64
  %32 = mul i64 %30, %31
  %33 = icmp ult i64 %25, %32
  br i1 %33, label %34, label %877

34:                                               ; preds = %17
  %35 = freeze i64 %31
  %36 = udiv i64 %25, %35
  %37 = mul i64 %36, %35
  %38 = sub i64 %25, %37
  %39 = freeze i64 %29
  %40 = udiv i64 %36, %39
  %41 = mul i64 %40, %39
  %42 = sub i64 %36, %41
  %43 = freeze i64 %27
  %44 = udiv i64 %40, %43
  %45 = mul i64 %44, %43
  %46 = sub i64 %40, %45
  %47 = icmp eq i32 %3, 1
  %48 = and i64 %44, 4294967295
  %49 = select i1 %47, i64 0, i64 %48
  %50 = getelementptr inbounds i8, ptr %0, i64 928
  %51 = load i32, ptr %50, align 8
  %52 = zext i32 %51 to i64
  %53 = add nuw nsw i64 %48, 1
  %54 = select i1 %47, i64 %52, i64 %53
  %55 = icmp eq i32 %5, 1
  %56 = select i1 %55, i64 0, i64 %46
  %57 = getelementptr inbounds i8, ptr %0, i64 328
  %58 = load i32, ptr %57, align 8
  %59 = zext i32 %58 to i64
  %60 = add nuw nsw i64 %46, 1
  %61 = select i1 %55, i64 %59, i64 %60
  %62 = icmp eq i32 %7, 1
  %63 = select i1 %62, i64 0, i64 %42
  %64 = getelementptr inbounds i8, ptr %0, i64 340
  %65 = load i32, ptr %64, align 4
  %66 = zext i32 %65 to i64
  %67 = add nuw nsw i64 %42, 1
  %68 = select i1 %62, i64 %66, i64 %67
  %69 = icmp eq i32 %9, 1
  %70 = select i1 %69, i64 0, i64 %38
  %71 = getelementptr inbounds i8, ptr %0, i64 344
  %72 = load i32, ptr %71, align 8
  %73 = zext i32 %72 to i64
  %74 = add nuw nsw i64 %38, 1
  %75 = select i1 %69, i64 %73, i64 %74
  %76 = getelementptr inbounds i8, ptr %0, i64 376
  %77 = load float, ptr %76, align 8, !tbaa !35
  %78 = getelementptr inbounds i8, ptr %0, i64 280
  %79 = load i64, ptr %78, align 8, !tbaa !36
  %80 = icmp eq i64 %79, 0
  br i1 %80, label %83, label %81

81:                                               ; preds = %34
  %82 = tail call float asm sideeffect "ld.global.f32 $0, [$1];", "=f,l"(i64 %79) #4, !srcloc !37
  br label %83

83:                                               ; preds = %34, %81
  %84 = phi float [ %82, %81 ], [ %77, %34 ]
  %85 = getelementptr inbounds i8, ptr %0, i64 512
  %86 = load i64, ptr %85, align 8, !tbaa !38
  %87 = icmp eq i64 %86, 0
  br i1 %87, label %99, label %88

88:                                               ; preds = %83
  %89 = inttoptr i64 %86 to ptr
  %90 = load i64, ptr %89, align 8, !tbaa !23
  %91 = getelementptr inbounds i8, ptr %0, i64 520
  %92 = load i64, ptr %91, align 8, !tbaa !39
  %93 = inttoptr i64 %92 to ptr
  %94 = load i64, ptr %93, align 8, !tbaa !23
  %95 = getelementptr inbounds i8, ptr %0, i64 568
  %96 = load i32, ptr %95, align 8, !tbaa !40
  %97 = getelementptr inbounds i8, ptr %0, i64 572
  %98 = load float, ptr %97, align 4, !tbaa !41
  br label %99

99:                                               ; preds = %83, %88
  %100 = phi i64 [ %94, %88 ], [ 0, %83 ]
  %101 = phi i32 [ %96, %88 ], [ 0, %83 ]
  %102 = phi float [ %98, %88 ], [ 1.000000e+00, %83 ]
  %103 = phi i64 [ %90, %88 ], [ 0, %83 ]
  %104 = icmp ult i64 %49, %54
  br i1 %104, label %105, label %366

105:                                              ; preds = %99
  %106 = icmp ult i64 %56, %61
  %107 = icmp ult i64 %63, %68
  %108 = load i32, ptr %64, align 4
  %109 = getelementptr inbounds i8, ptr %0, i64 288
  %110 = load i64, ptr %109, align 8
  %111 = icmp eq i64 %110, 0
  %112 = getelementptr inbounds i8, ptr %0, i64 320
  %113 = getelementptr inbounds i8, ptr %0, i64 304
  %114 = load i32, ptr %112, align 8
  %115 = load i64, ptr %113, align 8
  %116 = icmp eq i32 %114, 4
  %117 = inttoptr i64 %110 to ptr
  %118 = zext i32 %108 to i64
  %119 = load i32, ptr %71, align 8
  %120 = getelementptr inbounds i8, ptr %0, i64 296
  %121 = load i64, ptr %120, align 8
  %122 = icmp eq i64 %121, 0
  %123 = getelementptr inbounds i8, ptr %0, i64 324
  %124 = load i32, ptr %123, align 4
  %125 = getelementptr inbounds i8, ptr %0, i64 312
  %126 = load i64, ptr %125, align 8
  %127 = icmp eq i32 %124, 4
  %128 = inttoptr i64 %121 to ptr
  %129 = zext i32 %119 to i64
  %130 = getelementptr inbounds i8, ptr %0, i64 448
  %131 = getelementptr inbounds i8, ptr %0, i64 440
  %132 = load i32, ptr %131, align 8
  %133 = icmp eq i32 %132, 0
  %134 = getelementptr inbounds i8, ptr %0, i64 444
  %135 = load i32, ptr %134, align 4
  %136 = icmp eq i32 %135, 0
  %137 = getelementptr inbounds i8, ptr %0, i64 384
  %138 = getelementptr inbounds i8, ptr %0, i64 408
  %139 = load i64, ptr %137, align 8
  %140 = icmp eq i64 %139, 0
  %141 = getelementptr inbounds i8, ptr %0, i64 400
  %142 = load i32, ptr %141, align 8
  %143 = getelementptr inbounds i8, ptr %0, i64 392
  %144 = load i64, ptr %143, align 8
  %145 = icmp eq i32 %142, 4
  %146 = inttoptr i64 %139 to ptr
  %147 = getelementptr inbounds i8, ptr %0, i64 404
  %148 = load i32, ptr %147, align 4
  %149 = tail call i32 @llvm.umin.i32(i32 %148, i32 %108)
  %150 = load i64, ptr %138, align 8
  %151 = icmp eq i64 %150, 0
  %152 = getelementptr inbounds i8, ptr %0, i64 424
  %153 = load i32, ptr %152, align 8
  %154 = getelementptr inbounds i8, ptr %0, i64 416
  %155 = load i64, ptr %154, align 8
  %156 = icmp eq i32 %153, 4
  %157 = inttoptr i64 %150 to ptr
  %158 = getelementptr inbounds i8, ptr %0, i64 428
  %159 = load i32, ptr %158, align 4
  %160 = tail call i32 @llvm.umin.i32(i32 %159, i32 %119)
  %161 = getelementptr inbounds i8, ptr %0, i64 432
  %162 = load i64, ptr %161, align 8
  %163 = getelementptr inbounds i8, ptr %0, i64 504
  %164 = load i32, ptr %163, align 8
  %165 = icmp eq i32 %164, 0
  %166 = getelementptr inbounds i8, ptr %0, i64 508
  %167 = load i32, ptr %166, align 4
  %168 = icmp eq i32 %167, 0
  %169 = getelementptr inbounds i8, ptr %0, i64 472
  %170 = load i64, ptr %130, align 8
  %171 = icmp eq i64 %170, 0
  %172 = getelementptr inbounds i8, ptr %0, i64 464
  %173 = load i32, ptr %172, align 8
  %174 = getelementptr inbounds i8, ptr %0, i64 456
  %175 = load i64, ptr %174, align 8
  %176 = icmp eq i32 %173, 4
  %177 = inttoptr i64 %170 to ptr
  %178 = getelementptr inbounds i8, ptr %0, i64 468
  %179 = load i32, ptr %178, align 4
  %180 = tail call i32 @llvm.umin.i32(i32 %179, i32 %108)
  %181 = load i64, ptr %169, align 8
  %182 = icmp eq i64 %181, 0
  %183 = getelementptr inbounds i8, ptr %0, i64 488
  %184 = load i32, ptr %183, align 8
  %185 = getelementptr inbounds i8, ptr %0, i64 480
  %186 = load i64, ptr %185, align 8
  %187 = icmp eq i32 %184, 4
  %188 = inttoptr i64 %181 to ptr
  %189 = getelementptr inbounds i8, ptr %0, i64 492
  %190 = load i32, ptr %189, align 4
  %191 = tail call i32 @llvm.umin.i32(i32 %190, i32 %119)
  %192 = getelementptr inbounds i8, ptr %0, i64 496
  %193 = load i64, ptr %192, align 8
  %194 = getelementptr inbounds i8, ptr %0, i64 704
  %195 = load i64, ptr %194, align 8
  %196 = getelementptr inbounds i8, ptr %0, i64 712
  %197 = load i64, ptr %196, align 8
  %198 = getelementptr inbounds i8, ptr %0, i64 720
  %199 = load i64, ptr %198, align 8
  %200 = getelementptr inbounds i8, ptr %0, i64 56
  %201 = getelementptr inbounds i8, ptr %0, i64 152
  %202 = load i64, ptr %201, align 8
  %203 = getelementptr inbounds i8, ptr %0, i64 160
  %204 = load i64, ptr %203, align 8
  %205 = getelementptr inbounds i8, ptr %0, i64 168
  %206 = load i64, ptr %205, align 8
  %207 = getelementptr inbounds i8, ptr %0, i64 352
  %208 = load i32, ptr %207, align 8
  %209 = icmp eq i32 %208, 0
  %210 = getelementptr inbounds i8, ptr %0, i64 600
  %211 = load i64, ptr %210, align 8
  %212 = getelementptr inbounds i8, ptr %0, i64 728
  %213 = load i64, ptr %212, align 8
  %214 = getelementptr inbounds i8, ptr %0, i64 748
  %215 = load i32, ptr %214, align 4
  %216 = icmp eq i32 %215, 0
  %217 = inttoptr i64 %211 to ptr
  %218 = icmp eq i32 %215, 2
  %219 = getelementptr inbounds i8, ptr %0, i64 24
  %220 = load i64, ptr %219, align 8
  %221 = getelementptr inbounds i8, ptr %0, i64 176
  %222 = load i64, ptr %221, align 8
  %223 = getelementptr inbounds i8, ptr %0, i64 368
  %224 = load i32, ptr %223, align 8
  %225 = icmp eq i32 %224, 0
  %226 = inttoptr i64 %220 to ptr
  %227 = icmp eq i32 %224, 2
  %228 = icmp ult i64 %70, %75
  %229 = getelementptr inbounds i8, ptr %0, i64 832
  %230 = load i32, ptr %57, align 8
  %231 = getelementptr inbounds i8, ptr %0, i64 332
  %232 = load i32, ptr %231, align 4
  %233 = load i64, ptr %200, align 8
  %234 = getelementptr inbounds i8, ptr %0, i64 64
  %235 = load i64, ptr %234, align 8
  %236 = getelementptr inbounds i8, ptr %0, i64 72
  %237 = load i64, ptr %236, align 8
  %238 = getelementptr inbounds i8, ptr %0, i64 88
  %239 = load i64, ptr %238, align 8
  %240 = getelementptr inbounds i8, ptr %0, i64 96
  %241 = load i64, ptr %240, align 8
  %242 = getelementptr inbounds i8, ptr %0, i64 104
  %243 = load i64, ptr %242, align 8
  %244 = getelementptr inbounds i8, ptr %0, i64 348
  %245 = load i32, ptr %244, align 4
  %246 = icmp eq i32 %245, 0
  %247 = load i64, ptr %0, align 8
  %248 = getelementptr inbounds i8, ptr %0, i64 80
  %249 = load i64, ptr %248, align 8
  %250 = getelementptr inbounds i8, ptr %0, i64 356
  %251 = load i32, ptr %250, align 4
  %252 = icmp eq i32 %251, 0
  %253 = inttoptr i64 %247 to ptr
  %254 = icmp eq i32 %251, 2
  %255 = getelementptr inbounds i8, ptr %0, i64 8
  %256 = load i64, ptr %255, align 8
  %257 = getelementptr inbounds i8, ptr %0, i64 112
  %258 = load i64, ptr %257, align 8
  %259 = getelementptr inbounds i8, ptr %0, i64 360
  %260 = load i32, ptr %259, align 8
  %261 = icmp eq i32 %260, 0
  %262 = inttoptr i64 %256 to ptr
  %263 = icmp eq i32 %260, 2
  %264 = getelementptr inbounds i8, ptr %0, i64 184
  %265 = load i64, ptr %264, align 8
  %266 = getelementptr inbounds i8, ptr %0, i64 192
  %267 = load i64, ptr %266, align 8
  %268 = getelementptr inbounds i8, ptr %0, i64 200
  %269 = load i64, ptr %268, align 8
  %270 = getelementptr inbounds i8, ptr %0, i64 32
  %271 = load i64, ptr %270, align 8
  %272 = inttoptr i64 %271 to ptr
  %273 = load i64, ptr %229, align 8
  %274 = icmp eq i64 %273, 0
  %275 = getelementptr inbounds i8, ptr %0, i64 840
  %276 = load i64, ptr %275, align 8
  %277 = getelementptr inbounds i8, ptr %0, i64 848
  %278 = load i64, ptr %277, align 8
  %279 = getelementptr inbounds i8, ptr %0, i64 856
  %280 = load i64, ptr %279, align 8
  %281 = getelementptr inbounds i8, ptr %0, i64 864
  %282 = load i64, ptr %281, align 8
  %283 = getelementptr inbounds i8, ptr %0, i64 872
  %284 = load i32, ptr %283, align 8
  %285 = icmp eq i32 %284, 0
  %286 = inttoptr i64 %273 to ptr
  %287 = icmp eq i32 %284, 2
  %288 = zext i32 %230 to i64
  %289 = load i32, ptr %71, align 8
  %290 = zext i32 %289 to i64
  %291 = fcmp oeq float %102, 0.000000e+00
  %292 = icmp eq i32 %101, 0
  %293 = trunc i64 %103 to i32
  %294 = lshr i64 %103, 32
  %295 = trunc nuw i64 %294 to i32
  %296 = getelementptr inbounds i8, ptr %0, i64 336
  %297 = load i32, ptr %296, align 8
  %298 = getelementptr inbounds i8, ptr %0, i64 120
  %299 = load i64, ptr %298, align 8
  %300 = getelementptr inbounds i8, ptr %0, i64 128
  %301 = load i64, ptr %300, align 8
  %302 = getelementptr inbounds i8, ptr %0, i64 136
  %303 = load i64, ptr %302, align 8
  %304 = getelementptr inbounds i8, ptr %0, i64 16
  %305 = load i64, ptr %304, align 8
  %306 = getelementptr inbounds i8, ptr %0, i64 144
  %307 = load i64, ptr %306, align 8
  %308 = getelementptr inbounds i8, ptr %0, i64 364
  %309 = load i32, ptr %308, align 4
  %310 = icmp eq i32 %309, 0
  %311 = inttoptr i64 %305 to ptr
  %312 = icmp eq i32 %309, 2
  %313 = select i1 %291, i1 true, i1 %292
  %314 = xor i1 %291, true
  %315 = add i64 %103, 2654435769
  %316 = add nuw nsw i64 %294, 3144134277
  %317 = and i64 %103, 4294967295
  %318 = add i64 %103, 1013904242
  %319 = add nuw nsw i64 %294, 1993301258
  %320 = and i64 %315, 4294967295
  %321 = add i64 %103, 3668340011
  %322 = add nuw nsw i64 %294, 842468239
  %323 = add i64 %103, 2027808484
  %324 = add nuw nsw i64 %294, 3986602516
  %325 = add i64 %103, 387276957
  %326 = add nuw nsw i64 %294, 2835769497
  %327 = add i64 %103, 3041712726
  %328 = add nuw nsw i64 %294, 1684936478
  %329 = add i64 %103, 1401181199
  %330 = add nuw nsw i64 %294, 534103459
  %331 = add i64 %103, 4055616968
  %332 = add nuw nsw i64 %294, 3678237736
  %333 = add i32 %293, -1879881855
  %334 = add i32 %295, -1767562579
  br label %335

335:                                              ; preds = %105, %430
  %336 = phi float [ 0.000000e+00, %105 ], [ %431, %430 ]
  %337 = phi i64 [ %49, %105 ], [ %432, %430 ]
  br i1 %106, label %338, label %430

338:                                              ; preds = %335
  %339 = mul i64 %115, %337
  %340 = getelementptr inbounds i64, ptr %117, i64 %339
  %341 = getelementptr inbounds i32, ptr %117, i64 %339
  %342 = mul i64 %126, %337
  %343 = getelementptr inbounds i64, ptr %128, i64 %342
  %344 = getelementptr inbounds i32, ptr %128, i64 %342
  %345 = mul i64 %144, %337
  %346 = getelementptr inbounds i64, ptr %146, i64 %345
  %347 = getelementptr inbounds i32, ptr %146, i64 %345
  %348 = mul i64 %155, %337
  %349 = getelementptr inbounds i64, ptr %157, i64 %348
  %350 = getelementptr inbounds i32, ptr %157, i64 %348
  %351 = mul i64 %175, %337
  %352 = getelementptr inbounds i64, ptr %177, i64 %351
  %353 = getelementptr inbounds i32, ptr %177, i64 %351
  %354 = mul i64 %186, %337
  %355 = getelementptr inbounds i64, ptr %188, i64 %354
  %356 = getelementptr inbounds i32, ptr %188, i64 %354
  %357 = mul i64 %195, %337
  %358 = mul i64 %202, %337
  %359 = mul i64 %233, %337
  %360 = mul i64 %239, %337
  %361 = mul i64 %265, %337
  %362 = getelementptr float, ptr %272, i64 %361
  %363 = mul i64 %276, %337
  %364 = mul nuw i64 %337, %288
  %365 = mul i64 %299, %337
  br label %412

366:                                              ; preds = %430, %99
  %367 = phi float [ 0.000000e+00, %99 ], [ %431, %430 ]
  %368 = getelementptr inbounds i8, ptr %0, i64 880
  %369 = getelementptr inbounds i8, ptr %0, i64 888
  %370 = load i64, ptr %369, align 8, !tbaa !23
  %371 = mul i64 %370, %48
  %372 = getelementptr inbounds i8, ptr %0, i64 896
  %373 = load i64, ptr %372, align 8, !tbaa !23
  %374 = mul i64 %373, %46
  %375 = add i64 %374, %371
  %376 = getelementptr inbounds i8, ptr %0, i64 904
  %377 = load i64, ptr %376, align 8, !tbaa !23
  %378 = mul i64 %377, %42
  %379 = add i64 %375, %378
  %380 = getelementptr inbounds i8, ptr %0, i64 912
  %381 = load i64, ptr %380, align 8, !tbaa !23
  %382 = mul i64 %381, %38
  %383 = add i64 %379, %382
  %384 = load i64, ptr %368, align 8, !tbaa !70
  %385 = getelementptr inbounds i8, ptr %0, i64 920
  %386 = load i32, ptr %385, align 8, !tbaa !72
  switch i32 %386, label %392 [
    i32 0, label %387
    i32 2, label %390
  ]

387:                                              ; preds = %366
  %388 = inttoptr i64 %384 to ptr
  %389 = getelementptr inbounds float, ptr %388, i64 %383
  store float %367, ptr %389, align 4, !tbaa !43
  br label %877

390:                                              ; preds = %366
  %391 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %367) #5, !srcloc !59
  br label %408

392:                                              ; preds = %366
  %393 = bitcast float %367 to i32
  %394 = tail call float @llvm.fabs.f32(float %367)
  %395 = bitcast float %394 to i32
  %396 = icmp ugt i32 %395, 2139095040
  br i1 %396, label %397, label %401

397:                                              ; preds = %392
  %398 = lshr i32 %393, 16
  %399 = trunc nuw i32 %398 to i16
  %400 = or i16 %399, 64
  br label %408

401:                                              ; preds = %392
  %402 = add i32 %393, 32767
  %403 = lshr i32 %393, 16
  %404 = and i32 %403, 1
  %405 = add i32 %402, %404
  %406 = lshr i32 %405, 16
  %407 = trunc nuw i32 %406 to i16
  br label %408

408:                                              ; preds = %401, %397, %390
  %409 = phi i16 [ %391, %390 ], [ %400, %397 ], [ %407, %401 ]
  %410 = inttoptr i64 %384 to ptr
  %411 = getelementptr inbounds i16, ptr %410, i64 %383
  store i16 %409, ptr %411, align 2, !tbaa !48
  br label %877

412:                                              ; preds = %338, %434
  %413 = phi float [ %336, %338 ], [ %435, %434 ]
  %414 = phi i64 [ %56, %338 ], [ %436, %434 ]
  br i1 %107, label %415, label %434

415:                                              ; preds = %412
  %416 = trunc nuw i64 %414 to i32
  %417 = and i64 %414, 4294967295
  %418 = mul i64 %197, %417
  %419 = add i64 %418, %357
  %420 = mul i64 %204, %417
  %421 = add i64 %420, %358
  %422 = mul i64 %235, %417
  %423 = add i64 %422, %359
  %424 = mul i64 %267, %417
  %425 = getelementptr float, ptr %362, i64 %424
  %426 = mul i64 %278, %417
  %427 = add i64 %426, %363
  %428 = add nuw i64 %364, %414
  %429 = mul i64 %428, %118
  br label %438

430:                                              ; preds = %434, %335
  %431 = phi float [ %336, %335 ], [ %435, %434 ]
  %432 = add nuw nsw i64 %337, 1
  %433 = icmp ult i64 %432, %54
  br i1 %433, label %335, label %366, !llvm.loop !73

434:                                              ; preds = %617, %412
  %435 = phi float [ %413, %412 ], [ %618, %617 ]
  %436 = add nuw nsw i64 %414, 1
  %437 = icmp ult i64 %436, %61
  br i1 %437, label %412, label %430, !llvm.loop !74

438:                                              ; preds = %415, %617
  %439 = phi float [ %413, %415 ], [ %618, %617 ]
  %440 = phi i64 [ %63, %415 ], [ %619, %617 ]
  %441 = trunc nuw i64 %440 to i32
  br i1 %111, label %455, label %442

442:                                              ; preds = %438
  br i1 %116, label %443, label %446

443:                                              ; preds = %442
  %444 = load i32, ptr %341, align 4, !tbaa !24
  %445 = sext i32 %444 to i64
  br label %448

446:                                              ; preds = %442
  %447 = load i64, ptr %340, align 8, !tbaa !23
  br label %448

448:                                              ; preds = %446, %443
  %449 = phi i64 [ %445, %443 ], [ %447, %446 ]
  %450 = icmp slt i64 %449, 1
  %451 = icmp slt i64 %449, %118
  %452 = trunc i64 %449 to i32
  %453 = select i1 %451, i32 %452, i32 %108
  %454 = select i1 %450, i32 0, i32 %453
  br label %455

455:                                              ; preds = %438, %448
  %456 = phi i32 [ %454, %448 ], [ %108, %438 ]
  %457 = icmp ule i32 %456, %441
  %458 = select i1 %457, i1 true, i1 %122
  %459 = select i1 %457, i64 0, i64 %129
  br i1 %458, label %474, label %460

460:                                              ; preds = %455
  br i1 %127, label %461, label %464

461:                                              ; preds = %460
  %462 = load i32, ptr %344, align 4, !tbaa !24
  %463 = sext i32 %462 to i64
  br label %466

464:                                              ; preds = %460
  %465 = load i64, ptr %343, align 8, !tbaa !23
  br label %466

466:                                              ; preds = %464, %461
  %467 = phi i64 [ %463, %461 ], [ %465, %464 ]
  %468 = icmp slt i64 %467, %129
  %469 = trunc i64 %467 to i32
  %470 = select i1 %468, i32 %469, i32 %119
  %471 = zext i32 %470 to i64
  %472 = icmp sgt i64 %467, 0
  %473 = select i1 %472, i64 %471, i64 0
  br label %474

474:                                              ; preds = %455, %466
  %475 = phi i64 [ %459, %455 ], [ %473, %466 ]
  br i1 %133, label %517, label %476

476:                                              ; preds = %474
  %477 = and i64 %440, 4294967295
  br i1 %136, label %512, label %478

478:                                              ; preds = %476
  br i1 %140, label %492, label %479

479:                                              ; preds = %478
  br i1 %145, label %480, label %483

480:                                              ; preds = %479
  %481 = load i32, ptr %347, align 4, !tbaa !24
  %482 = sext i32 %481 to i64
  br label %485

483:                                              ; preds = %479
  %484 = load i64, ptr %346, align 8, !tbaa !23
  br label %485

485:                                              ; preds = %483, %480
  %486 = phi i64 [ %482, %480 ], [ %484, %483 ]
  %487 = icmp slt i64 %486, 1
  %488 = icmp slt i64 %486, %118
  %489 = trunc i64 %486 to i32
  %490 = select i1 %488, i32 %489, i32 %108
  %491 = select i1 %487, i32 0, i32 %490
  br label %492

492:                                              ; preds = %478, %485
  %493 = phi i32 [ %491, %485 ], [ %149, %478 ]
  %494 = zext i32 %493 to i64
  br i1 %151, label %508, label %495

495:                                              ; preds = %492
  br i1 %156, label %496, label %499

496:                                              ; preds = %495
  %497 = load i32, ptr %350, align 4, !tbaa !24
  %498 = sext i32 %497 to i64
  br label %501

499:                                              ; preds = %495
  %500 = load i64, ptr %349, align 8, !tbaa !23
  br label %501

501:                                              ; preds = %499, %496
  %502 = phi i64 [ %498, %496 ], [ %500, %499 ]
  %503 = icmp slt i64 %502, 1
  %504 = icmp slt i64 %502, %129
  %505 = trunc i64 %502 to i32
  %506 = select i1 %504, i32 %505, i32 %119
  %507 = select i1 %503, i32 0, i32 %506
  br label %508

508:                                              ; preds = %492, %501
  %509 = phi i32 [ %507, %501 ], [ %160, %492 ]
  %510 = zext i32 %509 to i64
  %511 = sub nsw i64 %510, %494
  br label %512

512:                                              ; preds = %476, %508
  %513 = phi i64 [ %511, %508 ], [ 0, %476 ]
  %514 = add nuw nsw i64 %477, 1
  %515 = add nsw i64 %514, %513
  %516 = sub i64 %515, %162
  br label %517

517:                                              ; preds = %512, %474
  %518 = phi i64 [ %516, %512 ], [ 0, %474 ]
  %519 = and i64 %440, 4294967295
  br i1 %165, label %560, label %520

520:                                              ; preds = %517
  br i1 %168, label %555, label %521

521:                                              ; preds = %520
  br i1 %171, label %535, label %522

522:                                              ; preds = %521
  br i1 %176, label %523, label %526

523:                                              ; preds = %522
  %524 = load i32, ptr %353, align 4, !tbaa !24
  %525 = sext i32 %524 to i64
  br label %528

526:                                              ; preds = %522
  %527 = load i64, ptr %352, align 8, !tbaa !23
  br label %528

528:                                              ; preds = %526, %523
  %529 = phi i64 [ %525, %523 ], [ %527, %526 ]
  %530 = icmp slt i64 %529, 1
  %531 = icmp slt i64 %529, %118
  %532 = trunc i64 %529 to i32
  %533 = select i1 %531, i32 %532, i32 %108
  %534 = select i1 %530, i32 0, i32 %533
  br label %535

535:                                              ; preds = %521, %528
  %536 = phi i32 [ %534, %528 ], [ %180, %521 ]
  %537 = zext i32 %536 to i64
  br i1 %182, label %551, label %538

538:                                              ; preds = %535
  br i1 %187, label %539, label %542

539:                                              ; preds = %538
  %540 = load i32, ptr %356, align 4, !tbaa !24
  %541 = sext i32 %540 to i64
  br label %544

542:                                              ; preds = %538
  %543 = load i64, ptr %355, align 8, !tbaa !23
  br label %544

544:                                              ; preds = %542, %539
  %545 = phi i64 [ %541, %539 ], [ %543, %542 ]
  %546 = icmp slt i64 %545, 1
  %547 = icmp slt i64 %545, %129
  %548 = trunc i64 %545 to i32
  %549 = select i1 %547, i32 %548, i32 %119
  %550 = select i1 %546, i32 0, i32 %549
  br label %551

551:                                              ; preds = %535, %544
  %552 = phi i32 [ %550, %544 ], [ %191, %535 ]
  %553 = zext i32 %552 to i64
  %554 = sub nsw i64 %553, %537
  br label %555

555:                                              ; preds = %520, %551
  %556 = phi i64 [ %554, %551 ], [ 0, %520 ]
  %557 = add nuw nsw i64 %519, 1
  %558 = add nsw i64 %557, %556
  %559 = add i64 %558, %193
  br label %560

560:                                              ; preds = %517, %555
  %561 = phi i64 [ %559, %555 ], [ %475, %517 ]
  %562 = tail call i64 @llvm.smin.i64(i64 %561, i64 %475)
  %563 = mul i64 %199, %519
  %564 = add i64 %419, %563
  %565 = mul i64 %206, %519
  %566 = add i64 %421, %565
  br i1 %209, label %567, label %578

567:                                              ; preds = %612, %560
  %568 = phi float [ 0.000000e+00, %560 ], [ %614, %612 ]
  br i1 %228, label %569, label %617

569:                                              ; preds = %567
  %570 = mul i64 %237, %519
  %571 = add i64 %423, %570
  %572 = mul i64 %269, %519
  %573 = getelementptr float, ptr %425, i64 %572
  %574 = mul i64 %280, %519
  %575 = add i64 %427, %574
  %576 = add i64 %429, %440
  %577 = mul i64 %576, %290
  br label %621

578:                                              ; preds = %560, %612
  %579 = phi float [ %614, %612 ], [ 0.000000e+00, %560 ]
  %580 = phi i32 [ %615, %612 ], [ 0, %560 ]
  %581 = zext i32 %580 to i64
  %582 = mul i64 %213, %581
  %583 = add i64 %582, %564
  br i1 %216, label %584, label %587

584:                                              ; preds = %578
  %585 = getelementptr inbounds float, ptr %217, i64 %583
  %586 = load float, ptr %585, align 4, !tbaa !43
  br label %596

587:                                              ; preds = %578
  %588 = getelementptr inbounds i16, ptr %217, i64 %583
  %589 = load i16, ptr %588, align 2, !tbaa !48
  br i1 %218, label %590, label %592

590:                                              ; preds = %587
  %591 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %589) #5, !srcloc !50
  br label %596

592:                                              ; preds = %587
  %593 = zext i16 %589 to i32
  %594 = shl nuw i32 %593, 16
  %595 = bitcast i32 %594 to float
  br label %596

596:                                              ; preds = %584, %590, %592
  %597 = phi float [ %586, %584 ], [ %591, %590 ], [ %595, %592 ]
  %598 = mul i64 %222, %581
  %599 = add i64 %566, %598
  br i1 %225, label %600, label %603

600:                                              ; preds = %596
  %601 = getelementptr inbounds float, ptr %226, i64 %599
  %602 = load float, ptr %601, align 4, !tbaa !43
  br label %612

603:                                              ; preds = %596
  %604 = getelementptr inbounds i16, ptr %226, i64 %599
  %605 = load i16, ptr %604, align 2, !tbaa !48
  br i1 %227, label %606, label %608

606:                                              ; preds = %603
  %607 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %605) #5, !srcloc !50
  br label %612

608:                                              ; preds = %603
  %609 = zext i16 %605 to i32
  %610 = shl nuw i32 %609, 16
  %611 = bitcast i32 %610 to float
  br label %612

612:                                              ; preds = %600, %606, %608
  %613 = phi float [ %602, %600 ], [ %607, %606 ], [ %611, %608 ]
  %614 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %597, float %613, float %579) #5, !srcloc !51
  %615 = add nuw i32 %580, 1
  %616 = icmp eq i32 %615, %208
  br i1 %616, label %567, label %578, !llvm.loop !52

617:                                              ; preds = %873, %567
  %618 = phi float [ %439, %567 ], [ %874, %873 ]
  %619 = add nuw nsw i64 %440, 1
  %620 = icmp ult i64 %619, %68
  br i1 %620, label %438, label %434, !llvm.loop !75

621:                                              ; preds = %569, %873
  %622 = phi float [ %439, %569 ], [ %874, %873 ]
  %623 = phi i64 [ %70, %569 ], [ %875, %873 ]
  %624 = icmp sle i64 %518, %623
  %625 = icmp sgt i64 %562, %623
  %626 = select i1 %624, i1 %625, i1 false
  br i1 %626, label %627, label %873

627:                                              ; preds = %621
  %628 = udiv i32 %230, %232
  %629 = udiv i32 %416, %628
  %630 = zext i32 %629 to i64
  %631 = mul i64 %241, %630
  %632 = add i64 %631, %360
  %633 = and i64 %623, 4294967295
  %634 = mul i64 %243, %633
  %635 = add i64 %632, %634
  br i1 %246, label %636, label %640

636:                                              ; preds = %674, %627
  %637 = phi float [ 0.000000e+00, %627 ], [ %676, %674 ]
  %638 = load float, ptr %573, align 4, !tbaa !43
  %639 = fcmp oeq float %638, 0xFFF0000000000000
  br i1 %639, label %704, label %679

640:                                              ; preds = %627, %674
  %641 = phi float [ %676, %674 ], [ 0.000000e+00, %627 ]
  %642 = phi i32 [ %677, %674 ], [ 0, %627 ]
  %643 = zext i32 %642 to i64
  %644 = mul i64 %249, %643
  %645 = add i64 %571, %644
  br i1 %252, label %646, label %649

646:                                              ; preds = %640
  %647 = getelementptr inbounds float, ptr %253, i64 %645
  %648 = load float, ptr %647, align 4, !tbaa !43
  br label %658

649:                                              ; preds = %640
  %650 = getelementptr inbounds i16, ptr %253, i64 %645
  %651 = load i16, ptr %650, align 2, !tbaa !48
  br i1 %254, label %652, label %654

652:                                              ; preds = %649
  %653 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %651) #5, !srcloc !50
  br label %658

654:                                              ; preds = %649
  %655 = zext i16 %651 to i32
  %656 = shl nuw i32 %655, 16
  %657 = bitcast i32 %656 to float
  br label %658

658:                                              ; preds = %646, %652, %654
  %659 = phi float [ %648, %646 ], [ %653, %652 ], [ %657, %654 ]
  %660 = mul i64 %258, %643
  %661 = add i64 %635, %660
  br i1 %261, label %662, label %665

662:                                              ; preds = %658
  %663 = getelementptr inbounds float, ptr %262, i64 %661
  %664 = load float, ptr %663, align 4, !tbaa !43
  br label %674

665:                                              ; preds = %658
  %666 = getelementptr inbounds i16, ptr %262, i64 %661
  %667 = load i16, ptr %666, align 2, !tbaa !48
  br i1 %263, label %668, label %670

668:                                              ; preds = %665
  %669 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %667) #5, !srcloc !50
  br label %674

670:                                              ; preds = %665
  %671 = zext i16 %667 to i32
  %672 = shl nuw i32 %671, 16
  %673 = bitcast i32 %672 to float
  br label %674

674:                                              ; preds = %662, %668, %670
  %675 = phi float [ %664, %662 ], [ %669, %668 ], [ %673, %670 ]
  %676 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %659, float %675, float %641) #5, !srcloc !51
  %677 = add nuw i32 %642, 1
  %678 = icmp eq i32 %677, %245
  br i1 %678, label %636, label %640, !llvm.loop !54

679:                                              ; preds = %636
  %680 = fmul float %84, %637
  br i1 %274, label %699, label %681

681:                                              ; preds = %679
  %682 = mul i64 %282, %633
  %683 = add i64 %575, %682
  br i1 %285, label %684, label %687

684:                                              ; preds = %681
  %685 = getelementptr inbounds float, ptr %286, i64 %683
  %686 = load float, ptr %685, align 4, !tbaa !43
  br label %696

687:                                              ; preds = %681
  %688 = getelementptr inbounds i16, ptr %286, i64 %683
  %689 = load i16, ptr %688, align 2, !tbaa !48
  br i1 %287, label %690, label %692

690:                                              ; preds = %687
  %691 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %689) #5, !srcloc !50
  br label %696

692:                                              ; preds = %687
  %693 = zext i16 %689 to i32
  %694 = shl nuw i32 %693, 16
  %695 = bitcast i32 %694 to float
  br label %696

696:                                              ; preds = %684, %690, %692
  %697 = phi float [ %686, %684 ], [ %691, %690 ], [ %695, %692 ]
  %698 = fadd float %680, %697
  br label %699

699:                                              ; preds = %696, %679
  %700 = phi float [ %698, %696 ], [ %680, %679 ]
  %701 = fsub float %700, %638
  %702 = fmul float %701, 0x3FF7154760000000
  %703 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %702) #5, !srcloc !55
  br label %704

704:                                              ; preds = %636, %699
  %705 = phi float [ %703, %699 ], [ 0.000000e+00, %636 ]
  br i1 %313, label %814, label %706

706:                                              ; preds = %704
  %707 = add i64 %623, %100
  %708 = add i64 %707, %577
  %709 = lshr i64 %708, 2
  %710 = lshr i64 %708, 34
  %711 = and i64 %709, 4294967295
  %712 = mul nuw i64 %711, 3528531795
  %713 = xor i64 %712, %103
  %714 = lshr i64 %713, 32
  %715 = xor i64 %317, %710
  %716 = mul nuw i64 %715, 3528531795
  %717 = mul nuw i64 %714, 3449720151
  %718 = lshr i64 %717, 32
  %719 = lshr i64 %716, 32
  %720 = xor i64 %719, %316
  %721 = xor i64 %720, %712
  %722 = xor i64 %320, %718
  %723 = mul nuw i64 %722, 3528531795
  %724 = and i64 %721, 4294967295
  %725 = mul nuw i64 %724, 3449720151
  %726 = lshr i64 %725, 32
  %727 = xor i64 %726, %318
  %728 = xor i64 %727, %717
  %729 = lshr i64 %723, 32
  %730 = xor i64 %729, %319
  %731 = xor i64 %730, %716
  %732 = and i64 %728, 4294967295
  %733 = mul nuw i64 %732, 3528531795
  %734 = and i64 %731, 4294967295
  %735 = mul nuw i64 %734, 3449720151
  %736 = lshr i64 %735, 32
  %737 = xor i64 %736, %321
  %738 = xor i64 %737, %725
  %739 = lshr i64 %733, 32
  %740 = xor i64 %739, %322
  %741 = xor i64 %740, %723
  %742 = and i64 %738, 4294967295
  %743 = mul nuw i64 %742, 3528531795
  %744 = and i64 %741, 4294967295
  %745 = mul nuw i64 %744, 3449720151
  %746 = lshr i64 %745, 32
  %747 = xor i64 %746, %323
  %748 = xor i64 %747, %735
  %749 = lshr i64 %743, 32
  %750 = xor i64 %749, %324
  %751 = xor i64 %750, %733
  %752 = and i64 %748, 4294967295
  %753 = mul nuw i64 %752, 3528531795
  %754 = and i64 %751, 4294967295
  %755 = mul nuw i64 %754, 3449720151
  %756 = lshr i64 %755, 32
  %757 = xor i64 %756, %325
  %758 = xor i64 %757, %745
  %759 = lshr i64 %753, 32
  %760 = xor i64 %759, %326
  %761 = xor i64 %760, %743
  %762 = and i64 %758, 4294967295
  %763 = mul nuw i64 %762, 3528531795
  %764 = and i64 %761, 4294967295
  %765 = mul nuw i64 %764, 3449720151
  %766 = lshr i64 %765, 32
  %767 = xor i64 %766, %327
  %768 = xor i64 %767, %755
  %769 = lshr i64 %763, 32
  %770 = xor i64 %769, %328
  %771 = xor i64 %770, %753
  %772 = and i64 %768, 4294967295
  %773 = mul nuw i64 %772, 3528531795
  %774 = and i64 %771, 4294967295
  %775 = mul nuw i64 %774, 3449720151
  %776 = lshr i64 %775, 32
  %777 = xor i64 %776, %329
  %778 = xor i64 %777, %765
  %779 = lshr i64 %773, 32
  %780 = xor i64 %779, %330
  %781 = xor i64 %780, %763
  %782 = and i64 %778, 4294967295
  %783 = mul nuw i64 %782, 3528531795
  %784 = and i64 %781, 4294967295
  %785 = mul nuw i64 %784, 3449720151
  %786 = lshr i64 %785, 32
  %787 = xor i64 %786, %331
  %788 = xor i64 %787, %775
  %789 = lshr i64 %783, 32
  %790 = xor i64 %789, %332
  %791 = xor i64 %790, %773
  %792 = and i64 %788, 4294967295
  %793 = mul nuw i64 %792, 3528531795
  %794 = and i64 %791, 4294967295
  %795 = mul nuw i64 %794, 3449720151
  %796 = lshr i64 %795, 32
  %797 = xor i64 %796, %785
  %798 = trunc i64 %797 to i32
  %799 = xor i32 %333, %798
  %800 = and i64 %708, 3
  switch i64 %800, label %808 [
    i64 0, label %811
    i64 1, label %801
    i64 2, label %803
    i64 3, label %809
  ]

801:                                              ; preds = %706
  %802 = trunc i64 %795 to i32
  br label %811

803:                                              ; preds = %706
  %804 = lshr i64 %793, 32
  %805 = xor i64 %783, %804
  %806 = trunc i64 %805 to i32
  %807 = xor i32 %334, %806
  br label %811

808:                                              ; preds = %706
  unreachable

809:                                              ; preds = %706
  %810 = trunc i64 %793 to i32
  br label %811

811:                                              ; preds = %706, %809, %803, %801
  %812 = phi i32 [ %810, %809 ], [ %807, %803 ], [ %802, %801 ], [ %799, %706 ]
  %813 = icmp uge i32 %812, %101
  br label %814

814:                                              ; preds = %704, %811
  %815 = phi i1 [ %813, %811 ], [ %314, %704 ]
  %816 = select i1 %815, float %102, float 0.000000e+00
  %817 = udiv i32 %230, %297
  %818 = udiv i32 %416, %817
  %819 = zext i32 %818 to i64
  %820 = mul i64 %301, %819
  %821 = add i64 %820, %365
  %822 = mul i64 %303, %633
  %823 = add i64 %821, %822
  %824 = fcmp oeq float %816, 0.000000e+00
  br i1 %824, label %868, label %825

825:                                              ; preds = %814
  br i1 %209, label %865, label %826

826:                                              ; preds = %825, %860
  %827 = phi float [ %862, %860 ], [ 0.000000e+00, %825 ]
  %828 = phi i32 [ %863, %860 ], [ 0, %825 ]
  %829 = zext i32 %828 to i64
  %830 = mul i64 %213, %829
  %831 = add i64 %830, %564
  br i1 %216, label %832, label %835

832:                                              ; preds = %826
  %833 = getelementptr inbounds float, ptr %217, i64 %831
  %834 = load float, ptr %833, align 4, !tbaa !43
  br label %844

835:                                              ; preds = %826
  %836 = getelementptr inbounds i16, ptr %217, i64 %831
  %837 = load i16, ptr %836, align 2, !tbaa !48
  br i1 %218, label %838, label %840

838:                                              ; preds = %835
  %839 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %837) #5, !srcloc !50
  br label %844

840:                                              ; preds = %835
  %841 = zext i16 %837 to i32
  %842 = shl nuw i32 %841, 16
  %843 = bitcast i32 %842 to float
  br label %844

844:                                              ; preds = %832, %838, %840
  %845 = phi float [ %834, %832 ], [ %839, %838 ], [ %843, %840 ]
  %846 = mul i64 %307, %829
  %847 = add i64 %823, %846
  br i1 %310, label %848, label %851

848:                                              ; preds = %844
  %849 = getelementptr inbounds float, ptr %311, i64 %847
  %850 = load float, ptr %849, align 4, !tbaa !43
  br label %860

851:                                              ; preds = %844
  %852 = getelementptr inbounds i16, ptr %311, i64 %847
  %853 = load i16, ptr %852, align 2, !tbaa !48
  br i1 %312, label %854, label %856

854:                                              ; preds = %851
  %855 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %853) #5, !srcloc !50
  br label %860

856:                                              ; preds = %851
  %857 = zext i16 %853 to i32
  %858 = shl nuw i32 %857, 16
  %859 = bitcast i32 %858 to float
  br label %860

860:                                              ; preds = %848, %854, %856
  %861 = phi float [ %850, %848 ], [ %855, %854 ], [ %859, %856 ]
  %862 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %845, float %861, float %827) #5, !srcloc !51
  %863 = add nuw i32 %828, 1
  %864 = icmp eq i32 %863, %208
  br i1 %864, label %865, label %826, !llvm.loop !52

865:                                              ; preds = %860, %825
  %866 = phi float [ 0.000000e+00, %825 ], [ %862, %860 ]
  %867 = fmul float %816, %866
  br label %868

868:                                              ; preds = %814, %865
  %869 = phi float [ %867, %865 ], [ 0.000000e+00, %814 ]
  %870 = fsub float %869, %568
  %871 = fmul float %705, %870
  %872 = fadd float %622, %871
  br label %873

873:                                              ; preds = %621, %868
  %874 = phi float [ %622, %621 ], [ %872, %868 ]
  %875 = add nuw nsw i64 %623, 1
  %876 = icmp ult i64 %875, %75
  br i1 %876, label %621, label %617, !llvm.loop !76

877:                                              ; preds = %408, %387, %17, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_sdpa_backward_dsink_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_sdpa_backward_sink_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %3 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = getelementptr inbounds i8, ptr %0, i64 328
  %5 = load i32, ptr %4, align 8, !tbaa !21
  %6 = icmp ult i32 %3, %5
  %7 = getelementptr inbounds i8, ptr %0, i64 968
  %8 = load i64, ptr %7, align 8
  %9 = icmp ne i64 %8, 0
  %10 = select i1 %6, i1 %9, i1 false
  br i1 %10, label %11, label %233

11:                                               ; preds = %1
  %12 = zext nneg i32 %3 to i64
  %13 = getelementptr inbounds i8, ptr %0, i64 976
  %14 = load i64, ptr %13, align 8, !tbaa !77
  %15 = mul i64 %14, %12
  %16 = getelementptr inbounds i8, ptr %0, i64 952
  %17 = load i64, ptr %16, align 8, !tbaa !79
  %18 = icmp eq i64 %17, 0
  br i1 %18, label %23, label %19

19:                                               ; preds = %11
  %20 = getelementptr inbounds i8, ptr %0, i64 32
  %21 = load i64, ptr %20, align 8, !tbaa !23
  %22 = icmp eq i64 %21, 0
  br i1 %22, label %23, label %28

23:                                               ; preds = %19, %11
  %24 = icmp eq i32 %2, 0
  br i1 %24, label %25, label %233

25:                                               ; preds = %23
  %26 = inttoptr i64 %8 to ptr
  %27 = getelementptr inbounds float, ptr %26, i64 %15
  store float 0.000000e+00, ptr %27, align 4, !tbaa !43
  br label %233

28:                                               ; preds = %19
  %29 = inttoptr i64 %17 to ptr
  %30 = getelementptr inbounds i8, ptr %0, i64 960
  %31 = load i64, ptr %30, align 8, !tbaa !80
  %32 = mul i64 %31, %12
  %33 = getelementptr inbounds float, ptr %29, i64 %32
  %34 = load float, ptr %33, align 4, !tbaa !43
  %35 = getelementptr inbounds i8, ptr %0, i64 928
  %36 = load i32, ptr %35, align 8, !tbaa !81
  %37 = zext i32 %36 to i64
  %38 = getelementptr inbounds i8, ptr %0, i64 340
  %39 = load i32, ptr %38, align 4, !tbaa !13
  %40 = zext i32 %39 to i64
  %41 = mul nuw i64 %40, %37
  %42 = zext nneg i32 %2 to i64
  %43 = icmp ugt i64 %41, %42
  br i1 %43, label %44, label %89

44:                                               ; preds = %28
  %45 = getelementptr inbounds i8, ptr %0, i64 184
  %46 = load i64, ptr %45, align 8, !tbaa !23
  %47 = getelementptr inbounds i8, ptr %0, i64 192
  %48 = load i64, ptr %47, align 8, !tbaa !23
  %49 = mul i64 %48, %12
  %50 = getelementptr inbounds i8, ptr %0, i64 200
  %51 = load i64, ptr %50, align 8, !tbaa !23
  %52 = inttoptr i64 %21 to ptr
  %53 = getelementptr float, ptr %52, i64 %49
  %54 = getelementptr inbounds i8, ptr %0, i64 704
  %55 = load i64, ptr %54, align 8
  %56 = getelementptr inbounds i8, ptr %0, i64 712
  %57 = load i64, ptr %56, align 8
  %58 = mul i64 %57, %12
  %59 = getelementptr inbounds i8, ptr %0, i64 720
  %60 = load i64, ptr %59, align 8
  %61 = getelementptr inbounds i8, ptr %0, i64 152
  %62 = load i64, ptr %61, align 8
  %63 = getelementptr inbounds i8, ptr %0, i64 160
  %64 = load i64, ptr %63, align 8
  %65 = mul i64 %64, %12
  %66 = getelementptr inbounds i8, ptr %0, i64 168
  %67 = load i64, ptr %66, align 8
  %68 = getelementptr inbounds i8, ptr %0, i64 352
  %69 = load i32, ptr %68, align 8
  %70 = icmp eq i32 %69, 0
  %71 = getelementptr inbounds i8, ptr %0, i64 600
  %72 = load i64, ptr %71, align 8
  %73 = getelementptr inbounds i8, ptr %0, i64 728
  %74 = load i64, ptr %73, align 8
  %75 = getelementptr inbounds i8, ptr %0, i64 748
  %76 = load i32, ptr %75, align 4
  %77 = icmp eq i32 %76, 0
  %78 = inttoptr i64 %72 to ptr
  %79 = icmp eq i32 %76, 2
  %80 = getelementptr inbounds i8, ptr %0, i64 24
  %81 = load i64, ptr %80, align 8
  %82 = getelementptr inbounds i8, ptr %0, i64 176
  %83 = load i64, ptr %82, align 8
  %84 = getelementptr inbounds i8, ptr %0, i64 368
  %85 = load i32, ptr %84, align 8
  %86 = icmp eq i32 %85, 0
  %87 = inttoptr i64 %81 to ptr
  %88 = icmp eq i32 %85, 2
  br label %93

89:                                               ; preds = %162, %28
  %90 = phi float [ 0.000000e+00, %28 ], [ %163, %162 ]
  %91 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %42
  store float %90, ptr %91, align 4, !tbaa !43
  tail call void @llvm.nvvm.barrier0()
  %92 = icmp ult i32 %2, 64
  br i1 %92, label %166, label %173

93:                                               ; preds = %44, %162
  %94 = phi float [ 0.000000e+00, %44 ], [ %163, %162 ]
  %95 = phi i64 [ %42, %44 ], [ %164, %162 ]
  %96 = freeze i64 %95
  %97 = freeze i64 %40
  %98 = udiv i64 %96, %97
  %99 = mul i64 %98, %97
  %100 = sub i64 %96, %99
  %101 = mul i64 %46, %98
  %102 = mul i64 %51, %100
  %103 = getelementptr float, ptr %53, i64 %101
  %104 = getelementptr float, ptr %103, i64 %102
  %105 = load float, ptr %104, align 4, !tbaa !43
  %106 = fcmp oeq float %105, 0xFFF0000000000000
  br i1 %106, label %162, label %107

107:                                              ; preds = %93
  %108 = mul i64 %55, %98
  %109 = add i64 %58, %108
  %110 = mul i64 %60, %100
  %111 = add i64 %109, %110
  %112 = mul i64 %62, %98
  %113 = add i64 %65, %112
  %114 = mul i64 %67, %100
  %115 = add i64 %113, %114
  br i1 %70, label %155, label %116

116:                                              ; preds = %107, %150
  %117 = phi float [ %152, %150 ], [ 0.000000e+00, %107 ]
  %118 = phi i32 [ %153, %150 ], [ 0, %107 ]
  %119 = zext i32 %118 to i64
  %120 = mul i64 %74, %119
  %121 = add i64 %111, %120
  br i1 %77, label %122, label %125

122:                                              ; preds = %116
  %123 = getelementptr inbounds float, ptr %78, i64 %121
  %124 = load float, ptr %123, align 4, !tbaa !43
  br label %134

125:                                              ; preds = %116
  %126 = getelementptr inbounds i16, ptr %78, i64 %121
  %127 = load i16, ptr %126, align 2, !tbaa !48
  br i1 %79, label %128, label %130

128:                                              ; preds = %125
  %129 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %127) #5, !srcloc !50
  br label %134

130:                                              ; preds = %125
  %131 = zext i16 %127 to i32
  %132 = shl nuw i32 %131, 16
  %133 = bitcast i32 %132 to float
  br label %134

134:                                              ; preds = %122, %128, %130
  %135 = phi float [ %124, %122 ], [ %129, %128 ], [ %133, %130 ]
  %136 = mul i64 %83, %119
  %137 = add i64 %115, %136
  br i1 %86, label %138, label %141

138:                                              ; preds = %134
  %139 = getelementptr inbounds float, ptr %87, i64 %137
  %140 = load float, ptr %139, align 4, !tbaa !43
  br label %150

141:                                              ; preds = %134
  %142 = getelementptr inbounds i16, ptr %87, i64 %137
  %143 = load i16, ptr %142, align 2, !tbaa !48
  br i1 %88, label %144, label %146

144:                                              ; preds = %141
  %145 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %143) #5, !srcloc !50
  br label %150

146:                                              ; preds = %141
  %147 = zext i16 %143 to i32
  %148 = shl nuw i32 %147, 16
  %149 = bitcast i32 %148 to float
  br label %150

150:                                              ; preds = %138, %144, %146
  %151 = phi float [ %140, %138 ], [ %145, %144 ], [ %149, %146 ]
  %152 = tail call noundef float asm "fma.rn.f32 $0, $1, $2, $0;", "=f,f,f,0"(float %135, float %151, float %117) #5, !srcloc !51
  %153 = add nuw i32 %118, 1
  %154 = icmp eq i32 %153, %69
  br i1 %154, label %155, label %116, !llvm.loop !52

155:                                              ; preds = %150, %107
  %156 = phi float [ 0.000000e+00, %107 ], [ %152, %150 ]
  %157 = fsub float %34, %105
  %158 = fmul float %157, 0x3FF7154760000000
  %159 = tail call noundef float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %158) #5, !srcloc !55
  %160 = fmul float %156, %159
  %161 = fadd float %94, %160
  br label %162

162:                                              ; preds = %93, %155
  %163 = phi float [ %161, %155 ], [ %94, %93 ]
  %164 = add nuw i64 %95, 128
  %165 = icmp ult i64 %164, %41
  br i1 %165, label %93, label %89, !llvm.loop !82

166:                                              ; preds = %89
  %167 = or disjoint i32 %2, 64
  %168 = zext nneg i32 %167 to i64
  %169 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %168
  %170 = load float, ptr %169, align 4, !tbaa !43
  %171 = load float, ptr %91, align 4, !tbaa !43
  %172 = fadd float %170, %171
  store float %172, ptr %91, align 4, !tbaa !43
  br label %173

173:                                              ; preds = %166, %89
  tail call void @llvm.nvvm.barrier0()
  %174 = icmp ult i32 %2, 32
  br i1 %174, label %175, label %182

175:                                              ; preds = %173
  %176 = or disjoint i32 %2, 32
  %177 = zext nneg i32 %176 to i64
  %178 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %177
  %179 = load float, ptr %178, align 4, !tbaa !43
  %180 = load float, ptr %91, align 4, !tbaa !43
  %181 = fadd float %179, %180
  store float %181, ptr %91, align 4, !tbaa !43
  br label %182

182:                                              ; preds = %175, %173
  tail call void @llvm.nvvm.barrier0()
  %183 = icmp ult i32 %2, 16
  br i1 %183, label %184, label %191

184:                                              ; preds = %182
  %185 = or disjoint i32 %2, 16
  %186 = zext nneg i32 %185 to i64
  %187 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %186
  %188 = load float, ptr %187, align 4, !tbaa !43
  %189 = load float, ptr %91, align 4, !tbaa !43
  %190 = fadd float %188, %189
  store float %190, ptr %91, align 4, !tbaa !43
  br label %191

191:                                              ; preds = %184, %182
  tail call void @llvm.nvvm.barrier0()
  %192 = icmp ult i32 %2, 8
  br i1 %192, label %193, label %200

193:                                              ; preds = %191
  %194 = or disjoint i32 %2, 8
  %195 = zext nneg i32 %194 to i64
  %196 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %195
  %197 = load float, ptr %196, align 4, !tbaa !43
  %198 = load float, ptr %91, align 4, !tbaa !43
  %199 = fadd float %197, %198
  store float %199, ptr %91, align 4, !tbaa !43
  br label %200

200:                                              ; preds = %193, %191
  tail call void @llvm.nvvm.barrier0()
  %201 = icmp ult i32 %2, 4
  br i1 %201, label %202, label %209

202:                                              ; preds = %200
  %203 = or disjoint i32 %2, 4
  %204 = zext nneg i32 %203 to i64
  %205 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %204
  %206 = load float, ptr %205, align 4, !tbaa !43
  %207 = load float, ptr %91, align 4, !tbaa !43
  %208 = fadd float %206, %207
  store float %208, ptr %91, align 4, !tbaa !43
  br label %209

209:                                              ; preds = %202, %200
  tail call void @llvm.nvvm.barrier0()
  %210 = icmp ult i32 %2, 2
  br i1 %210, label %211, label %218

211:                                              ; preds = %209
  %212 = or disjoint i32 %2, 2
  %213 = zext nneg i32 %212 to i64
  %214 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 0, i64 %213
  %215 = load float, ptr %214, align 4, !tbaa !43
  %216 = load float, ptr %91, align 4, !tbaa !43
  %217 = fadd float %215, %216
  store float %217, ptr %91, align 4, !tbaa !43
  br label %218

218:                                              ; preds = %211, %209
  tail call void @llvm.nvvm.barrier0()
  %219 = icmp eq i32 %2, 0
  br i1 %219, label %220, label %224

220:                                              ; preds = %218
  %221 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), i64 4), align 4, !tbaa !43
  %222 = load float, ptr %91, align 4, !tbaa !43
  %223 = fadd float %221, %222
  store float %223, ptr %91, align 4, !tbaa !43
  br label %224

224:                                              ; preds = %220, %218
  tail call void @llvm.nvvm.barrier0()
  %225 = icmp eq i32 %2, 0
  br i1 %225, label %226, label %233

226:                                              ; preds = %224
  %227 = inttoptr i64 %8 to ptr
  %228 = getelementptr inbounds float, ptr %227, i64 %15
  %229 = getelementptr inbounds i8, ptr %0, i64 984
  %230 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ32nvk_cudnn_sdpa_backward_dsink_v1E7scratch to ptr), align 4, !tbaa !43
  %231 = load float, ptr %229, align 8, !tbaa !83
  %232 = fmul float %230, %231
  store float %232, ptr %228, align 4, !tbaa !43
  br label %233

233:                                              ; preds = %25, %23, %226, %224, %1
  ret void
}

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier0() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() #2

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
!nvvm.annotations = !{!4, !5, !6, !7, !8, !9, !10, !11}
!llvm.ident = !{!12}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!3 = !{i32 7, !"frame-pointer", i32 2}
!4 = !{ptr @nvk_cudnn_sdpa_backward_q, !"kernel", i32 1}
!5 = !{ptr @nvk_cudnn_sdpa_backward_q_bias_v1, !"kernel", i32 1}
!6 = !{ptr @nvk_cudnn_sdpa_backward_k, !"kernel", i32 1}
!7 = !{ptr @nvk_cudnn_sdpa_backward_v, !"kernel", i32 1}
!8 = !{ptr @nvk_cudnn_sdpa_backward_k_bias_v1, !"kernel", i32 1}
!9 = !{ptr @nvk_cudnn_sdpa_backward_v_bias_v1, !"kernel", i32 1}
!10 = !{ptr @nvk_cudnn_sdpa_backward_dbias_v1, !"kernel", i32 1}
!11 = !{ptr @nvk_cudnn_sdpa_backward_dsink_v1, !"kernel", i32 1}
!12 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!13 = !{!14, !18, i64 340}
!14 = !{!"_ZTS29nvk_cudnn_sdpa_forward_params", !15, i64 0, !15, i64 56, !17, i64 280, !15, i64 288, !15, i64 304, !15, i64 320, !18, i64 328, !18, i64 332, !18, i64 336, !18, i64 340, !18, i64 344, !18, i64 348, !18, i64 352, !15, i64 356, !18, i64 372, !19, i64 376, !18, i64 380, !15, i64 384, !20, i64 512}
!15 = !{!"omnipotent char", !16, i64 0}
!16 = !{!"Simple C++ TBAA"}
!17 = !{!"long long", !15, i64 0}
!18 = !{!"int", !15, i64 0}
!19 = !{!"float", !15, i64 0}
!20 = !{!"_ZTS22nvk_cudnn_sdpa_dropout", !17, i64 0, !17, i64 8, !17, i64 16, !15, i64 24, !18, i64 56, !19, i64 60}
!21 = !{!14, !18, i64 328}
!22 = !{!14, !18, i64 332}
!23 = !{!17, !17, i64 0}
!24 = !{!18, !18, i64 0}
!25 = !{!14, !18, i64 344}
!26 = !{!27, !18, i64 56}
!27 = !{!"_ZTS19nvk_cudnn_sdpa_band", !15, i64 0, !17, i64 48, !18, i64 56, !18, i64 60}
!28 = !{!27, !18, i64 60}
!29 = !{!30, !17, i64 0}
!30 = !{!"_ZTS21nvk_cudnn_sdpa_length", !17, i64 0, !17, i64 8, !18, i64 16, !18, i64 20}
!31 = !{!30, !18, i64 20}
!32 = !{!30, !18, i64 16}
!33 = !{!30, !17, i64 8}
!34 = !{!27, !17, i64 48}
!35 = !{!14, !19, i64 376}
!36 = !{!14, !17, i64 280}
!37 = !{i64 344484}
!38 = !{!20, !17, i64 0}
!39 = !{!20, !17, i64 8}
!40 = !{!20, !18, i64 56}
!41 = !{!20, !19, i64 60}
!42 = !{!14, !17, i64 528}
!43 = !{!19, !19, i64 0}
!44 = distinct !{!44, !45}
!45 = !{!"llvm.loop.mustprogress"}
!46 = !{!47, !18, i64 352}
!47 = !{!"_ZTS30nvk_cudnn_sdpa_backward_params", !14, i64 0, !15, i64 576, !15, i64 608, !15, i64 736, !15, i64 752, !15, i64 768}
!48 = !{!49, !49, i64 0}
!49 = !{!"short", !15, i64 0}
!50 = !{i64 340704}
!51 = !{i64 122}
!52 = distinct !{!52, !45}
!53 = !{!14, !18, i64 348}
!54 = distinct !{!54, !45}
!55 = !{i64 343376}
!56 = !{!14, !18, i64 336}
!57 = distinct !{!57, !45}
!58 = distinct !{!58, !45}
!59 = !{i64 341317}
!60 = !{!61, !17, i64 0}
!61 = !{!"_ZTS26nvk_cudnn_sdpa_bias_tensor", !17, i64 0, !15, i64 8, !18, i64 40, !18, i64 44}
!62 = !{!61, !18, i64 40}
!63 = distinct !{!63, !45}
!64 = distinct !{!64, !45}
!65 = distinct !{!65, !45}
!66 = !{!14, !18, i64 352}
!67 = distinct !{!67, !45}
!68 = distinct !{!68, !45}
!69 = distinct !{!69, !45}
!70 = !{!71, !17, i64 880}
!71 = !{!"_ZTS35nvk_cudnn_sdpa_backward_bias_params", !47, i64 0, !61, i64 832, !61, i64 880, !18, i64 928, !15, i64 932, !18, i64 948}
!72 = !{!71, !18, i64 920}
!73 = distinct !{!73, !45}
!74 = distinct !{!74, !45}
!75 = distinct !{!75, !45}
!76 = distinct !{!76, !45}
!77 = !{!78, !17, i64 976}
!78 = !{!"_ZTS35nvk_cudnn_sdpa_backward_sink_params", !71, i64 0, !17, i64 952, !17, i64 960, !17, i64 968, !17, i64 976, !19, i64 984, !18, i64 988}
!79 = !{!78, !17, i64 952}
!80 = !{!78, !17, i64 960}
!81 = !{!71, !18, i64 928}
!82 = distinct !{!82, !45}
!83 = !{!78, !19, i64 984}
