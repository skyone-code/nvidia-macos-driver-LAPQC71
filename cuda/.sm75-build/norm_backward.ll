; ModuleID = 'norm_backward.cu'
source_filename = "norm_backward.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_norm_backward_params = type { [8 x i64], [8 x [5 x i64]], [5 x i32], i32, i32, i32, i32, i32, [8 x i32] }

@_ZZ28nvk_cudnn_norm_backward_dataE7scratch = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ30nvk_cudnn_norm_backward_affineE7scratch = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_norm_backward_data(ptr noundef readonly byval(%struct.nvk_cudnn_norm_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %3 = zext nneg i32 %2 to i64
  %4 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %5 = icmp eq i32 %4, 128
  %6 = getelementptr inbounds i8, ptr %0, i64 40
  %7 = load i64, ptr %6, align 8
  %8 = icmp ne i64 %7, 0
  %9 = select i1 %5, i1 %8, i1 false
  br i1 %9, label %10, label %728

10:                                               ; preds = %1
  %11 = getelementptr inbounds i8, ptr %0, i64 404
  %12 = load i32, ptr %11, align 4, !tbaa !7
  %13 = add i32 %12, -6
  %14 = icmp ult i32 %13, -4
  br i1 %14, label %15, label %18

15:                                               ; preds = %10
  %16 = getelementptr inbounds i8, ptr %0, i64 412
  %17 = load i32, ptr %16, align 4
  br label %104

18:                                               ; preds = %10
  %19 = getelementptr inbounds i8, ptr %0, i64 408
  %20 = load i32, ptr %19, align 8, !tbaa !12
  %21 = icmp eq i32 %20, 0
  %22 = lshr i32 %20, %12
  %23 = icmp ne i32 %22, 0
  %24 = select i1 %21, i1 true, i1 %23
  %25 = getelementptr inbounds i8, ptr %0, i64 412
  %26 = load i32, ptr %25, align 4
  %27 = icmp eq i32 %26, 0
  %28 = select i1 %24, i1 true, i1 %27
  %29 = getelementptr inbounds i8, ptr %0, i64 416
  %30 = load i32, ptr %29, align 8
  %31 = icmp eq i32 %30, 0
  %32 = select i1 %28, i1 true, i1 %31
  br i1 %32, label %104, label %33

33:                                               ; preds = %18
  %34 = getelementptr inbounds i8, ptr %0, i64 420
  %35 = load i32, ptr %34, align 4, !tbaa !13
  %36 = icmp ugt i32 %35, 1
  %37 = load i64, ptr %0, align 8
  %38 = icmp eq i64 %37, 0
  %39 = select i1 %36, i1 true, i1 %38
  %40 = getelementptr inbounds i8, ptr %0, i64 8
  %41 = load i64, ptr %40, align 8
  %42 = icmp eq i64 %41, 0
  %43 = select i1 %39, i1 true, i1 %42
  %44 = getelementptr inbounds i8, ptr %0, i64 32
  %45 = load i64, ptr %44, align 8
  %46 = icmp eq i64 %45, 0
  %47 = select i1 %43, i1 true, i1 %46
  br i1 %47, label %104, label %48

48:                                               ; preds = %33
  %49 = getelementptr inbounds i8, ptr %0, i64 424
  %50 = getelementptr inbounds i8, ptr %0, i64 436
  %51 = load i32, ptr %50, align 4, !tbaa !14
  %52 = icmp eq i32 %51, 0
  %53 = getelementptr inbounds i8, ptr %0, i64 440
  %54 = load i32, ptr %53, align 8
  %55 = icmp eq i32 %54, 0
  %56 = select i1 %52, i1 %55, i1 false
  br i1 %56, label %57, label %104

57:                                               ; preds = %48
  %58 = icmp eq i32 %35, 0
  %59 = getelementptr inbounds i8, ptr %0, i64 24
  %60 = load i64, ptr %59, align 8
  %61 = icmp eq i64 %60, 0
  %62 = select i1 %58, i1 %61, i1 false
  br i1 %62, label %104, label %63

63:                                               ; preds = %57
  %64 = getelementptr inbounds i8, ptr %0, i64 384
  br label %68

65:                                               ; preds = %68
  %66 = add nuw i32 %69, 1
  %67 = icmp eq i32 %66, %12
  br i1 %67, label %74, label %68, !llvm.loop !15

68:                                               ; preds = %63, %65
  %69 = phi i32 [ 0, %63 ], [ %66, %65 ]
  %70 = zext i32 %69 to i64
  %71 = getelementptr inbounds [5 x i32], ptr %64, i64 0, i64 %70
  %72 = load i32, ptr %71, align 4, !tbaa !14
  %73 = icmp eq i32 %72, 0
  br i1 %73, label %104, label %65

74:                                               ; preds = %65
  %75 = load i32, ptr %49, align 8, !tbaa !14
  switch i32 %75, label %104 [
    i32 9, label %76
    i32 2, label %76
    i32 0, label %76
  ]

76:                                               ; preds = %74, %74, %74
  %77 = getelementptr inbounds i8, ptr %0, i64 428
  %78 = load i32, ptr %77, align 4, !tbaa !14
  switch i32 %78, label %104 [
    i32 9, label %79
    i32 2, label %79
    i32 0, label %79
  ]

79:                                               ; preds = %76, %76, %76
  %80 = getelementptr inbounds i8, ptr %0, i64 16
  %81 = load i64, ptr %80, align 8, !tbaa !17
  %82 = icmp eq i64 %81, 0
  br i1 %82, label %86, label %83

83:                                               ; preds = %79
  %84 = getelementptr inbounds i8, ptr %0, i64 432
  %85 = load i32, ptr %84, align 8, !tbaa !14
  switch i32 %85, label %104 [
    i32 9, label %86
    i32 2, label %86
    i32 0, label %86
  ]

86:                                               ; preds = %79, %83, %83, %83
  %87 = getelementptr inbounds i8, ptr %0, i64 444
  %88 = load i32, ptr %87, align 4, !tbaa !14
  switch i32 %88, label %104 [
    i32 9, label %89
    i32 2, label %89
    i32 0, label %89
  ]

89:                                               ; preds = %86, %86, %86
  %90 = getelementptr inbounds i8, ptr %0, i64 48
  %91 = load i64, ptr %90, align 8, !tbaa !17
  %92 = icmp eq i64 %91, 0
  br i1 %92, label %96, label %93

93:                                               ; preds = %89
  %94 = getelementptr inbounds i8, ptr %0, i64 448
  %95 = load i32, ptr %94, align 8, !tbaa !14
  switch i32 %95, label %104 [
    i32 9, label %96
    i32 2, label %96
    i32 0, label %96
  ]

96:                                               ; preds = %93, %93, %93, %89
  %97 = getelementptr inbounds i8, ptr %0, i64 56
  %98 = load i64, ptr %97, align 8, !tbaa !17
  %99 = icmp eq i64 %98, 0
  br i1 %99, label %103, label %100

100:                                              ; preds = %96
  %101 = getelementptr inbounds i8, ptr %0, i64 452
  %102 = load i32, ptr %101, align 4, !tbaa !14
  switch i32 %102, label %104 [
    i32 9, label %103
    i32 2, label %103
    i32 0, label %103
  ]

103:                                              ; preds = %100, %100, %100, %96
  br label %104

104:                                              ; preds = %68, %15, %100, %93, %86, %83, %76, %74, %18, %33, %48, %57, %103
  %105 = phi i32 [ %26, %103 ], [ %26, %48 ], [ %26, %33 ], [ %26, %18 ], [ %17, %15 ], [ %26, %57 ], [ %26, %76 ], [ %26, %74 ], [ %26, %83 ], [ %26, %86 ], [ %26, %93 ], [ %26, %100 ], [ %26, %68 ]
  %106 = phi i1 [ true, %103 ], [ false, %48 ], [ false, %33 ], [ false, %18 ], [ false, %15 ], [ false, %57 ], [ false, %76 ], [ false, %74 ], [ false, %83 ], [ false, %86 ], [ false, %93 ], [ false, %100 ], [ false, %68 ]
  %107 = icmp ult i32 %2, %105
  %108 = select i1 %106, i1 %107, i1 false
  br i1 %108, label %109, label %728

109:                                              ; preds = %104
  %110 = getelementptr inbounds i8, ptr %0, i64 420
  %111 = load i32, ptr %110, align 4, !tbaa !13
  %112 = icmp eq i32 %111, 0
  br i1 %112, label %113, label %153

113:                                              ; preds = %109
  %114 = icmp sgt i32 %12, 0
  br i1 %114, label %115, label %146

115:                                              ; preds = %113
  %116 = getelementptr inbounds i8, ptr %0, i64 408
  %117 = load i32, ptr %116, align 8, !tbaa !12
  %118 = getelementptr inbounds i8, ptr %0, i64 384
  %119 = getelementptr inbounds i8, ptr %0, i64 64
  br label %120

120:                                              ; preds = %115, %142
  %121 = phi i32 [ %12, %115 ], [ %124, %142 ]
  %122 = phi i64 [ %3, %115 ], [ %144, %142 ]
  %123 = phi i64 [ 0, %115 ], [ %143, %142 ]
  %124 = add nsw i32 %121, -1
  %125 = shl nuw i32 1, %124
  %126 = and i32 %117, %125
  %127 = icmp eq i32 %126, 0
  br i1 %127, label %128, label %142

128:                                              ; preds = %120
  %129 = zext nneg i32 %124 to i64
  %130 = getelementptr inbounds [5 x i32], ptr %118, i64 0, i64 %129
  %131 = load i32, ptr %130, align 4, !tbaa !14
  %132 = zext i32 %131 to i64
  %133 = freeze i64 %122
  %134 = freeze i64 %132
  %135 = udiv i64 %133, %134
  %136 = mul i64 %135, %134
  %137 = sub i64 %133, %136
  %138 = getelementptr inbounds [8 x [5 x i64]], ptr %119, i64 0, i64 3, i64 %129
  %139 = load i64, ptr %138, align 8, !tbaa !17
  %140 = mul i64 %139, %137
  %141 = add i64 %140, %123
  br label %142

142:                                              ; preds = %128, %120
  %143 = phi i64 [ %123, %120 ], [ %141, %128 ]
  %144 = phi i64 [ %122, %120 ], [ %135, %128 ]
  %145 = icmp ugt i32 %121, 1
  br i1 %145, label %120, label %146, !llvm.loop !19

146:                                              ; preds = %142, %113
  %147 = phi i64 [ 0, %113 ], [ %143, %142 ]
  %148 = getelementptr inbounds i8, ptr %0, i64 24
  %149 = load i64, ptr %148, align 8, !tbaa !17
  %150 = inttoptr i64 %149 to ptr
  %151 = getelementptr inbounds float, ptr %150, i64 %147
  %152 = load float, ptr %151, align 4, !tbaa !20
  br label %153

153:                                              ; preds = %109, %146
  %154 = phi float [ %152, %146 ], [ 0.000000e+00, %109 ]
  %155 = icmp sgt i32 %12, 0
  br i1 %155, label %156, label %187

156:                                              ; preds = %153
  %157 = getelementptr inbounds i8, ptr %0, i64 408
  %158 = load i32, ptr %157, align 8, !tbaa !12
  %159 = getelementptr inbounds i8, ptr %0, i64 384
  %160 = getelementptr inbounds i8, ptr %0, i64 64
  br label %161

161:                                              ; preds = %156, %183
  %162 = phi i32 [ %12, %156 ], [ %165, %183 ]
  %163 = phi i64 [ %3, %156 ], [ %185, %183 ]
  %164 = phi i64 [ 0, %156 ], [ %184, %183 ]
  %165 = add nsw i32 %162, -1
  %166 = shl nuw i32 1, %165
  %167 = and i32 %158, %166
  %168 = icmp eq i32 %167, 0
  br i1 %168, label %169, label %183

169:                                              ; preds = %161
  %170 = zext nneg i32 %165 to i64
  %171 = getelementptr inbounds [5 x i32], ptr %159, i64 0, i64 %170
  %172 = load i32, ptr %171, align 4, !tbaa !14
  %173 = zext i32 %172 to i64
  %174 = freeze i64 %163
  %175 = freeze i64 %173
  %176 = udiv i64 %174, %175
  %177 = mul i64 %176, %175
  %178 = sub i64 %174, %177
  %179 = getelementptr inbounds [8 x [5 x i64]], ptr %160, i64 0, i64 4, i64 %170
  %180 = load i64, ptr %179, align 8, !tbaa !17
  %181 = mul i64 %180, %178
  %182 = add i64 %181, %164
  br label %183

183:                                              ; preds = %169, %161
  %184 = phi i64 [ %164, %161 ], [ %182, %169 ]
  %185 = phi i64 [ %163, %161 ], [ %176, %169 ]
  %186 = icmp ugt i32 %162, 1
  br i1 %186, label %161, label %187, !llvm.loop !19

187:                                              ; preds = %183, %153
  %188 = phi i64 [ 0, %153 ], [ %184, %183 ]
  %189 = getelementptr inbounds i8, ptr %0, i64 32
  %190 = load i64, ptr %189, align 8, !tbaa !17
  %191 = inttoptr i64 %190 to ptr
  %192 = getelementptr inbounds float, ptr %191, i64 %188
  %193 = load float, ptr %192, align 4, !tbaa !20
  %194 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %195 = zext nneg i32 %194 to i64
  %196 = getelementptr inbounds i8, ptr %0, i64 416
  %197 = load i32, ptr %196, align 8, !tbaa !22
  %198 = zext i32 %197 to i64
  %199 = icmp ult i32 %194, %197
  br i1 %199, label %200, label %230

200:                                              ; preds = %187
  %201 = getelementptr inbounds i8, ptr %0, i64 384
  %202 = getelementptr inbounds i8, ptr %0, i64 408
  %203 = load i32, ptr %202, align 8
  %204 = getelementptr inbounds i8, ptr %0, i64 64
  %205 = getelementptr inbounds i8, ptr %0, i64 8
  %206 = load i64, ptr %205, align 8, !tbaa !17
  %207 = getelementptr inbounds i8, ptr %0, i64 428
  %208 = load i32, ptr %207, align 4, !tbaa !14
  %209 = icmp eq i32 %208, 0
  %210 = inttoptr i64 %206 to ptr
  %211 = icmp eq i32 %208, 2
  %212 = getelementptr inbounds i8, ptr %0, i64 16
  %213 = load i64, ptr %212, align 8
  %214 = icmp eq i64 %213, 0
  %215 = getelementptr inbounds i8, ptr %0, i64 432
  %216 = load i32, ptr %215, align 8
  %217 = icmp eq i32 %216, 0
  %218 = inttoptr i64 %213 to ptr
  %219 = icmp eq i32 %216, 2
  %220 = load i64, ptr %0, align 8
  %221 = getelementptr inbounds i8, ptr %0, i64 424
  %222 = load i32, ptr %221, align 8
  %223 = icmp eq i32 %222, 0
  %224 = inttoptr i64 %220 to ptr
  %225 = icmp eq i32 %222, 2
  br label %226

226:                                              ; preds = %200, %520
  %227 = phi float [ 0.000000e+00, %200 ], [ %525, %520 ]
  %228 = phi float [ 0.000000e+00, %200 ], [ %527, %520 ]
  %229 = phi i64 [ %195, %200 ], [ %528, %520 ]
  br i1 %155, label %389, label %416

230:                                              ; preds = %520, %187
  %231 = phi float [ 0.000000e+00, %187 ], [ %527, %520 ]
  %232 = phi float [ 0.000000e+00, %187 ], [ %525, %520 ]
  %233 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %195
  store float %232, ptr %233, align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  %234 = icmp ult i32 %194, 64
  br i1 %234, label %235, label %242

235:                                              ; preds = %230
  %236 = or disjoint i32 %194, 64
  %237 = zext nneg i32 %236 to i64
  %238 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %237
  %239 = load float, ptr %238, align 4, !tbaa !20
  %240 = load float, ptr %233, align 4, !tbaa !20
  %241 = fadd float %239, %240
  store float %241, ptr %233, align 4, !tbaa !20
  br label %242

242:                                              ; preds = %235, %230
  tail call void @llvm.nvvm.barrier0()
  %243 = icmp ult i32 %194, 32
  br i1 %243, label %244, label %251

244:                                              ; preds = %242
  %245 = or disjoint i32 %194, 32
  %246 = zext nneg i32 %245 to i64
  %247 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %246
  %248 = load float, ptr %247, align 4, !tbaa !20
  %249 = load float, ptr %233, align 4, !tbaa !20
  %250 = fadd float %248, %249
  store float %250, ptr %233, align 4, !tbaa !20
  br label %251

251:                                              ; preds = %244, %242
  tail call void @llvm.nvvm.barrier0()
  %252 = icmp ult i32 %194, 16
  br i1 %252, label %253, label %260

253:                                              ; preds = %251
  %254 = or disjoint i32 %194, 16
  %255 = zext nneg i32 %254 to i64
  %256 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %255
  %257 = load float, ptr %256, align 4, !tbaa !20
  %258 = load float, ptr %233, align 4, !tbaa !20
  %259 = fadd float %257, %258
  store float %259, ptr %233, align 4, !tbaa !20
  br label %260

260:                                              ; preds = %253, %251
  tail call void @llvm.nvvm.barrier0()
  %261 = icmp ult i32 %194, 8
  br i1 %261, label %262, label %269

262:                                              ; preds = %260
  %263 = or disjoint i32 %194, 8
  %264 = zext nneg i32 %263 to i64
  %265 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %264
  %266 = load float, ptr %265, align 4, !tbaa !20
  %267 = load float, ptr %233, align 4, !tbaa !20
  %268 = fadd float %266, %267
  store float %268, ptr %233, align 4, !tbaa !20
  br label %269

269:                                              ; preds = %262, %260
  tail call void @llvm.nvvm.barrier0()
  %270 = icmp ult i32 %194, 4
  br i1 %270, label %271, label %278

271:                                              ; preds = %269
  %272 = or disjoint i32 %194, 4
  %273 = zext nneg i32 %272 to i64
  %274 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %273
  %275 = load float, ptr %274, align 4, !tbaa !20
  %276 = load float, ptr %233, align 4, !tbaa !20
  %277 = fadd float %275, %276
  store float %277, ptr %233, align 4, !tbaa !20
  br label %278

278:                                              ; preds = %271, %269
  tail call void @llvm.nvvm.barrier0()
  %279 = icmp ult i32 %194, 2
  br i1 %279, label %280, label %287

280:                                              ; preds = %278
  %281 = or disjoint i32 %194, 2
  %282 = zext nneg i32 %281 to i64
  %283 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %282
  %284 = load float, ptr %283, align 4, !tbaa !20
  %285 = load float, ptr %233, align 4, !tbaa !20
  %286 = fadd float %284, %285
  store float %286, ptr %233, align 4, !tbaa !20
  br label %287

287:                                              ; preds = %280, %278
  tail call void @llvm.nvvm.barrier0()
  %288 = icmp eq i32 %194, 0
  br i1 %288, label %289, label %293

289:                                              ; preds = %287
  %290 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 4), align 4, !tbaa !20
  %291 = load float, ptr %233, align 4, !tbaa !20
  %292 = fadd float %290, %291
  store float %292, ptr %233, align 4, !tbaa !20
  br label %293

293:                                              ; preds = %289, %287
  tail call void @llvm.nvvm.barrier0()
  %294 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  store float %231, ptr %233, align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  br i1 %234, label %295, label %302

295:                                              ; preds = %293
  %296 = or disjoint i32 %194, 64
  %297 = zext nneg i32 %296 to i64
  %298 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %297
  %299 = load float, ptr %298, align 4, !tbaa !20
  %300 = load float, ptr %233, align 4, !tbaa !20
  %301 = fadd float %299, %300
  store float %301, ptr %233, align 4, !tbaa !20
  br label %302

302:                                              ; preds = %295, %293
  tail call void @llvm.nvvm.barrier0()
  br i1 %243, label %303, label %310

303:                                              ; preds = %302
  %304 = or disjoint i32 %194, 32
  %305 = zext nneg i32 %304 to i64
  %306 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %305
  %307 = load float, ptr %306, align 4, !tbaa !20
  %308 = load float, ptr %233, align 4, !tbaa !20
  %309 = fadd float %307, %308
  store float %309, ptr %233, align 4, !tbaa !20
  br label %310

310:                                              ; preds = %303, %302
  tail call void @llvm.nvvm.barrier0()
  br i1 %252, label %311, label %318

311:                                              ; preds = %310
  %312 = or disjoint i32 %194, 16
  %313 = zext nneg i32 %312 to i64
  %314 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %313
  %315 = load float, ptr %314, align 4, !tbaa !20
  %316 = load float, ptr %233, align 4, !tbaa !20
  %317 = fadd float %315, %316
  store float %317, ptr %233, align 4, !tbaa !20
  br label %318

318:                                              ; preds = %311, %310
  tail call void @llvm.nvvm.barrier0()
  br i1 %261, label %319, label %326

319:                                              ; preds = %318
  %320 = or disjoint i32 %194, 8
  %321 = zext nneg i32 %320 to i64
  %322 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %321
  %323 = load float, ptr %322, align 4, !tbaa !20
  %324 = load float, ptr %233, align 4, !tbaa !20
  %325 = fadd float %323, %324
  store float %325, ptr %233, align 4, !tbaa !20
  br label %326

326:                                              ; preds = %319, %318
  tail call void @llvm.nvvm.barrier0()
  br i1 %270, label %327, label %334

327:                                              ; preds = %326
  %328 = or disjoint i32 %194, 4
  %329 = zext nneg i32 %328 to i64
  %330 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %329
  %331 = load float, ptr %330, align 4, !tbaa !20
  %332 = load float, ptr %233, align 4, !tbaa !20
  %333 = fadd float %331, %332
  store float %333, ptr %233, align 4, !tbaa !20
  br label %334

334:                                              ; preds = %327, %326
  tail call void @llvm.nvvm.barrier0()
  br i1 %279, label %335, label %342

335:                                              ; preds = %334
  %336 = or disjoint i32 %194, 2
  %337 = zext nneg i32 %336 to i64
  %338 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 %337
  %339 = load float, ptr %338, align 4, !tbaa !20
  %340 = load float, ptr %233, align 4, !tbaa !20
  %341 = fadd float %339, %340
  store float %341, ptr %233, align 4, !tbaa !20
  br label %342

342:                                              ; preds = %335, %334
  tail call void @llvm.nvvm.barrier0()
  br i1 %288, label %343, label %347

343:                                              ; preds = %342
  %344 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), i64 4), align 4, !tbaa !20
  %345 = load float, ptr %233, align 4, !tbaa !20
  %346 = fadd float %344, %345
  store float %346, ptr %233, align 4, !tbaa !20
  br label %347

347:                                              ; preds = %343, %342
  tail call void @llvm.nvvm.barrier0()
  %348 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ28nvk_cudnn_norm_backward_dataE7scratch to ptr), align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  %349 = load i32, ptr %196, align 8, !tbaa !22
  %350 = uitofp i32 %349 to float
  %351 = fdiv float %294, %350
  %352 = fdiv float %348, %350
  %353 = zext i32 %349 to i64
  %354 = icmp ult i32 %194, %349
  br i1 %354, label %355, label %728

355:                                              ; preds = %347
  %356 = load i32, ptr %11, align 4, !tbaa !7
  %357 = icmp sgt i32 %356, 0
  %358 = getelementptr inbounds i8, ptr %0, i64 384
  %359 = getelementptr inbounds i8, ptr %0, i64 408
  %360 = load i32, ptr %359, align 8
  %361 = getelementptr inbounds i8, ptr %0, i64 64
  %362 = getelementptr inbounds i8, ptr %0, i64 8
  %363 = load i64, ptr %362, align 8, !tbaa !17
  %364 = getelementptr inbounds i8, ptr %0, i64 428
  %365 = load i32, ptr %364, align 4, !tbaa !14
  %366 = icmp eq i32 %365, 0
  %367 = inttoptr i64 %363 to ptr
  %368 = icmp eq i32 %365, 2
  %369 = getelementptr inbounds i8, ptr %0, i64 16
  %370 = load i64, ptr %369, align 8
  %371 = icmp eq i64 %370, 0
  %372 = getelementptr inbounds i8, ptr %0, i64 432
  %373 = load i32, ptr %372, align 8
  %374 = icmp eq i32 %373, 0
  %375 = inttoptr i64 %370 to ptr
  %376 = icmp eq i32 %373, 2
  %377 = load i64, ptr %0, align 8
  %378 = getelementptr inbounds i8, ptr %0, i64 424
  %379 = load i32, ptr %378, align 8
  %380 = icmp eq i32 %379, 0
  %381 = inttoptr i64 %377 to ptr
  %382 = icmp eq i32 %379, 2
  %383 = load i32, ptr %110, align 4
  %384 = icmp eq i32 %383, 0
  %385 = load i64, ptr %6, align 8
  %386 = getelementptr inbounds i8, ptr %0, i64 444
  %387 = load i32, ptr %386, align 4
  %388 = inttoptr i64 %385 to ptr
  br label %530

389:                                              ; preds = %226, %406
  %390 = phi i32 [ %394, %406 ], [ %12, %226 ]
  %391 = phi i64 [ %408, %406 ], [ %3, %226 ]
  %392 = phi i64 [ %414, %406 ], [ 0, %226 ]
  %393 = phi i64 [ %407, %406 ], [ %229, %226 ]
  %394 = add nsw i32 %390, -1
  %395 = zext nneg i32 %394 to i64
  %396 = getelementptr inbounds [5 x i32], ptr %201, i64 0, i64 %395
  %397 = load i32, ptr %396, align 4, !tbaa !14
  %398 = zext i32 %397 to i64
  %399 = shl nuw i32 1, %394
  %400 = and i32 %203, %399
  %401 = icmp eq i32 %400, 0
  br i1 %401, label %404, label %402

402:                                              ; preds = %389
  %403 = udiv i64 %393, %398
  br label %406

404:                                              ; preds = %389
  %405 = udiv i64 %391, %398
  br label %406

406:                                              ; preds = %404, %402
  %407 = phi i64 [ %403, %402 ], [ %393, %404 ]
  %408 = phi i64 [ %391, %402 ], [ %405, %404 ]
  %409 = phi i64 [ %393, %402 ], [ %391, %404 ]
  %410 = urem i64 %409, %398
  %411 = getelementptr inbounds [8 x [5 x i64]], ptr %204, i64 0, i64 1, i64 %395
  %412 = load i64, ptr %411, align 8, !tbaa !17
  %413 = mul i64 %412, %410
  %414 = add i64 %413, %392
  %415 = icmp ugt i32 %390, 1
  br i1 %415, label %389, label %416, !llvm.loop !23

416:                                              ; preds = %406, %226
  %417 = phi i64 [ 0, %226 ], [ %414, %406 ]
  br i1 %209, label %418, label %421

418:                                              ; preds = %416
  %419 = getelementptr inbounds float, ptr %210, i64 %417
  %420 = load float, ptr %419, align 4, !tbaa !20
  br label %430

421:                                              ; preds = %416
  %422 = getelementptr inbounds i16, ptr %210, i64 %417
  %423 = load i16, ptr %422, align 2, !tbaa !24
  br i1 %211, label %424, label %426

424:                                              ; preds = %421
  %425 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %423) #4, !srcloc !26
  br label %430

426:                                              ; preds = %421
  %427 = zext i16 %423 to i32
  %428 = shl nuw i32 %427, 16
  %429 = bitcast i32 %428 to float
  br label %430

430:                                              ; preds = %418, %424, %426
  %431 = phi float [ %420, %418 ], [ %425, %424 ], [ %429, %426 ]
  br i1 %214, label %477, label %432

432:                                              ; preds = %430
  br i1 %155, label %433, label %460

433:                                              ; preds = %432, %450
  %434 = phi i32 [ %438, %450 ], [ %12, %432 ]
  %435 = phi i64 [ %452, %450 ], [ %3, %432 ]
  %436 = phi i64 [ %458, %450 ], [ 0, %432 ]
  %437 = phi i64 [ %451, %450 ], [ %229, %432 ]
  %438 = add nsw i32 %434, -1
  %439 = zext nneg i32 %438 to i64
  %440 = getelementptr inbounds [5 x i32], ptr %201, i64 0, i64 %439
  %441 = load i32, ptr %440, align 4, !tbaa !14
  %442 = zext i32 %441 to i64
  %443 = shl nuw i32 1, %438
  %444 = and i32 %203, %443
  %445 = icmp eq i32 %444, 0
  br i1 %445, label %448, label %446

446:                                              ; preds = %433
  %447 = udiv i64 %437, %442
  br label %450

448:                                              ; preds = %433
  %449 = udiv i64 %435, %442
  br label %450

450:                                              ; preds = %448, %446
  %451 = phi i64 [ %447, %446 ], [ %437, %448 ]
  %452 = phi i64 [ %435, %446 ], [ %449, %448 ]
  %453 = phi i64 [ %437, %446 ], [ %435, %448 ]
  %454 = urem i64 %453, %442
  %455 = getelementptr inbounds [8 x [5 x i64]], ptr %204, i64 0, i64 2, i64 %439
  %456 = load i64, ptr %455, align 8, !tbaa !17
  %457 = mul i64 %456, %454
  %458 = add i64 %457, %436
  %459 = icmp ugt i32 %434, 1
  br i1 %459, label %433, label %460, !llvm.loop !23

460:                                              ; preds = %450, %432
  %461 = phi i64 [ 0, %432 ], [ %458, %450 ]
  br i1 %217, label %462, label %465

462:                                              ; preds = %460
  %463 = getelementptr inbounds float, ptr %218, i64 %461
  %464 = load float, ptr %463, align 4, !tbaa !20
  br label %474

465:                                              ; preds = %460
  %466 = getelementptr inbounds i16, ptr %218, i64 %461
  %467 = load i16, ptr %466, align 2, !tbaa !24
  br i1 %219, label %468, label %470

468:                                              ; preds = %465
  %469 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %467) #4, !srcloc !26
  br label %474

470:                                              ; preds = %465
  %471 = zext i16 %467 to i32
  %472 = shl nuw i32 %471, 16
  %473 = bitcast i32 %472 to float
  br label %474

474:                                              ; preds = %462, %468, %470
  %475 = phi float [ %464, %462 ], [ %469, %468 ], [ %473, %470 ]
  %476 = fmul float %431, %475
  br label %477

477:                                              ; preds = %430, %474
  %478 = phi float [ %476, %474 ], [ %431, %430 ]
  br i1 %155, label %479, label %506

479:                                              ; preds = %477, %496
  %480 = phi i32 [ %484, %496 ], [ %12, %477 ]
  %481 = phi i64 [ %498, %496 ], [ %3, %477 ]
  %482 = phi i64 [ %504, %496 ], [ 0, %477 ]
  %483 = phi i64 [ %497, %496 ], [ %229, %477 ]
  %484 = add nsw i32 %480, -1
  %485 = zext nneg i32 %484 to i64
  %486 = getelementptr inbounds [5 x i32], ptr %201, i64 0, i64 %485
  %487 = load i32, ptr %486, align 4, !tbaa !14
  %488 = zext i32 %487 to i64
  %489 = shl nuw i32 1, %484
  %490 = and i32 %203, %489
  %491 = icmp eq i32 %490, 0
  br i1 %491, label %494, label %492

492:                                              ; preds = %479
  %493 = udiv i64 %483, %488
  br label %496

494:                                              ; preds = %479
  %495 = udiv i64 %481, %488
  br label %496

496:                                              ; preds = %494, %492
  %497 = phi i64 [ %493, %492 ], [ %483, %494 ]
  %498 = phi i64 [ %481, %492 ], [ %495, %494 ]
  %499 = phi i64 [ %483, %492 ], [ %481, %494 ]
  %500 = urem i64 %499, %488
  %501 = getelementptr inbounds [8 x [5 x i64]], ptr %204, i64 0, i64 0, i64 %485
  %502 = load i64, ptr %501, align 8, !tbaa !17
  %503 = mul i64 %502, %500
  %504 = add i64 %503, %482
  %505 = icmp ugt i32 %480, 1
  br i1 %505, label %479, label %506, !llvm.loop !23

506:                                              ; preds = %496, %477
  %507 = phi i64 [ 0, %477 ], [ %504, %496 ]
  br i1 %223, label %508, label %511

508:                                              ; preds = %506
  %509 = getelementptr inbounds float, ptr %224, i64 %507
  %510 = load float, ptr %509, align 4, !tbaa !20
  br label %520

511:                                              ; preds = %506
  %512 = getelementptr inbounds i16, ptr %224, i64 %507
  %513 = load i16, ptr %512, align 2, !tbaa !24
  br i1 %225, label %514, label %516

514:                                              ; preds = %511
  %515 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %513) #4, !srcloc !26
  br label %520

516:                                              ; preds = %511
  %517 = zext i16 %513 to i32
  %518 = shl nuw i32 %517, 16
  %519 = bitcast i32 %518 to float
  br label %520

520:                                              ; preds = %508, %514, %516
  %521 = phi float [ %510, %508 ], [ %515, %514 ], [ %519, %516 ]
  %522 = fsub float %521, %154
  %523 = select i1 %112, float %522, float %521
  %524 = fmul float %193, %523
  %525 = fadd float %227, %478
  %526 = fmul float %478, %524
  %527 = fadd float %228, %526
  %528 = add nuw nsw i64 %229, 128
  %529 = icmp ult i64 %528, %198
  br i1 %529, label %226, label %230, !llvm.loop !27

530:                                              ; preds = %355, %725
  %531 = phi i64 [ %195, %355 ], [ %726, %725 ]
  br i1 %357, label %532, label %559

532:                                              ; preds = %530, %549
  %533 = phi i32 [ %537, %549 ], [ %356, %530 ]
  %534 = phi i64 [ %551, %549 ], [ %3, %530 ]
  %535 = phi i64 [ %557, %549 ], [ 0, %530 ]
  %536 = phi i64 [ %550, %549 ], [ %531, %530 ]
  %537 = add nsw i32 %533, -1
  %538 = zext nneg i32 %537 to i64
  %539 = getelementptr inbounds [5 x i32], ptr %358, i64 0, i64 %538
  %540 = load i32, ptr %539, align 4, !tbaa !14
  %541 = zext i32 %540 to i64
  %542 = shl nuw i32 1, %537
  %543 = and i32 %360, %542
  %544 = icmp eq i32 %543, 0
  br i1 %544, label %547, label %545

545:                                              ; preds = %532
  %546 = udiv i64 %536, %541
  br label %549

547:                                              ; preds = %532
  %548 = udiv i64 %534, %541
  br label %549

549:                                              ; preds = %547, %545
  %550 = phi i64 [ %546, %545 ], [ %536, %547 ]
  %551 = phi i64 [ %534, %545 ], [ %548, %547 ]
  %552 = phi i64 [ %536, %545 ], [ %534, %547 ]
  %553 = urem i64 %552, %541
  %554 = getelementptr inbounds [8 x [5 x i64]], ptr %361, i64 0, i64 1, i64 %538
  %555 = load i64, ptr %554, align 8, !tbaa !17
  %556 = mul i64 %555, %553
  %557 = add i64 %556, %535
  %558 = icmp ugt i32 %533, 1
  br i1 %558, label %532, label %559, !llvm.loop !23

559:                                              ; preds = %549, %530
  %560 = phi i64 [ 0, %530 ], [ %557, %549 ]
  br i1 %366, label %561, label %564

561:                                              ; preds = %559
  %562 = getelementptr inbounds float, ptr %367, i64 %560
  %563 = load float, ptr %562, align 4, !tbaa !20
  br label %573

564:                                              ; preds = %559
  %565 = getelementptr inbounds i16, ptr %367, i64 %560
  %566 = load i16, ptr %565, align 2, !tbaa !24
  br i1 %368, label %567, label %569

567:                                              ; preds = %564
  %568 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %566) #4, !srcloc !26
  br label %573

569:                                              ; preds = %564
  %570 = zext i16 %566 to i32
  %571 = shl nuw i32 %570, 16
  %572 = bitcast i32 %571 to float
  br label %573

573:                                              ; preds = %561, %567, %569
  %574 = phi float [ %563, %561 ], [ %568, %567 ], [ %572, %569 ]
  br i1 %371, label %620, label %575

575:                                              ; preds = %573
  br i1 %357, label %576, label %603

576:                                              ; preds = %575, %593
  %577 = phi i32 [ %581, %593 ], [ %356, %575 ]
  %578 = phi i64 [ %595, %593 ], [ %3, %575 ]
  %579 = phi i64 [ %601, %593 ], [ 0, %575 ]
  %580 = phi i64 [ %594, %593 ], [ %531, %575 ]
  %581 = add nsw i32 %577, -1
  %582 = zext nneg i32 %581 to i64
  %583 = getelementptr inbounds [5 x i32], ptr %358, i64 0, i64 %582
  %584 = load i32, ptr %583, align 4, !tbaa !14
  %585 = zext i32 %584 to i64
  %586 = shl nuw i32 1, %581
  %587 = and i32 %360, %586
  %588 = icmp eq i32 %587, 0
  br i1 %588, label %591, label %589

589:                                              ; preds = %576
  %590 = udiv i64 %580, %585
  br label %593

591:                                              ; preds = %576
  %592 = udiv i64 %578, %585
  br label %593

593:                                              ; preds = %591, %589
  %594 = phi i64 [ %590, %589 ], [ %580, %591 ]
  %595 = phi i64 [ %578, %589 ], [ %592, %591 ]
  %596 = phi i64 [ %580, %589 ], [ %578, %591 ]
  %597 = urem i64 %596, %585
  %598 = getelementptr inbounds [8 x [5 x i64]], ptr %361, i64 0, i64 2, i64 %582
  %599 = load i64, ptr %598, align 8, !tbaa !17
  %600 = mul i64 %599, %597
  %601 = add i64 %600, %579
  %602 = icmp ugt i32 %577, 1
  br i1 %602, label %576, label %603, !llvm.loop !23

603:                                              ; preds = %593, %575
  %604 = phi i64 [ 0, %575 ], [ %601, %593 ]
  br i1 %374, label %605, label %608

605:                                              ; preds = %603
  %606 = getelementptr inbounds float, ptr %375, i64 %604
  %607 = load float, ptr %606, align 4, !tbaa !20
  br label %617

608:                                              ; preds = %603
  %609 = getelementptr inbounds i16, ptr %375, i64 %604
  %610 = load i16, ptr %609, align 2, !tbaa !24
  br i1 %376, label %611, label %613

611:                                              ; preds = %608
  %612 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %610) #4, !srcloc !26
  br label %617

613:                                              ; preds = %608
  %614 = zext i16 %610 to i32
  %615 = shl nuw i32 %614, 16
  %616 = bitcast i32 %615 to float
  br label %617

617:                                              ; preds = %605, %611, %613
  %618 = phi float [ %607, %605 ], [ %612, %611 ], [ %616, %613 ]
  %619 = fmul float %574, %618
  br label %620

620:                                              ; preds = %573, %617
  %621 = phi float [ %619, %617 ], [ %574, %573 ]
  br i1 %357, label %622, label %649

622:                                              ; preds = %620, %639
  %623 = phi i32 [ %627, %639 ], [ %356, %620 ]
  %624 = phi i64 [ %641, %639 ], [ %3, %620 ]
  %625 = phi i64 [ %647, %639 ], [ 0, %620 ]
  %626 = phi i64 [ %640, %639 ], [ %531, %620 ]
  %627 = add nsw i32 %623, -1
  %628 = zext nneg i32 %627 to i64
  %629 = getelementptr inbounds [5 x i32], ptr %358, i64 0, i64 %628
  %630 = load i32, ptr %629, align 4, !tbaa !14
  %631 = zext i32 %630 to i64
  %632 = shl nuw i32 1, %627
  %633 = and i32 %360, %632
  %634 = icmp eq i32 %633, 0
  br i1 %634, label %637, label %635

635:                                              ; preds = %622
  %636 = udiv i64 %626, %631
  br label %639

637:                                              ; preds = %622
  %638 = udiv i64 %624, %631
  br label %639

639:                                              ; preds = %637, %635
  %640 = phi i64 [ %636, %635 ], [ %626, %637 ]
  %641 = phi i64 [ %624, %635 ], [ %638, %637 ]
  %642 = phi i64 [ %626, %635 ], [ %624, %637 ]
  %643 = urem i64 %642, %631
  %644 = getelementptr inbounds [8 x [5 x i64]], ptr %361, i64 0, i64 0, i64 %628
  %645 = load i64, ptr %644, align 8, !tbaa !17
  %646 = mul i64 %645, %643
  %647 = add i64 %646, %625
  %648 = icmp ugt i32 %623, 1
  br i1 %648, label %622, label %649, !llvm.loop !23

649:                                              ; preds = %639, %620
  %650 = phi i64 [ 0, %620 ], [ %647, %639 ]
  br i1 %380, label %651, label %654

651:                                              ; preds = %649
  %652 = getelementptr inbounds float, ptr %381, i64 %650
  %653 = load float, ptr %652, align 4, !tbaa !20
  br label %663

654:                                              ; preds = %649
  %655 = getelementptr inbounds i16, ptr %381, i64 %650
  %656 = load i16, ptr %655, align 2, !tbaa !24
  br i1 %382, label %657, label %659

657:                                              ; preds = %654
  %658 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %656) #4, !srcloc !26
  br label %663

659:                                              ; preds = %654
  %660 = zext i16 %656 to i32
  %661 = shl nuw i32 %660, 16
  %662 = bitcast i32 %661 to float
  br label %663

663:                                              ; preds = %651, %657, %659
  %664 = phi float [ %653, %651 ], [ %658, %657 ], [ %662, %659 ]
  %665 = fsub float %664, %154
  %666 = select i1 %384, float %665, float %664
  %667 = fmul float %193, %666
  %668 = fmul float %352, %667
  %669 = fsub float %621, %668
  %670 = fsub float %669, %351
  %671 = select i1 %384, float %670, float %669
  %672 = fmul float %193, %671
  br i1 %357, label %673, label %700

673:                                              ; preds = %663, %690
  %674 = phi i32 [ %678, %690 ], [ %356, %663 ]
  %675 = phi i64 [ %692, %690 ], [ %3, %663 ]
  %676 = phi i64 [ %698, %690 ], [ 0, %663 ]
  %677 = phi i64 [ %691, %690 ], [ %531, %663 ]
  %678 = add nsw i32 %674, -1
  %679 = zext nneg i32 %678 to i64
  %680 = getelementptr inbounds [5 x i32], ptr %358, i64 0, i64 %679
  %681 = load i32, ptr %680, align 4, !tbaa !14
  %682 = zext i32 %681 to i64
  %683 = shl nuw i32 1, %678
  %684 = and i32 %360, %683
  %685 = icmp eq i32 %684, 0
  br i1 %685, label %688, label %686

686:                                              ; preds = %673
  %687 = udiv i64 %677, %682
  br label %690

688:                                              ; preds = %673
  %689 = udiv i64 %675, %682
  br label %690

690:                                              ; preds = %688, %686
  %691 = phi i64 [ %687, %686 ], [ %677, %688 ]
  %692 = phi i64 [ %675, %686 ], [ %689, %688 ]
  %693 = phi i64 [ %677, %686 ], [ %675, %688 ]
  %694 = urem i64 %693, %682
  %695 = getelementptr inbounds [8 x [5 x i64]], ptr %361, i64 0, i64 5, i64 %679
  %696 = load i64, ptr %695, align 8, !tbaa !17
  %697 = mul i64 %696, %694
  %698 = add i64 %697, %676
  %699 = icmp ugt i32 %674, 1
  br i1 %699, label %673, label %700, !llvm.loop !23

700:                                              ; preds = %690, %663
  %701 = phi i64 [ 0, %663 ], [ %698, %690 ]
  switch i32 %387, label %706 [
    i32 0, label %702
    i32 2, label %704
  ]

702:                                              ; preds = %700
  %703 = getelementptr inbounds float, ptr %388, i64 %701
  store float %672, ptr %703, align 4, !tbaa !20
  br label %725

704:                                              ; preds = %700
  %705 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %672) #4, !srcloc !28
  br label %722

706:                                              ; preds = %700
  %707 = bitcast float %672 to i32
  %708 = tail call float @llvm.fabs.f32(float %672)
  %709 = bitcast float %708 to i32
  %710 = icmp ugt i32 %709, 2139095040
  br i1 %710, label %711, label %715

711:                                              ; preds = %706
  %712 = lshr i32 %707, 16
  %713 = trunc nuw i32 %712 to i16
  %714 = or i16 %713, 64
  br label %722

715:                                              ; preds = %706
  %716 = add i32 %707, 32767
  %717 = lshr i32 %707, 16
  %718 = and i32 %717, 1
  %719 = add i32 %716, %718
  %720 = lshr i32 %719, 16
  %721 = trunc nuw i32 %720 to i16
  br label %722

722:                                              ; preds = %715, %711, %704
  %723 = phi i16 [ %705, %704 ], [ %714, %711 ], [ %721, %715 ]
  %724 = getelementptr inbounds i16, ptr %388, i64 %701
  store i16 %723, ptr %724, align 2, !tbaa !24
  br label %725

725:                                              ; preds = %702, %722
  %726 = add nuw nsw i64 %531, 128
  %727 = icmp ult i64 %726, %353
  br i1 %727, label %530, label %728, !llvm.loop !29

728:                                              ; preds = %725, %347, %1, %104
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_norm_backward_affine(ptr noundef readonly byval(%struct.nvk_cudnn_norm_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %3 = zext nneg i32 %2 to i64
  %4 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %5 = icmp eq i32 %4, 128
  br i1 %5, label %6, label %1118

6:                                                ; preds = %1
  %7 = getelementptr inbounds i8, ptr %0, i64 48
  %8 = load i64, ptr %7, align 8, !tbaa !17
  %9 = icmp ne i64 %8, 0
  %10 = getelementptr inbounds i8, ptr %0, i64 56
  %11 = load i64, ptr %10, align 8
  %12 = icmp ne i64 %11, 0
  %13 = select i1 %9, i1 true, i1 %12
  br i1 %13, label %14, label %1118

14:                                               ; preds = %6
  %15 = getelementptr inbounds i8, ptr %0, i64 404
  %16 = load i32, ptr %15, align 4, !tbaa !7
  %17 = add i32 %16, -6
  %18 = icmp ult i32 %17, -4
  br i1 %18, label %19, label %22

19:                                               ; preds = %14
  %20 = getelementptr inbounds i8, ptr %0, i64 416
  %21 = load i32, ptr %20, align 8
  br label %108

22:                                               ; preds = %14
  %23 = getelementptr inbounds i8, ptr %0, i64 408
  %24 = load i32, ptr %23, align 8, !tbaa !12
  %25 = icmp eq i32 %24, 0
  %26 = lshr i32 %24, %16
  %27 = icmp ne i32 %26, 0
  %28 = select i1 %25, i1 true, i1 %27
  %29 = getelementptr inbounds i8, ptr %0, i64 412
  %30 = load i32, ptr %29, align 4
  %31 = icmp eq i32 %30, 0
  %32 = select i1 %28, i1 true, i1 %31
  %33 = getelementptr inbounds i8, ptr %0, i64 416
  %34 = load i32, ptr %33, align 8
  %35 = icmp eq i32 %34, 0
  %36 = select i1 %32, i1 true, i1 %35
  br i1 %36, label %108, label %37

37:                                               ; preds = %22
  %38 = getelementptr inbounds i8, ptr %0, i64 420
  %39 = load i32, ptr %38, align 4, !tbaa !13
  %40 = icmp ugt i32 %39, 1
  %41 = load i64, ptr %0, align 8
  %42 = icmp eq i64 %41, 0
  %43 = select i1 %40, i1 true, i1 %42
  %44 = getelementptr inbounds i8, ptr %0, i64 8
  %45 = load i64, ptr %44, align 8
  %46 = icmp eq i64 %45, 0
  %47 = select i1 %43, i1 true, i1 %46
  %48 = getelementptr inbounds i8, ptr %0, i64 32
  %49 = load i64, ptr %48, align 8
  %50 = icmp eq i64 %49, 0
  %51 = select i1 %47, i1 true, i1 %50
  br i1 %51, label %108, label %52

52:                                               ; preds = %37
  %53 = getelementptr inbounds i8, ptr %0, i64 424
  %54 = getelementptr inbounds i8, ptr %0, i64 436
  %55 = load i32, ptr %54, align 4, !tbaa !14
  %56 = icmp eq i32 %55, 0
  %57 = getelementptr inbounds i8, ptr %0, i64 440
  %58 = load i32, ptr %57, align 8
  %59 = icmp eq i32 %58, 0
  %60 = select i1 %56, i1 %59, i1 false
  br i1 %60, label %61, label %108

61:                                               ; preds = %52
  %62 = icmp eq i32 %39, 0
  %63 = getelementptr inbounds i8, ptr %0, i64 24
  %64 = load i64, ptr %63, align 8
  %65 = icmp eq i64 %64, 0
  %66 = select i1 %62, i1 %65, i1 false
  br i1 %66, label %108, label %67

67:                                               ; preds = %61
  %68 = getelementptr inbounds i8, ptr %0, i64 384
  br label %72

69:                                               ; preds = %72
  %70 = add nuw i32 %73, 1
  %71 = icmp eq i32 %70, %16
  br i1 %71, label %78, label %72, !llvm.loop !15

72:                                               ; preds = %67, %69
  %73 = phi i32 [ 0, %67 ], [ %70, %69 ]
  %74 = zext i32 %73 to i64
  %75 = getelementptr inbounds [5 x i32], ptr %68, i64 0, i64 %74
  %76 = load i32, ptr %75, align 4, !tbaa !14
  %77 = icmp eq i32 %76, 0
  br i1 %77, label %108, label %69

78:                                               ; preds = %69
  %79 = load i32, ptr %53, align 8, !tbaa !14
  switch i32 %79, label %108 [
    i32 9, label %80
    i32 2, label %80
    i32 0, label %80
  ]

80:                                               ; preds = %78, %78, %78
  %81 = getelementptr inbounds i8, ptr %0, i64 428
  %82 = load i32, ptr %81, align 4, !tbaa !14
  switch i32 %82, label %108 [
    i32 9, label %83
    i32 2, label %83
    i32 0, label %83
  ]

83:                                               ; preds = %80, %80, %80
  %84 = getelementptr inbounds i8, ptr %0, i64 16
  %85 = load i64, ptr %84, align 8, !tbaa !17
  %86 = icmp eq i64 %85, 0
  br i1 %86, label %90, label %87

87:                                               ; preds = %83
  %88 = getelementptr inbounds i8, ptr %0, i64 432
  %89 = load i32, ptr %88, align 8, !tbaa !14
  switch i32 %89, label %108 [
    i32 9, label %90
    i32 2, label %90
    i32 0, label %90
  ]

90:                                               ; preds = %87, %87, %87, %83
  %91 = getelementptr inbounds i8, ptr %0, i64 40
  %92 = load i64, ptr %91, align 8, !tbaa !17
  %93 = icmp eq i64 %92, 0
  br i1 %93, label %97, label %94

94:                                               ; preds = %90
  %95 = getelementptr inbounds i8, ptr %0, i64 444
  %96 = load i32, ptr %95, align 4, !tbaa !14
  switch i32 %96, label %108 [
    i32 9, label %97
    i32 2, label %97
    i32 0, label %97
  ]

97:                                               ; preds = %94, %94, %94, %90
  %98 = icmp eq i64 %8, 0
  br i1 %98, label %102, label %99

99:                                               ; preds = %97
  %100 = getelementptr inbounds i8, ptr %0, i64 448
  %101 = load i32, ptr %100, align 8, !tbaa !14
  switch i32 %101, label %108 [
    i32 9, label %102
    i32 2, label %102
    i32 0, label %102
  ]

102:                                              ; preds = %99, %99, %99, %97
  %103 = icmp eq i64 %11, 0
  br i1 %103, label %107, label %104

104:                                              ; preds = %102
  %105 = getelementptr inbounds i8, ptr %0, i64 452
  %106 = load i32, ptr %105, align 4, !tbaa !14
  switch i32 %106, label %108 [
    i32 9, label %107
    i32 2, label %107
    i32 0, label %107
  ]

107:                                              ; preds = %104, %104, %104, %102
  br label %108

108:                                              ; preds = %72, %19, %104, %99, %94, %87, %80, %78, %22, %37, %52, %61, %107
  %109 = phi i32 [ %34, %107 ], [ %34, %52 ], [ %34, %37 ], [ %34, %22 ], [ %21, %19 ], [ %34, %61 ], [ %34, %80 ], [ %34, %78 ], [ %34, %87 ], [ %34, %94 ], [ %34, %99 ], [ %34, %104 ], [ %34, %72 ]
  %110 = phi i1 [ true, %107 ], [ false, %52 ], [ false, %37 ], [ false, %22 ], [ false, %19 ], [ false, %61 ], [ false, %80 ], [ false, %78 ], [ false, %87 ], [ false, %94 ], [ false, %99 ], [ false, %104 ], [ false, %72 ]
  %111 = icmp ult i32 %2, %109
  %112 = select i1 %110, i1 %111, i1 false
  br i1 %112, label %113, label %1118

113:                                              ; preds = %108
  %114 = icmp eq i64 %8, 0
  br i1 %114, label %677, label %115

115:                                              ; preds = %113
  %116 = icmp eq i32 %16, 0
  br i1 %116, label %205, label %117

117:                                              ; preds = %115
  %118 = getelementptr inbounds i8, ptr %0, i64 408
  %119 = load i32, ptr %118, align 8, !tbaa !12
  %120 = getelementptr inbounds i8, ptr %0, i64 384
  %121 = getelementptr inbounds i8, ptr %0, i64 64
  br label %122

122:                                              ; preds = %117, %136
  %123 = phi i32 [ 0, %117 ], [ %137, %136 ]
  %124 = shl nuw i32 1, %123
  %125 = and i32 %119, %124
  %126 = icmp eq i32 %125, 0
  br i1 %126, label %127, label %136

127:                                              ; preds = %122
  %128 = zext i32 %123 to i64
  %129 = getelementptr inbounds [5 x i32], ptr %120, i64 0, i64 %128
  %130 = load i32, ptr %129, align 4, !tbaa !14
  %131 = icmp ugt i32 %130, 1
  br i1 %131, label %132, label %136

132:                                              ; preds = %127
  %133 = getelementptr inbounds [8 x [5 x i64]], ptr %121, i64 0, i64 6, i64 %128
  %134 = load i64, ptr %133, align 8, !tbaa !17
  %135 = icmp eq i64 %134, 0
  br i1 %135, label %136, label %677

136:                                              ; preds = %132, %127, %122
  %137 = add nuw i32 %123, 1
  %138 = icmp eq i32 %137, %16
  br i1 %138, label %139, label %122, !llvm.loop !30

139:                                              ; preds = %136
  %140 = getelementptr inbounds i8, ptr %0, i64 408
  %141 = load i32, ptr %140, align 8, !tbaa !12
  %142 = getelementptr inbounds i8, ptr %0, i64 64
  %143 = getelementptr inbounds i8, ptr %0, i64 384
  %144 = and i32 %16, 1
  %145 = icmp eq i32 %16, 1
  br i1 %145, label %186, label %146

146:                                              ; preds = %139
  %147 = and i32 %16, -2
  br label %148

148:                                              ; preds = %181, %146
  %149 = phi i32 [ 0, %146 ], [ %183, %181 ]
  %150 = phi i64 [ 1, %146 ], [ %182, %181 ]
  %151 = phi i32 [ 0, %146 ], [ %184, %181 ]
  %152 = shl nuw i32 1, %149
  %153 = and i32 %141, %152
  %154 = icmp eq i32 %153, 0
  br i1 %154, label %165, label %155

155:                                              ; preds = %148
  %156 = zext i32 %149 to i64
  %157 = getelementptr inbounds [8 x [5 x i64]], ptr %142, i64 0, i64 6, i64 %156
  %158 = load i64, ptr %157, align 8, !tbaa !17
  %159 = icmp eq i64 %158, 0
  br i1 %159, label %165, label %160

160:                                              ; preds = %155
  %161 = getelementptr inbounds [5 x i32], ptr %143, i64 0, i64 %156
  %162 = load i32, ptr %161, align 8, !tbaa !14
  %163 = zext i32 %162 to i64
  %164 = mul i64 %150, %163
  br label %165

165:                                              ; preds = %160, %155, %148
  %166 = phi i64 [ %164, %160 ], [ %150, %155 ], [ %150, %148 ]
  %167 = shl nuw i32 2, %149
  %168 = and i32 %141, %167
  %169 = icmp eq i32 %168, 0
  br i1 %169, label %181, label %170

170:                                              ; preds = %165
  %171 = or disjoint i32 %149, 1
  %172 = zext i32 %171 to i64
  %173 = getelementptr inbounds [8 x [5 x i64]], ptr %142, i64 0, i64 6, i64 %172
  %174 = load i64, ptr %173, align 8, !tbaa !17
  %175 = icmp eq i64 %174, 0
  br i1 %175, label %181, label %176

176:                                              ; preds = %170
  %177 = getelementptr inbounds [5 x i32], ptr %143, i64 0, i64 %172
  %178 = load i32, ptr %177, align 4, !tbaa !14
  %179 = zext i32 %178 to i64
  %180 = mul i64 %166, %179
  br label %181

181:                                              ; preds = %176, %170, %165
  %182 = phi i64 [ %180, %176 ], [ %166, %170 ], [ %166, %165 ]
  %183 = add nuw i32 %149, 2
  %184 = add i32 %151, 2
  %185 = icmp eq i32 %184, %147
  br i1 %185, label %186, label %148, !llvm.loop !31

186:                                              ; preds = %181, %139
  %187 = phi i64 [ poison, %139 ], [ %182, %181 ]
  %188 = phi i32 [ 0, %139 ], [ %183, %181 ]
  %189 = phi i64 [ 1, %139 ], [ %182, %181 ]
  %190 = icmp eq i32 %144, 0
  br i1 %190, label %205, label %191

191:                                              ; preds = %186
  %192 = shl nuw i32 1, %188
  %193 = and i32 %141, %192
  %194 = icmp eq i32 %193, 0
  br i1 %194, label %205, label %195

195:                                              ; preds = %191
  %196 = zext i32 %188 to i64
  %197 = getelementptr inbounds [8 x [5 x i64]], ptr %142, i64 0, i64 6, i64 %196
  %198 = load i64, ptr %197, align 8, !tbaa !17
  %199 = icmp eq i64 %198, 0
  br i1 %199, label %205, label %200

200:                                              ; preds = %195
  %201 = getelementptr inbounds [5 x i32], ptr %143, i64 0, i64 %196
  %202 = load i32, ptr %201, align 4, !tbaa !14
  %203 = zext i32 %202 to i64
  %204 = mul i64 %189, %203
  br label %205

205:                                              ; preds = %186, %200, %195, %191, %115
  %206 = phi i64 [ 1, %115 ], [ %187, %186 ], [ %204, %200 ], [ %189, %195 ], [ %189, %191 ]
  %207 = icmp ugt i64 %206, %3
  br i1 %207, label %208, label %677

208:                                              ; preds = %205
  br i1 %116, label %275, label %209

209:                                              ; preds = %208
  %210 = getelementptr inbounds i8, ptr %0, i64 408
  %211 = load i32, ptr %210, align 8, !tbaa !12
  %212 = getelementptr inbounds i8, ptr %0, i64 64
  %213 = getelementptr inbounds i8, ptr %0, i64 384
  %214 = and i32 %16, 1
  %215 = icmp eq i32 %16, 1
  br i1 %215, label %256, label %216

216:                                              ; preds = %209
  %217 = and i32 %16, -2
  br label %218

218:                                              ; preds = %251, %216
  %219 = phi i32 [ 0, %216 ], [ %253, %251 ]
  %220 = phi i64 [ 1, %216 ], [ %252, %251 ]
  %221 = phi i32 [ 0, %216 ], [ %254, %251 ]
  %222 = shl nuw i32 1, %219
  %223 = and i32 %211, %222
  %224 = icmp eq i32 %223, 0
  br i1 %224, label %235, label %225

225:                                              ; preds = %218
  %226 = zext i32 %219 to i64
  %227 = getelementptr inbounds [8 x [5 x i64]], ptr %212, i64 0, i64 6, i64 %226
  %228 = load i64, ptr %227, align 8, !tbaa !17
  %229 = icmp eq i64 %228, 0
  br i1 %229, label %230, label %235

230:                                              ; preds = %225
  %231 = getelementptr inbounds [5 x i32], ptr %213, i64 0, i64 %226
  %232 = load i32, ptr %231, align 8, !tbaa !14
  %233 = zext i32 %232 to i64
  %234 = mul i64 %220, %233
  br label %235

235:                                              ; preds = %230, %225, %218
  %236 = phi i64 [ %234, %230 ], [ %220, %225 ], [ %220, %218 ]
  %237 = shl nuw i32 2, %219
  %238 = and i32 %211, %237
  %239 = icmp eq i32 %238, 0
  br i1 %239, label %251, label %240

240:                                              ; preds = %235
  %241 = or disjoint i32 %219, 1
  %242 = zext i32 %241 to i64
  %243 = getelementptr inbounds [8 x [5 x i64]], ptr %212, i64 0, i64 6, i64 %242
  %244 = load i64, ptr %243, align 8, !tbaa !17
  %245 = icmp eq i64 %244, 0
  br i1 %245, label %246, label %251

246:                                              ; preds = %240
  %247 = getelementptr inbounds [5 x i32], ptr %213, i64 0, i64 %242
  %248 = load i32, ptr %247, align 4, !tbaa !14
  %249 = zext i32 %248 to i64
  %250 = mul i64 %236, %249
  br label %251

251:                                              ; preds = %246, %240, %235
  %252 = phi i64 [ %250, %246 ], [ %236, %240 ], [ %236, %235 ]
  %253 = add nuw i32 %219, 2
  %254 = add i32 %221, 2
  %255 = icmp eq i32 %254, %217
  br i1 %255, label %256, label %218, !llvm.loop !32

256:                                              ; preds = %251, %209
  %257 = phi i64 [ poison, %209 ], [ %252, %251 ]
  %258 = phi i32 [ 0, %209 ], [ %253, %251 ]
  %259 = phi i64 [ 1, %209 ], [ %252, %251 ]
  %260 = icmp eq i32 %214, 0
  br i1 %260, label %275, label %261

261:                                              ; preds = %256
  %262 = shl nuw i32 1, %258
  %263 = and i32 %211, %262
  %264 = icmp eq i32 %263, 0
  br i1 %264, label %275, label %265

265:                                              ; preds = %261
  %266 = zext i32 %258 to i64
  %267 = getelementptr inbounds [8 x [5 x i64]], ptr %212, i64 0, i64 6, i64 %266
  %268 = load i64, ptr %267, align 8, !tbaa !17
  %269 = icmp eq i64 %268, 0
  br i1 %269, label %270, label %275

270:                                              ; preds = %265
  %271 = getelementptr inbounds [5 x i32], ptr %213, i64 0, i64 %266
  %272 = load i32, ptr %271, align 4, !tbaa !14
  %273 = zext i32 %272 to i64
  %274 = mul i64 %259, %273
  br label %275

275:                                              ; preds = %256, %270, %265, %261, %208
  %276 = phi i64 [ 1, %208 ], [ %257, %256 ], [ %274, %270 ], [ %259, %265 ], [ %259, %261 ]
  %277 = getelementptr inbounds i8, ptr %0, i64 412
  %278 = load i32, ptr %277, align 4, !tbaa !33
  %279 = zext i32 %278 to i64
  %280 = mul i64 %276, %279
  %281 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %282 = zext nneg i32 %281 to i64
  %283 = icmp ugt i64 %280, %282
  br i1 %283, label %284, label %312

284:                                              ; preds = %275
  %285 = getelementptr inbounds i8, ptr %0, i64 408
  %286 = load i32, ptr %285, align 8
  %287 = getelementptr inbounds i8, ptr %0, i64 64
  %288 = getelementptr inbounds i8, ptr %0, i64 384
  %289 = getelementptr inbounds i8, ptr %0, i64 420
  %290 = load i32, ptr %289, align 4, !tbaa !13
  %291 = icmp eq i32 %290, 0
  %292 = icmp sgt i32 %16, 0
  %293 = getelementptr inbounds i8, ptr %0, i64 24
  %294 = load i64, ptr %293, align 8
  %295 = inttoptr i64 %294 to ptr
  %296 = getelementptr inbounds i8, ptr %0, i64 32
  %297 = load i64, ptr %296, align 8, !tbaa !17
  %298 = inttoptr i64 %297 to ptr
  %299 = getelementptr inbounds i8, ptr %0, i64 8
  %300 = load i64, ptr %299, align 8, !tbaa !17
  %301 = getelementptr inbounds i8, ptr %0, i64 428
  %302 = load i32, ptr %301, align 4, !tbaa !14
  %303 = icmp eq i32 %302, 0
  %304 = inttoptr i64 %300 to ptr
  %305 = icmp eq i32 %302, 2
  %306 = load i64, ptr %0, align 8
  %307 = getelementptr inbounds i8, ptr %0, i64 424
  %308 = load i32, ptr %307, align 8
  %309 = icmp eq i32 %308, 0
  %310 = inttoptr i64 %306 to ptr
  %311 = icmp eq i32 %308, 2
  br label %377

312:                                              ; preds = %567, %275
  %313 = phi float [ 0.000000e+00, %275 ], [ %573, %567 ]
  %314 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %282
  store float %313, ptr %314, align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  %315 = icmp ult i32 %281, 64
  br i1 %315, label %316, label %323

316:                                              ; preds = %312
  %317 = or disjoint i32 %281, 64
  %318 = zext nneg i32 %317 to i64
  %319 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %318
  %320 = load float, ptr %319, align 4, !tbaa !20
  %321 = load float, ptr %314, align 4, !tbaa !20
  %322 = fadd float %320, %321
  store float %322, ptr %314, align 4, !tbaa !20
  br label %323

323:                                              ; preds = %316, %312
  tail call void @llvm.nvvm.barrier0()
  %324 = icmp ult i32 %281, 32
  br i1 %324, label %325, label %332

325:                                              ; preds = %323
  %326 = or disjoint i32 %281, 32
  %327 = zext nneg i32 %326 to i64
  %328 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %327
  %329 = load float, ptr %328, align 4, !tbaa !20
  %330 = load float, ptr %314, align 4, !tbaa !20
  %331 = fadd float %329, %330
  store float %331, ptr %314, align 4, !tbaa !20
  br label %332

332:                                              ; preds = %325, %323
  tail call void @llvm.nvvm.barrier0()
  %333 = icmp ult i32 %281, 16
  br i1 %333, label %334, label %341

334:                                              ; preds = %332
  %335 = or disjoint i32 %281, 16
  %336 = zext nneg i32 %335 to i64
  %337 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %336
  %338 = load float, ptr %337, align 4, !tbaa !20
  %339 = load float, ptr %314, align 4, !tbaa !20
  %340 = fadd float %338, %339
  store float %340, ptr %314, align 4, !tbaa !20
  br label %341

341:                                              ; preds = %334, %332
  tail call void @llvm.nvvm.barrier0()
  %342 = icmp ult i32 %281, 8
  br i1 %342, label %343, label %350

343:                                              ; preds = %341
  %344 = or disjoint i32 %281, 8
  %345 = zext nneg i32 %344 to i64
  %346 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %345
  %347 = load float, ptr %346, align 4, !tbaa !20
  %348 = load float, ptr %314, align 4, !tbaa !20
  %349 = fadd float %347, %348
  store float %349, ptr %314, align 4, !tbaa !20
  br label %350

350:                                              ; preds = %343, %341
  tail call void @llvm.nvvm.barrier0()
  %351 = icmp ult i32 %281, 4
  br i1 %351, label %352, label %359

352:                                              ; preds = %350
  %353 = or disjoint i32 %281, 4
  %354 = zext nneg i32 %353 to i64
  %355 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %354
  %356 = load float, ptr %355, align 4, !tbaa !20
  %357 = load float, ptr %314, align 4, !tbaa !20
  %358 = fadd float %356, %357
  store float %358, ptr %314, align 4, !tbaa !20
  br label %359

359:                                              ; preds = %352, %350
  tail call void @llvm.nvvm.barrier0()
  %360 = icmp ult i32 %281, 2
  br i1 %360, label %361, label %368

361:                                              ; preds = %359
  %362 = or disjoint i32 %281, 2
  %363 = zext nneg i32 %362 to i64
  %364 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %363
  %365 = load float, ptr %364, align 4, !tbaa !20
  %366 = load float, ptr %314, align 4, !tbaa !20
  %367 = fadd float %365, %366
  store float %367, ptr %314, align 4, !tbaa !20
  br label %368

368:                                              ; preds = %361, %359
  tail call void @llvm.nvvm.barrier0()
  %369 = icmp eq i32 %281, 0
  br i1 %369, label %370, label %374

370:                                              ; preds = %368
  %371 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 4), align 4, !tbaa !20
  %372 = load float, ptr %314, align 4, !tbaa !20
  %373 = fadd float %371, %372
  store float %373, ptr %314, align 4, !tbaa !20
  br label %374

374:                                              ; preds = %370, %368
  tail call void @llvm.nvvm.barrier0()
  %375 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  %376 = icmp eq i32 %281, 0
  br i1 %376, label %576, label %677

377:                                              ; preds = %284, %567
  %378 = phi float [ 0.000000e+00, %284 ], [ %573, %567 ]
  %379 = phi i64 [ %282, %284 ], [ %574, %567 ]
  %380 = freeze i64 %379
  %381 = freeze i64 %276
  %382 = udiv i64 %380, %381
  br i1 %116, label %418, label %383

383:                                              ; preds = %377
  %384 = mul i64 %382, %381
  %385 = sub i64 %380, %384
  br label %386

386:                                              ; preds = %383, %412
  %387 = phi i64 [ %415, %412 ], [ 0, %383 ]
  %388 = phi i32 [ %416, %412 ], [ 0, %383 ]
  %389 = phi i64 [ %414, %412 ], [ %385, %383 ]
  %390 = phi i64 [ %413, %412 ], [ %3, %383 ]
  %391 = shl nuw i32 1, %388
  %392 = and i32 %286, %391
  %393 = icmp eq i32 %392, 0
  br i1 %393, label %412, label %394

394:                                              ; preds = %386
  %395 = zext i32 %388 to i64
  %396 = getelementptr inbounds [8 x [5 x i64]], ptr %287, i64 0, i64 6, i64 %395
  %397 = load i64, ptr %396, align 8, !tbaa !17
  %398 = icmp eq i64 %397, 0
  %399 = select i1 %398, i64 %389, i64 %390
  %400 = getelementptr inbounds [5 x i32], ptr %288, i64 0, i64 %395
  %401 = load i32, ptr %400, align 4, !tbaa !14
  %402 = zext i32 %401 to i64
  %403 = freeze i64 %399
  %404 = freeze i64 %402
  %405 = udiv i64 %403, %404
  %406 = mul i64 %405, %404
  %407 = sub i64 %403, %406
  %408 = select i1 %398, i64 %390, i64 %405
  %409 = select i1 %398, i64 %405, i64 %389
  %410 = mul i64 %387, %402
  %411 = add i64 %410, %407
  br label %412

412:                                              ; preds = %394, %386
  %413 = phi i64 [ %390, %386 ], [ %408, %394 ]
  %414 = phi i64 [ %389, %386 ], [ %409, %394 ]
  %415 = phi i64 [ %387, %386 ], [ %411, %394 ]
  %416 = add nuw i32 %388, 1
  %417 = icmp eq i32 %416, %16
  br i1 %417, label %418, label %386, !llvm.loop !34

418:                                              ; preds = %412, %377
  %419 = phi i64 [ 0, %377 ], [ %415, %412 ]
  br i1 %291, label %420, label %451

420:                                              ; preds = %418
  br i1 %292, label %421, label %447

421:                                              ; preds = %420, %443
  %422 = phi i32 [ %425, %443 ], [ %16, %420 ]
  %423 = phi i64 [ %445, %443 ], [ %382, %420 ]
  %424 = phi i64 [ %444, %443 ], [ 0, %420 ]
  %425 = add nsw i32 %422, -1
  %426 = shl nuw i32 1, %425
  %427 = and i32 %286, %426
  %428 = icmp eq i32 %427, 0
  br i1 %428, label %429, label %443

429:                                              ; preds = %421
  %430 = zext nneg i32 %425 to i64
  %431 = getelementptr inbounds [5 x i32], ptr %288, i64 0, i64 %430
  %432 = load i32, ptr %431, align 4, !tbaa !14
  %433 = zext i32 %432 to i64
  %434 = freeze i64 %423
  %435 = freeze i64 %433
  %436 = udiv i64 %434, %435
  %437 = mul i64 %436, %435
  %438 = sub i64 %434, %437
  %439 = getelementptr inbounds [8 x [5 x i64]], ptr %287, i64 0, i64 3, i64 %430
  %440 = load i64, ptr %439, align 8, !tbaa !17
  %441 = mul i64 %440, %438
  %442 = add i64 %441, %424
  br label %443

443:                                              ; preds = %429, %421
  %444 = phi i64 [ %424, %421 ], [ %442, %429 ]
  %445 = phi i64 [ %423, %421 ], [ %436, %429 ]
  %446 = icmp ugt i32 %422, 1
  br i1 %446, label %421, label %447, !llvm.loop !19

447:                                              ; preds = %443, %420
  %448 = phi i64 [ 0, %420 ], [ %444, %443 ]
  %449 = getelementptr inbounds float, ptr %295, i64 %448
  %450 = load float, ptr %449, align 4, !tbaa !20
  br label %451

451:                                              ; preds = %447, %418
  %452 = phi float [ %450, %447 ], [ 0.000000e+00, %418 ]
  br i1 %292, label %453, label %479

453:                                              ; preds = %451, %475
  %454 = phi i32 [ %457, %475 ], [ %16, %451 ]
  %455 = phi i64 [ %477, %475 ], [ %382, %451 ]
  %456 = phi i64 [ %476, %475 ], [ 0, %451 ]
  %457 = add nsw i32 %454, -1
  %458 = shl nuw i32 1, %457
  %459 = and i32 %286, %458
  %460 = icmp eq i32 %459, 0
  br i1 %460, label %461, label %475

461:                                              ; preds = %453
  %462 = zext nneg i32 %457 to i64
  %463 = getelementptr inbounds [5 x i32], ptr %288, i64 0, i64 %462
  %464 = load i32, ptr %463, align 4, !tbaa !14
  %465 = zext i32 %464 to i64
  %466 = freeze i64 %455
  %467 = freeze i64 %465
  %468 = udiv i64 %466, %467
  %469 = mul i64 %468, %467
  %470 = sub i64 %466, %469
  %471 = getelementptr inbounds [8 x [5 x i64]], ptr %287, i64 0, i64 4, i64 %462
  %472 = load i64, ptr %471, align 8, !tbaa !17
  %473 = mul i64 %472, %470
  %474 = add i64 %473, %456
  br label %475

475:                                              ; preds = %461, %453
  %476 = phi i64 [ %456, %453 ], [ %474, %461 ]
  %477 = phi i64 [ %455, %453 ], [ %468, %461 ]
  %478 = icmp ugt i32 %454, 1
  br i1 %478, label %453, label %479, !llvm.loop !19

479:                                              ; preds = %475, %451
  %480 = phi i64 [ 0, %451 ], [ %476, %475 ]
  %481 = getelementptr inbounds float, ptr %298, i64 %480
  %482 = load float, ptr %481, align 4, !tbaa !20
  br i1 %292, label %483, label %510

483:                                              ; preds = %479, %500
  %484 = phi i32 [ %488, %500 ], [ %16, %479 ]
  %485 = phi i64 [ %502, %500 ], [ %382, %479 ]
  %486 = phi i64 [ %508, %500 ], [ 0, %479 ]
  %487 = phi i64 [ %501, %500 ], [ %419, %479 ]
  %488 = add nsw i32 %484, -1
  %489 = zext nneg i32 %488 to i64
  %490 = getelementptr inbounds [5 x i32], ptr %288, i64 0, i64 %489
  %491 = load i32, ptr %490, align 4, !tbaa !14
  %492 = zext i32 %491 to i64
  %493 = shl nuw i32 1, %488
  %494 = and i32 %286, %493
  %495 = icmp eq i32 %494, 0
  br i1 %495, label %498, label %496

496:                                              ; preds = %483
  %497 = udiv i64 %487, %492
  br label %500

498:                                              ; preds = %483
  %499 = udiv i64 %485, %492
  br label %500

500:                                              ; preds = %498, %496
  %501 = phi i64 [ %497, %496 ], [ %487, %498 ]
  %502 = phi i64 [ %485, %496 ], [ %499, %498 ]
  %503 = phi i64 [ %487, %496 ], [ %485, %498 ]
  %504 = urem i64 %503, %492
  %505 = getelementptr inbounds [8 x [5 x i64]], ptr %287, i64 0, i64 1, i64 %489
  %506 = load i64, ptr %505, align 8, !tbaa !17
  %507 = mul i64 %506, %504
  %508 = add i64 %507, %486
  %509 = icmp ugt i32 %484, 1
  br i1 %509, label %483, label %510, !llvm.loop !23

510:                                              ; preds = %500, %479
  %511 = phi i64 [ 0, %479 ], [ %508, %500 ]
  br i1 %303, label %512, label %515

512:                                              ; preds = %510
  %513 = getelementptr inbounds float, ptr %304, i64 %511
  %514 = load float, ptr %513, align 4, !tbaa !20
  br label %524

515:                                              ; preds = %510
  %516 = getelementptr inbounds i16, ptr %304, i64 %511
  %517 = load i16, ptr %516, align 2, !tbaa !24
  br i1 %305, label %518, label %520

518:                                              ; preds = %515
  %519 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %517) #4, !srcloc !26
  br label %524

520:                                              ; preds = %515
  %521 = zext i16 %517 to i32
  %522 = shl nuw i32 %521, 16
  %523 = bitcast i32 %522 to float
  br label %524

524:                                              ; preds = %512, %518, %520
  %525 = phi float [ %514, %512 ], [ %519, %518 ], [ %523, %520 ]
  br i1 %292, label %526, label %553

526:                                              ; preds = %524, %543
  %527 = phi i32 [ %531, %543 ], [ %16, %524 ]
  %528 = phi i64 [ %545, %543 ], [ %382, %524 ]
  %529 = phi i64 [ %551, %543 ], [ 0, %524 ]
  %530 = phi i64 [ %544, %543 ], [ %419, %524 ]
  %531 = add nsw i32 %527, -1
  %532 = zext nneg i32 %531 to i64
  %533 = getelementptr inbounds [5 x i32], ptr %288, i64 0, i64 %532
  %534 = load i32, ptr %533, align 4, !tbaa !14
  %535 = zext i32 %534 to i64
  %536 = shl nuw i32 1, %531
  %537 = and i32 %286, %536
  %538 = icmp eq i32 %537, 0
  br i1 %538, label %541, label %539

539:                                              ; preds = %526
  %540 = udiv i64 %530, %535
  br label %543

541:                                              ; preds = %526
  %542 = udiv i64 %528, %535
  br label %543

543:                                              ; preds = %541, %539
  %544 = phi i64 [ %540, %539 ], [ %530, %541 ]
  %545 = phi i64 [ %528, %539 ], [ %542, %541 ]
  %546 = phi i64 [ %530, %539 ], [ %528, %541 ]
  %547 = urem i64 %546, %535
  %548 = getelementptr inbounds [8 x [5 x i64]], ptr %287, i64 0, i64 0, i64 %532
  %549 = load i64, ptr %548, align 8, !tbaa !17
  %550 = mul i64 %549, %547
  %551 = add i64 %550, %529
  %552 = icmp ugt i32 %527, 1
  br i1 %552, label %526, label %553, !llvm.loop !23

553:                                              ; preds = %543, %524
  %554 = phi i64 [ 0, %524 ], [ %551, %543 ]
  br i1 %309, label %555, label %558

555:                                              ; preds = %553
  %556 = getelementptr inbounds float, ptr %310, i64 %554
  %557 = load float, ptr %556, align 4, !tbaa !20
  br label %567

558:                                              ; preds = %553
  %559 = getelementptr inbounds i16, ptr %310, i64 %554
  %560 = load i16, ptr %559, align 2, !tbaa !24
  br i1 %311, label %561, label %563

561:                                              ; preds = %558
  %562 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %560) #4, !srcloc !26
  br label %567

563:                                              ; preds = %558
  %564 = zext i16 %560 to i32
  %565 = shl nuw i32 %564, 16
  %566 = bitcast i32 %565 to float
  br label %567

567:                                              ; preds = %555, %561, %563
  %568 = phi float [ %557, %555 ], [ %562, %561 ], [ %566, %563 ]
  %569 = fsub float %568, %452
  %570 = select i1 %291, float %569, float %568
  %571 = fmul float %482, %570
  %572 = fmul float %525, %571
  %573 = fadd float %378, %572
  %574 = add i64 %379, 128
  %575 = icmp ult i64 %574, %280
  br i1 %575, label %377, label %312, !llvm.loop !35

576:                                              ; preds = %374
  %577 = load i32, ptr %15, align 4, !tbaa !7
  %578 = icmp eq i32 %577, 0
  br i1 %578, label %584, label %579

579:                                              ; preds = %576
  %580 = getelementptr inbounds i8, ptr %0, i64 408
  %581 = load i32, ptr %580, align 8, !tbaa !12
  %582 = getelementptr inbounds i8, ptr %0, i64 64
  %583 = getelementptr inbounds i8, ptr %0, i64 384
  br label %592

584:                                              ; preds = %618, %576
  %585 = phi i64 [ 0, %576 ], [ %621, %618 ]
  %586 = icmp sgt i32 %577, 0
  br i1 %586, label %587, label %647

587:                                              ; preds = %584
  %588 = getelementptr inbounds i8, ptr %0, i64 384
  %589 = getelementptr inbounds i8, ptr %0, i64 408
  %590 = load i32, ptr %589, align 8, !tbaa !12
  %591 = getelementptr inbounds i8, ptr %0, i64 64
  br label %624

592:                                              ; preds = %579, %618
  %593 = phi i64 [ 0, %579 ], [ %621, %618 ]
  %594 = phi i32 [ 0, %579 ], [ %622, %618 ]
  %595 = phi i64 [ 0, %579 ], [ %620, %618 ]
  %596 = phi i64 [ %3, %579 ], [ %619, %618 ]
  %597 = shl nuw i32 1, %594
  %598 = and i32 %581, %597
  %599 = icmp eq i32 %598, 0
  br i1 %599, label %618, label %600

600:                                              ; preds = %592
  %601 = zext i32 %594 to i64
  %602 = getelementptr inbounds [8 x [5 x i64]], ptr %582, i64 0, i64 6, i64 %601
  %603 = load i64, ptr %602, align 8, !tbaa !17
  %604 = icmp eq i64 %603, 0
  %605 = select i1 %604, i64 %595, i64 %596
  %606 = getelementptr inbounds [5 x i32], ptr %583, i64 0, i64 %601
  %607 = load i32, ptr %606, align 4, !tbaa !14
  %608 = zext i32 %607 to i64
  %609 = freeze i64 %605
  %610 = freeze i64 %608
  %611 = udiv i64 %609, %610
  %612 = mul i64 %611, %610
  %613 = sub i64 %609, %612
  %614 = select i1 %604, i64 %596, i64 %611
  %615 = select i1 %604, i64 %611, i64 %595
  %616 = mul i64 %593, %608
  %617 = add i64 %616, %613
  br label %618

618:                                              ; preds = %600, %592
  %619 = phi i64 [ %596, %592 ], [ %614, %600 ]
  %620 = phi i64 [ %595, %592 ], [ %615, %600 ]
  %621 = phi i64 [ %593, %592 ], [ %617, %600 ]
  %622 = add nuw i32 %594, 1
  %623 = icmp eq i32 %622, %577
  br i1 %623, label %584, label %592, !llvm.loop !34

624:                                              ; preds = %587, %638
  %625 = phi i32 [ %577, %587 ], [ %628, %638 ]
  %626 = phi i64 [ 0, %587 ], [ %645, %638 ]
  %627 = phi i64 [ %585, %587 ], [ %639, %638 ]
  %628 = add nsw i32 %625, -1
  %629 = zext nneg i32 %628 to i64
  %630 = getelementptr inbounds [5 x i32], ptr %588, i64 0, i64 %629
  %631 = load i32, ptr %630, align 4, !tbaa !14
  %632 = zext i32 %631 to i64
  %633 = shl nuw i32 1, %628
  %634 = and i32 %590, %633
  %635 = icmp eq i32 %634, 0
  br i1 %635, label %638, label %636

636:                                              ; preds = %624
  %637 = udiv i64 %627, %632
  br label %638

638:                                              ; preds = %624, %636
  %639 = phi i64 [ %637, %636 ], [ %627, %624 ]
  %640 = phi i64 [ %627, %636 ], [ 0, %624 ]
  %641 = urem i64 %640, %632
  %642 = getelementptr inbounds [8 x [5 x i64]], ptr %591, i64 0, i64 6, i64 %629
  %643 = load i64, ptr %642, align 8, !tbaa !17
  %644 = mul i64 %643, %641
  %645 = add i64 %644, %626
  %646 = icmp ugt i32 %625, 1
  br i1 %646, label %624, label %647, !llvm.loop !23

647:                                              ; preds = %638, %584
  %648 = phi i64 [ 0, %584 ], [ %645, %638 ]
  %649 = load i64, ptr %7, align 8, !tbaa !17
  %650 = getelementptr inbounds i8, ptr %0, i64 448
  %651 = load i32, ptr %650, align 8, !tbaa !14
  switch i32 %651, label %657 [
    i32 0, label %652
    i32 2, label %655
  ]

652:                                              ; preds = %647
  %653 = inttoptr i64 %649 to ptr
  %654 = getelementptr inbounds float, ptr %653, i64 %648
  store float %375, ptr %654, align 4, !tbaa !20
  br label %677

655:                                              ; preds = %647
  %656 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %375) #4, !srcloc !28
  br label %673

657:                                              ; preds = %647
  %658 = bitcast float %375 to i32
  %659 = tail call float @llvm.fabs.f32(float %375)
  %660 = bitcast float %659 to i32
  %661 = icmp ugt i32 %660, 2139095040
  br i1 %661, label %662, label %666

662:                                              ; preds = %657
  %663 = lshr i32 %658, 16
  %664 = trunc nuw i32 %663 to i16
  %665 = or i16 %664, 64
  br label %673

666:                                              ; preds = %657
  %667 = add i32 %658, 32767
  %668 = lshr i32 %658, 16
  %669 = and i32 %668, 1
  %670 = add i32 %667, %669
  %671 = lshr i32 %670, 16
  %672 = trunc nuw i32 %671 to i16
  br label %673

673:                                              ; preds = %666, %662, %655
  %674 = phi i16 [ %656, %655 ], [ %665, %662 ], [ %672, %666 ]
  %675 = inttoptr i64 %649 to ptr
  %676 = getelementptr inbounds i16, ptr %675, i64 %648
  store i16 %674, ptr %676, align 2, !tbaa !24
  br label %677

677:                                              ; preds = %132, %673, %652, %374, %205, %113
  %678 = load i64, ptr %10, align 8, !tbaa !17
  %679 = icmp eq i64 %678, 0
  br i1 %679, label %1118, label %680

680:                                              ; preds = %677
  %681 = load i32, ptr %15, align 4, !tbaa !7
  %682 = icmp eq i32 %681, 0
  br i1 %682, label %771, label %683

683:                                              ; preds = %680
  %684 = getelementptr inbounds i8, ptr %0, i64 408
  %685 = load i32, ptr %684, align 8, !tbaa !12
  %686 = getelementptr inbounds i8, ptr %0, i64 384
  %687 = getelementptr inbounds i8, ptr %0, i64 64
  br label %688

688:                                              ; preds = %683, %702
  %689 = phi i32 [ 0, %683 ], [ %703, %702 ]
  %690 = shl nuw i32 1, %689
  %691 = and i32 %685, %690
  %692 = icmp eq i32 %691, 0
  br i1 %692, label %693, label %702

693:                                              ; preds = %688
  %694 = zext i32 %689 to i64
  %695 = getelementptr inbounds [5 x i32], ptr %686, i64 0, i64 %694
  %696 = load i32, ptr %695, align 4, !tbaa !14
  %697 = icmp ugt i32 %696, 1
  br i1 %697, label %698, label %702

698:                                              ; preds = %693
  %699 = getelementptr inbounds [8 x [5 x i64]], ptr %687, i64 0, i64 7, i64 %694
  %700 = load i64, ptr %699, align 8, !tbaa !17
  %701 = icmp eq i64 %700, 0
  br i1 %701, label %702, label %1118

702:                                              ; preds = %698, %693, %688
  %703 = add nuw i32 %689, 1
  %704 = icmp eq i32 %703, %681
  br i1 %704, label %705, label %688, !llvm.loop !30

705:                                              ; preds = %702
  %706 = getelementptr inbounds i8, ptr %0, i64 408
  %707 = load i32, ptr %706, align 8, !tbaa !12
  %708 = getelementptr inbounds i8, ptr %0, i64 64
  %709 = getelementptr inbounds i8, ptr %0, i64 384
  %710 = and i32 %681, 1
  %711 = icmp eq i32 %681, 1
  br i1 %711, label %752, label %712

712:                                              ; preds = %705
  %713 = and i32 %681, -2
  br label %714

714:                                              ; preds = %747, %712
  %715 = phi i32 [ 0, %712 ], [ %749, %747 ]
  %716 = phi i64 [ 1, %712 ], [ %748, %747 ]
  %717 = phi i32 [ 0, %712 ], [ %750, %747 ]
  %718 = shl nuw i32 1, %715
  %719 = and i32 %707, %718
  %720 = icmp eq i32 %719, 0
  br i1 %720, label %731, label %721

721:                                              ; preds = %714
  %722 = zext i32 %715 to i64
  %723 = getelementptr inbounds [8 x [5 x i64]], ptr %708, i64 0, i64 7, i64 %722
  %724 = load i64, ptr %723, align 8, !tbaa !17
  %725 = icmp eq i64 %724, 0
  br i1 %725, label %731, label %726

726:                                              ; preds = %721
  %727 = getelementptr inbounds [5 x i32], ptr %709, i64 0, i64 %722
  %728 = load i32, ptr %727, align 8, !tbaa !14
  %729 = zext i32 %728 to i64
  %730 = mul i64 %716, %729
  br label %731

731:                                              ; preds = %726, %721, %714
  %732 = phi i64 [ %730, %726 ], [ %716, %721 ], [ %716, %714 ]
  %733 = shl nuw i32 2, %715
  %734 = and i32 %707, %733
  %735 = icmp eq i32 %734, 0
  br i1 %735, label %747, label %736

736:                                              ; preds = %731
  %737 = or disjoint i32 %715, 1
  %738 = zext i32 %737 to i64
  %739 = getelementptr inbounds [8 x [5 x i64]], ptr %708, i64 0, i64 7, i64 %738
  %740 = load i64, ptr %739, align 8, !tbaa !17
  %741 = icmp eq i64 %740, 0
  br i1 %741, label %747, label %742

742:                                              ; preds = %736
  %743 = getelementptr inbounds [5 x i32], ptr %709, i64 0, i64 %738
  %744 = load i32, ptr %743, align 4, !tbaa !14
  %745 = zext i32 %744 to i64
  %746 = mul i64 %732, %745
  br label %747

747:                                              ; preds = %742, %736, %731
  %748 = phi i64 [ %746, %742 ], [ %732, %736 ], [ %732, %731 ]
  %749 = add nuw i32 %715, 2
  %750 = add i32 %717, 2
  %751 = icmp eq i32 %750, %713
  br i1 %751, label %752, label %714, !llvm.loop !31

752:                                              ; preds = %747, %705
  %753 = phi i64 [ poison, %705 ], [ %748, %747 ]
  %754 = phi i32 [ 0, %705 ], [ %749, %747 ]
  %755 = phi i64 [ 1, %705 ], [ %748, %747 ]
  %756 = icmp eq i32 %710, 0
  br i1 %756, label %771, label %757

757:                                              ; preds = %752
  %758 = shl nuw i32 1, %754
  %759 = and i32 %707, %758
  %760 = icmp eq i32 %759, 0
  br i1 %760, label %771, label %761

761:                                              ; preds = %757
  %762 = zext i32 %754 to i64
  %763 = getelementptr inbounds [8 x [5 x i64]], ptr %708, i64 0, i64 7, i64 %762
  %764 = load i64, ptr %763, align 8, !tbaa !17
  %765 = icmp eq i64 %764, 0
  br i1 %765, label %771, label %766

766:                                              ; preds = %761
  %767 = getelementptr inbounds [5 x i32], ptr %709, i64 0, i64 %762
  %768 = load i32, ptr %767, align 4, !tbaa !14
  %769 = zext i32 %768 to i64
  %770 = mul i64 %755, %769
  br label %771

771:                                              ; preds = %752, %766, %761, %757, %680
  %772 = phi i64 [ 1, %680 ], [ %753, %752 ], [ %770, %766 ], [ %755, %761 ], [ %755, %757 ]
  %773 = icmp ugt i64 %772, %3
  br i1 %773, label %774, label %1118

774:                                              ; preds = %771
  br i1 %682, label %841, label %775

775:                                              ; preds = %774
  %776 = getelementptr inbounds i8, ptr %0, i64 408
  %777 = load i32, ptr %776, align 8, !tbaa !12
  %778 = getelementptr inbounds i8, ptr %0, i64 64
  %779 = getelementptr inbounds i8, ptr %0, i64 384
  %780 = and i32 %681, 1
  %781 = icmp eq i32 %681, 1
  br i1 %781, label %822, label %782

782:                                              ; preds = %775
  %783 = and i32 %681, -2
  br label %784

784:                                              ; preds = %817, %782
  %785 = phi i32 [ 0, %782 ], [ %819, %817 ]
  %786 = phi i64 [ 1, %782 ], [ %818, %817 ]
  %787 = phi i32 [ 0, %782 ], [ %820, %817 ]
  %788 = shl nuw i32 1, %785
  %789 = and i32 %777, %788
  %790 = icmp eq i32 %789, 0
  br i1 %790, label %801, label %791

791:                                              ; preds = %784
  %792 = zext i32 %785 to i64
  %793 = getelementptr inbounds [8 x [5 x i64]], ptr %778, i64 0, i64 7, i64 %792
  %794 = load i64, ptr %793, align 8, !tbaa !17
  %795 = icmp eq i64 %794, 0
  br i1 %795, label %796, label %801

796:                                              ; preds = %791
  %797 = getelementptr inbounds [5 x i32], ptr %779, i64 0, i64 %792
  %798 = load i32, ptr %797, align 8, !tbaa !14
  %799 = zext i32 %798 to i64
  %800 = mul i64 %786, %799
  br label %801

801:                                              ; preds = %796, %791, %784
  %802 = phi i64 [ %800, %796 ], [ %786, %791 ], [ %786, %784 ]
  %803 = shl nuw i32 2, %785
  %804 = and i32 %777, %803
  %805 = icmp eq i32 %804, 0
  br i1 %805, label %817, label %806

806:                                              ; preds = %801
  %807 = or disjoint i32 %785, 1
  %808 = zext i32 %807 to i64
  %809 = getelementptr inbounds [8 x [5 x i64]], ptr %778, i64 0, i64 7, i64 %808
  %810 = load i64, ptr %809, align 8, !tbaa !17
  %811 = icmp eq i64 %810, 0
  br i1 %811, label %812, label %817

812:                                              ; preds = %806
  %813 = getelementptr inbounds [5 x i32], ptr %779, i64 0, i64 %808
  %814 = load i32, ptr %813, align 4, !tbaa !14
  %815 = zext i32 %814 to i64
  %816 = mul i64 %802, %815
  br label %817

817:                                              ; preds = %812, %806, %801
  %818 = phi i64 [ %816, %812 ], [ %802, %806 ], [ %802, %801 ]
  %819 = add nuw i32 %785, 2
  %820 = add i32 %787, 2
  %821 = icmp eq i32 %820, %783
  br i1 %821, label %822, label %784, !llvm.loop !32

822:                                              ; preds = %817, %775
  %823 = phi i64 [ poison, %775 ], [ %818, %817 ]
  %824 = phi i32 [ 0, %775 ], [ %819, %817 ]
  %825 = phi i64 [ 1, %775 ], [ %818, %817 ]
  %826 = icmp eq i32 %780, 0
  br i1 %826, label %841, label %827

827:                                              ; preds = %822
  %828 = shl nuw i32 1, %824
  %829 = and i32 %777, %828
  %830 = icmp eq i32 %829, 0
  br i1 %830, label %841, label %831

831:                                              ; preds = %827
  %832 = zext i32 %824 to i64
  %833 = getelementptr inbounds [8 x [5 x i64]], ptr %778, i64 0, i64 7, i64 %832
  %834 = load i64, ptr %833, align 8, !tbaa !17
  %835 = icmp eq i64 %834, 0
  br i1 %835, label %836, label %841

836:                                              ; preds = %831
  %837 = getelementptr inbounds [5 x i32], ptr %779, i64 0, i64 %832
  %838 = load i32, ptr %837, align 4, !tbaa !14
  %839 = zext i32 %838 to i64
  %840 = mul i64 %825, %839
  br label %841

841:                                              ; preds = %822, %836, %831, %827, %774
  %842 = phi i64 [ 1, %774 ], [ %823, %822 ], [ %840, %836 ], [ %825, %831 ], [ %825, %827 ]
  %843 = getelementptr inbounds i8, ptr %0, i64 412
  %844 = load i32, ptr %843, align 4, !tbaa !33
  %845 = zext i32 %844 to i64
  %846 = mul i64 %842, %845
  %847 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %848 = zext nneg i32 %847 to i64
  %849 = icmp ugt i64 %846, %848
  br i1 %849, label %850, label %863

850:                                              ; preds = %841
  %851 = getelementptr inbounds i8, ptr %0, i64 408
  %852 = load i32, ptr %851, align 8
  %853 = getelementptr inbounds i8, ptr %0, i64 64
  %854 = getelementptr inbounds i8, ptr %0, i64 384
  %855 = icmp sgt i32 %681, 0
  %856 = getelementptr inbounds i8, ptr %0, i64 8
  %857 = load i64, ptr %856, align 8, !tbaa !17
  %858 = getelementptr inbounds i8, ptr %0, i64 428
  %859 = load i32, ptr %858, align 4, !tbaa !14
  %860 = icmp eq i32 %859, 0
  %861 = inttoptr i64 %857 to ptr
  %862 = icmp eq i32 %859, 2
  br label %928

863:                                              ; preds = %1012, %841
  %864 = phi float [ 0.000000e+00, %841 ], [ %1014, %1012 ]
  %865 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %848
  store float %864, ptr %865, align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  %866 = icmp ult i32 %847, 64
  br i1 %866, label %867, label %874

867:                                              ; preds = %863
  %868 = or disjoint i32 %847, 64
  %869 = zext nneg i32 %868 to i64
  %870 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %869
  %871 = load float, ptr %870, align 4, !tbaa !20
  %872 = load float, ptr %865, align 4, !tbaa !20
  %873 = fadd float %871, %872
  store float %873, ptr %865, align 4, !tbaa !20
  br label %874

874:                                              ; preds = %867, %863
  tail call void @llvm.nvvm.barrier0()
  %875 = icmp ult i32 %847, 32
  br i1 %875, label %876, label %883

876:                                              ; preds = %874
  %877 = or disjoint i32 %847, 32
  %878 = zext nneg i32 %877 to i64
  %879 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %878
  %880 = load float, ptr %879, align 4, !tbaa !20
  %881 = load float, ptr %865, align 4, !tbaa !20
  %882 = fadd float %880, %881
  store float %882, ptr %865, align 4, !tbaa !20
  br label %883

883:                                              ; preds = %876, %874
  tail call void @llvm.nvvm.barrier0()
  %884 = icmp ult i32 %847, 16
  br i1 %884, label %885, label %892

885:                                              ; preds = %883
  %886 = or disjoint i32 %847, 16
  %887 = zext nneg i32 %886 to i64
  %888 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %887
  %889 = load float, ptr %888, align 4, !tbaa !20
  %890 = load float, ptr %865, align 4, !tbaa !20
  %891 = fadd float %889, %890
  store float %891, ptr %865, align 4, !tbaa !20
  br label %892

892:                                              ; preds = %885, %883
  tail call void @llvm.nvvm.barrier0()
  %893 = icmp ult i32 %847, 8
  br i1 %893, label %894, label %901

894:                                              ; preds = %892
  %895 = or disjoint i32 %847, 8
  %896 = zext nneg i32 %895 to i64
  %897 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %896
  %898 = load float, ptr %897, align 4, !tbaa !20
  %899 = load float, ptr %865, align 4, !tbaa !20
  %900 = fadd float %898, %899
  store float %900, ptr %865, align 4, !tbaa !20
  br label %901

901:                                              ; preds = %894, %892
  tail call void @llvm.nvvm.barrier0()
  %902 = icmp ult i32 %847, 4
  br i1 %902, label %903, label %910

903:                                              ; preds = %901
  %904 = or disjoint i32 %847, 4
  %905 = zext nneg i32 %904 to i64
  %906 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %905
  %907 = load float, ptr %906, align 4, !tbaa !20
  %908 = load float, ptr %865, align 4, !tbaa !20
  %909 = fadd float %907, %908
  store float %909, ptr %865, align 4, !tbaa !20
  br label %910

910:                                              ; preds = %903, %901
  tail call void @llvm.nvvm.barrier0()
  %911 = icmp ult i32 %847, 2
  br i1 %911, label %912, label %919

912:                                              ; preds = %910
  %913 = or disjoint i32 %847, 2
  %914 = zext nneg i32 %913 to i64
  %915 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 %914
  %916 = load float, ptr %915, align 4, !tbaa !20
  %917 = load float, ptr %865, align 4, !tbaa !20
  %918 = fadd float %916, %917
  store float %918, ptr %865, align 4, !tbaa !20
  br label %919

919:                                              ; preds = %912, %910
  tail call void @llvm.nvvm.barrier0()
  %920 = icmp eq i32 %847, 0
  br i1 %920, label %921, label %925

921:                                              ; preds = %919
  %922 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), i64 4), align 4, !tbaa !20
  %923 = load float, ptr %865, align 4, !tbaa !20
  %924 = fadd float %922, %923
  store float %924, ptr %865, align 4, !tbaa !20
  br label %925

925:                                              ; preds = %921, %919
  tail call void @llvm.nvvm.barrier0()
  %926 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ30nvk_cudnn_norm_backward_affineE7scratch to ptr), align 4, !tbaa !20
  tail call void @llvm.nvvm.barrier0()
  %927 = icmp eq i32 %847, 0
  br i1 %927, label %1017, label %1118

928:                                              ; preds = %850, %1012
  %929 = phi float [ 0.000000e+00, %850 ], [ %1014, %1012 ]
  %930 = phi i64 [ %848, %850 ], [ %1015, %1012 ]
  %931 = freeze i64 %930
  %932 = freeze i64 %842
  %933 = udiv i64 %931, %932
  br i1 %682, label %969, label %934

934:                                              ; preds = %928
  %935 = mul i64 %933, %932
  %936 = sub i64 %931, %935
  br label %937

937:                                              ; preds = %934, %963
  %938 = phi i64 [ %966, %963 ], [ 0, %934 ]
  %939 = phi i32 [ %967, %963 ], [ 0, %934 ]
  %940 = phi i64 [ %965, %963 ], [ %936, %934 ]
  %941 = phi i64 [ %964, %963 ], [ %3, %934 ]
  %942 = shl nuw i32 1, %939
  %943 = and i32 %852, %942
  %944 = icmp eq i32 %943, 0
  br i1 %944, label %963, label %945

945:                                              ; preds = %937
  %946 = zext i32 %939 to i64
  %947 = getelementptr inbounds [8 x [5 x i64]], ptr %853, i64 0, i64 7, i64 %946
  %948 = load i64, ptr %947, align 8, !tbaa !17
  %949 = icmp eq i64 %948, 0
  %950 = select i1 %949, i64 %940, i64 %941
  %951 = getelementptr inbounds [5 x i32], ptr %854, i64 0, i64 %946
  %952 = load i32, ptr %951, align 4, !tbaa !14
  %953 = zext i32 %952 to i64
  %954 = freeze i64 %950
  %955 = freeze i64 %953
  %956 = udiv i64 %954, %955
  %957 = mul i64 %956, %955
  %958 = sub i64 %954, %957
  %959 = select i1 %949, i64 %941, i64 %956
  %960 = select i1 %949, i64 %956, i64 %940
  %961 = mul i64 %938, %953
  %962 = add i64 %961, %958
  br label %963

963:                                              ; preds = %945, %937
  %964 = phi i64 [ %941, %937 ], [ %959, %945 ]
  %965 = phi i64 [ %940, %937 ], [ %960, %945 ]
  %966 = phi i64 [ %938, %937 ], [ %962, %945 ]
  %967 = add nuw i32 %939, 1
  %968 = icmp eq i32 %967, %681
  br i1 %968, label %969, label %937, !llvm.loop !34

969:                                              ; preds = %963, %928
  %970 = phi i64 [ 0, %928 ], [ %966, %963 ]
  br i1 %855, label %971, label %998

971:                                              ; preds = %969, %988
  %972 = phi i32 [ %976, %988 ], [ %681, %969 ]
  %973 = phi i64 [ %990, %988 ], [ %933, %969 ]
  %974 = phi i64 [ %996, %988 ], [ 0, %969 ]
  %975 = phi i64 [ %989, %988 ], [ %970, %969 ]
  %976 = add nsw i32 %972, -1
  %977 = zext nneg i32 %976 to i64
  %978 = getelementptr inbounds [5 x i32], ptr %854, i64 0, i64 %977
  %979 = load i32, ptr %978, align 4, !tbaa !14
  %980 = zext i32 %979 to i64
  %981 = shl nuw i32 1, %976
  %982 = and i32 %852, %981
  %983 = icmp eq i32 %982, 0
  br i1 %983, label %986, label %984

984:                                              ; preds = %971
  %985 = udiv i64 %975, %980
  br label %988

986:                                              ; preds = %971
  %987 = udiv i64 %973, %980
  br label %988

988:                                              ; preds = %986, %984
  %989 = phi i64 [ %985, %984 ], [ %975, %986 ]
  %990 = phi i64 [ %973, %984 ], [ %987, %986 ]
  %991 = phi i64 [ %975, %984 ], [ %973, %986 ]
  %992 = urem i64 %991, %980
  %993 = getelementptr inbounds [8 x [5 x i64]], ptr %853, i64 0, i64 1, i64 %977
  %994 = load i64, ptr %993, align 8, !tbaa !17
  %995 = mul i64 %994, %992
  %996 = add i64 %995, %974
  %997 = icmp ugt i32 %972, 1
  br i1 %997, label %971, label %998, !llvm.loop !23

998:                                              ; preds = %988, %969
  %999 = phi i64 [ 0, %969 ], [ %996, %988 ]
  br i1 %860, label %1000, label %1003

1000:                                             ; preds = %998
  %1001 = getelementptr inbounds float, ptr %861, i64 %999
  %1002 = load float, ptr %1001, align 4, !tbaa !20
  br label %1012

1003:                                             ; preds = %998
  %1004 = getelementptr inbounds i16, ptr %861, i64 %999
  %1005 = load i16, ptr %1004, align 2, !tbaa !24
  br i1 %862, label %1006, label %1008

1006:                                             ; preds = %1003
  %1007 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %1005) #4, !srcloc !26
  br label %1012

1008:                                             ; preds = %1003
  %1009 = zext i16 %1005 to i32
  %1010 = shl nuw i32 %1009, 16
  %1011 = bitcast i32 %1010 to float
  br label %1012

1012:                                             ; preds = %1000, %1006, %1008
  %1013 = phi float [ %1002, %1000 ], [ %1007, %1006 ], [ %1011, %1008 ]
  %1014 = fadd float %929, %1013
  %1015 = add i64 %930, 128
  %1016 = icmp ult i64 %1015, %846
  br i1 %1016, label %928, label %863, !llvm.loop !35

1017:                                             ; preds = %925
  %1018 = load i32, ptr %15, align 4, !tbaa !7
  %1019 = icmp eq i32 %1018, 0
  br i1 %1019, label %1025, label %1020

1020:                                             ; preds = %1017
  %1021 = getelementptr inbounds i8, ptr %0, i64 408
  %1022 = load i32, ptr %1021, align 8, !tbaa !12
  %1023 = getelementptr inbounds i8, ptr %0, i64 64
  %1024 = getelementptr inbounds i8, ptr %0, i64 384
  br label %1033

1025:                                             ; preds = %1059, %1017
  %1026 = phi i64 [ 0, %1017 ], [ %1062, %1059 ]
  %1027 = icmp sgt i32 %1018, 0
  br i1 %1027, label %1028, label %1088

1028:                                             ; preds = %1025
  %1029 = getelementptr inbounds i8, ptr %0, i64 384
  %1030 = getelementptr inbounds i8, ptr %0, i64 408
  %1031 = load i32, ptr %1030, align 8, !tbaa !12
  %1032 = getelementptr inbounds i8, ptr %0, i64 64
  br label %1065

1033:                                             ; preds = %1020, %1059
  %1034 = phi i64 [ 0, %1020 ], [ %1062, %1059 ]
  %1035 = phi i32 [ 0, %1020 ], [ %1063, %1059 ]
  %1036 = phi i64 [ 0, %1020 ], [ %1061, %1059 ]
  %1037 = phi i64 [ %3, %1020 ], [ %1060, %1059 ]
  %1038 = shl nuw i32 1, %1035
  %1039 = and i32 %1022, %1038
  %1040 = icmp eq i32 %1039, 0
  br i1 %1040, label %1059, label %1041

1041:                                             ; preds = %1033
  %1042 = zext i32 %1035 to i64
  %1043 = getelementptr inbounds [8 x [5 x i64]], ptr %1023, i64 0, i64 7, i64 %1042
  %1044 = load i64, ptr %1043, align 8, !tbaa !17
  %1045 = icmp eq i64 %1044, 0
  %1046 = select i1 %1045, i64 %1036, i64 %1037
  %1047 = getelementptr inbounds [5 x i32], ptr %1024, i64 0, i64 %1042
  %1048 = load i32, ptr %1047, align 4, !tbaa !14
  %1049 = zext i32 %1048 to i64
  %1050 = freeze i64 %1046
  %1051 = freeze i64 %1049
  %1052 = udiv i64 %1050, %1051
  %1053 = mul i64 %1052, %1051
  %1054 = sub i64 %1050, %1053
  %1055 = select i1 %1045, i64 %1037, i64 %1052
  %1056 = select i1 %1045, i64 %1052, i64 %1036
  %1057 = mul i64 %1034, %1049
  %1058 = add i64 %1057, %1054
  br label %1059

1059:                                             ; preds = %1041, %1033
  %1060 = phi i64 [ %1037, %1033 ], [ %1055, %1041 ]
  %1061 = phi i64 [ %1036, %1033 ], [ %1056, %1041 ]
  %1062 = phi i64 [ %1034, %1033 ], [ %1058, %1041 ]
  %1063 = add nuw i32 %1035, 1
  %1064 = icmp eq i32 %1063, %1018
  br i1 %1064, label %1025, label %1033, !llvm.loop !34

1065:                                             ; preds = %1028, %1079
  %1066 = phi i32 [ %1018, %1028 ], [ %1069, %1079 ]
  %1067 = phi i64 [ 0, %1028 ], [ %1086, %1079 ]
  %1068 = phi i64 [ %1026, %1028 ], [ %1080, %1079 ]
  %1069 = add nsw i32 %1066, -1
  %1070 = zext nneg i32 %1069 to i64
  %1071 = getelementptr inbounds [5 x i32], ptr %1029, i64 0, i64 %1070
  %1072 = load i32, ptr %1071, align 4, !tbaa !14
  %1073 = zext i32 %1072 to i64
  %1074 = shl nuw i32 1, %1069
  %1075 = and i32 %1031, %1074
  %1076 = icmp eq i32 %1075, 0
  br i1 %1076, label %1079, label %1077

1077:                                             ; preds = %1065
  %1078 = udiv i64 %1068, %1073
  br label %1079

1079:                                             ; preds = %1065, %1077
  %1080 = phi i64 [ %1078, %1077 ], [ %1068, %1065 ]
  %1081 = phi i64 [ %1068, %1077 ], [ 0, %1065 ]
  %1082 = urem i64 %1081, %1073
  %1083 = getelementptr inbounds [8 x [5 x i64]], ptr %1032, i64 0, i64 7, i64 %1070
  %1084 = load i64, ptr %1083, align 8, !tbaa !17
  %1085 = mul i64 %1084, %1082
  %1086 = add i64 %1085, %1067
  %1087 = icmp ugt i32 %1066, 1
  br i1 %1087, label %1065, label %1088, !llvm.loop !23

1088:                                             ; preds = %1079, %1025
  %1089 = phi i64 [ 0, %1025 ], [ %1086, %1079 ]
  %1090 = load i64, ptr %10, align 8, !tbaa !17
  %1091 = getelementptr inbounds i8, ptr %0, i64 452
  %1092 = load i32, ptr %1091, align 4, !tbaa !14
  switch i32 %1092, label %1098 [
    i32 0, label %1093
    i32 2, label %1096
  ]

1093:                                             ; preds = %1088
  %1094 = inttoptr i64 %1090 to ptr
  %1095 = getelementptr inbounds float, ptr %1094, i64 %1089
  store float %926, ptr %1095, align 4, !tbaa !20
  br label %1118

1096:                                             ; preds = %1088
  %1097 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %926) #4, !srcloc !28
  br label %1114

1098:                                             ; preds = %1088
  %1099 = bitcast float %926 to i32
  %1100 = tail call float @llvm.fabs.f32(float %926)
  %1101 = bitcast float %1100 to i32
  %1102 = icmp ugt i32 %1101, 2139095040
  br i1 %1102, label %1103, label %1107

1103:                                             ; preds = %1098
  %1104 = lshr i32 %1099, 16
  %1105 = trunc nuw i32 %1104 to i16
  %1106 = or i16 %1105, 64
  br label %1114

1107:                                             ; preds = %1098
  %1108 = add i32 %1099, 32767
  %1109 = lshr i32 %1099, 16
  %1110 = and i32 %1109, 1
  %1111 = add i32 %1108, %1110
  %1112 = lshr i32 %1111, 16
  %1113 = trunc nuw i32 %1112 to i16
  br label %1114

1114:                                             ; preds = %1107, %1103, %1096
  %1115 = phi i16 [ %1097, %1096 ], [ %1106, %1103 ], [ %1113, %1107 ]
  %1116 = inttoptr i64 %1090 to ptr
  %1117 = getelementptr inbounds i16, ptr %1116, i64 %1089
  store i16 %1115, ptr %1117, align 2, !tbaa !24
  br label %1118

1118:                                             ; preds = %698, %1114, %1093, %677, %771, %925, %1, %108, %6
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier0() #2

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #3

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nounwind }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3}
!nvvm.annotations = !{!4, !5}
!llvm.ident = !{!6}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!3 = !{i32 7, !"frame-pointer", i32 2}
!4 = !{ptr @nvk_cudnn_norm_backward_data, !"kernel", i32 1}
!5 = !{ptr @nvk_cudnn_norm_backward_affine, !"kernel", i32 1}
!6 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!7 = !{!8, !11, i64 404}
!8 = !{!"_ZTS30nvk_cudnn_norm_backward_params", !9, i64 0, !9, i64 64, !9, i64 384, !11, i64 404, !11, i64 408, !11, i64 412, !11, i64 416, !11, i64 420, !9, i64 424}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!"int", !9, i64 0}
!12 = !{!8, !11, i64 408}
!13 = !{!8, !11, i64 420}
!14 = !{!11, !11, i64 0}
!15 = distinct !{!15, !16}
!16 = !{!"llvm.loop.mustprogress"}
!17 = !{!18, !18, i64 0}
!18 = !{!"long long", !9, i64 0}
!19 = distinct !{!19, !16}
!20 = !{!21, !21, i64 0}
!21 = !{!"float", !9, i64 0}
!22 = !{!8, !11, i64 416}
!23 = distinct !{!23, !16}
!24 = !{!25, !25, i64 0}
!25 = !{!"short", !9, i64 0}
!26 = !{i64 1719}
!27 = distinct !{!27, !16}
!28 = !{i64 2387}
!29 = distinct !{!29, !16}
!30 = distinct !{!30, !16}
!31 = distinct !{!31, !16}
!32 = distinct !{!32, !16}
!33 = !{!8, !11, i64 412}
!34 = distinct !{!34, !16}
!35 = distinct !{!35, !16}
