; ModuleID = 'norm_forward.cu'
source_filename = "norm_forward.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_norm_forward_params = type { [6 x i64], [6 x [5 x i64]], [5 x i32], i32, i32, i32, i32, i32, [4 x i32], float, i32 }

@_ZZ22nvk_cudnn_norm_forwardE7scratch = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_norm_forward(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_norm_forward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %3 = zext nneg i32 %2 to i64
  %4 = getelementptr inbounds i8, ptr %0, i64 308
  %5 = load i32, ptr %4, align 4
  %6 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %7 = icmp eq i32 %6, 128
  %8 = add i32 %5, -2
  %9 = icmp ult i32 %8, 4
  %10 = select i1 %7, i1 %9, i1 false
  %11 = getelementptr inbounds i8, ptr %0, i64 312
  %12 = load i32, ptr %11, align 8
  %13 = icmp ne i32 %12, 0
  %14 = select i1 %10, i1 %13, i1 false
  br i1 %14, label %15, label %652

15:                                               ; preds = %1
  %16 = lshr i32 %12, %5
  %17 = icmp eq i32 %16, 0
  %18 = getelementptr inbounds i8, ptr %0, i64 316
  %19 = load i32, ptr %18, align 4
  %20 = icmp ne i32 %19, 0
  %21 = select i1 %17, i1 %20, i1 false
  %22 = getelementptr inbounds i8, ptr %0, i64 320
  %23 = load i32, ptr %22, align 8
  %24 = icmp ne i32 %23, 0
  %25 = select i1 %21, i1 %24, i1 false
  br i1 %25, label %26, label %652

26:                                               ; preds = %15
  %27 = icmp uge i32 %2, %19
  %28 = load i64, ptr %0, align 8
  %29 = icmp eq i64 %28, 0
  %30 = select i1 %27, i1 true, i1 %29
  %31 = getelementptr inbounds i8, ptr %0, i64 8
  %32 = load i64, ptr %31, align 8
  %33 = icmp eq i64 %32, 0
  %34 = select i1 %30, i1 true, i1 %33
  %35 = getelementptr inbounds i8, ptr %0, i64 324
  %36 = load i32, ptr %35, align 4
  %37 = icmp ugt i32 %36, 1
  %38 = select i1 %34, i1 true, i1 %37
  br i1 %38, label %652, label %39

39:                                               ; preds = %26
  %40 = getelementptr inbounds i8, ptr %0, i64 328
  %41 = load i32, ptr %40, align 8
  switch i32 %41, label %652 [
    i32 9, label %42
    i32 2, label %42
    i32 0, label %42
  ]

42:                                               ; preds = %39, %39, %39
  %43 = getelementptr inbounds i8, ptr %0, i64 332
  %44 = load i32, ptr %43, align 4
  switch i32 %44, label %652 [
    i32 9, label %45
    i32 2, label %45
    i32 0, label %45
  ]

45:                                               ; preds = %42, %42, %42
  %46 = getelementptr inbounds i8, ptr %0, i64 16
  %47 = load i64, ptr %46, align 8, !tbaa !6
  %48 = icmp ne i64 %47, 0
  %49 = getelementptr inbounds i8, ptr %0, i64 336
  %50 = load i32, ptr %49, align 8
  %51 = and i32 %50, -3
  %52 = icmp ne i32 %51, 0
  %53 = icmp ne i32 %50, 9
  %54 = and i1 %53, %52
  %55 = select i1 %48, i1 %54, i1 false
  br i1 %55, label %652, label %56

56:                                               ; preds = %45
  %57 = getelementptr inbounds i8, ptr %0, i64 24
  %58 = load i64, ptr %57, align 8, !tbaa !6
  %59 = icmp ne i64 %58, 0
  %60 = getelementptr inbounds i8, ptr %0, i64 340
  %61 = load i32, ptr %60, align 4
  %62 = and i32 %61, -3
  %63 = icmp ne i32 %62, 0
  %64 = icmp ne i32 %61, 9
  %65 = and i1 %64, %63
  %66 = select i1 %59, i1 %65, i1 false
  br i1 %66, label %652, label %67

67:                                               ; preds = %56
  %68 = getelementptr inbounds i8, ptr %0, i64 288
  br label %72

69:                                               ; preds = %72
  %70 = add nuw i32 %73, 1
  %71 = icmp eq i32 %70, %5
  br i1 %71, label %78, label %72, !llvm.loop !10

72:                                               ; preds = %67, %69
  %73 = phi i32 [ 0, %67 ], [ %70, %69 ]
  %74 = zext i32 %73 to i64
  %75 = getelementptr inbounds [5 x i32], ptr %68, i64 0, i64 %74
  %76 = load i32, ptr %75, align 4, !tbaa !12
  %77 = icmp eq i32 %76, 0
  br i1 %77, label %652, label %69

78:                                               ; preds = %69
  %79 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %80 = zext nneg i32 %79 to i64
  %81 = zext i32 %23 to i64
  %82 = icmp ult i32 %79, %23
  br i1 %82, label %83, label %94

83:                                               ; preds = %78
  %84 = icmp sgt i32 %5, 0
  %85 = getelementptr inbounds i8, ptr %0, i64 288
  %86 = getelementptr inbounds i8, ptr %0, i64 48
  %87 = icmp eq i32 %41, 0
  %88 = inttoptr i64 %28 to ptr
  %89 = icmp eq i32 %41, 2
  %90 = icmp eq i32 %36, 0
  br label %91

91:                                               ; preds = %83, %202
  %92 = phi float [ 0.000000e+00, %83 ], [ %206, %202 ]
  %93 = phi i64 [ %80, %83 ], [ %207, %202 ]
  br i1 %84, label %161, label %188

94:                                               ; preds = %202, %78
  %95 = phi float [ 0.000000e+00, %78 ], [ %206, %202 ]
  %96 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %80
  store float %95, ptr %96, align 4, !tbaa !14
  tail call void @llvm.nvvm.barrier0()
  %97 = icmp ult i32 %79, 64
  br i1 %97, label %98, label %105

98:                                               ; preds = %94
  %99 = or disjoint i32 %79, 64
  %100 = zext nneg i32 %99 to i64
  %101 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %100
  %102 = load float, ptr %101, align 4, !tbaa !14
  %103 = load float, ptr %96, align 4, !tbaa !14
  %104 = fadd float %102, %103
  store float %104, ptr %96, align 4, !tbaa !14
  br label %105

105:                                              ; preds = %98, %94
  tail call void @llvm.nvvm.barrier0()
  %106 = icmp ult i32 %79, 32
  br i1 %106, label %107, label %114

107:                                              ; preds = %105
  %108 = or disjoint i32 %79, 32
  %109 = zext nneg i32 %108 to i64
  %110 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %109
  %111 = load float, ptr %110, align 4, !tbaa !14
  %112 = load float, ptr %96, align 4, !tbaa !14
  %113 = fadd float %111, %112
  store float %113, ptr %96, align 4, !tbaa !14
  br label %114

114:                                              ; preds = %107, %105
  tail call void @llvm.nvvm.barrier0()
  %115 = icmp ult i32 %79, 16
  br i1 %115, label %116, label %123

116:                                              ; preds = %114
  %117 = or disjoint i32 %79, 16
  %118 = zext nneg i32 %117 to i64
  %119 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %118
  %120 = load float, ptr %119, align 4, !tbaa !14
  %121 = load float, ptr %96, align 4, !tbaa !14
  %122 = fadd float %120, %121
  store float %122, ptr %96, align 4, !tbaa !14
  br label %123

123:                                              ; preds = %116, %114
  tail call void @llvm.nvvm.barrier0()
  %124 = icmp ult i32 %79, 8
  br i1 %124, label %125, label %132

125:                                              ; preds = %123
  %126 = or disjoint i32 %79, 8
  %127 = zext nneg i32 %126 to i64
  %128 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %127
  %129 = load float, ptr %128, align 4, !tbaa !14
  %130 = load float, ptr %96, align 4, !tbaa !14
  %131 = fadd float %129, %130
  store float %131, ptr %96, align 4, !tbaa !14
  br label %132

132:                                              ; preds = %125, %123
  tail call void @llvm.nvvm.barrier0()
  %133 = icmp ult i32 %79, 4
  br i1 %133, label %134, label %141

134:                                              ; preds = %132
  %135 = or disjoint i32 %79, 4
  %136 = zext nneg i32 %135 to i64
  %137 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %136
  %138 = load float, ptr %137, align 4, !tbaa !14
  %139 = load float, ptr %96, align 4, !tbaa !14
  %140 = fadd float %138, %139
  store float %140, ptr %96, align 4, !tbaa !14
  br label %141

141:                                              ; preds = %134, %132
  tail call void @llvm.nvvm.barrier0()
  %142 = icmp ult i32 %79, 2
  br i1 %142, label %143, label %150

143:                                              ; preds = %141
  %144 = or disjoint i32 %79, 2
  %145 = zext nneg i32 %144 to i64
  %146 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %145
  %147 = load float, ptr %146, align 4, !tbaa !14
  %148 = load float, ptr %96, align 4, !tbaa !14
  %149 = fadd float %147, %148
  store float %149, ptr %96, align 4, !tbaa !14
  br label %150

150:                                              ; preds = %143, %141
  tail call void @llvm.nvvm.barrier0()
  %151 = icmp eq i32 %79, 0
  br i1 %151, label %152, label %156

152:                                              ; preds = %150
  %153 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 4), align 4, !tbaa !14
  %154 = load float, ptr %96, align 4, !tbaa !14
  %155 = fadd float %153, %154
  store float %155, ptr %96, align 4, !tbaa !14
  br label %156

156:                                              ; preds = %152, %150
  tail call void @llvm.nvvm.barrier0()
  %157 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), align 4, !tbaa !14
  tail call void @llvm.nvvm.barrier0()
  %158 = load i32, ptr %35, align 4, !tbaa !16
  %159 = icmp eq i32 %158, 0
  %160 = load i32, ptr %22, align 8, !tbaa !18
  br i1 %159, label %209, label %212

161:                                              ; preds = %91, %178
  %162 = phi i32 [ %166, %178 ], [ %5, %91 ]
  %163 = phi i64 [ %180, %178 ], [ %3, %91 ]
  %164 = phi i64 [ %186, %178 ], [ 0, %91 ]
  %165 = phi i64 [ %179, %178 ], [ %93, %91 ]
  %166 = add nsw i32 %162, -1
  %167 = zext nneg i32 %166 to i64
  %168 = getelementptr inbounds [5 x i32], ptr %85, i64 0, i64 %167
  %169 = load i32, ptr %168, align 4, !tbaa !12
  %170 = zext i32 %169 to i64
  %171 = shl nuw i32 1, %166
  %172 = and i32 %171, %12
  %173 = icmp eq i32 %172, 0
  br i1 %173, label %176, label %174

174:                                              ; preds = %161
  %175 = udiv i64 %165, %170
  br label %178

176:                                              ; preds = %161
  %177 = udiv i64 %163, %170
  br label %178

178:                                              ; preds = %176, %174
  %179 = phi i64 [ %175, %174 ], [ %165, %176 ]
  %180 = phi i64 [ %163, %174 ], [ %177, %176 ]
  %181 = phi i64 [ %165, %174 ], [ %163, %176 ]
  %182 = urem i64 %181, %170
  %183 = getelementptr inbounds [6 x [5 x i64]], ptr %86, i64 0, i64 0, i64 %167
  %184 = load i64, ptr %183, align 8, !tbaa !6
  %185 = mul i64 %184, %182
  %186 = add i64 %185, %164
  %187 = icmp ugt i32 %162, 1
  br i1 %187, label %161, label %188, !llvm.loop !19

188:                                              ; preds = %178, %91
  %189 = phi i64 [ 0, %91 ], [ %186, %178 ]
  br i1 %87, label %190, label %193

190:                                              ; preds = %188
  %191 = getelementptr inbounds float, ptr %88, i64 %189
  %192 = load float, ptr %191, align 4, !tbaa !14
  br label %202

193:                                              ; preds = %188
  %194 = getelementptr inbounds i16, ptr %88, i64 %189
  %195 = load i16, ptr %194, align 2, !tbaa !20
  br i1 %89, label %196, label %198

196:                                              ; preds = %193
  %197 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %195) #4, !srcloc !22
  br label %202

198:                                              ; preds = %193
  %199 = zext i16 %195 to i32
  %200 = shl nuw i32 %199, 16
  %201 = bitcast i32 %200 to float
  br label %202

202:                                              ; preds = %190, %196, %198
  %203 = phi float [ %192, %190 ], [ %197, %196 ], [ %201, %198 ]
  %204 = fmul float %203, %203
  %205 = select i1 %90, float %203, float %204
  %206 = fadd float %92, %205
  %207 = add nuw nsw i64 %93, 128
  %208 = icmp ult i64 %207, %81
  br i1 %208, label %91, label %94, !llvm.loop !23

209:                                              ; preds = %156
  %210 = uitofp i32 %160 to float
  %211 = fdiv float %157, %210
  br label %212

212:                                              ; preds = %156, %209
  %213 = phi float [ %211, %209 ], [ 0.000000e+00, %156 ]
  br i1 %159, label %214, label %336

214:                                              ; preds = %212
  %215 = zext i32 %160 to i64
  %216 = icmp ult i32 %79, %160
  br i1 %216, label %217, label %228

217:                                              ; preds = %214
  %218 = load i32, ptr %4, align 4, !tbaa !24
  %219 = icmp sgt i32 %218, 0
  %220 = getelementptr inbounds i8, ptr %0, i64 288
  %221 = load i32, ptr %11, align 8
  %222 = getelementptr inbounds i8, ptr %0, i64 48
  %223 = load i64, ptr %0, align 8, !tbaa !6
  %224 = load i32, ptr %40, align 8, !tbaa !12
  %225 = icmp eq i32 %224, 0
  %226 = inttoptr i64 %223 to ptr
  %227 = icmp eq i32 %224, 2
  br label %285

228:                                              ; preds = %329, %214
  %229 = phi float [ 0.000000e+00, %214 ], [ %333, %329 ]
  store float %229, ptr %96, align 4, !tbaa !14
  tail call void @llvm.nvvm.barrier0()
  br i1 %97, label %230, label %237

230:                                              ; preds = %228
  %231 = or disjoint i32 %79, 64
  %232 = zext nneg i32 %231 to i64
  %233 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %232
  %234 = load float, ptr %233, align 4, !tbaa !14
  %235 = load float, ptr %96, align 4, !tbaa !14
  %236 = fadd float %234, %235
  store float %236, ptr %96, align 4, !tbaa !14
  br label %237

237:                                              ; preds = %230, %228
  tail call void @llvm.nvvm.barrier0()
  br i1 %106, label %238, label %245

238:                                              ; preds = %237
  %239 = or disjoint i32 %79, 32
  %240 = zext nneg i32 %239 to i64
  %241 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %240
  %242 = load float, ptr %241, align 4, !tbaa !14
  %243 = load float, ptr %96, align 4, !tbaa !14
  %244 = fadd float %242, %243
  store float %244, ptr %96, align 4, !tbaa !14
  br label %245

245:                                              ; preds = %238, %237
  tail call void @llvm.nvvm.barrier0()
  br i1 %115, label %246, label %253

246:                                              ; preds = %245
  %247 = or disjoint i32 %79, 16
  %248 = zext nneg i32 %247 to i64
  %249 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %248
  %250 = load float, ptr %249, align 4, !tbaa !14
  %251 = load float, ptr %96, align 4, !tbaa !14
  %252 = fadd float %250, %251
  store float %252, ptr %96, align 4, !tbaa !14
  br label %253

253:                                              ; preds = %246, %245
  tail call void @llvm.nvvm.barrier0()
  br i1 %124, label %254, label %261

254:                                              ; preds = %253
  %255 = or disjoint i32 %79, 8
  %256 = zext nneg i32 %255 to i64
  %257 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %256
  %258 = load float, ptr %257, align 4, !tbaa !14
  %259 = load float, ptr %96, align 4, !tbaa !14
  %260 = fadd float %258, %259
  store float %260, ptr %96, align 4, !tbaa !14
  br label %261

261:                                              ; preds = %254, %253
  tail call void @llvm.nvvm.barrier0()
  br i1 %133, label %262, label %269

262:                                              ; preds = %261
  %263 = or disjoint i32 %79, 4
  %264 = zext nneg i32 %263 to i64
  %265 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %264
  %266 = load float, ptr %265, align 4, !tbaa !14
  %267 = load float, ptr %96, align 4, !tbaa !14
  %268 = fadd float %266, %267
  store float %268, ptr %96, align 4, !tbaa !14
  br label %269

269:                                              ; preds = %262, %261
  tail call void @llvm.nvvm.barrier0()
  br i1 %142, label %270, label %277

270:                                              ; preds = %269
  %271 = or disjoint i32 %79, 2
  %272 = zext nneg i32 %271 to i64
  %273 = getelementptr inbounds float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 %272
  %274 = load float, ptr %273, align 4, !tbaa !14
  %275 = load float, ptr %96, align 4, !tbaa !14
  %276 = fadd float %274, %275
  store float %276, ptr %96, align 4, !tbaa !14
  br label %277

277:                                              ; preds = %270, %269
  tail call void @llvm.nvvm.barrier0()
  br i1 %151, label %278, label %282

278:                                              ; preds = %277
  %279 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), i64 4), align 4, !tbaa !14
  %280 = load float, ptr %96, align 4, !tbaa !14
  %281 = fadd float %279, %280
  store float %281, ptr %96, align 4, !tbaa !14
  br label %282

282:                                              ; preds = %278, %277
  tail call void @llvm.nvvm.barrier0()
  %283 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ22nvk_cudnn_norm_forwardE7scratch to ptr), align 4, !tbaa !14
  tail call void @llvm.nvvm.barrier0()
  %284 = load i32, ptr %22, align 8, !tbaa !18
  br label %336

285:                                              ; preds = %217, %329
  %286 = phi float [ 0.000000e+00, %217 ], [ %333, %329 ]
  %287 = phi i64 [ %80, %217 ], [ %334, %329 ]
  br i1 %219, label %288, label %315

288:                                              ; preds = %285, %305
  %289 = phi i32 [ %293, %305 ], [ %218, %285 ]
  %290 = phi i64 [ %307, %305 ], [ %3, %285 ]
  %291 = phi i64 [ %313, %305 ], [ 0, %285 ]
  %292 = phi i64 [ %306, %305 ], [ %287, %285 ]
  %293 = add nsw i32 %289, -1
  %294 = zext nneg i32 %293 to i64
  %295 = getelementptr inbounds [5 x i32], ptr %220, i64 0, i64 %294
  %296 = load i32, ptr %295, align 4, !tbaa !12
  %297 = zext i32 %296 to i64
  %298 = shl nuw i32 1, %293
  %299 = and i32 %221, %298
  %300 = icmp eq i32 %299, 0
  br i1 %300, label %303, label %301

301:                                              ; preds = %288
  %302 = udiv i64 %292, %297
  br label %305

303:                                              ; preds = %288
  %304 = udiv i64 %290, %297
  br label %305

305:                                              ; preds = %303, %301
  %306 = phi i64 [ %302, %301 ], [ %292, %303 ]
  %307 = phi i64 [ %290, %301 ], [ %304, %303 ]
  %308 = phi i64 [ %292, %301 ], [ %290, %303 ]
  %309 = urem i64 %308, %297
  %310 = getelementptr inbounds [6 x [5 x i64]], ptr %222, i64 0, i64 0, i64 %294
  %311 = load i64, ptr %310, align 8, !tbaa !6
  %312 = mul i64 %311, %309
  %313 = add i64 %312, %291
  %314 = icmp ugt i32 %289, 1
  br i1 %314, label %288, label %315, !llvm.loop !19

315:                                              ; preds = %305, %285
  %316 = phi i64 [ 0, %285 ], [ %313, %305 ]
  br i1 %225, label %317, label %320

317:                                              ; preds = %315
  %318 = getelementptr inbounds float, ptr %226, i64 %316
  %319 = load float, ptr %318, align 4, !tbaa !14
  br label %329

320:                                              ; preds = %315
  %321 = getelementptr inbounds i16, ptr %226, i64 %316
  %322 = load i16, ptr %321, align 2, !tbaa !20
  br i1 %227, label %323, label %325

323:                                              ; preds = %320
  %324 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %322) #4, !srcloc !22
  br label %329

325:                                              ; preds = %320
  %326 = zext i16 %322 to i32
  %327 = shl nuw i32 %326, 16
  %328 = bitcast i32 %327 to float
  br label %329

329:                                              ; preds = %317, %323, %325
  %330 = phi float [ %319, %317 ], [ %324, %323 ], [ %328, %325 ]
  %331 = fsub float %330, %213
  %332 = fmul float %331, %331
  %333 = fadd float %286, %332
  %334 = add nuw nsw i64 %287, 128
  %335 = icmp ult i64 %334, %215
  br i1 %335, label %285, label %228, !llvm.loop !25

336:                                              ; preds = %212, %282
  %337 = phi i32 [ %284, %282 ], [ %160, %212 ]
  %338 = phi float [ %283, %282 ], [ %157, %212 ]
  %339 = uitofp i32 %337 to float
  %340 = fdiv float %338, %339
  %341 = getelementptr inbounds i8, ptr %0, i64 344
  %342 = load float, ptr %341, align 8, !tbaa !26
  %343 = fadd float %342, %340
  %344 = tail call float asm "sqrt.rn.f32 $0, $1;", "=f,f"(float %343) #4, !srcloc !27
  %345 = tail call noundef float asm "div.rn.f32 $0, 1.0, $1;", "=f,f"(float %344) #4, !srcloc !28
  %346 = icmp eq i32 %79, 0
  br i1 %346, label %347, label %427

347:                                              ; preds = %336
  %348 = load i32, ptr %4, align 4, !tbaa !24
  %349 = icmp sgt i32 %348, 0
  br i1 %349, label %350, label %354

350:                                              ; preds = %347
  %351 = load i32, ptr %11, align 8, !tbaa !29
  %352 = getelementptr inbounds i8, ptr %0, i64 288
  %353 = getelementptr inbounds i8, ptr %0, i64 48
  br label %360

354:                                              ; preds = %382, %347
  %355 = phi i64 [ 0, %347 ], [ %383, %382 ]
  br i1 %349, label %356, label %412

356:                                              ; preds = %354
  %357 = load i32, ptr %11, align 8, !tbaa !29
  %358 = getelementptr inbounds i8, ptr %0, i64 288
  %359 = getelementptr inbounds i8, ptr %0, i64 48
  br label %386

360:                                              ; preds = %350, %382
  %361 = phi i32 [ %348, %350 ], [ %364, %382 ]
  %362 = phi i64 [ %3, %350 ], [ %384, %382 ]
  %363 = phi i64 [ 0, %350 ], [ %383, %382 ]
  %364 = add nsw i32 %361, -1
  %365 = shl nuw i32 1, %364
  %366 = and i32 %351, %365
  %367 = icmp eq i32 %366, 0
  br i1 %367, label %368, label %382

368:                                              ; preds = %360
  %369 = zext nneg i32 %364 to i64
  %370 = getelementptr inbounds [5 x i32], ptr %352, i64 0, i64 %369
  %371 = load i32, ptr %370, align 4, !tbaa !12
  %372 = zext i32 %371 to i64
  %373 = freeze i64 %362
  %374 = freeze i64 %372
  %375 = udiv i64 %373, %374
  %376 = mul i64 %375, %374
  %377 = sub i64 %373, %376
  %378 = getelementptr inbounds [6 x [5 x i64]], ptr %353, i64 0, i64 4, i64 %369
  %379 = load i64, ptr %378, align 8, !tbaa !6
  %380 = mul i64 %379, %377
  %381 = add i64 %380, %363
  br label %382

382:                                              ; preds = %368, %360
  %383 = phi i64 [ %363, %360 ], [ %381, %368 ]
  %384 = phi i64 [ %362, %360 ], [ %375, %368 ]
  %385 = icmp ugt i32 %361, 1
  br i1 %385, label %360, label %354, !llvm.loop !30

386:                                              ; preds = %356, %408
  %387 = phi i32 [ %348, %356 ], [ %390, %408 ]
  %388 = phi i64 [ %3, %356 ], [ %410, %408 ]
  %389 = phi i64 [ 0, %356 ], [ %409, %408 ]
  %390 = add nsw i32 %387, -1
  %391 = shl nuw i32 1, %390
  %392 = and i32 %357, %391
  %393 = icmp eq i32 %392, 0
  br i1 %393, label %394, label %408

394:                                              ; preds = %386
  %395 = zext nneg i32 %390 to i64
  %396 = getelementptr inbounds [5 x i32], ptr %358, i64 0, i64 %395
  %397 = load i32, ptr %396, align 4, !tbaa !12
  %398 = zext i32 %397 to i64
  %399 = freeze i64 %388
  %400 = freeze i64 %398
  %401 = udiv i64 %399, %400
  %402 = mul i64 %401, %400
  %403 = sub i64 %399, %402
  %404 = getelementptr inbounds [6 x [5 x i64]], ptr %359, i64 0, i64 5, i64 %395
  %405 = load i64, ptr %404, align 8, !tbaa !6
  %406 = mul i64 %405, %403
  %407 = add i64 %406, %389
  br label %408

408:                                              ; preds = %394, %386
  %409 = phi i64 [ %389, %386 ], [ %407, %394 ]
  %410 = phi i64 [ %388, %386 ], [ %401, %394 ]
  %411 = icmp ugt i32 %387, 1
  br i1 %411, label %386, label %412, !llvm.loop !30

412:                                              ; preds = %408, %354
  %413 = phi i64 [ 0, %354 ], [ %409, %408 ]
  %414 = getelementptr inbounds i8, ptr %0, i64 32
  %415 = load i64, ptr %414, align 8, !tbaa !6
  %416 = icmp eq i64 %415, 0
  br i1 %416, label %420, label %417

417:                                              ; preds = %412
  %418 = inttoptr i64 %415 to ptr
  %419 = getelementptr inbounds float, ptr %418, i64 %355
  store float %213, ptr %419, align 4, !tbaa !14
  br label %420

420:                                              ; preds = %417, %412
  %421 = getelementptr inbounds i8, ptr %0, i64 40
  %422 = load i64, ptr %421, align 8, !tbaa !6
  %423 = icmp eq i64 %422, 0
  br i1 %423, label %427, label %424

424:                                              ; preds = %420
  %425 = inttoptr i64 %422 to ptr
  %426 = getelementptr inbounds float, ptr %425, i64 %413
  store float %345, ptr %426, align 4, !tbaa !14
  br label %427

427:                                              ; preds = %420, %424, %336
  %428 = zext i32 %337 to i64
  %429 = icmp ult i32 %79, %337
  br i1 %429, label %430, label %652

430:                                              ; preds = %427
  %431 = load i32, ptr %4, align 4, !tbaa !24
  %432 = icmp sgt i32 %431, 0
  %433 = getelementptr inbounds i8, ptr %0, i64 288
  %434 = load i32, ptr %11, align 8
  %435 = getelementptr inbounds i8, ptr %0, i64 48
  %436 = load i64, ptr %0, align 8, !tbaa !6
  %437 = load i32, ptr %40, align 8, !tbaa !12
  %438 = icmp eq i32 %437, 0
  %439 = inttoptr i64 %436 to ptr
  %440 = icmp eq i32 %437, 2
  %441 = load i64, ptr %46, align 8
  %442 = icmp eq i64 %441, 0
  %443 = load i32, ptr %49, align 8
  %444 = icmp eq i32 %443, 0
  %445 = inttoptr i64 %441 to ptr
  %446 = icmp eq i32 %443, 2
  %447 = load i64, ptr %57, align 8
  %448 = icmp eq i64 %447, 0
  %449 = load i32, ptr %60, align 4
  %450 = icmp eq i32 %449, 0
  %451 = inttoptr i64 %447 to ptr
  %452 = icmp eq i32 %449, 2
  %453 = load i64, ptr %31, align 8
  %454 = load i32, ptr %43, align 4
  %455 = inttoptr i64 %453 to ptr
  br label %456

456:                                              ; preds = %430, %649
  %457 = phi i64 [ %80, %430 ], [ %650, %649 ]
  br i1 %432, label %460, label %458

458:                                              ; preds = %477, %456
  %459 = phi i64 [ 0, %456 ], [ %485, %477 ]
  br i1 %432, label %487, label %514

460:                                              ; preds = %456, %477
  %461 = phi i32 [ %465, %477 ], [ %431, %456 ]
  %462 = phi i64 [ %479, %477 ], [ %3, %456 ]
  %463 = phi i64 [ %485, %477 ], [ 0, %456 ]
  %464 = phi i64 [ %478, %477 ], [ %457, %456 ]
  %465 = add nsw i32 %461, -1
  %466 = zext nneg i32 %465 to i64
  %467 = getelementptr inbounds [5 x i32], ptr %433, i64 0, i64 %466
  %468 = load i32, ptr %467, align 4, !tbaa !12
  %469 = zext i32 %468 to i64
  %470 = shl nuw i32 1, %465
  %471 = and i32 %434, %470
  %472 = icmp eq i32 %471, 0
  br i1 %472, label %475, label %473

473:                                              ; preds = %460
  %474 = udiv i64 %464, %469
  br label %477

475:                                              ; preds = %460
  %476 = udiv i64 %462, %469
  br label %477

477:                                              ; preds = %475, %473
  %478 = phi i64 [ %474, %473 ], [ %464, %475 ]
  %479 = phi i64 [ %462, %473 ], [ %476, %475 ]
  %480 = phi i64 [ %464, %473 ], [ %462, %475 ]
  %481 = urem i64 %480, %469
  %482 = getelementptr inbounds [6 x [5 x i64]], ptr %435, i64 0, i64 0, i64 %466
  %483 = load i64, ptr %482, align 8, !tbaa !6
  %484 = mul i64 %483, %481
  %485 = add i64 %484, %463
  %486 = icmp ugt i32 %461, 1
  br i1 %486, label %460, label %458, !llvm.loop !19

487:                                              ; preds = %458, %504
  %488 = phi i32 [ %492, %504 ], [ %431, %458 ]
  %489 = phi i64 [ %506, %504 ], [ %3, %458 ]
  %490 = phi i64 [ %512, %504 ], [ 0, %458 ]
  %491 = phi i64 [ %505, %504 ], [ %457, %458 ]
  %492 = add nsw i32 %488, -1
  %493 = zext nneg i32 %492 to i64
  %494 = getelementptr inbounds [5 x i32], ptr %433, i64 0, i64 %493
  %495 = load i32, ptr %494, align 4, !tbaa !12
  %496 = zext i32 %495 to i64
  %497 = shl nuw i32 1, %492
  %498 = and i32 %434, %497
  %499 = icmp eq i32 %498, 0
  br i1 %499, label %502, label %500

500:                                              ; preds = %487
  %501 = udiv i64 %491, %496
  br label %504

502:                                              ; preds = %487
  %503 = udiv i64 %489, %496
  br label %504

504:                                              ; preds = %502, %500
  %505 = phi i64 [ %501, %500 ], [ %491, %502 ]
  %506 = phi i64 [ %489, %500 ], [ %503, %502 ]
  %507 = phi i64 [ %491, %500 ], [ %489, %502 ]
  %508 = urem i64 %507, %496
  %509 = getelementptr inbounds [6 x [5 x i64]], ptr %435, i64 0, i64 1, i64 %493
  %510 = load i64, ptr %509, align 8, !tbaa !6
  %511 = mul i64 %510, %508
  %512 = add i64 %511, %490
  %513 = icmp ugt i32 %488, 1
  br i1 %513, label %487, label %514, !llvm.loop !19

514:                                              ; preds = %504, %458
  %515 = phi i64 [ 0, %458 ], [ %512, %504 ]
  br i1 %438, label %516, label %519

516:                                              ; preds = %514
  %517 = getelementptr inbounds float, ptr %439, i64 %459
  %518 = load float, ptr %517, align 4, !tbaa !14
  br label %528

519:                                              ; preds = %514
  %520 = getelementptr inbounds i16, ptr %439, i64 %459
  %521 = load i16, ptr %520, align 2, !tbaa !20
  br i1 %440, label %522, label %524

522:                                              ; preds = %519
  %523 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %521) #4, !srcloc !22
  br label %528

524:                                              ; preds = %519
  %525 = zext i16 %521 to i32
  %526 = shl nuw i32 %525, 16
  %527 = bitcast i32 %526 to float
  br label %528

528:                                              ; preds = %516, %522, %524
  %529 = phi float [ %518, %516 ], [ %523, %522 ], [ %527, %524 ]
  %530 = fsub float %529, %213
  %531 = fmul float %345, %530
  br i1 %442, label %577, label %532

532:                                              ; preds = %528
  br i1 %432, label %533, label %560

533:                                              ; preds = %532, %550
  %534 = phi i32 [ %538, %550 ], [ %431, %532 ]
  %535 = phi i64 [ %552, %550 ], [ %3, %532 ]
  %536 = phi i64 [ %558, %550 ], [ 0, %532 ]
  %537 = phi i64 [ %551, %550 ], [ %457, %532 ]
  %538 = add nsw i32 %534, -1
  %539 = zext nneg i32 %538 to i64
  %540 = getelementptr inbounds [5 x i32], ptr %433, i64 0, i64 %539
  %541 = load i32, ptr %540, align 4, !tbaa !12
  %542 = zext i32 %541 to i64
  %543 = shl nuw i32 1, %538
  %544 = and i32 %434, %543
  %545 = icmp eq i32 %544, 0
  br i1 %545, label %548, label %546

546:                                              ; preds = %533
  %547 = udiv i64 %537, %542
  br label %550

548:                                              ; preds = %533
  %549 = udiv i64 %535, %542
  br label %550

550:                                              ; preds = %548, %546
  %551 = phi i64 [ %547, %546 ], [ %537, %548 ]
  %552 = phi i64 [ %535, %546 ], [ %549, %548 ]
  %553 = phi i64 [ %537, %546 ], [ %535, %548 ]
  %554 = urem i64 %553, %542
  %555 = getelementptr inbounds [6 x [5 x i64]], ptr %435, i64 0, i64 2, i64 %539
  %556 = load i64, ptr %555, align 8, !tbaa !6
  %557 = mul i64 %556, %554
  %558 = add i64 %557, %536
  %559 = icmp ugt i32 %534, 1
  br i1 %559, label %533, label %560, !llvm.loop !19

560:                                              ; preds = %550, %532
  %561 = phi i64 [ 0, %532 ], [ %558, %550 ]
  br i1 %444, label %562, label %565

562:                                              ; preds = %560
  %563 = getelementptr inbounds float, ptr %445, i64 %561
  %564 = load float, ptr %563, align 4, !tbaa !14
  br label %574

565:                                              ; preds = %560
  %566 = getelementptr inbounds i16, ptr %445, i64 %561
  %567 = load i16, ptr %566, align 2, !tbaa !20
  br i1 %446, label %568, label %570

568:                                              ; preds = %565
  %569 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %567) #4, !srcloc !22
  br label %574

570:                                              ; preds = %565
  %571 = zext i16 %567 to i32
  %572 = shl nuw i32 %571, 16
  %573 = bitcast i32 %572 to float
  br label %574

574:                                              ; preds = %562, %568, %570
  %575 = phi float [ %564, %562 ], [ %569, %568 ], [ %573, %570 ]
  %576 = fmul float %531, %575
  br label %577

577:                                              ; preds = %574, %528
  %578 = phi float [ %576, %574 ], [ %531, %528 ]
  br i1 %448, label %624, label %579

579:                                              ; preds = %577
  br i1 %432, label %580, label %607

580:                                              ; preds = %579, %597
  %581 = phi i32 [ %585, %597 ], [ %431, %579 ]
  %582 = phi i64 [ %599, %597 ], [ %3, %579 ]
  %583 = phi i64 [ %605, %597 ], [ 0, %579 ]
  %584 = phi i64 [ %598, %597 ], [ %457, %579 ]
  %585 = add nsw i32 %581, -1
  %586 = zext nneg i32 %585 to i64
  %587 = getelementptr inbounds [5 x i32], ptr %433, i64 0, i64 %586
  %588 = load i32, ptr %587, align 4, !tbaa !12
  %589 = zext i32 %588 to i64
  %590 = shl nuw i32 1, %585
  %591 = and i32 %434, %590
  %592 = icmp eq i32 %591, 0
  br i1 %592, label %595, label %593

593:                                              ; preds = %580
  %594 = udiv i64 %584, %589
  br label %597

595:                                              ; preds = %580
  %596 = udiv i64 %582, %589
  br label %597

597:                                              ; preds = %595, %593
  %598 = phi i64 [ %594, %593 ], [ %584, %595 ]
  %599 = phi i64 [ %582, %593 ], [ %596, %595 ]
  %600 = phi i64 [ %584, %593 ], [ %582, %595 ]
  %601 = urem i64 %600, %589
  %602 = getelementptr inbounds [6 x [5 x i64]], ptr %435, i64 0, i64 3, i64 %586
  %603 = load i64, ptr %602, align 8, !tbaa !6
  %604 = mul i64 %603, %601
  %605 = add i64 %604, %583
  %606 = icmp ugt i32 %581, 1
  br i1 %606, label %580, label %607, !llvm.loop !19

607:                                              ; preds = %597, %579
  %608 = phi i64 [ 0, %579 ], [ %605, %597 ]
  br i1 %450, label %609, label %612

609:                                              ; preds = %607
  %610 = getelementptr inbounds float, ptr %451, i64 %608
  %611 = load float, ptr %610, align 4, !tbaa !14
  br label %621

612:                                              ; preds = %607
  %613 = getelementptr inbounds i16, ptr %451, i64 %608
  %614 = load i16, ptr %613, align 2, !tbaa !20
  br i1 %452, label %615, label %617

615:                                              ; preds = %612
  %616 = tail call float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %614) #4, !srcloc !22
  br label %621

617:                                              ; preds = %612
  %618 = zext i16 %614 to i32
  %619 = shl nuw i32 %618, 16
  %620 = bitcast i32 %619 to float
  br label %621

621:                                              ; preds = %609, %615, %617
  %622 = phi float [ %611, %609 ], [ %616, %615 ], [ %620, %617 ]
  %623 = fadd float %578, %622
  br label %624

624:                                              ; preds = %621, %577
  %625 = phi float [ %623, %621 ], [ %578, %577 ]
  switch i32 %454, label %630 [
    i32 0, label %626
    i32 2, label %628
  ]

626:                                              ; preds = %624
  %627 = getelementptr inbounds float, ptr %455, i64 %515
  store float %625, ptr %627, align 4, !tbaa !14
  br label %649

628:                                              ; preds = %624
  %629 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %625) #4, !srcloc !31
  br label %646

630:                                              ; preds = %624
  %631 = bitcast float %625 to i32
  %632 = tail call float @llvm.fabs.f32(float %625)
  %633 = bitcast float %632 to i32
  %634 = icmp ugt i32 %633, 2139095040
  br i1 %634, label %635, label %639

635:                                              ; preds = %630
  %636 = lshr i32 %631, 16
  %637 = trunc nuw i32 %636 to i16
  %638 = or i16 %637, 64
  br label %646

639:                                              ; preds = %630
  %640 = add i32 %631, 32767
  %641 = lshr i32 %631, 16
  %642 = and i32 %641, 1
  %643 = add i32 %640, %642
  %644 = lshr i32 %643, 16
  %645 = trunc nuw i32 %644 to i16
  br label %646

646:                                              ; preds = %639, %635, %628
  %647 = phi i16 [ %629, %628 ], [ %638, %635 ], [ %645, %639 ]
  %648 = getelementptr inbounds i16, ptr %455, i64 %515
  store i16 %647, ptr %648, align 2, !tbaa !20
  br label %649

649:                                              ; preds = %626, %646
  %650 = add nuw nsw i64 %457, 128
  %651 = icmp ult i64 %650, %428
  br i1 %651, label %456, label %652, !llvm.loop !32

652:                                              ; preds = %72, %649, %427, %1, %15, %26, %45, %56, %39, %42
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
!nvvm.annotations = !{!4}
!llvm.ident = !{!5}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!3 = !{i32 7, !"frame-pointer", i32 2}
!4 = !{ptr @nvk_cudnn_norm_forward, !"kernel", i32 1}
!5 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!6 = !{!7, !7, i64 0}
!7 = !{!"long long", !8, i64 0}
!8 = !{!"omnipotent char", !9, i64 0}
!9 = !{!"Simple C++ TBAA"}
!10 = distinct !{!10, !11}
!11 = !{!"llvm.loop.mustprogress"}
!12 = !{!13, !13, i64 0}
!13 = !{!"int", !8, i64 0}
!14 = !{!15, !15, i64 0}
!15 = !{!"float", !8, i64 0}
!16 = !{!17, !13, i64 324}
!17 = !{!"_ZTS29nvk_cudnn_norm_forward_params", !8, i64 0, !8, i64 48, !8, i64 288, !13, i64 308, !13, i64 312, !13, i64 316, !13, i64 320, !13, i64 324, !8, i64 328, !15, i64 344, !13, i64 348}
!18 = !{!17, !13, i64 320}
!19 = distinct !{!19, !11}
!20 = !{!21, !21, i64 0}
!21 = !{!"short", !8, i64 0}
!22 = !{i64 1493}
!23 = distinct !{!23, !11}
!24 = !{!17, !13, i64 308}
!25 = distinct !{!25, !11}
!26 = !{!17, !15, i64 344}
!27 = !{i64 3159}
!28 = !{i64 3215}
!29 = !{!17, !13, i64 312}
!30 = distinct !{!30, !11}
!31 = !{i64 2143}
!32 = distinct !{!32, !11}
