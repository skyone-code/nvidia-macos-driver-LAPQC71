; ModuleID = 'ctc_f32.cu'
source_filename = "ctc_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_ctc_preprocess_params = type { i64, i64, i32, i32, i32, i32 }
%struct.nvk_cudnn_ctc_loss_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, i32, i32 }

@_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction = internal unnamed_addr addrspace(3) global [128 x float] undef, align 4
@_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan = internal unnamed_addr addrspace(3) global [128 x i32] undef, align 4

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_ctc_preprocess_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_ctc_preprocess_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %3 = tail call noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %4 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %5 = getelementptr inbounds i8, ptr %0, i64 16
  %6 = load i32, ptr %5, align 8, !tbaa !6
  %7 = icmp ult i32 %2, %6
  br i1 %7, label %8, label %252

8:                                                ; preds = %1
  %9 = getelementptr inbounds i8, ptr %0, i64 20
  %10 = load i32, ptr %9, align 4, !tbaa !12
  %11 = icmp ult i32 %3, %10
  br i1 %11, label %12, label %252

12:                                               ; preds = %8
  %13 = load i64, ptr %0, align 8, !tbaa !13
  %14 = inttoptr i64 %13 to ptr
  %15 = getelementptr inbounds i8, ptr %0, i64 8
  %16 = load i64, ptr %15, align 8, !tbaa !14
  %17 = inttoptr i64 %16 to ptr
  %18 = zext nneg i32 %2 to i64
  %19 = zext i32 %10 to i64
  %20 = mul nuw nsw i64 %19, %18
  %21 = zext nneg i32 %3 to i64
  %22 = add nuw nsw i64 %20, %21
  %23 = getelementptr inbounds i8, ptr %0, i64 24
  %24 = load i32, ptr %23, align 8, !tbaa !15
  %25 = zext i32 %24 to i64
  %26 = mul i64 %22, %25
  %27 = getelementptr inbounds i8, ptr %0, i64 28
  %28 = load i32, ptr %27, align 4, !tbaa !16
  %29 = icmp eq i32 %28, 0
  %30 = icmp ult i32 %4, %24
  br i1 %29, label %34, label %31

31:                                               ; preds = %12
  br i1 %30, label %32, label %50

32:                                               ; preds = %31
  %33 = getelementptr float, ptr %14, i64 %26
  br label %57

34:                                               ; preds = %12
  br i1 %30, label %35, label %252

35:                                               ; preds = %34, %45
  %36 = phi i32 [ %48, %45 ], [ %4, %34 ]
  %37 = zext i32 %36 to i64
  %38 = add i64 %26, %37
  %39 = getelementptr inbounds float, ptr %14, i64 %38
  %40 = load float, ptr %39, align 4, !tbaa !17
  %41 = fcmp oeq float %40, 0.000000e+00
  br i1 %41, label %45, label %42

42:                                               ; preds = %35
  %43 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %40) #4, !srcloc !19
  %44 = fmul float %43, 0x3FE62E4300000000
  br label %45

45:                                               ; preds = %35, %42
  %46 = phi float [ %44, %42 ], [ 0xFFF0000000000000, %35 ]
  %47 = getelementptr inbounds float, ptr %17, i64 %38
  store float %46, ptr %47, align 4, !tbaa !17
  %48 = add i32 %36, 128
  %49 = icmp ult i32 %48, %24
  br i1 %49, label %35, label %252, !llvm.loop !20

50:                                               ; preds = %57, %31
  %51 = phi i32 [ 0, %31 ], [ %66, %57 ]
  %52 = phi float [ 0xFFF0000000000000, %31 ], [ %67, %57 ]
  %53 = zext nneg i32 %4 to i64
  %54 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %53
  store float %52, ptr %54, align 4, !tbaa !17
  %55 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %53
  store i32 %51, ptr %55, align 4, !tbaa !22
  tail call void @llvm.nvvm.barrier0()
  %56 = icmp ult i32 %4, 64
  br i1 %56, label %73, label %84

57:                                               ; preds = %32, %57
  %58 = phi float [ 0xFFF0000000000000, %32 ], [ %67, %57 ]
  %59 = phi i32 [ %4, %32 ], [ %68, %57 ]
  %60 = phi i32 [ 0, %32 ], [ %66, %57 ]
  %61 = zext i32 %59 to i64
  %62 = getelementptr float, ptr %33, i64 %61
  %63 = load float, ptr %62, align 4, !tbaa !17
  %64 = fcmp uno float %63, 0.000000e+00
  %65 = tail call float @llvm.maxnum.f32(float %58, float %63)
  %66 = select i1 %64, i32 1, i32 %60
  %67 = select i1 %64, float %58, float %65
  %68 = add i32 %59, 128
  %69 = icmp ult i32 %68, %24
  br i1 %69, label %57, label %50, !llvm.loop !23

70:                                               ; preds = %158
  br i1 %30, label %71, label %252

71:                                               ; preds = %70
  %72 = getelementptr float, ptr %17, i64 %26
  br label %161

73:                                               ; preds = %50
  %74 = load float, ptr %54, align 4, !tbaa !17
  %75 = or disjoint i32 %4, 64
  %76 = zext nneg i32 %75 to i64
  %77 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %76
  %78 = load float, ptr %77, align 4, !tbaa !17
  %79 = tail call float @llvm.maxnum.f32(float %74, float %78)
  store float %79, ptr %54, align 4, !tbaa !17
  %80 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %76
  %81 = load i32, ptr %80, align 4, !tbaa !22
  %82 = load i32, ptr %55, align 4, !tbaa !22
  %83 = or i32 %82, %81
  store i32 %83, ptr %55, align 4, !tbaa !22
  br label %84

84:                                               ; preds = %73, %50
  tail call void @llvm.nvvm.barrier0()
  %85 = icmp ult i32 %4, 32
  br i1 %85, label %86, label %97

86:                                               ; preds = %84
  %87 = load float, ptr %54, align 4, !tbaa !17
  %88 = or disjoint i32 %4, 32
  %89 = zext nneg i32 %88 to i64
  %90 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %89
  %91 = load float, ptr %90, align 4, !tbaa !17
  %92 = tail call float @llvm.maxnum.f32(float %87, float %91)
  store float %92, ptr %54, align 4, !tbaa !17
  %93 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %89
  %94 = load i32, ptr %93, align 4, !tbaa !22
  %95 = load i32, ptr %55, align 4, !tbaa !22
  %96 = or i32 %95, %94
  store i32 %96, ptr %55, align 4, !tbaa !22
  br label %97

97:                                               ; preds = %86, %84
  tail call void @llvm.nvvm.barrier0()
  %98 = icmp ult i32 %4, 16
  br i1 %98, label %99, label %110

99:                                               ; preds = %97
  %100 = load float, ptr %54, align 4, !tbaa !17
  %101 = or disjoint i32 %4, 16
  %102 = zext nneg i32 %101 to i64
  %103 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %102
  %104 = load float, ptr %103, align 4, !tbaa !17
  %105 = tail call float @llvm.maxnum.f32(float %100, float %104)
  store float %105, ptr %54, align 4, !tbaa !17
  %106 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %102
  %107 = load i32, ptr %106, align 4, !tbaa !22
  %108 = load i32, ptr %55, align 4, !tbaa !22
  %109 = or i32 %108, %107
  store i32 %109, ptr %55, align 4, !tbaa !22
  br label %110

110:                                              ; preds = %99, %97
  tail call void @llvm.nvvm.barrier0()
  %111 = icmp ult i32 %4, 8
  br i1 %111, label %112, label %123

112:                                              ; preds = %110
  %113 = load float, ptr %54, align 4, !tbaa !17
  %114 = or disjoint i32 %4, 8
  %115 = zext nneg i32 %114 to i64
  %116 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %115
  %117 = load float, ptr %116, align 4, !tbaa !17
  %118 = tail call float @llvm.maxnum.f32(float %113, float %117)
  store float %118, ptr %54, align 4, !tbaa !17
  %119 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %115
  %120 = load i32, ptr %119, align 4, !tbaa !22
  %121 = load i32, ptr %55, align 4, !tbaa !22
  %122 = or i32 %121, %120
  store i32 %122, ptr %55, align 4, !tbaa !22
  br label %123

123:                                              ; preds = %112, %110
  tail call void @llvm.nvvm.barrier0()
  %124 = icmp ult i32 %4, 4
  br i1 %124, label %125, label %136

125:                                              ; preds = %123
  %126 = load float, ptr %54, align 4, !tbaa !17
  %127 = or disjoint i32 %4, 4
  %128 = zext nneg i32 %127 to i64
  %129 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %128
  %130 = load float, ptr %129, align 4, !tbaa !17
  %131 = tail call float @llvm.maxnum.f32(float %126, float %130)
  store float %131, ptr %54, align 4, !tbaa !17
  %132 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %128
  %133 = load i32, ptr %132, align 4, !tbaa !22
  %134 = load i32, ptr %55, align 4, !tbaa !22
  %135 = or i32 %134, %133
  store i32 %135, ptr %55, align 4, !tbaa !22
  br label %136

136:                                              ; preds = %125, %123
  tail call void @llvm.nvvm.barrier0()
  %137 = icmp ult i32 %4, 2
  br i1 %137, label %138, label %149

138:                                              ; preds = %136
  %139 = load float, ptr %54, align 4, !tbaa !17
  %140 = or disjoint i32 %4, 2
  %141 = zext nneg i32 %140 to i64
  %142 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %141
  %143 = load float, ptr %142, align 4, !tbaa !17
  %144 = tail call float @llvm.maxnum.f32(float %139, float %143)
  store float %144, ptr %54, align 4, !tbaa !17
  %145 = getelementptr inbounds [128 x i32], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 0, i64 %141
  %146 = load i32, ptr %145, align 4, !tbaa !22
  %147 = load i32, ptr %55, align 4, !tbaa !22
  %148 = or i32 %147, %146
  store i32 %148, ptr %55, align 4, !tbaa !22
  br label %149

149:                                              ; preds = %138, %136
  tail call void @llvm.nvvm.barrier0()
  %150 = icmp eq i32 %4, 0
  br i1 %150, label %151, label %158

151:                                              ; preds = %149
  %152 = load float, ptr %54, align 4, !tbaa !17
  %153 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 4), align 4, !tbaa !17
  %154 = tail call float @llvm.maxnum.f32(float %152, float %153)
  store float %154, ptr %54, align 4, !tbaa !17
  %155 = load i32, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), i64 4), align 4, !tbaa !22
  %156 = load i32, ptr %55, align 4, !tbaa !22
  %157 = or i32 %156, %155
  store i32 %157, ptr %55, align 4, !tbaa !22
  br label %158

158:                                              ; preds = %151, %149
  tail call void @llvm.nvvm.barrier0()
  %159 = load i32, ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E7has_nan to ptr), align 4, !tbaa !22
  %160 = icmp eq i32 %159, 0
  br i1 %160, label %167, label %70

161:                                              ; preds = %71, %161
  %162 = phi i32 [ %4, %71 ], [ %165, %161 ]
  %163 = zext i32 %162 to i64
  %164 = getelementptr float, ptr %72, i64 %163
  store float 0x7FF8000000000000, ptr %164, align 4, !tbaa !17
  %165 = add i32 %162, 128
  %166 = icmp ult i32 %165, %24
  br i1 %166, label %161, label %252, !llvm.loop !24

167:                                              ; preds = %158
  %168 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), align 4, !tbaa !17
  br i1 %30, label %169, label %171

169:                                              ; preds = %167
  %170 = getelementptr float, ptr %14, i64 %26
  br label %173

171:                                              ; preds = %173, %167
  %172 = phi float [ 0.000000e+00, %167 ], [ %182, %173 ]
  store float %172, ptr %54, align 4, !tbaa !17
  tail call void @llvm.nvvm.barrier0()
  br i1 %56, label %185, label %192

173:                                              ; preds = %169, %173
  %174 = phi i32 [ %4, %169 ], [ %183, %173 ]
  %175 = phi float [ 0.000000e+00, %169 ], [ %182, %173 ]
  %176 = zext i32 %174 to i64
  %177 = getelementptr float, ptr %170, i64 %176
  %178 = load float, ptr %177, align 4, !tbaa !17
  %179 = fsub float %178, %168
  %180 = fmul float %179, 0x3FF7154760000000
  %181 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %180) #4, !srcloc !25
  %182 = fadd float %175, %181
  %183 = add i32 %174, 128
  %184 = icmp ult i32 %183, %24
  br i1 %184, label %173, label %171, !llvm.loop !26

185:                                              ; preds = %171
  %186 = or disjoint i32 %4, 64
  %187 = zext nneg i32 %186 to i64
  %188 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %187
  %189 = load float, ptr %188, align 4, !tbaa !17
  %190 = load float, ptr %54, align 4, !tbaa !17
  %191 = fadd float %189, %190
  store float %191, ptr %54, align 4, !tbaa !17
  br label %192

192:                                              ; preds = %185, %171
  tail call void @llvm.nvvm.barrier0()
  br i1 %85, label %193, label %200

193:                                              ; preds = %192
  %194 = or disjoint i32 %4, 32
  %195 = zext nneg i32 %194 to i64
  %196 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %195
  %197 = load float, ptr %196, align 4, !tbaa !17
  %198 = load float, ptr %54, align 4, !tbaa !17
  %199 = fadd float %197, %198
  store float %199, ptr %54, align 4, !tbaa !17
  br label %200

200:                                              ; preds = %193, %192
  tail call void @llvm.nvvm.barrier0()
  br i1 %98, label %201, label %208

201:                                              ; preds = %200
  %202 = or disjoint i32 %4, 16
  %203 = zext nneg i32 %202 to i64
  %204 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %203
  %205 = load float, ptr %204, align 4, !tbaa !17
  %206 = load float, ptr %54, align 4, !tbaa !17
  %207 = fadd float %205, %206
  store float %207, ptr %54, align 4, !tbaa !17
  br label %208

208:                                              ; preds = %201, %200
  tail call void @llvm.nvvm.barrier0()
  br i1 %111, label %209, label %216

209:                                              ; preds = %208
  %210 = or disjoint i32 %4, 8
  %211 = zext nneg i32 %210 to i64
  %212 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %211
  %213 = load float, ptr %212, align 4, !tbaa !17
  %214 = load float, ptr %54, align 4, !tbaa !17
  %215 = fadd float %213, %214
  store float %215, ptr %54, align 4, !tbaa !17
  br label %216

216:                                              ; preds = %209, %208
  tail call void @llvm.nvvm.barrier0()
  br i1 %124, label %217, label %224

217:                                              ; preds = %216
  %218 = or disjoint i32 %4, 4
  %219 = zext nneg i32 %218 to i64
  %220 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %219
  %221 = load float, ptr %220, align 4, !tbaa !17
  %222 = load float, ptr %54, align 4, !tbaa !17
  %223 = fadd float %221, %222
  store float %223, ptr %54, align 4, !tbaa !17
  br label %224

224:                                              ; preds = %217, %216
  tail call void @llvm.nvvm.barrier0()
  br i1 %137, label %225, label %232

225:                                              ; preds = %224
  %226 = or disjoint i32 %4, 2
  %227 = zext nneg i32 %226 to i64
  %228 = getelementptr inbounds [128 x float], ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 0, i64 %227
  %229 = load float, ptr %228, align 4, !tbaa !17
  %230 = load float, ptr %54, align 4, !tbaa !17
  %231 = fadd float %229, %230
  store float %231, ptr %54, align 4, !tbaa !17
  br label %232

232:                                              ; preds = %225, %224
  tail call void @llvm.nvvm.barrier0()
  br i1 %150, label %233, label %237

233:                                              ; preds = %232
  %234 = load float, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), i64 4), align 4, !tbaa !17
  %235 = load float, ptr %54, align 4, !tbaa !17
  %236 = fadd float %234, %235
  store float %236, ptr %54, align 4, !tbaa !17
  br label %237

237:                                              ; preds = %233, %232
  tail call void @llvm.nvvm.barrier0()
  %238 = load float, ptr addrspacecast (ptr addrspace(3) @_ZZ31nvk_cudnn_ctc_preprocess_f32_v1E9reduction to ptr), align 4, !tbaa !17
  %239 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %238) #4, !srcloc !19
  %240 = fmul float %239, 0x3FE62E4300000000
  %241 = fadd float %168, %240
  br i1 %30, label %242, label %252

242:                                              ; preds = %237, %242
  %243 = phi i32 [ %250, %242 ], [ %4, %237 ]
  %244 = zext i32 %243 to i64
  %245 = add i64 %26, %244
  %246 = getelementptr inbounds float, ptr %14, i64 %245
  %247 = load float, ptr %246, align 4, !tbaa !17
  %248 = fsub float %247, %241
  %249 = getelementptr inbounds float, ptr %17, i64 %245
  store float %248, ptr %249, align 4, !tbaa !17
  %250 = add i32 %243, 128
  %251 = icmp ult i32 %250, %24
  br i1 %251, label %242, label %252, !llvm.loop !27

252:                                              ; preds = %161, %242, %45, %70, %237, %34, %1, %8
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.maxnum.f32(float, float) #1

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier0() #2

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_ctc_loss_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_ctc_loss_params) align 8 %0) local_unnamed_addr #0 {
  %2 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %3 = icmp eq i32 %2, 0
  br i1 %3, label %4, label %1009

4:                                                ; preds = %1
  %5 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %6 = getelementptr inbounds i8, ptr %0, i64 68
  %7 = load i32, ptr %6, align 4, !tbaa !28
  %8 = icmp ult i32 %5, %7
  br i1 %8, label %9, label %1009

9:                                                ; preds = %4
  %10 = load i64, ptr %0, align 8, !tbaa !30
  %11 = inttoptr i64 %10 to ptr
  %12 = getelementptr inbounds i8, ptr %0, i64 8
  %13 = load i64, ptr %12, align 8, !tbaa !31
  %14 = inttoptr i64 %13 to ptr
  %15 = getelementptr inbounds i8, ptr %0, i64 16
  %16 = load i64, ptr %15, align 8, !tbaa !32
  %17 = inttoptr i64 %16 to ptr
  %18 = getelementptr inbounds i8, ptr %0, i64 24
  %19 = load i64, ptr %18, align 8, !tbaa !33
  %20 = inttoptr i64 %19 to ptr
  %21 = getelementptr inbounds i8, ptr %0, i64 32
  %22 = load i64, ptr %21, align 8, !tbaa !34
  %23 = inttoptr i64 %22 to ptr
  %24 = getelementptr inbounds i8, ptr %0, i64 40
  %25 = load i64, ptr %24, align 8, !tbaa !35
  %26 = inttoptr i64 %25 to ptr
  %27 = getelementptr inbounds i8, ptr %0, i64 48
  %28 = load i64, ptr %27, align 8, !tbaa !36
  %29 = inttoptr i64 %28 to ptr
  %30 = getelementptr inbounds i8, ptr %0, i64 56
  %31 = load i64, ptr %30, align 8, !tbaa !37
  %32 = inttoptr i64 %31 to ptr
  %33 = icmp eq i32 %5, 0
  br i1 %33, label %65, label %34

34:                                               ; preds = %9
  %35 = getelementptr inbounds i8, ptr %0, i64 76
  %36 = load i32, ptr %35, align 4
  %37 = getelementptr inbounds i8, ptr %0, i64 80
  %38 = load i32, ptr %37, align 8
  %39 = zext i32 %38 to i64
  br label %40

40:                                               ; preds = %58, %34
  %41 = phi i64 [ 0, %34 ], [ %60, %58 ]
  %42 = phi i1 [ false, %34 ], [ %59, %58 ]
  %43 = phi i32 [ 0, %34 ], [ %62, %58 ]
  %44 = zext nneg i32 %43 to i64
  %45 = getelementptr inbounds i32, ptr %23, i64 %44
  %46 = load i32, ptr %45, align 4, !tbaa !22
  %47 = icmp slt i32 %46, 0
  %48 = icmp ugt i32 %46, %36
  %49 = select i1 %47, i1 true, i1 %48
  %50 = icmp ugt i64 %41, %39
  %51 = select i1 %49, i1 true, i1 %50
  br i1 %51, label %58, label %52

52:                                               ; preds = %40
  %53 = zext nneg i32 %46 to i64
  %54 = sub nsw i64 %39, %41
  %55 = icmp ult i64 %54, %53
  br i1 %55, label %58, label %56

56:                                               ; preds = %52
  %57 = add nuw nsw i64 %41, %53
  br label %58

58:                                               ; preds = %40, %52, %56
  %59 = phi i1 [ %42, %56 ], [ true, %52 ], [ true, %40 ]
  %60 = phi i64 [ %57, %56 ], [ %41, %52 ], [ %41, %40 ]
  %61 = phi i1 [ false, %56 ], [ true, %52 ], [ true, %40 ]
  %62 = add nuw nsw i32 %43, 1
  %63 = icmp eq i32 %62, %5
  %64 = select i1 %61, i1 true, i1 %63
  br i1 %64, label %65, label %40, !llvm.loop !38

65:                                               ; preds = %58, %9
  %66 = phi i1 [ false, %9 ], [ %59, %58 ]
  %67 = phi i64 [ 0, %9 ], [ %60, %58 ]
  %68 = zext nneg i32 %5 to i64
  %69 = getelementptr inbounds i32, ptr %23, i64 %68
  %70 = load i32, ptr %69, align 4, !tbaa !22
  %71 = getelementptr inbounds i32, ptr %26, i64 %68
  %72 = load i32, ptr %71, align 4, !tbaa !22
  %73 = icmp slt i32 %70, 0
  %74 = getelementptr inbounds i8, ptr %0, i64 76
  %75 = load i32, ptr %74, align 4, !tbaa !39
  br i1 %73, label %76, label %79

76:                                               ; preds = %65
  %77 = getelementptr inbounds i8, ptr %0, i64 64
  %78 = load i32, ptr %77, align 8, !tbaa !40
  br label %97

79:                                               ; preds = %65
  %80 = icmp ugt i32 %70, %75
  %81 = icmp slt i32 %72, 0
  %82 = select i1 %80, i1 true, i1 %81
  %83 = getelementptr inbounds i8, ptr %0, i64 64
  %84 = load i32, ptr %83, align 8
  %85 = icmp ugt i32 %72, %84
  %86 = select i1 %82, i1 true, i1 %85
  br i1 %86, label %97, label %87

87:                                               ; preds = %79
  %88 = getelementptr inbounds i8, ptr %0, i64 80
  %89 = load i32, ptr %88, align 8, !tbaa !41
  %90 = zext i32 %89 to i64
  %91 = icmp ugt i64 %67, %90
  %92 = zext nneg i32 %70 to i64
  %93 = sub nsw i64 %90, %67
  %94 = icmp ult i64 %93, %92
  %95 = select i1 %91, i1 true, i1 %94
  %96 = select i1 %95, i1 true, i1 %66
  br label %97

97:                                               ; preds = %87, %79, %76
  %98 = phi i32 [ %78, %76 ], [ %84, %79 ], [ %84, %87 ]
  %99 = phi i1 [ true, %76 ], [ true, %79 ], [ %96, %87 ]
  %100 = select i1 %99, i32 0, i32 %70
  %101 = select i1 %99, i32 0, i32 %72
  %102 = shl i32 %100, 1
  %103 = or disjoint i32 %102, 1
  %104 = shl i32 %75, 1
  %105 = or disjoint i32 %104, 1
  %106 = zext i32 %98 to i64
  %107 = mul nuw nsw i64 %106, %68
  %108 = zext i32 %105 to i64
  %109 = mul i64 %107, %108
  %110 = shl nuw nsw i64 %68, 1
  %111 = mul nuw i64 %110, %108
  %112 = getelementptr inbounds i8, ptr %0, i64 72
  br i1 %99, label %139, label %113

113:                                              ; preds = %97
  %114 = icmp eq i32 %70, 0
  br i1 %114, label %121, label %115

115:                                              ; preds = %113
  %116 = getelementptr i32, ptr %20, i64 %67
  %117 = load i32, ptr %112, align 8
  br label %131

118:                                              ; preds = %131
  %119 = add nuw i32 %132, 1
  %120 = icmp eq i32 %119, %100
  br i1 %120, label %121, label %131, !llvm.loop !42

121:                                              ; preds = %118, %113
  %122 = icmp ugt i32 %100, 1
  br i1 %122, label %123, label %225

123:                                              ; preds = %121
  %124 = getelementptr i32, ptr %20, i64 %67
  %125 = add i32 %100, -1
  %126 = add i32 %100, -2
  %127 = and i32 %125, 3
  %128 = icmp ult i32 %126, 3
  br i1 %128, label %205, label %129

129:                                              ; preds = %123
  %130 = and i32 %125, -4
  br label %229

131:                                              ; preds = %115, %118
  %132 = phi i32 [ 0, %115 ], [ %119, %118 ]
  %133 = zext i32 %132 to i64
  %134 = getelementptr i32, ptr %116, i64 %133
  %135 = load i32, ptr %134, align 4, !tbaa !22
  %136 = icmp sgt i32 %135, 0
  %137 = icmp ult i32 %135, %117
  %138 = select i1 %136, i1 %137, i1 false
  br i1 %138, label %118, label %139

139:                                              ; preds = %131, %97
  %140 = getelementptr inbounds float, ptr %29, i64 %68
  store float 0x7FF8000000000000, ptr %140, align 4, !tbaa !17
  %141 = getelementptr inbounds i8, ptr %0, i64 92
  %142 = load i32, ptr %141, align 4, !tbaa !43
  %143 = icmp eq i32 %142, 0
  br i1 %143, label %1009, label %144

144:                                              ; preds = %139
  %145 = load i32, ptr %112, align 8, !tbaa !44
  %146 = icmp eq i32 %98, 0
  br i1 %146, label %1009, label %147

147:                                              ; preds = %144
  %148 = icmp eq i32 %145, 0
  %149 = zext i32 %7 to i64
  %150 = zext i32 %145 to i64
  %151 = and i32 %145, 7
  %152 = icmp ult i32 %145, 8
  %153 = and i32 %145, -8
  %154 = icmp eq i32 %151, 0
  br label %155

155:                                              ; preds = %147, %173
  %156 = phi i32 [ 0, %147 ], [ %174, %173 ]
  br i1 %148, label %173, label %157

157:                                              ; preds = %155
  %158 = zext i32 %156 to i64
  %159 = mul nuw i64 %158, %149
  %160 = add nuw i64 %159, %68
  %161 = mul i64 %160, %150
  %162 = getelementptr float, ptr %32, i64 %161
  br i1 %152, label %163, label %176

163:                                              ; preds = %176, %157
  %164 = phi i32 [ 0, %157 ], [ %202, %176 ]
  br i1 %154, label %173, label %165

165:                                              ; preds = %163, %165
  %166 = phi i32 [ %170, %165 ], [ %164, %163 ]
  %167 = phi i32 [ %171, %165 ], [ 0, %163 ]
  %168 = zext i32 %166 to i64
  %169 = getelementptr float, ptr %162, i64 %168
  store float 0.000000e+00, ptr %169, align 4, !tbaa !17
  %170 = add nuw i32 %166, 1
  %171 = add i32 %167, 1
  %172 = icmp eq i32 %171, %151
  br i1 %172, label %173, label %165, !llvm.loop !45

173:                                              ; preds = %163, %165, %155
  %174 = add nuw i32 %156, 1
  %175 = icmp eq i32 %174, %98
  br i1 %175, label %1009, label %155, !llvm.loop !47

176:                                              ; preds = %157, %176
  %177 = phi i32 [ %202, %176 ], [ 0, %157 ]
  %178 = phi i32 [ %203, %176 ], [ 0, %157 ]
  %179 = zext i32 %177 to i64
  %180 = getelementptr float, ptr %162, i64 %179
  store float 0.000000e+00, ptr %180, align 4, !tbaa !17
  %181 = or disjoint i32 %177, 1
  %182 = zext i32 %181 to i64
  %183 = getelementptr float, ptr %162, i64 %182
  store float 0.000000e+00, ptr %183, align 4, !tbaa !17
  %184 = or disjoint i32 %177, 2
  %185 = zext i32 %184 to i64
  %186 = getelementptr float, ptr %162, i64 %185
  store float 0.000000e+00, ptr %186, align 4, !tbaa !17
  %187 = or disjoint i32 %177, 3
  %188 = zext i32 %187 to i64
  %189 = getelementptr float, ptr %162, i64 %188
  store float 0.000000e+00, ptr %189, align 4, !tbaa !17
  %190 = or disjoint i32 %177, 4
  %191 = zext i32 %190 to i64
  %192 = getelementptr float, ptr %162, i64 %191
  store float 0.000000e+00, ptr %192, align 4, !tbaa !17
  %193 = or disjoint i32 %177, 5
  %194 = zext i32 %193 to i64
  %195 = getelementptr float, ptr %162, i64 %194
  store float 0.000000e+00, ptr %195, align 4, !tbaa !17
  %196 = or disjoint i32 %177, 6
  %197 = zext i32 %196 to i64
  %198 = getelementptr float, ptr %162, i64 %197
  store float 0.000000e+00, ptr %198, align 4, !tbaa !17
  %199 = or disjoint i32 %177, 7
  %200 = zext i32 %199 to i64
  %201 = getelementptr float, ptr %162, i64 %200
  store float 0.000000e+00, ptr %201, align 4, !tbaa !17
  %202 = add nuw i32 %177, 8
  %203 = add i32 %178, 8
  %204 = icmp eq i32 %203, %153
  br i1 %204, label %163, label %176, !llvm.loop !48

205:                                              ; preds = %229, %123
  %206 = phi i32 [ poison, %123 ], [ %263, %229 ]
  %207 = phi i32 [ 0, %123 ], [ %263, %229 ]
  %208 = phi i32 [ 1, %123 ], [ %264, %229 ]
  %209 = icmp eq i32 %127, 0
  br i1 %209, label %225, label %210

210:                                              ; preds = %205, %210
  %211 = phi i32 [ %221, %210 ], [ %207, %205 ]
  %212 = phi i32 [ %222, %210 ], [ %208, %205 ]
  %213 = phi i32 [ %223, %210 ], [ 0, %205 ]
  %214 = zext i32 %212 to i64
  %215 = getelementptr i32, ptr %124, i64 %214
  %216 = load i32, ptr %215, align 4, !tbaa !22
  %217 = getelementptr i8, ptr %215, i64 -4
  %218 = load i32, ptr %217, align 4, !tbaa !22
  %219 = icmp eq i32 %216, %218
  %220 = zext i1 %219 to i32
  %221 = add i32 %211, %220
  %222 = add nuw i32 %212, 1
  %223 = add i32 %213, 1
  %224 = icmp eq i32 %223, %127
  br i1 %224, label %225, label %210, !llvm.loop !49

225:                                              ; preds = %205, %210, %121
  %226 = phi i32 [ 0, %121 ], [ %206, %205 ], [ %221, %210 ]
  %227 = add i32 %226, %100
  %228 = icmp ugt i32 %227, %101
  br i1 %228, label %267, label %337

229:                                              ; preds = %229, %129
  %230 = phi i32 [ 0, %129 ], [ %263, %229 ]
  %231 = phi i32 [ 1, %129 ], [ %264, %229 ]
  %232 = phi i32 [ 0, %129 ], [ %265, %229 ]
  %233 = zext i32 %231 to i64
  %234 = getelementptr i32, ptr %124, i64 %233
  %235 = load i32, ptr %234, align 4, !tbaa !22
  %236 = getelementptr i8, ptr %234, i64 -4
  %237 = load i32, ptr %236, align 4, !tbaa !22
  %238 = icmp eq i32 %235, %237
  %239 = zext i1 %238 to i32
  %240 = add i32 %230, %239
  %241 = add nuw nsw i32 %231, 1
  %242 = zext i32 %241 to i64
  %243 = getelementptr i32, ptr %124, i64 %242
  %244 = load i32, ptr %243, align 4, !tbaa !22
  %245 = icmp eq i32 %244, %235
  %246 = zext i1 %245 to i32
  %247 = add i32 %240, %246
  %248 = add nuw nsw i32 %231, 2
  %249 = zext i32 %248 to i64
  %250 = getelementptr i32, ptr %124, i64 %249
  %251 = load i32, ptr %250, align 4, !tbaa !22
  %252 = icmp eq i32 %251, %244
  %253 = zext i1 %252 to i32
  %254 = add i32 %247, %253
  %255 = add nuw i32 %231, 3
  %256 = zext i32 %255 to i64
  %257 = getelementptr i32, ptr %124, i64 %256
  %258 = load i32, ptr %257, align 4, !tbaa !22
  %259 = getelementptr i8, ptr %257, i64 -4
  %260 = load i32, ptr %259, align 4, !tbaa !22
  %261 = icmp eq i32 %258, %260
  %262 = zext i1 %261 to i32
  %263 = add i32 %254, %262
  %264 = add nuw i32 %231, 4
  %265 = add i32 %232, 4
  %266 = icmp eq i32 %265, %130
  br i1 %266, label %205, label %229, !llvm.loop !50

267:                                              ; preds = %225
  %268 = getelementptr inbounds float, ptr %29, i64 %68
  store float 0x7FF0000000000000, ptr %268, align 4, !tbaa !17
  %269 = getelementptr inbounds i8, ptr %0, i64 92
  %270 = load i32, ptr %269, align 4, !tbaa !43
  %271 = icmp ne i32 %270, 0
  %272 = getelementptr inbounds i8, ptr %0, i64 88
  %273 = load i32, ptr %272, align 8
  %274 = icmp eq i32 %273, 0
  %275 = select i1 %271, i1 %274, i1 false
  br i1 %275, label %276, label %1009

276:                                              ; preds = %267
  %277 = load i32, ptr %112, align 8, !tbaa !44
  %278 = icmp eq i32 %98, 0
  br i1 %278, label %1009, label %279

279:                                              ; preds = %276
  %280 = icmp eq i32 %277, 0
  %281 = zext i32 %7 to i64
  %282 = zext i32 %277 to i64
  %283 = and i32 %277, 7
  %284 = icmp ult i32 %277, 8
  %285 = and i32 %277, -8
  %286 = icmp eq i32 %283, 0
  br label %287

287:                                              ; preds = %279, %305
  %288 = phi i32 [ 0, %279 ], [ %306, %305 ]
  br i1 %280, label %305, label %289

289:                                              ; preds = %287
  %290 = zext i32 %288 to i64
  %291 = mul nuw i64 %290, %281
  %292 = add nuw i64 %291, %68
  %293 = mul i64 %292, %282
  %294 = getelementptr float, ptr %32, i64 %293
  br i1 %284, label %295, label %308

295:                                              ; preds = %308, %289
  %296 = phi i32 [ 0, %289 ], [ %334, %308 ]
  br i1 %286, label %305, label %297

297:                                              ; preds = %295, %297
  %298 = phi i32 [ %302, %297 ], [ %296, %295 ]
  %299 = phi i32 [ %303, %297 ], [ 0, %295 ]
  %300 = zext i32 %298 to i64
  %301 = getelementptr float, ptr %294, i64 %300
  store float 0.000000e+00, ptr %301, align 4, !tbaa !17
  %302 = add nuw i32 %298, 1
  %303 = add i32 %299, 1
  %304 = icmp eq i32 %303, %283
  br i1 %304, label %305, label %297, !llvm.loop !51

305:                                              ; preds = %295, %297, %287
  %306 = add nuw i32 %288, 1
  %307 = icmp eq i32 %306, %98
  br i1 %307, label %1009, label %287, !llvm.loop !47

308:                                              ; preds = %289, %308
  %309 = phi i32 [ %334, %308 ], [ 0, %289 ]
  %310 = phi i32 [ %335, %308 ], [ 0, %289 ]
  %311 = zext i32 %309 to i64
  %312 = getelementptr float, ptr %294, i64 %311
  store float 0.000000e+00, ptr %312, align 4, !tbaa !17
  %313 = or disjoint i32 %309, 1
  %314 = zext i32 %313 to i64
  %315 = getelementptr float, ptr %294, i64 %314
  store float 0.000000e+00, ptr %315, align 4, !tbaa !17
  %316 = or disjoint i32 %309, 2
  %317 = zext i32 %316 to i64
  %318 = getelementptr float, ptr %294, i64 %317
  store float 0.000000e+00, ptr %318, align 4, !tbaa !17
  %319 = or disjoint i32 %309, 3
  %320 = zext i32 %319 to i64
  %321 = getelementptr float, ptr %294, i64 %320
  store float 0.000000e+00, ptr %321, align 4, !tbaa !17
  %322 = or disjoint i32 %309, 4
  %323 = zext i32 %322 to i64
  %324 = getelementptr float, ptr %294, i64 %323
  store float 0.000000e+00, ptr %324, align 4, !tbaa !17
  %325 = or disjoint i32 %309, 5
  %326 = zext i32 %325 to i64
  %327 = getelementptr float, ptr %294, i64 %326
  store float 0.000000e+00, ptr %327, align 4, !tbaa !17
  %328 = or disjoint i32 %309, 6
  %329 = zext i32 %328 to i64
  %330 = getelementptr float, ptr %294, i64 %329
  store float 0.000000e+00, ptr %330, align 4, !tbaa !17
  %331 = or disjoint i32 %309, 7
  %332 = zext i32 %331 to i64
  %333 = getelementptr float, ptr %294, i64 %332
  store float 0.000000e+00, ptr %333, align 4, !tbaa !17
  %334 = add nuw i32 %309, 8
  %335 = add i32 %310, 8
  %336 = icmp eq i32 %335, %285
  br i1 %336, label %295, label %308, !llvm.loop !48

337:                                              ; preds = %225
  %338 = icmp eq i32 %101, 0
  br i1 %338, label %339, label %405

339:                                              ; preds = %337
  %340 = getelementptr inbounds float, ptr %29, i64 %68
  store float 0.000000e+00, ptr %340, align 4, !tbaa !17
  %341 = getelementptr inbounds i8, ptr %0, i64 92
  %342 = load i32, ptr %341, align 4, !tbaa !43
  %343 = icmp eq i32 %342, 0
  br i1 %343, label %1009, label %344

344:                                              ; preds = %339
  %345 = load i32, ptr %112, align 8, !tbaa !44
  %346 = icmp eq i32 %98, 0
  br i1 %346, label %1009, label %347

347:                                              ; preds = %344
  %348 = icmp eq i32 %345, 0
  %349 = zext i32 %7 to i64
  %350 = zext i32 %345 to i64
  %351 = and i32 %345, 7
  %352 = icmp ult i32 %345, 8
  %353 = and i32 %345, -8
  %354 = icmp eq i32 %351, 0
  br label %355

355:                                              ; preds = %347, %373
  %356 = phi i32 [ 0, %347 ], [ %374, %373 ]
  br i1 %348, label %373, label %357

357:                                              ; preds = %355
  %358 = zext i32 %356 to i64
  %359 = mul nuw i64 %358, %349
  %360 = add nuw i64 %359, %68
  %361 = mul i64 %360, %350
  %362 = getelementptr float, ptr %32, i64 %361
  br i1 %352, label %363, label %376

363:                                              ; preds = %376, %357
  %364 = phi i32 [ 0, %357 ], [ %402, %376 ]
  br i1 %354, label %373, label %365

365:                                              ; preds = %363, %365
  %366 = phi i32 [ %370, %365 ], [ %364, %363 ]
  %367 = phi i32 [ %371, %365 ], [ 0, %363 ]
  %368 = zext i32 %366 to i64
  %369 = getelementptr float, ptr %362, i64 %368
  store float 0.000000e+00, ptr %369, align 4, !tbaa !17
  %370 = add nuw i32 %366, 1
  %371 = add i32 %367, 1
  %372 = icmp eq i32 %371, %351
  br i1 %372, label %373, label %365, !llvm.loop !52

373:                                              ; preds = %363, %365, %355
  %374 = add nuw i32 %356, 1
  %375 = icmp eq i32 %374, %98
  br i1 %375, label %1009, label %355, !llvm.loop !47

376:                                              ; preds = %357, %376
  %377 = phi i32 [ %402, %376 ], [ 0, %357 ]
  %378 = phi i32 [ %403, %376 ], [ 0, %357 ]
  %379 = zext i32 %377 to i64
  %380 = getelementptr float, ptr %362, i64 %379
  store float 0.000000e+00, ptr %380, align 4, !tbaa !17
  %381 = or disjoint i32 %377, 1
  %382 = zext i32 %381 to i64
  %383 = getelementptr float, ptr %362, i64 %382
  store float 0.000000e+00, ptr %383, align 4, !tbaa !17
  %384 = or disjoint i32 %377, 2
  %385 = zext i32 %384 to i64
  %386 = getelementptr float, ptr %362, i64 %385
  store float 0.000000e+00, ptr %386, align 4, !tbaa !17
  %387 = or disjoint i32 %377, 3
  %388 = zext i32 %387 to i64
  %389 = getelementptr float, ptr %362, i64 %388
  store float 0.000000e+00, ptr %389, align 4, !tbaa !17
  %390 = or disjoint i32 %377, 4
  %391 = zext i32 %390 to i64
  %392 = getelementptr float, ptr %362, i64 %391
  store float 0.000000e+00, ptr %392, align 4, !tbaa !17
  %393 = or disjoint i32 %377, 5
  %394 = zext i32 %393 to i64
  %395 = getelementptr float, ptr %362, i64 %394
  store float 0.000000e+00, ptr %395, align 4, !tbaa !17
  %396 = or disjoint i32 %377, 6
  %397 = zext i32 %396 to i64
  %398 = getelementptr float, ptr %362, i64 %397
  store float 0.000000e+00, ptr %398, align 4, !tbaa !17
  %399 = or disjoint i32 %377, 7
  %400 = zext i32 %399 to i64
  %401 = getelementptr float, ptr %362, i64 %400
  store float 0.000000e+00, ptr %401, align 4, !tbaa !17
  %402 = add nuw i32 %377, 8
  %403 = add i32 %378, 8
  %404 = icmp eq i32 %403, %353
  br i1 %404, label %363, label %376, !llvm.loop !48

405:                                              ; preds = %337
  %406 = load i32, ptr %112, align 8, !tbaa !44
  %407 = zext i32 %406 to i64
  %408 = getelementptr float, ptr %14, i64 %109
  %409 = and i32 %104, 6
  %410 = icmp ult i32 %104, 7
  br i1 %410, label %413, label %411

411:                                              ; preds = %405
  %412 = and i32 %104, -8
  br label %427

413:                                              ; preds = %405, %427
  %414 = phi i32 [ 0, %405 ], [ %453, %427 ]
  br label %415

415:                                              ; preds = %415, %413
  %416 = phi i32 [ %414, %413 ], [ %420, %415 ]
  %417 = phi i32 [ 0, %413 ], [ %421, %415 ]
  %418 = zext i32 %416 to i64
  %419 = getelementptr float, ptr %408, i64 %418
  store float 0xFFF0000000000000, ptr %419, align 4, !tbaa !17
  %420 = add nuw i32 %416, 1
  %421 = add i32 %417, 1
  %422 = icmp eq i32 %417, %409
  br i1 %422, label %423, label %415, !llvm.loop !53

423:                                              ; preds = %415
  %424 = mul nuw nsw i64 %407, %68
  %425 = getelementptr inbounds float, ptr %11, i64 %424
  %426 = load float, ptr %425, align 4, !tbaa !17
  store float %426, ptr %408, align 4, !tbaa !17
  br i1 %114, label %463, label %456

427:                                              ; preds = %427, %411
  %428 = phi i32 [ 0, %411 ], [ %453, %427 ]
  %429 = phi i32 [ 0, %411 ], [ %454, %427 ]
  %430 = zext i32 %428 to i64
  %431 = getelementptr float, ptr %408, i64 %430
  store float 0xFFF0000000000000, ptr %431, align 4, !tbaa !17
  %432 = or disjoint i32 %428, 1
  %433 = zext i32 %432 to i64
  %434 = getelementptr float, ptr %408, i64 %433
  store float 0xFFF0000000000000, ptr %434, align 4, !tbaa !17
  %435 = or disjoint i32 %428, 2
  %436 = zext i32 %435 to i64
  %437 = getelementptr float, ptr %408, i64 %436
  store float 0xFFF0000000000000, ptr %437, align 4, !tbaa !17
  %438 = or disjoint i32 %428, 3
  %439 = zext i32 %438 to i64
  %440 = getelementptr float, ptr %408, i64 %439
  store float 0xFFF0000000000000, ptr %440, align 4, !tbaa !17
  %441 = or disjoint i32 %428, 4
  %442 = zext i32 %441 to i64
  %443 = getelementptr float, ptr %408, i64 %442
  store float 0xFFF0000000000000, ptr %443, align 4, !tbaa !17
  %444 = or disjoint i32 %428, 5
  %445 = zext i32 %444 to i64
  %446 = getelementptr float, ptr %408, i64 %445
  store float 0xFFF0000000000000, ptr %446, align 4, !tbaa !17
  %447 = or disjoint i32 %428, 6
  %448 = zext i32 %447 to i64
  %449 = getelementptr float, ptr %408, i64 %448
  store float 0xFFF0000000000000, ptr %449, align 4, !tbaa !17
  %450 = or disjoint i32 %428, 7
  %451 = zext i32 %450 to i64
  %452 = getelementptr float, ptr %408, i64 %451
  store float 0xFFF0000000000000, ptr %452, align 4, !tbaa !17
  %453 = add nuw i32 %428, 8
  %454 = add i32 %429, 8
  %455 = icmp eq i32 %454, %412
  br i1 %455, label %413, label %427, !llvm.loop !54

456:                                              ; preds = %423
  %457 = getelementptr inbounds i32, ptr %20, i64 %67
  %458 = load i32, ptr %457, align 4, !tbaa !22
  %459 = zext i32 %458 to i64
  %460 = getelementptr float, ptr %425, i64 %459
  %461 = load float, ptr %460, align 4, !tbaa !17
  %462 = getelementptr i8, ptr %408, i64 4
  store float %461, ptr %462, align 4, !tbaa !17
  br label %463

463:                                              ; preds = %456, %423
  %464 = icmp eq i32 %101, 1
  br i1 %464, label %470, label %465

465:                                              ; preds = %463
  %466 = zext i32 %7 to i64
  %467 = getelementptr i32, ptr %20, i64 %67
  %468 = icmp ult i32 %102, %104
  %469 = tail call i32 @llvm.umax.i32(i32 %101, i32 2)
  br label %481

470:                                              ; preds = %576, %463
  %471 = add i32 %101, -1
  %472 = zext i32 %471 to i64
  %473 = add nuw nsw i64 %107, %472
  %474 = mul i64 %473, %108
  %475 = zext i32 %103 to i64
  %476 = getelementptr float, ptr %14, i64 %474
  %477 = getelementptr float, ptr %476, i64 %475
  %478 = getelementptr i8, ptr %477, i64 -4
  %479 = load float, ptr %478, align 4, !tbaa !17
  %480 = icmp eq i32 %102, 0
  br i1 %480, label %605, label %585

481:                                              ; preds = %465, %576
  %482 = phi i32 [ 1, %465 ], [ %577, %576 ]
  %483 = add i32 %482, -1
  %484 = zext i32 %483 to i64
  %485 = add nuw nsw i64 %107, %484
  %486 = mul i64 %485, %108
  %487 = zext i32 %482 to i64
  %488 = add nuw nsw i64 %107, %487
  %489 = mul i64 %488, %108
  %490 = mul nuw i64 %487, %466
  %491 = add nuw i64 %490, %68
  %492 = mul i64 %491, %407
  %493 = getelementptr float, ptr %14, i64 %486
  %494 = getelementptr float, ptr %11, i64 %492
  %495 = getelementptr float, ptr %14, i64 %489
  br label %497

496:                                              ; preds = %567
  br i1 %468, label %579, label %576

497:                                              ; preds = %481, %567
  %498 = phi i32 [ 0, %481 ], [ %574, %567 ]
  %499 = and i32 %498, 1
  %500 = icmp eq i32 %499, 0
  br i1 %500, label %506, label %501

501:                                              ; preds = %497
  %502 = lshr i32 %498, 1
  %503 = zext nneg i32 %502 to i64
  %504 = getelementptr i32, ptr %467, i64 %503
  %505 = load i32, ptr %504, align 4, !tbaa !22
  br label %506

506:                                              ; preds = %497, %501
  %507 = phi i32 [ %505, %501 ], [ 0, %497 ]
  %508 = zext i32 %498 to i64
  %509 = getelementptr float, ptr %493, i64 %508
  %510 = load float, ptr %509, align 4, !tbaa !17
  %511 = icmp eq i32 %498, 0
  br i1 %511, label %532, label %512

512:                                              ; preds = %506
  %513 = getelementptr i8, ptr %509, i64 -4
  %514 = load float, ptr %513, align 4, !tbaa !17
  %515 = fcmp uno float %510, %514
  br i1 %515, label %532, label %516

516:                                              ; preds = %512
  %517 = fcmp oeq float %510, 0xFFF0000000000000
  br i1 %517, label %532, label %518

518:                                              ; preds = %516
  %519 = fcmp oeq float %514, 0xFFF0000000000000
  br i1 %519, label %532, label %520

520:                                              ; preds = %518
  %521 = tail call float @llvm.maxnum.f32(float %510, float %514)
  %522 = fsub float %510, %521
  %523 = fmul float %522, 0x3FF7154760000000
  %524 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %523) #4, !srcloc !25
  %525 = fsub float %514, %521
  %526 = fmul float %525, 0x3FF7154760000000
  %527 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %526) #4, !srcloc !25
  %528 = fadd float %524, %527
  %529 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %528) #4, !srcloc !19
  %530 = fmul float %529, 0x3FE62E4300000000
  %531 = fadd float %521, %530
  br label %532

532:                                              ; preds = %520, %518, %516, %512, %506
  %533 = phi float [ %510, %506 ], [ %531, %520 ], [ 0x7FF8000000000000, %512 ], [ %514, %516 ], [ %510, %518 ]
  %534 = icmp ugt i32 %498, 1
  %535 = icmp ne i32 %507, 0
  %536 = and i1 %534, %535
  br i1 %536, label %537, label %567

537:                                              ; preds = %532
  br i1 %500, label %544, label %538

538:                                              ; preds = %537
  %539 = add i32 %498, -2
  %540 = lshr i32 %539, 1
  %541 = zext nneg i32 %540 to i64
  %542 = getelementptr i32, ptr %467, i64 %541
  %543 = load i32, ptr %542, align 4, !tbaa !22
  br label %544

544:                                              ; preds = %537, %538
  %545 = phi i32 [ %543, %538 ], [ 0, %537 ]
  %546 = icmp eq i32 %507, %545
  br i1 %546, label %567, label %547

547:                                              ; preds = %544
  %548 = getelementptr i8, ptr %509, i64 -8
  %549 = load float, ptr %548, align 4, !tbaa !17
  %550 = fcmp uno float %533, %549
  br i1 %550, label %567, label %551

551:                                              ; preds = %547
  %552 = fcmp oeq float %533, 0xFFF0000000000000
  br i1 %552, label %567, label %553

553:                                              ; preds = %551
  %554 = fcmp oeq float %549, 0xFFF0000000000000
  br i1 %554, label %567, label %555

555:                                              ; preds = %553
  %556 = tail call float @llvm.maxnum.f32(float %533, float %549)
  %557 = fsub float %533, %556
  %558 = fmul float %557, 0x3FF7154760000000
  %559 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %558) #4, !srcloc !25
  %560 = fsub float %549, %556
  %561 = fmul float %560, 0x3FF7154760000000
  %562 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %561) #4, !srcloc !25
  %563 = fadd float %559, %562
  %564 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %563) #4, !srcloc !19
  %565 = fmul float %564, 0x3FE62E4300000000
  %566 = fadd float %556, %565
  br label %567

567:                                              ; preds = %555, %553, %551, %547, %544, %532
  %568 = phi float [ %533, %544 ], [ %533, %532 ], [ %566, %555 ], [ 0x7FF8000000000000, %547 ], [ %549, %551 ], [ %533, %553 ]
  %569 = zext i32 %507 to i64
  %570 = getelementptr float, ptr %494, i64 %569
  %571 = load float, ptr %570, align 4, !tbaa !17
  %572 = fadd float %568, %571
  %573 = getelementptr float, ptr %495, i64 %508
  store float %572, ptr %573, align 4, !tbaa !17
  %574 = add nuw i32 %498, 1
  %575 = icmp eq i32 %498, %102
  br i1 %575, label %496, label %497, !llvm.loop !55

576:                                              ; preds = %579, %496
  %577 = add nuw i32 %482, 1
  %578 = icmp eq i32 %577, %469
  br i1 %578, label %470, label %481, !llvm.loop !56

579:                                              ; preds = %496, %579
  %580 = phi i32 [ %583, %579 ], [ %103, %496 ]
  %581 = zext i32 %580 to i64
  %582 = getelementptr float, ptr %495, i64 %581
  store float 0xFFF0000000000000, ptr %582, align 4, !tbaa !17
  %583 = add i32 %580, 1
  %584 = icmp ugt i32 %583, %104
  br i1 %584, label %576, label %579, !llvm.loop !57

585:                                              ; preds = %470
  %586 = getelementptr i8, ptr %477, i64 -8
  %587 = load float, ptr %586, align 4, !tbaa !17
  %588 = fcmp uno float %479, %587
  br i1 %588, label %605, label %589

589:                                              ; preds = %585
  %590 = fcmp oeq float %479, 0xFFF0000000000000
  br i1 %590, label %605, label %591

591:                                              ; preds = %589
  %592 = fcmp oeq float %587, 0xFFF0000000000000
  br i1 %592, label %605, label %593

593:                                              ; preds = %591
  %594 = tail call float @llvm.maxnum.f32(float %479, float %587)
  %595 = fsub float %479, %594
  %596 = fmul float %595, 0x3FF7154760000000
  %597 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %596) #4, !srcloc !25
  %598 = fsub float %587, %594
  %599 = fmul float %598, 0x3FF7154760000000
  %600 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %599) #4, !srcloc !25
  %601 = fadd float %597, %600
  %602 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %601) #4, !srcloc !19
  %603 = fmul float %602, 0x3FE62E4300000000
  %604 = fadd float %594, %603
  br label %605

605:                                              ; preds = %593, %591, %589, %585, %470
  %606 = phi float [ %479, %470 ], [ %604, %593 ], [ 0x7FF8000000000000, %585 ], [ %587, %589 ], [ %479, %591 ]
  %607 = fneg float %606
  %608 = getelementptr inbounds float, ptr %29, i64 %68
  store float %607, ptr %608, align 4, !tbaa !17
  %609 = getelementptr inbounds i8, ptr %0, i64 92
  %610 = load i32, ptr %609, align 4, !tbaa !43
  %611 = icmp eq i32 %610, 0
  br i1 %611, label %1009, label %612

612:                                              ; preds = %605
  %613 = fcmp oeq float %606, 0xFFF0000000000000
  br i1 %613, label %614, label %677

614:                                              ; preds = %612
  %615 = getelementptr inbounds i8, ptr %0, i64 88
  %616 = load i32, ptr %615, align 8, !tbaa !58
  %617 = icmp eq i32 %616, 0
  %618 = icmp ne i32 %98, 0
  %619 = select i1 %617, i1 %618, i1 false
  br i1 %619, label %620, label %1009

620:                                              ; preds = %614
  %621 = icmp eq i32 %406, 0
  %622 = zext i32 %7 to i64
  %623 = and i32 %406, 7
  %624 = icmp ult i32 %406, 8
  %625 = and i32 %406, -8
  %626 = icmp eq i32 %623, 0
  br label %627

627:                                              ; preds = %620, %645
  %628 = phi i32 [ 0, %620 ], [ %646, %645 ]
  br i1 %621, label %645, label %629

629:                                              ; preds = %627
  %630 = zext i32 %628 to i64
  %631 = mul nuw i64 %630, %622
  %632 = add nuw i64 %631, %68
  %633 = mul i64 %632, %407
  %634 = getelementptr float, ptr %32, i64 %633
  br i1 %624, label %635, label %648

635:                                              ; preds = %648, %629
  %636 = phi i32 [ 0, %629 ], [ %674, %648 ]
  br i1 %626, label %645, label %637

637:                                              ; preds = %635, %637
  %638 = phi i32 [ %642, %637 ], [ %636, %635 ]
  %639 = phi i32 [ %643, %637 ], [ 0, %635 ]
  %640 = zext i32 %638 to i64
  %641 = getelementptr float, ptr %634, i64 %640
  store float 0.000000e+00, ptr %641, align 4, !tbaa !17
  %642 = add nuw i32 %638, 1
  %643 = add i32 %639, 1
  %644 = icmp eq i32 %643, %623
  br i1 %644, label %645, label %637, !llvm.loop !59

645:                                              ; preds = %635, %637, %627
  %646 = add nuw i32 %628, 1
  %647 = icmp eq i32 %646, %98
  br i1 %647, label %1009, label %627, !llvm.loop !47

648:                                              ; preds = %629, %648
  %649 = phi i32 [ %674, %648 ], [ 0, %629 ]
  %650 = phi i32 [ %675, %648 ], [ 0, %629 ]
  %651 = zext i32 %649 to i64
  %652 = getelementptr float, ptr %634, i64 %651
  store float 0.000000e+00, ptr %652, align 4, !tbaa !17
  %653 = or disjoint i32 %649, 1
  %654 = zext i32 %653 to i64
  %655 = getelementptr float, ptr %634, i64 %654
  store float 0.000000e+00, ptr %655, align 4, !tbaa !17
  %656 = or disjoint i32 %649, 2
  %657 = zext i32 %656 to i64
  %658 = getelementptr float, ptr %634, i64 %657
  store float 0.000000e+00, ptr %658, align 4, !tbaa !17
  %659 = or disjoint i32 %649, 3
  %660 = zext i32 %659 to i64
  %661 = getelementptr float, ptr %634, i64 %660
  store float 0.000000e+00, ptr %661, align 4, !tbaa !17
  %662 = or disjoint i32 %649, 4
  %663 = zext i32 %662 to i64
  %664 = getelementptr float, ptr %634, i64 %663
  store float 0.000000e+00, ptr %664, align 4, !tbaa !17
  %665 = or disjoint i32 %649, 5
  %666 = zext i32 %665 to i64
  %667 = getelementptr float, ptr %634, i64 %666
  store float 0.000000e+00, ptr %667, align 4, !tbaa !17
  %668 = or disjoint i32 %649, 6
  %669 = zext i32 %668 to i64
  %670 = getelementptr float, ptr %634, i64 %669
  store float 0.000000e+00, ptr %670, align 4, !tbaa !17
  %671 = or disjoint i32 %649, 7
  %672 = zext i32 %671 to i64
  %673 = getelementptr float, ptr %634, i64 %672
  store float 0.000000e+00, ptr %673, align 4, !tbaa !17
  %674 = add nuw i32 %649, 8
  %675 = add i32 %650, 8
  %676 = icmp eq i32 %675, %625
  br i1 %676, label %635, label %648, !llvm.loop !48

677:                                              ; preds = %612
  %678 = getelementptr inbounds float, ptr %17, i64 %111
  %679 = and i32 %102, 2
  %680 = icmp ult i32 %102, 3
  br i1 %680, label %683, label %681

681:                                              ; preds = %677
  %682 = and i32 %102, -4
  br label %708

683:                                              ; preds = %677, %708
  %684 = phi i32 [ 0, %677 ], [ %734, %708 ]
  br label %685

685:                                              ; preds = %685, %683
  %686 = phi i32 [ %684, %683 ], [ %693, %685 ]
  %687 = phi i32 [ 0, %683 ], [ %694, %685 ]
  %688 = add i32 %686, 2
  %689 = icmp ugt i32 %688, %102
  %690 = select i1 %689, float 0.000000e+00, float 0xFFF0000000000000
  %691 = zext i32 %686 to i64
  %692 = getelementptr inbounds float, ptr %678, i64 %691
  store float %690, ptr %692, align 4, !tbaa !17
  %693 = add nuw i32 %686, 1
  %694 = add i32 %687, 1
  %695 = icmp eq i32 %687, %679
  br i1 %695, label %696, label %685, !llvm.loop !60

696:                                              ; preds = %685
  %697 = getelementptr inbounds float, ptr %678, i64 %108
  %698 = zext i32 %7 to i64
  %699 = getelementptr inbounds i8, ptr %0, i64 84
  %700 = load i32, ptr %699, align 4, !tbaa !61
  %701 = icmp eq i32 %700, 1
  %702 = icmp eq i32 %406, 0
  %703 = getelementptr i32, ptr %20, i64 %67
  %704 = and i32 %406, 7
  %705 = icmp ult i32 %406, 8
  %706 = and i32 %406, -8
  %707 = icmp eq i32 %704, 0
  br label %737

708:                                              ; preds = %708, %681
  %709 = phi i32 [ 0, %681 ], [ %734, %708 ]
  %710 = phi i32 [ 0, %681 ], [ %735, %708 ]
  %711 = or disjoint i32 %709, 2
  %712 = icmp ugt i32 %711, %102
  %713 = select i1 %712, float 0.000000e+00, float 0xFFF0000000000000
  %714 = zext i32 %709 to i64
  %715 = getelementptr inbounds float, ptr %678, i64 %714
  store float %713, ptr %715, align 4, !tbaa !17
  %716 = or disjoint i32 %709, 1
  %717 = or disjoint i32 %709, 3
  %718 = icmp ugt i32 %717, %102
  %719 = select i1 %718, float 0.000000e+00, float 0xFFF0000000000000
  %720 = zext i32 %716 to i64
  %721 = getelementptr inbounds float, ptr %678, i64 %720
  store float %719, ptr %721, align 4, !tbaa !17
  %722 = or disjoint i32 %709, 2
  %723 = add i32 %709, 4
  %724 = icmp ugt i32 %723, %102
  %725 = select i1 %724, float 0.000000e+00, float 0xFFF0000000000000
  %726 = zext i32 %722 to i64
  %727 = getelementptr inbounds float, ptr %678, i64 %726
  store float %725, ptr %727, align 4, !tbaa !17
  %728 = or disjoint i32 %709, 3
  %729 = add i32 %709, 5
  %730 = icmp ugt i32 %729, %102
  %731 = select i1 %730, float 0.000000e+00, float 0xFFF0000000000000
  %732 = zext i32 %728 to i64
  %733 = getelementptr inbounds float, ptr %678, i64 %732
  store float %731, ptr %733, align 4, !tbaa !17
  %734 = add nuw i32 %709, 4
  %735 = add i32 %710, 4
  %736 = icmp eq i32 %735, %682
  br i1 %736, label %683, label %708, !llvm.loop !62

737:                                              ; preds = %696, %949
  %738 = phi ptr [ %950, %949 ], [ %678, %696 ]
  %739 = phi ptr [ %951, %949 ], [ %697, %696 ]
  %740 = phi i32 [ %741, %949 ], [ %101, %696 ]
  %741 = add i32 %740, -1
  %742 = zext i32 %741 to i64
  %743 = add nuw nsw i64 %107, %742
  %744 = mul i64 %743, %108
  %745 = mul nuw i64 %742, %698
  %746 = add nuw i64 %745, %68
  %747 = mul i64 %746, %407
  br i1 %701, label %751, label %748

748:                                              ; preds = %737
  br i1 %702, label %802, label %749

749:                                              ; preds = %748
  %750 = getelementptr float, ptr %32, i64 %747
  br i1 %705, label %792, label %763

751:                                              ; preds = %737
  br i1 %702, label %802, label %752

752:                                              ; preds = %751, %752
  %753 = phi i32 [ %761, %752 ], [ 0, %751 ]
  %754 = zext i32 %753 to i64
  %755 = add i64 %747, %754
  %756 = getelementptr inbounds float, ptr %11, i64 %755
  %757 = load float, ptr %756, align 4, !tbaa !17
  %758 = fmul float %757, 0x3FF7154760000000
  %759 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %758) #4, !srcloc !25
  %760 = getelementptr inbounds float, ptr %32, i64 %755
  store float %759, ptr %760, align 4, !tbaa !17
  %761 = add nuw i32 %753, 1
  %762 = icmp eq i32 %761, %406
  br i1 %762, label %802, label %752, !llvm.loop !63

763:                                              ; preds = %749, %763
  %764 = phi i32 [ %789, %763 ], [ 0, %749 ]
  %765 = phi i32 [ %790, %763 ], [ 0, %749 ]
  %766 = zext i32 %764 to i64
  %767 = getelementptr float, ptr %750, i64 %766
  store float 0.000000e+00, ptr %767, align 4, !tbaa !17
  %768 = or disjoint i32 %764, 1
  %769 = zext i32 %768 to i64
  %770 = getelementptr float, ptr %750, i64 %769
  store float 0.000000e+00, ptr %770, align 4, !tbaa !17
  %771 = or disjoint i32 %764, 2
  %772 = zext i32 %771 to i64
  %773 = getelementptr float, ptr %750, i64 %772
  store float 0.000000e+00, ptr %773, align 4, !tbaa !17
  %774 = or disjoint i32 %764, 3
  %775 = zext i32 %774 to i64
  %776 = getelementptr float, ptr %750, i64 %775
  store float 0.000000e+00, ptr %776, align 4, !tbaa !17
  %777 = or disjoint i32 %764, 4
  %778 = zext i32 %777 to i64
  %779 = getelementptr float, ptr %750, i64 %778
  store float 0.000000e+00, ptr %779, align 4, !tbaa !17
  %780 = or disjoint i32 %764, 5
  %781 = zext i32 %780 to i64
  %782 = getelementptr float, ptr %750, i64 %781
  store float 0.000000e+00, ptr %782, align 4, !tbaa !17
  %783 = or disjoint i32 %764, 6
  %784 = zext i32 %783 to i64
  %785 = getelementptr float, ptr %750, i64 %784
  store float 0.000000e+00, ptr %785, align 4, !tbaa !17
  %786 = or disjoint i32 %764, 7
  %787 = zext i32 %786 to i64
  %788 = getelementptr float, ptr %750, i64 %787
  store float 0.000000e+00, ptr %788, align 4, !tbaa !17
  %789 = add nuw i32 %764, 8
  %790 = add i32 %765, 8
  %791 = icmp eq i32 %790, %706
  br i1 %791, label %792, label %763, !llvm.loop !64

792:                                              ; preds = %763, %749
  %793 = phi i32 [ 0, %749 ], [ %789, %763 ]
  br i1 %707, label %802, label %794

794:                                              ; preds = %792, %794
  %795 = phi i32 [ %799, %794 ], [ %793, %792 ]
  %796 = phi i32 [ %800, %794 ], [ 0, %792 ]
  %797 = zext i32 %795 to i64
  %798 = getelementptr float, ptr %750, i64 %797
  store float 0.000000e+00, ptr %798, align 4, !tbaa !17
  %799 = add nuw i32 %795, 1
  %800 = add i32 %796, 1
  %801 = icmp eq i32 %800, %704
  br i1 %801, label %802, label %794, !llvm.loop !65

802:                                              ; preds = %792, %794, %752, %748, %751
  %803 = getelementptr float, ptr %14, i64 %744
  %804 = getelementptr float, ptr %32, i64 %747
  br label %809

805:                                              ; preds = %846
  %806 = icmp eq i32 %741, 0
  br i1 %806, label %949, label %807

807:                                              ; preds = %805
  %808 = getelementptr float, ptr %11, i64 %747
  br label %853

809:                                              ; preds = %802, %846
  %810 = phi i32 [ 0, %802 ], [ %851, %846 ]
  %811 = and i32 %810, 1
  %812 = icmp eq i32 %811, 0
  br i1 %812, label %818, label %813

813:                                              ; preds = %809
  %814 = lshr i32 %810, 1
  %815 = zext nneg i32 %814 to i64
  %816 = getelementptr i32, ptr %703, i64 %815
  %817 = load i32, ptr %816, align 4, !tbaa !22
  br label %818

818:                                              ; preds = %809, %813
  %819 = phi i32 [ %817, %813 ], [ 0, %809 ]
  %820 = zext i32 %810 to i64
  %821 = getelementptr float, ptr %803, i64 %820
  %822 = load float, ptr %821, align 4, !tbaa !17
  %823 = getelementptr inbounds float, ptr %738, i64 %820
  %824 = load float, ptr %823, align 4, !tbaa !17
  %825 = fadd float %822, %824
  %826 = fsub float %825, %606
  %827 = fmul float %826, 0x3FF7154760000000
  %828 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %827) #4, !srcloc !25
  %829 = zext i32 %819 to i64
  br i1 %701, label %830, label %832

830:                                              ; preds = %818
  %831 = getelementptr float, ptr %804, i64 %829
  br label %846

832:                                              ; preds = %818
  %833 = add i64 %747, %829
  %834 = getelementptr inbounds float, ptr %11, i64 %833
  %835 = load float, ptr %834, align 4, !tbaa !17
  %836 = fmul float %835, 0x3FF7154760000000
  %837 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %836) #4, !srcloc !25
  %838 = fcmp oeq float %828, 0.000000e+00
  br i1 %838, label %843, label %839

839:                                              ; preds = %832
  %840 = fcmp ogt float %837, 0.000000e+00
  br i1 %840, label %841, label %843

841:                                              ; preds = %839
  %842 = fdiv float %828, %837
  br label %843

843:                                              ; preds = %841, %839, %832
  %844 = phi float [ 0.000000e+00, %832 ], [ %842, %841 ], [ 0x7FF0000000000000, %839 ]
  %845 = getelementptr inbounds float, ptr %32, i64 %833
  br label %846

846:                                              ; preds = %843, %830
  %847 = phi ptr [ %845, %843 ], [ %831, %830 ]
  %848 = phi float [ %844, %843 ], [ %828, %830 ]
  %849 = load float, ptr %847, align 4, !tbaa !17
  %850 = fsub float %849, %848
  store float %850, ptr %847, align 4, !tbaa !17
  %851 = add nuw i32 %810, 1
  %852 = icmp eq i32 %810, %102
  br i1 %852, label %805, label %809, !llvm.loop !66

853:                                              ; preds = %807, %945
  %854 = phi i32 [ 0, %807 ], [ %871, %945 ]
  %855 = and i32 %854, 1
  %856 = icmp eq i32 %855, 0
  br i1 %856, label %862, label %857

857:                                              ; preds = %853
  %858 = lshr i32 %854, 1
  %859 = zext nneg i32 %858 to i64
  %860 = getelementptr i32, ptr %703, i64 %859
  %861 = load i32, ptr %860, align 4, !tbaa !22
  br label %862

862:                                              ; preds = %853, %857
  %863 = phi i32 [ %861, %857 ], [ 0, %853 ]
  %864 = zext i32 %863 to i64
  %865 = getelementptr float, ptr %808, i64 %864
  %866 = load float, ptr %865, align 4, !tbaa !17
  %867 = zext i32 %854 to i64
  %868 = getelementptr inbounds float, ptr %738, i64 %867
  %869 = load float, ptr %868, align 4, !tbaa !17
  %870 = fadd float %866, %869
  %871 = add nuw i32 %854, 1
  %872 = icmp ult i32 %854, %102
  br i1 %872, label %873, label %905

873:                                              ; preds = %862
  br i1 %856, label %874, label %879

874:                                              ; preds = %873
  %875 = lshr i32 %871, 1
  %876 = zext nneg i32 %875 to i64
  %877 = getelementptr i32, ptr %703, i64 %876
  %878 = load i32, ptr %877, align 4, !tbaa !22
  br label %879

879:                                              ; preds = %873, %874
  %880 = phi i32 [ %878, %874 ], [ 0, %873 ]
  %881 = zext i32 %880 to i64
  %882 = getelementptr float, ptr %808, i64 %881
  %883 = load float, ptr %882, align 4, !tbaa !17
  %884 = zext i32 %871 to i64
  %885 = getelementptr inbounds float, ptr %738, i64 %884
  %886 = load float, ptr %885, align 4, !tbaa !17
  %887 = fadd float %883, %886
  %888 = fcmp uno float %870, %887
  br i1 %888, label %905, label %889

889:                                              ; preds = %879
  %890 = fcmp oeq float %870, 0xFFF0000000000000
  br i1 %890, label %905, label %891

891:                                              ; preds = %889
  %892 = fcmp oeq float %887, 0xFFF0000000000000
  br i1 %892, label %905, label %893

893:                                              ; preds = %891
  %894 = tail call float @llvm.maxnum.f32(float %870, float %887)
  %895 = fsub float %870, %894
  %896 = fmul float %895, 0x3FF7154760000000
  %897 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %896) #4, !srcloc !25
  %898 = fsub float %887, %894
  %899 = fmul float %898, 0x3FF7154760000000
  %900 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %899) #4, !srcloc !25
  %901 = fadd float %897, %900
  %902 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %901) #4, !srcloc !19
  %903 = fmul float %902, 0x3FE62E4300000000
  %904 = fadd float %894, %903
  br label %905

905:                                              ; preds = %893, %891, %889, %879, %862
  %906 = phi float [ %870, %862 ], [ %904, %893 ], [ 0x7FF8000000000000, %879 ], [ %887, %889 ], [ %870, %891 ]
  %907 = add i32 %854, 2
  %908 = icmp ugt i32 %907, %102
  br i1 %908, label %945, label %909

909:                                              ; preds = %905
  br i1 %856, label %915, label %910

910:                                              ; preds = %909
  %911 = lshr i32 %907, 1
  %912 = zext nneg i32 %911 to i64
  %913 = getelementptr i32, ptr %703, i64 %912
  %914 = load i32, ptr %913, align 4, !tbaa !22
  br label %915

915:                                              ; preds = %909, %910
  %916 = phi i32 [ %914, %910 ], [ 0, %909 ]
  %917 = icmp eq i32 %916, 0
  %918 = icmp eq i32 %916, %863
  %919 = or i1 %917, %918
  br i1 %919, label %945, label %920

920:                                              ; preds = %915
  %921 = zext i32 %916 to i64
  %922 = getelementptr float, ptr %808, i64 %921
  %923 = load float, ptr %922, align 4, !tbaa !17
  %924 = zext i32 %907 to i64
  %925 = getelementptr inbounds float, ptr %738, i64 %924
  %926 = load float, ptr %925, align 4, !tbaa !17
  %927 = fadd float %923, %926
  %928 = fcmp uno float %906, %927
  br i1 %928, label %945, label %929

929:                                              ; preds = %920
  %930 = fcmp oeq float %906, 0xFFF0000000000000
  br i1 %930, label %945, label %931

931:                                              ; preds = %929
  %932 = fcmp oeq float %927, 0xFFF0000000000000
  br i1 %932, label %945, label %933

933:                                              ; preds = %931
  %934 = tail call float @llvm.maxnum.f32(float %906, float %927)
  %935 = fsub float %906, %934
  %936 = fmul float %935, 0x3FF7154760000000
  %937 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %936) #4, !srcloc !25
  %938 = fsub float %927, %934
  %939 = fmul float %938, 0x3FF7154760000000
  %940 = tail call noundef float asm sideeffect "ex2.approx.f32 $0, $1;", "=f,f"(float %939) #4, !srcloc !25
  %941 = fadd float %937, %940
  %942 = tail call float asm sideeffect "lg2.approx.f32 $0, $1;", "=f,f"(float %941) #4, !srcloc !19
  %943 = fmul float %942, 0x3FE62E4300000000
  %944 = fadd float %934, %943
  br label %945

945:                                              ; preds = %933, %931, %929, %920, %915, %905
  %946 = phi float [ %906, %905 ], [ %906, %915 ], [ %944, %933 ], [ 0x7FF8000000000000, %920 ], [ %927, %929 ], [ %906, %931 ]
  %947 = getelementptr inbounds float, ptr %739, i64 %867
  store float %946, ptr %947, align 4, !tbaa !17
  %948 = icmp eq i32 %854, %102
  br i1 %948, label %949, label %853, !llvm.loop !67

949:                                              ; preds = %945, %805
  %950 = phi ptr [ %738, %805 ], [ %739, %945 ]
  %951 = phi ptr [ %739, %805 ], [ %738, %945 ]
  br i1 %806, label %952, label %737, !llvm.loop !68

952:                                              ; preds = %949
  %953 = icmp ult i32 %101, %98
  br i1 %953, label %954, label %1009

954:                                              ; preds = %952
  %955 = and i32 %406, 7
  %956 = icmp ult i32 %406, 8
  %957 = and i32 %406, -8
  %958 = icmp eq i32 %955, 0
  br label %959

959:                                              ; preds = %954, %977
  %960 = phi i32 [ %978, %977 ], [ %101, %954 ]
  br i1 %702, label %977, label %961

961:                                              ; preds = %959
  %962 = zext i32 %960 to i64
  %963 = mul nuw i64 %962, %698
  %964 = add nuw i64 %963, %68
  %965 = mul i64 %964, %407
  %966 = getelementptr float, ptr %32, i64 %965
  br i1 %956, label %967, label %980

967:                                              ; preds = %980, %961
  %968 = phi i32 [ 0, %961 ], [ %1006, %980 ]
  br i1 %958, label %977, label %969

969:                                              ; preds = %967, %969
  %970 = phi i32 [ %974, %969 ], [ %968, %967 ]
  %971 = phi i32 [ %975, %969 ], [ 0, %967 ]
  %972 = zext i32 %970 to i64
  %973 = getelementptr float, ptr %966, i64 %972
  store float 0.000000e+00, ptr %973, align 4, !tbaa !17
  %974 = add nuw i32 %970, 1
  %975 = add i32 %971, 1
  %976 = icmp eq i32 %975, %955
  br i1 %976, label %977, label %969, !llvm.loop !69

977:                                              ; preds = %967, %969, %959
  %978 = add nuw i32 %960, 1
  %979 = icmp eq i32 %978, %98
  br i1 %979, label %1009, label %959, !llvm.loop !70

980:                                              ; preds = %961, %980
  %981 = phi i32 [ %1006, %980 ], [ 0, %961 ]
  %982 = phi i32 [ %1007, %980 ], [ 0, %961 ]
  %983 = zext i32 %981 to i64
  %984 = getelementptr float, ptr %966, i64 %983
  store float 0.000000e+00, ptr %984, align 4, !tbaa !17
  %985 = or disjoint i32 %981, 1
  %986 = zext i32 %985 to i64
  %987 = getelementptr float, ptr %966, i64 %986
  store float 0.000000e+00, ptr %987, align 4, !tbaa !17
  %988 = or disjoint i32 %981, 2
  %989 = zext i32 %988 to i64
  %990 = getelementptr float, ptr %966, i64 %989
  store float 0.000000e+00, ptr %990, align 4, !tbaa !17
  %991 = or disjoint i32 %981, 3
  %992 = zext i32 %991 to i64
  %993 = getelementptr float, ptr %966, i64 %992
  store float 0.000000e+00, ptr %993, align 4, !tbaa !17
  %994 = or disjoint i32 %981, 4
  %995 = zext i32 %994 to i64
  %996 = getelementptr float, ptr %966, i64 %995
  store float 0.000000e+00, ptr %996, align 4, !tbaa !17
  %997 = or disjoint i32 %981, 5
  %998 = zext i32 %997 to i64
  %999 = getelementptr float, ptr %966, i64 %998
  store float 0.000000e+00, ptr %999, align 4, !tbaa !17
  %1000 = or disjoint i32 %981, 6
  %1001 = zext i32 %1000 to i64
  %1002 = getelementptr float, ptr %966, i64 %1001
  store float 0.000000e+00, ptr %1002, align 4, !tbaa !17
  %1003 = or disjoint i32 %981, 7
  %1004 = zext i32 %1003 to i64
  %1005 = getelementptr float, ptr %966, i64 %1004
  store float 0.000000e+00, ptr %1005, align 4, !tbaa !17
  %1006 = add nuw i32 %981, 8
  %1007 = add i32 %982, 8
  %1008 = icmp eq i32 %1007, %957
  br i1 %1008, label %967, label %980, !llvm.loop !71

1009:                                             ; preds = %977, %645, %373, %305, %173, %952, %344, %276, %144, %4, %267, %339, %614, %605, %139, %1
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umax.i32(i32, i32) #3

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nounwind }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind }

!nvvm.annotations = !{!0, !1}
!llvm.module.flags = !{!2, !3, !4}
!llvm.ident = !{!5}

!0 = !{ptr @nvk_cudnn_ctc_preprocess_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_ctc_loss_f32_v1, !"kernel", i32 1}
!2 = !{i32 1, !"wchar_size", i32 4}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!6 = !{!7, !11, i64 16}
!7 = !{!"_ZTS31nvk_cudnn_ctc_preprocess_params", !8, i64 0, !8, i64 8, !11, i64 16, !11, i64 20, !11, i64 24, !11, i64 28}
!8 = !{!"long long", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!"int", !9, i64 0}
!12 = !{!7, !11, i64 20}
!13 = !{!7, !8, i64 0}
!14 = !{!7, !8, i64 8}
!15 = !{!7, !11, i64 24}
!16 = !{!7, !11, i64 28}
!17 = !{!18, !18, i64 0}
!18 = !{!"float", !9, i64 0}
!19 = !{i64 507}
!20 = distinct !{!20, !21}
!21 = !{!"llvm.loop.mustprogress"}
!22 = !{!11, !11, i64 0}
!23 = distinct !{!23, !21}
!24 = distinct !{!24, !21}
!25 = !{i64 286}
!26 = distinct !{!26, !21}
!27 = distinct !{!27, !21}
!28 = !{!29, !11, i64 68}
!29 = !{!"_ZTS25nvk_cudnn_ctc_loss_params", !8, i64 0, !8, i64 8, !8, i64 16, !8, i64 24, !8, i64 32, !8, i64 40, !8, i64 48, !8, i64 56, !11, i64 64, !11, i64 68, !11, i64 72, !11, i64 76, !11, i64 80, !11, i64 84, !11, i64 88, !11, i64 92}
!30 = !{!29, !8, i64 0}
!31 = !{!29, !8, i64 8}
!32 = !{!29, !8, i64 16}
!33 = !{!29, !8, i64 24}
!34 = !{!29, !8, i64 32}
!35 = !{!29, !8, i64 40}
!36 = !{!29, !8, i64 48}
!37 = !{!29, !8, i64 56}
!38 = distinct !{!38, !21}
!39 = !{!29, !11, i64 76}
!40 = !{!29, !11, i64 64}
!41 = !{!29, !11, i64 80}
!42 = distinct !{!42, !21}
!43 = !{!29, !11, i64 92}
!44 = !{!29, !11, i64 72}
!45 = distinct !{!45, !46}
!46 = !{!"llvm.loop.unroll.disable"}
!47 = distinct !{!47, !21}
!48 = distinct !{!48, !21}
!49 = distinct !{!49, !46}
!50 = distinct !{!50, !21}
!51 = distinct !{!51, !46}
!52 = distinct !{!52, !46}
!53 = distinct !{!53, !46}
!54 = distinct !{!54, !21}
!55 = distinct !{!55, !21}
!56 = distinct !{!56, !21}
!57 = distinct !{!57, !21}
!58 = !{!29, !11, i64 88}
!59 = distinct !{!59, !46}
!60 = distinct !{!60, !46}
!61 = !{!29, !11, i64 84}
!62 = distinct !{!62, !21}
!63 = distinct !{!63, !21}
!64 = distinct !{!64, !21}
!65 = distinct !{!65, !46}
!66 = distinct !{!66, !21}
!67 = distinct !{!67, !21}
!68 = distinct !{!68, !21}
!69 = distinct !{!69, !46}
!70 = distinct !{!70, !21}
!71 = distinct !{!71, !21}
