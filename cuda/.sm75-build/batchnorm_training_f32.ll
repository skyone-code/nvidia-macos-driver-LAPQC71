; ModuleID = 'batchnorm_training_f32.cu'
source_filename = "batchnorm_training_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_bn_training_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, [5 x i32], [5 x i32], [5 x i32], [5 x i32], [5 x i32], [8 x i32], double, double, float, float, float, float, i32, i32, i64 }
%struct.Bfloat16 = type { i16 }

@_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch = internal unnamed_addr addrspace(3) global [128 x double] undef, align 8
@_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch = internal unnamed_addr addrspace(3) global [128 x double] undef, align 8
@_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch = internal unnamed_addr addrspace(3) global [128 x double] undef, align 8

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_batchnorm_training_f32_v4(ptr noundef readonly byval(%struct.nvk_cudnn_bn_training_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 96
  %3 = getelementptr inbounds i8, ptr %0, i64 104
  %4 = load i32, ptr %3, align 8, !tbaa !7
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds i8, ptr %0, i64 108
  %7 = load i32, ptr %6, align 4, !tbaa !7
  %8 = zext i32 %7 to i64
  %9 = mul nuw i64 %8, %5
  %10 = getelementptr inbounds i8, ptr %0, i64 112
  %11 = load i32, ptr %10, align 8, !tbaa !7
  %12 = zext i32 %11 to i64
  %13 = mul i64 %9, %12
  %14 = getelementptr inbounds i8, ptr %0, i64 100
  %15 = load i32, ptr %14, align 4, !tbaa !7
  %16 = zext i32 %15 to i64
  %17 = getelementptr inbounds i8, ptr %0, i64 264
  %18 = load i32, ptr %17, align 8, !tbaa !11
  %19 = icmp eq i32 %18, 0
  %20 = select i1 %19, i64 %13, i64 1
  %21 = mul i64 %20, %16
  %22 = load i32, ptr %2, align 8, !tbaa !7
  %23 = zext i32 %22 to i64
  %24 = select i1 %19, i64 1, i64 %13
  %25 = mul i64 %24, %23
  %26 = load i64, ptr %0, align 8, !tbaa !16
  %27 = inttoptr i64 %26 to ptr
  %28 = getelementptr inbounds i8, ptr %0, i64 8
  %29 = load i64, ptr %28, align 8, !tbaa !17
  %30 = inttoptr i64 %29 to ptr
  %31 = getelementptr inbounds i8, ptr %0, i64 16
  %32 = load i64, ptr %31, align 8, !tbaa !18
  %33 = inttoptr i64 %32 to ptr
  %34 = getelementptr inbounds i8, ptr %0, i64 24
  %35 = load i64, ptr %34, align 8, !tbaa !19
  %36 = inttoptr i64 %35 to ptr
  %37 = getelementptr inbounds i8, ptr %0, i64 32
  %38 = load i64, ptr %37, align 8, !tbaa !20
  %39 = inttoptr i64 %38 to ptr
  %40 = getelementptr inbounds i8, ptr %0, i64 64
  %41 = load i64, ptr %40, align 8, !tbaa !21
  %42 = inttoptr i64 %41 to ptr
  %43 = getelementptr inbounds i8, ptr %0, i64 72
  %44 = load i64, ptr %43, align 8, !tbaa !22
  %45 = inttoptr i64 %44 to ptr
  %46 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %47 = zext nneg i32 %46 to i64
  %48 = icmp ugt i64 %21, %47
  br i1 %48, label %49, label %1028

49:                                               ; preds = %1
  %50 = getelementptr inbounds i8, ptr %0, i64 180
  %51 = getelementptr inbounds i8, ptr %0, i64 184
  %52 = getelementptr inbounds i8, ptr %0, i64 188
  %53 = getelementptr inbounds i8, ptr %0, i64 192
  %54 = getelementptr inbounds i8, ptr %0, i64 196
  %55 = getelementptr inbounds i8, ptr %0, i64 200
  %56 = getelementptr inbounds i8, ptr %0, i64 204
  %57 = getelementptr inbounds i8, ptr %0, i64 208
  %58 = getelementptr inbounds i8, ptr %0, i64 268
  %59 = icmp ne i64 %41, 0
  %60 = tail call range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %61 = zext nneg i32 %60 to i64
  %62 = icmp ugt i64 %25, %61
  %63 = getelementptr inbounds i8, ptr %0, i64 116
  %64 = getelementptr inbounds i8, ptr %0, i64 120
  %65 = getelementptr inbounds i8, ptr %0, i64 124
  %66 = getelementptr inbounds i8, ptr %0, i64 128
  %67 = getelementptr inbounds i8, ptr %0, i64 132
  %68 = tail call range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %69 = zext nneg i32 %68 to i64
  %70 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %61
  %71 = uitofp i64 %25 to double
  %72 = getelementptr inbounds i8, ptr %0, i64 232
  %73 = getelementptr inbounds i8, ptr %0, i64 272
  %74 = getelementptr inbounds i8, ptr %0, i64 136
  %75 = getelementptr inbounds i8, ptr %0, i64 140
  %76 = getelementptr inbounds i8, ptr %0, i64 144
  %77 = getelementptr inbounds i8, ptr %0, i64 148
  %78 = getelementptr inbounds i8, ptr %0, i64 152
  %79 = icmp eq i32 %60, 0
  %80 = getelementptr inbounds i8, ptr %0, i64 212
  %81 = getelementptr inbounds i8, ptr %0, i64 40
  %82 = getelementptr inbounds i8, ptr %0, i64 256
  %83 = getelementptr inbounds i8, ptr %0, i64 260
  %84 = getelementptr inbounds i8, ptr %0, i64 156
  %85 = getelementptr inbounds i8, ptr %0, i64 160
  %86 = getelementptr inbounds i8, ptr %0, i64 164
  %87 = getelementptr inbounds i8, ptr %0, i64 168
  %88 = getelementptr inbounds i8, ptr %0, i64 172
  %89 = getelementptr inbounds i8, ptr %0, i64 248
  %90 = getelementptr inbounds i8, ptr %0, i64 252
  %91 = icmp eq i64 %44, 0
  %92 = getelementptr inbounds i8, ptr %0, i64 48
  %93 = icmp ugt i64 %25, 1
  %94 = add i64 %25, -1
  %95 = uitofp i64 %94 to double
  %96 = getelementptr inbounds i8, ptr %0, i64 220
  %97 = getelementptr inbounds i8, ptr %0, i64 56
  %98 = getelementptr inbounds i8, ptr %0, i64 224
  %99 = getelementptr inbounds i8, ptr %0, i64 80
  %100 = getelementptr inbounds i8, ptr %0, i64 88
  %101 = getelementptr inbounds i8, ptr %0, i64 216
  %102 = getelementptr inbounds i8, ptr %0, i64 240
  %103 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %104 = zext nneg i32 %103 to i64
  %105 = icmp ult i32 %60, 64
  %106 = or disjoint i32 %60, 64
  %107 = zext nneg i32 %106 to i64
  %108 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %107
  %109 = icmp ult i32 %60, 32
  %110 = or disjoint i32 %60, 32
  %111 = zext nneg i32 %110 to i64
  %112 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %111
  %113 = icmp ult i32 %60, 16
  %114 = or disjoint i32 %60, 16
  %115 = zext nneg i32 %114 to i64
  %116 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %115
  %117 = icmp ult i32 %60, 8
  %118 = or disjoint i32 %60, 8
  %119 = zext nneg i32 %118 to i64
  %120 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %119
  %121 = icmp ult i32 %60, 4
  %122 = or disjoint i32 %60, 4
  %123 = zext nneg i32 %122 to i64
  %124 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %123
  %125 = icmp ult i32 %60, 2
  %126 = or disjoint i32 %60, 2
  %127 = zext nneg i32 %126 to i64
  %128 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %127
  %129 = icmp eq i32 %60, 0
  %130 = or disjoint i32 %60, 64
  %131 = zext nneg i32 %130 to i64
  %132 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %131
  %133 = or disjoint i32 %60, 32
  %134 = zext nneg i32 %133 to i64
  %135 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %134
  %136 = or disjoint i32 %60, 16
  %137 = zext nneg i32 %136 to i64
  %138 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %137
  %139 = or disjoint i32 %60, 8
  %140 = zext nneg i32 %139 to i64
  %141 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %140
  %142 = or disjoint i32 %60, 4
  %143 = zext nneg i32 %142 to i64
  %144 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %143
  %145 = or disjoint i32 %60, 2
  %146 = zext nneg i32 %145 to i64
  %147 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %146
  %148 = icmp ult i32 %60, 64
  %149 = or disjoint i32 %60, 64
  %150 = zext nneg i32 %149 to i64
  %151 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %150
  %152 = icmp ult i32 %60, 32
  %153 = or disjoint i32 %60, 32
  %154 = zext nneg i32 %153 to i64
  %155 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %154
  %156 = icmp ult i32 %60, 16
  %157 = or disjoint i32 %60, 16
  %158 = zext nneg i32 %157 to i64
  %159 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %158
  %160 = icmp ult i32 %60, 8
  %161 = or disjoint i32 %60, 8
  %162 = zext nneg i32 %161 to i64
  %163 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %162
  %164 = icmp ult i32 %60, 4
  %165 = or disjoint i32 %60, 4
  %166 = zext nneg i32 %165 to i64
  %167 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %166
  %168 = icmp ult i32 %60, 2
  %169 = or disjoint i32 %60, 2
  %170 = zext nneg i32 %169 to i64
  %171 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %170
  %172 = icmp eq i32 %60, 0
  %173 = or disjoint i32 %60, 64
  %174 = zext nneg i32 %173 to i64
  %175 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %174
  %176 = or disjoint i32 %60, 32
  %177 = zext nneg i32 %176 to i64
  %178 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %177
  %179 = or disjoint i32 %60, 16
  %180 = zext nneg i32 %179 to i64
  %181 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %180
  %182 = or disjoint i32 %60, 8
  %183 = zext nneg i32 %182 to i64
  %184 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %183
  %185 = or disjoint i32 %60, 4
  %186 = zext nneg i32 %185 to i64
  %187 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %186
  %188 = or disjoint i32 %60, 2
  %189 = zext nneg i32 %188 to i64
  %190 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 %189
  br label %191

191:                                              ; preds = %49, %1025
  %192 = phi i64 [ %47, %49 ], [ %1026, %1025 ]
  %193 = load i32, ptr %17, align 8, !tbaa !11
  %194 = icmp eq i32 %193, 0
  br i1 %194, label %195, label %213

195:                                              ; preds = %191
  %196 = freeze i64 %192
  %197 = freeze i64 %13
  %198 = udiv i64 %196, %197
  %199 = mul i64 %198, %197
  %200 = sub i64 %196, %199
  %201 = load i32, ptr %10, align 8, !tbaa !7
  %202 = zext i32 %201 to i64
  %203 = freeze i64 %202
  %204 = udiv i64 %200, %203
  %205 = mul i64 %204, %203
  %206 = sub i64 %200, %205
  %207 = load i32, ptr %6, align 4, !tbaa !7
  %208 = zext i32 %207 to i64
  %209 = freeze i64 %208
  %210 = udiv i64 %204, %209
  %211 = mul i64 %210, %209
  %212 = sub i64 %204, %211
  br label %213

213:                                              ; preds = %195, %191
  %214 = phi i64 [ 0, %191 ], [ %206, %195 ]
  %215 = phi i64 [ 0, %191 ], [ %212, %195 ]
  %216 = phi i64 [ 0, %191 ], [ %210, %195 ]
  %217 = phi i64 [ %192, %191 ], [ %198, %195 ]
  %218 = load i32, ptr %50, align 4, !tbaa !7
  %219 = zext i32 %218 to i64
  %220 = mul i64 %217, %219
  %221 = load i32, ptr %51, align 8, !tbaa !7
  %222 = zext i32 %221 to i64
  %223 = mul i64 %216, %222
  %224 = add i64 %223, %220
  %225 = load i32, ptr %52, align 4, !tbaa !7
  %226 = zext i32 %225 to i64
  %227 = mul nuw i64 %215, %226
  %228 = add i64 %224, %227
  %229 = load i32, ptr %53, align 8, !tbaa !7
  %230 = zext i32 %229 to i64
  %231 = mul nuw i64 %214, %230
  %232 = add i64 %228, %231
  %233 = load i32, ptr %54, align 4, !tbaa !7
  %234 = zext i32 %233 to i64
  %235 = mul i64 %217, %234
  %236 = add i64 %232, %235
  %237 = load i32, ptr %55, align 8, !tbaa !7
  %238 = zext i32 %237 to i64
  %239 = mul i64 %217, %238
  %240 = load i32, ptr %56, align 4, !tbaa !7
  %241 = zext i32 %240 to i64
  %242 = mul i64 %217, %241
  %243 = add i64 %242, %232
  %244 = load i32, ptr %57, align 8, !tbaa !7
  %245 = zext i32 %244 to i64
  %246 = mul i64 %217, %245
  %247 = add i64 %246, %232
  %248 = load i32, ptr %58, align 4, !tbaa !23
  %249 = icmp ne i32 %248, 0
  %250 = select i1 %249, i1 %59, i1 false
  br i1 %250, label %251, label %257

251:                                              ; preds = %213
  %252 = getelementptr inbounds float, ptr %42, i64 %243
  %253 = load float, ptr %252, align 4, !tbaa !24
  %254 = fpext float %253 to double
  %255 = getelementptr inbounds float, ptr %45, i64 %247
  %256 = load float, ptr %255, align 4, !tbaa !24
  br label %460

257:                                              ; preds = %213
  br i1 %62, label %258, label %277

258:                                              ; preds = %257
  %259 = load i32, ptr %10, align 8
  %260 = zext i32 %259 to i64
  %261 = load i32, ptr %6, align 4
  %262 = zext i32 %261 to i64
  %263 = load i32, ptr %3, align 8
  %264 = zext i32 %263 to i64
  %265 = load i32, ptr %63, align 4, !tbaa !7
  %266 = zext i32 %265 to i64
  %267 = load i32, ptr %64, align 8, !tbaa !7
  %268 = zext i32 %267 to i64
  %269 = mul i64 %217, %268
  %270 = load i32, ptr %65, align 4, !tbaa !7
  %271 = zext i32 %270 to i64
  %272 = load i32, ptr %66, align 8, !tbaa !7
  %273 = zext i32 %272 to i64
  %274 = load i32, ptr %67, align 4, !tbaa !7
  %275 = zext i32 %274 to i64
  %276 = getelementptr float, ptr %27, i64 %269
  br label %337

277:                                              ; preds = %354, %257
  %278 = phi double [ 0.000000e+00, %257 ], [ %369, %354 ]
  store double %278, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %105, label %279, label %283

279:                                              ; preds = %277
  %280 = load double, ptr %108, align 8, !tbaa !25
  %281 = load double, ptr %70, align 8, !tbaa !25
  %282 = fadd double %280, %281
  store double %282, ptr %70, align 8, !tbaa !25
  br label %283

283:                                              ; preds = %279, %277
  tail call void @llvm.nvvm.barrier0()
  br i1 %109, label %284, label %288

284:                                              ; preds = %283
  %285 = load double, ptr %112, align 8, !tbaa !25
  %286 = load double, ptr %70, align 8, !tbaa !25
  %287 = fadd double %285, %286
  store double %287, ptr %70, align 8, !tbaa !25
  br label %288

288:                                              ; preds = %284, %283
  tail call void @llvm.nvvm.barrier0()
  br i1 %113, label %289, label %293

289:                                              ; preds = %288
  %290 = load double, ptr %116, align 8, !tbaa !25
  %291 = load double, ptr %70, align 8, !tbaa !25
  %292 = fadd double %290, %291
  store double %292, ptr %70, align 8, !tbaa !25
  br label %293

293:                                              ; preds = %289, %288
  tail call void @llvm.nvvm.barrier0()
  br i1 %117, label %294, label %298

294:                                              ; preds = %293
  %295 = load double, ptr %120, align 8, !tbaa !25
  %296 = load double, ptr %70, align 8, !tbaa !25
  %297 = fadd double %295, %296
  store double %297, ptr %70, align 8, !tbaa !25
  br label %298

298:                                              ; preds = %294, %293
  tail call void @llvm.nvvm.barrier0()
  br i1 %121, label %299, label %303

299:                                              ; preds = %298
  %300 = load double, ptr %124, align 8, !tbaa !25
  %301 = load double, ptr %70, align 8, !tbaa !25
  %302 = fadd double %300, %301
  store double %302, ptr %70, align 8, !tbaa !25
  br label %303

303:                                              ; preds = %299, %298
  tail call void @llvm.nvvm.barrier0()
  br i1 %125, label %304, label %308

304:                                              ; preds = %303
  %305 = load double, ptr %128, align 8, !tbaa !25
  %306 = load double, ptr %70, align 8, !tbaa !25
  %307 = fadd double %305, %306
  store double %307, ptr %70, align 8, !tbaa !25
  br label %308

308:                                              ; preds = %304, %303
  tail call void @llvm.nvvm.barrier0()
  br i1 %129, label %309, label %313

309:                                              ; preds = %308
  %310 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 8), align 8, !tbaa !25
  %311 = load double, ptr %70, align 8, !tbaa !25
  %312 = fadd double %310, %311
  store double %312, ptr %70, align 8, !tbaa !25
  br label %313

313:                                              ; preds = %309, %308
  tail call void @llvm.nvvm.barrier0()
  %314 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  %315 = fdiv double %314, %71
  br i1 %62, label %316, label %372

316:                                              ; preds = %313
  %317 = load i32, ptr %17, align 8, !tbaa !11
  %318 = icmp eq i32 %317, 0
  %319 = load i32, ptr %10, align 8
  %320 = zext i32 %319 to i64
  %321 = load i32, ptr %6, align 4
  %322 = zext i32 %321 to i64
  %323 = load i32, ptr %3, align 8
  %324 = zext i32 %323 to i64
  %325 = load i32, ptr %63, align 4, !tbaa !7
  %326 = zext i32 %325 to i64
  %327 = load i32, ptr %64, align 8, !tbaa !7
  %328 = zext i32 %327 to i64
  %329 = mul i64 %217, %328
  %330 = load i32, ptr %65, align 4, !tbaa !7
  %331 = zext i32 %330 to i64
  %332 = load i32, ptr %66, align 8, !tbaa !7
  %333 = zext i32 %332 to i64
  %334 = load i32, ptr %67, align 4, !tbaa !7
  %335 = zext i32 %334 to i64
  %336 = getelementptr float, ptr %27, i64 %329
  br label %418

337:                                              ; preds = %258, %354
  %338 = phi double [ 0.000000e+00, %258 ], [ %369, %354 ]
  %339 = phi i64 [ %61, %258 ], [ %370, %354 ]
  br i1 %194, label %354, label %340

340:                                              ; preds = %337
  %341 = freeze i64 %339
  %342 = freeze i64 %260
  %343 = udiv i64 %341, %342
  %344 = mul i64 %343, %342
  %345 = sub i64 %341, %344
  %346 = freeze i64 %262
  %347 = udiv i64 %343, %346
  %348 = mul i64 %347, %346
  %349 = sub i64 %343, %348
  %350 = freeze i64 %264
  %351 = udiv i64 %347, %350
  %352 = mul i64 %351, %350
  %353 = sub i64 %347, %352
  br label %354

354:                                              ; preds = %337, %340
  %355 = phi i64 [ %349, %340 ], [ %215, %337 ]
  %356 = phi i64 [ %353, %340 ], [ %216, %337 ]
  %357 = phi i64 [ %351, %340 ], [ %339, %337 ]
  %358 = phi i64 [ %345, %340 ], [ %214, %337 ]
  %359 = mul i64 %357, %266
  %360 = mul i64 %356, %271
  %361 = mul i64 %355, %273
  %362 = mul i64 %358, %275
  %363 = getelementptr float, ptr %276, i64 %359
  %364 = getelementptr float, ptr %363, i64 %360
  %365 = getelementptr float, ptr %364, i64 %361
  %366 = getelementptr float, ptr %365, i64 %362
  %367 = load float, ptr %366, align 4, !tbaa !24
  %368 = fpext float %367 to double
  %369 = fadd double %338, %368
  %370 = add i64 %339, %69
  %371 = icmp ult i64 %370, %25
  br i1 %371, label %337, label %277, !llvm.loop !26

372:                                              ; preds = %435, %313
  %373 = phi double [ 0.000000e+00, %313 ], [ %452, %435 ]
  store double %373, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %105, label %374, label %378

374:                                              ; preds = %372
  %375 = load double, ptr %132, align 8, !tbaa !25
  %376 = load double, ptr %70, align 8, !tbaa !25
  %377 = fadd double %375, %376
  store double %377, ptr %70, align 8, !tbaa !25
  br label %378

378:                                              ; preds = %374, %372
  tail call void @llvm.nvvm.barrier0()
  br i1 %109, label %379, label %383

379:                                              ; preds = %378
  %380 = load double, ptr %135, align 8, !tbaa !25
  %381 = load double, ptr %70, align 8, !tbaa !25
  %382 = fadd double %380, %381
  store double %382, ptr %70, align 8, !tbaa !25
  br label %383

383:                                              ; preds = %379, %378
  tail call void @llvm.nvvm.barrier0()
  br i1 %113, label %384, label %388

384:                                              ; preds = %383
  %385 = load double, ptr %138, align 8, !tbaa !25
  %386 = load double, ptr %70, align 8, !tbaa !25
  %387 = fadd double %385, %386
  store double %387, ptr %70, align 8, !tbaa !25
  br label %388

388:                                              ; preds = %384, %383
  tail call void @llvm.nvvm.barrier0()
  br i1 %117, label %389, label %393

389:                                              ; preds = %388
  %390 = load double, ptr %141, align 8, !tbaa !25
  %391 = load double, ptr %70, align 8, !tbaa !25
  %392 = fadd double %390, %391
  store double %392, ptr %70, align 8, !tbaa !25
  br label %393

393:                                              ; preds = %389, %388
  tail call void @llvm.nvvm.barrier0()
  br i1 %121, label %394, label %398

394:                                              ; preds = %393
  %395 = load double, ptr %144, align 8, !tbaa !25
  %396 = load double, ptr %70, align 8, !tbaa !25
  %397 = fadd double %395, %396
  store double %397, ptr %70, align 8, !tbaa !25
  br label %398

398:                                              ; preds = %394, %393
  tail call void @llvm.nvvm.barrier0()
  br i1 %125, label %399, label %403

399:                                              ; preds = %398
  %400 = load double, ptr %147, align 8, !tbaa !25
  %401 = load double, ptr %70, align 8, !tbaa !25
  %402 = fadd double %400, %401
  store double %402, ptr %70, align 8, !tbaa !25
  br label %403

403:                                              ; preds = %399, %398
  tail call void @llvm.nvvm.barrier0()
  br i1 %129, label %404, label %408

404:                                              ; preds = %403
  %405 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 8), align 8, !tbaa !25
  %406 = load double, ptr %70, align 8, !tbaa !25
  %407 = fadd double %405, %406
  store double %407, ptr %70, align 8, !tbaa !25
  br label %408

408:                                              ; preds = %404, %403
  tail call void @llvm.nvvm.barrier0()
  %409 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  %410 = fdiv double %409, %71
  %411 = load double, ptr %72, align 8, !tbaa !28
  %412 = fadd double %410, %411
  %413 = tail call double asm "sqrt.rn.f64 $0, $1;", "=d,d"(double %412) #4, !srcloc !29
  %414 = fdiv double 1.000000e+00, %413
  %415 = fptrunc double %414 to float
  %416 = tail call float @llvm.fabs.f32(float %415)
  %417 = fcmp oeq float %416, 0x7FF0000000000000
  br i1 %417, label %455, label %460

418:                                              ; preds = %316, %435
  %419 = phi double [ 0.000000e+00, %316 ], [ %452, %435 ]
  %420 = phi i64 [ %61, %316 ], [ %453, %435 ]
  br i1 %318, label %435, label %421

421:                                              ; preds = %418
  %422 = freeze i64 %420
  %423 = freeze i64 %320
  %424 = udiv i64 %422, %423
  %425 = mul i64 %424, %423
  %426 = sub i64 %422, %425
  %427 = freeze i64 %322
  %428 = udiv i64 %424, %427
  %429 = mul i64 %428, %427
  %430 = sub i64 %424, %429
  %431 = freeze i64 %324
  %432 = udiv i64 %428, %431
  %433 = mul i64 %432, %431
  %434 = sub i64 %428, %433
  br label %435

435:                                              ; preds = %418, %421
  %436 = phi i64 [ %430, %421 ], [ %215, %418 ]
  %437 = phi i64 [ %434, %421 ], [ %216, %418 ]
  %438 = phi i64 [ %432, %421 ], [ %420, %418 ]
  %439 = phi i64 [ %426, %421 ], [ %214, %418 ]
  %440 = mul i64 %438, %326
  %441 = mul i64 %437, %331
  %442 = mul i64 %436, %333
  %443 = mul i64 %439, %335
  %444 = getelementptr float, ptr %336, i64 %440
  %445 = getelementptr float, ptr %444, i64 %441
  %446 = getelementptr float, ptr %445, i64 %442
  %447 = getelementptr float, ptr %446, i64 %443
  %448 = load float, ptr %447, align 4, !tbaa !24
  %449 = fpext float %448 to double
  %450 = fsub double %449, %315
  %451 = fmul double %450, %450
  %452 = fadd double %419, %451
  %453 = add i64 %420, %69
  %454 = icmp ult i64 %453, %25
  br i1 %454, label %418, label %372, !llvm.loop !30

455:                                              ; preds = %408
  %456 = load i64, ptr %73, align 8, !tbaa !31
  %457 = icmp eq i64 %456, 0
  br i1 %457, label %460, label %458

458:                                              ; preds = %455
  %459 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %456, i32 1007) #5, !srcloc !32
  br label %460

460:                                              ; preds = %458, %455, %408, %251
  %461 = phi double [ 0.000000e+00, %251 ], [ %409, %408 ], [ %409, %455 ], [ %409, %458 ]
  %462 = phi double [ %254, %251 ], [ %315, %408 ], [ %315, %455 ], [ %315, %458 ]
  %463 = phi float [ %256, %251 ], [ %415, %408 ], [ %415, %455 ], [ %415, %458 ]
  %464 = load i32, ptr %58, align 4, !tbaa !23
  %465 = icmp eq i32 %464, 0
  br i1 %465, label %466, label %674

466:                                              ; preds = %460
  br i1 %79, label %467, label %564

467:                                              ; preds = %466
  br i1 %59, label %468, label %471

468:                                              ; preds = %467
  %469 = getelementptr inbounds float, ptr %42, i64 %243
  %470 = fptrunc double %462 to float
  store float %470, ptr %469, align 4, !tbaa !24
  br label %471

471:                                              ; preds = %468, %467
  br i1 %91, label %474, label %472

472:                                              ; preds = %471
  %473 = getelementptr inbounds float, ptr %45, i64 %247
  store float %463, ptr %473, align 4, !tbaa !24
  br label %474

474:                                              ; preds = %472, %471
  %475 = tail call float @llvm.fabs.f32(float %463)
  %476 = fcmp oeq float %475, 0x7FF0000000000000
  br i1 %476, label %477, label %482

477:                                              ; preds = %474
  %478 = load i64, ptr %73, align 8, !tbaa !31
  %479 = icmp eq i64 %478, 0
  br i1 %479, label %482, label %480

480:                                              ; preds = %477
  %481 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %478, i32 1007) #5, !srcloc !32
  br label %482

482:                                              ; preds = %480, %477, %474
  %483 = load i64, ptr %92, align 8, !tbaa !33
  %484 = icmp eq i64 %483, 0
  br i1 %484, label %564, label %485

485:                                              ; preds = %482
  %486 = fdiv double %461, %95
  %487 = select i1 %93, double %486, double 0.000000e+00
  %488 = inttoptr i64 %483 to ptr
  %489 = getelementptr inbounds float, ptr %488, i64 %232
  %490 = load i32, ptr %96, align 4, !tbaa !7
  %491 = zext i32 %490 to i64
  %492 = mul i64 %217, %491
  %493 = getelementptr inbounds float, ptr %489, i64 %492
  %494 = load i64, ptr %97, align 8, !tbaa !34
  %495 = inttoptr i64 %494 to ptr
  %496 = getelementptr inbounds float, ptr %495, i64 %232
  %497 = load i32, ptr %98, align 8, !tbaa !7
  %498 = zext i32 %497 to i64
  %499 = mul i64 %217, %498
  %500 = getelementptr inbounds float, ptr %496, i64 %499
  %501 = load i64, ptr %99, align 8, !tbaa !35
  %502 = icmp eq i64 %501, 0
  %503 = inttoptr i64 %501 to ptr
  %504 = getelementptr inbounds float, ptr %503, i64 %232
  %505 = load i32, ptr %80, align 4
  %506 = zext i32 %505 to i64
  %507 = mul i64 %217, %506
  %508 = getelementptr inbounds float, ptr %504, i64 %507
  %509 = select i1 %502, ptr %493, ptr %508
  %510 = load i64, ptr %100, align 8, !tbaa !36
  %511 = icmp eq i64 %510, 0
  %512 = inttoptr i64 %510 to ptr
  %513 = getelementptr inbounds float, ptr %512, i64 %232
  %514 = load i32, ptr %101, align 8
  %515 = zext i32 %514 to i64
  %516 = mul i64 %217, %515
  %517 = getelementptr inbounds float, ptr %513, i64 %516
  %518 = select i1 %511, ptr %500, ptr %517
  %519 = load double, ptr %102, align 8, !tbaa !37
  %520 = fcmp oeq double %519, 1.000000e+00
  br i1 %520, label %521, label %523

521:                                              ; preds = %485
  %522 = fptrunc double %462 to float
  br label %535

523:                                              ; preds = %485
  %524 = fcmp oeq double %519, 0.000000e+00
  br i1 %524, label %525, label %527

525:                                              ; preds = %523
  %526 = load float, ptr %509, align 4, !tbaa !24
  br label %535

527:                                              ; preds = %523
  %528 = fsub double 1.000000e+00, %519
  %529 = load float, ptr %509, align 4, !tbaa !24
  %530 = fpext float %529 to double
  %531 = fmul double %528, %530
  %532 = fmul double %462, %519
  %533 = fadd double %532, %531
  %534 = fptrunc double %533 to float
  br label %535

535:                                              ; preds = %521, %525, %527
  %536 = phi float [ %522, %521 ], [ %526, %525 ], [ %534, %527 ]
  store float %536, ptr %493, align 4, !tbaa !24
  br i1 %520, label %537, label %539

537:                                              ; preds = %535
  %538 = fptrunc double %487 to float
  br label %551

539:                                              ; preds = %535
  %540 = fcmp oeq double %519, 0.000000e+00
  br i1 %540, label %541, label %543

541:                                              ; preds = %539
  %542 = load float, ptr %518, align 4, !tbaa !24
  br label %551

543:                                              ; preds = %539
  %544 = fsub double 1.000000e+00, %519
  %545 = load float, ptr %518, align 4, !tbaa !24
  %546 = fpext float %545 to double
  %547 = fmul double %544, %546
  %548 = fmul double %487, %519
  %549 = fadd double %548, %547
  %550 = fptrunc double %549 to float
  br label %551

551:                                              ; preds = %537, %541, %543
  %552 = phi float [ %538, %537 ], [ %542, %541 ], [ %550, %543 ]
  store float %552, ptr %500, align 4, !tbaa !24
  %553 = load float, ptr %493, align 4, !tbaa !24
  %554 = tail call float @llvm.fabs.f32(float %553)
  %555 = fcmp oeq float %554, 0x7FF0000000000000
  %556 = tail call float @llvm.fabs.f32(float %552)
  %557 = fcmp oeq float %556, 0x7FF0000000000000
  %558 = select i1 %555, i1 true, i1 %557
  br i1 %558, label %559, label %564

559:                                              ; preds = %551
  %560 = load i64, ptr %73, align 8, !tbaa !31
  %561 = icmp eq i64 %560, 0
  br i1 %561, label %564, label %562

562:                                              ; preds = %559
  %563 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %560, i32 1007) #5, !srcloc !32
  br label %564

564:                                              ; preds = %551, %562, %559, %482, %466
  %565 = getelementptr float, ptr %39, i64 %232
  %566 = getelementptr float, ptr %565, i64 %239
  %567 = load float, ptr %566, align 4, !tbaa !24
  br i1 %62, label %568, label %1025

568:                                              ; preds = %564
  %569 = fpext float %463 to double
  %570 = getelementptr inbounds float, ptr %36, i64 %236
  br label %571

571:                                              ; preds = %568, %671
  %572 = phi i64 [ %61, %568 ], [ %672, %671 ]
  %573 = load i32, ptr %17, align 8, !tbaa !11
  %574 = icmp eq i32 %573, 0
  br i1 %574, label %595, label %575

575:                                              ; preds = %571
  %576 = load i32, ptr %10, align 8, !tbaa !7
  %577 = zext i32 %576 to i64
  %578 = freeze i64 %572
  %579 = freeze i64 %577
  %580 = udiv i64 %578, %579
  %581 = mul i64 %580, %579
  %582 = sub i64 %578, %581
  %583 = load i32, ptr %6, align 4, !tbaa !7
  %584 = zext i32 %583 to i64
  %585 = freeze i64 %584
  %586 = udiv i64 %580, %585
  %587 = mul i64 %586, %585
  %588 = sub i64 %580, %587
  %589 = load i32, ptr %3, align 8, !tbaa !7
  %590 = zext i32 %589 to i64
  %591 = freeze i64 %590
  %592 = udiv i64 %586, %591
  %593 = mul i64 %592, %591
  %594 = sub i64 %586, %593
  br label %595

595:                                              ; preds = %571, %575
  %596 = phi i64 [ %588, %575 ], [ %215, %571 ]
  %597 = phi i64 [ %594, %575 ], [ %216, %571 ]
  %598 = phi i64 [ %592, %575 ], [ %572, %571 ]
  %599 = phi i64 [ %582, %575 ], [ %214, %571 ]
  %600 = load i32, ptr %63, align 4, !tbaa !7
  %601 = zext i32 %600 to i64
  %602 = mul i64 %598, %601
  %603 = load i32, ptr %64, align 8, !tbaa !7
  %604 = zext i32 %603 to i64
  %605 = mul i64 %217, %604
  %606 = load i32, ptr %65, align 4, !tbaa !7
  %607 = zext i32 %606 to i64
  %608 = mul i64 %597, %607
  %609 = load i32, ptr %66, align 8, !tbaa !7
  %610 = zext i32 %609 to i64
  %611 = mul i64 %596, %610
  %612 = load i32, ptr %67, align 4, !tbaa !7
  %613 = zext i32 %612 to i64
  %614 = mul i64 %599, %613
  %615 = getelementptr float, ptr %27, i64 %602
  %616 = getelementptr float, ptr %615, i64 %605
  %617 = getelementptr float, ptr %616, i64 %608
  %618 = getelementptr float, ptr %617, i64 %611
  %619 = getelementptr float, ptr %618, i64 %614
  %620 = load float, ptr %619, align 4, !tbaa !24
  %621 = fpext float %620 to double
  %622 = fsub double %621, %462
  %623 = fmul double %622, %569
  %624 = fptrunc double %623 to float
  %625 = load float, ptr %570, align 4, !tbaa !24
  %626 = fmul float %625, %624
  %627 = fadd float %567, %626
  %628 = load i32, ptr %84, align 4, !tbaa !7
  %629 = zext i32 %628 to i64
  %630 = mul i64 %598, %629
  %631 = load i32, ptr %85, align 8, !tbaa !7
  %632 = zext i32 %631 to i64
  %633 = mul i64 %217, %632
  %634 = load i32, ptr %86, align 4, !tbaa !7
  %635 = zext i32 %634 to i64
  %636 = mul i64 %597, %635
  %637 = load i32, ptr %87, align 8, !tbaa !7
  %638 = zext i32 %637 to i64
  %639 = mul i64 %596, %638
  %640 = load i32, ptr %88, align 4, !tbaa !7
  %641 = zext i32 %640 to i64
  %642 = mul i64 %599, %641
  %643 = getelementptr float, ptr %33, i64 %630
  %644 = getelementptr float, ptr %643, i64 %633
  %645 = getelementptr float, ptr %644, i64 %636
  %646 = getelementptr float, ptr %645, i64 %639
  %647 = getelementptr float, ptr %646, i64 %642
  %648 = load float, ptr %89, align 8, !tbaa !38
  %649 = load float, ptr %90, align 4, !tbaa !39
  %650 = fcmp oeq float %649, 0.000000e+00
  br i1 %650, label %654, label %651

651:                                              ; preds = %595
  %652 = load float, ptr %647, align 4, !tbaa !24
  %653 = fmul float %649, %652
  br label %654

654:                                              ; preds = %595, %651
  %655 = phi float [ %653, %651 ], [ 0.000000e+00, %595 ]
  %656 = fmul float %627, %648
  %657 = fadd float %656, %655
  store float %657, ptr %647, align 4, !tbaa !24
  %658 = tail call float @llvm.fabs.f32(float %624)
  %659 = fcmp oeq float %658, 0x7FF0000000000000
  %660 = tail call float @llvm.fabs.f32(float %627)
  %661 = fcmp oeq float %660, 0x7FF0000000000000
  %662 = select i1 %659, i1 true, i1 %661
  %663 = tail call float @llvm.fabs.f32(float %657)
  %664 = fcmp oeq float %663, 0x7FF0000000000000
  %665 = select i1 %662, i1 true, i1 %664
  br i1 %665, label %666, label %671

666:                                              ; preds = %654
  %667 = load i64, ptr %73, align 8, !tbaa !31
  %668 = icmp eq i64 %667, 0
  br i1 %668, label %671, label %669

669:                                              ; preds = %666
  %670 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %667, i32 1007) #5, !srcloc !32
  br label %671

671:                                              ; preds = %669, %666, %654
  %672 = add i64 %572, %69
  %673 = icmp ult i64 %672, %25
  br i1 %673, label %571, label %1025, !llvm.loop !40

674:                                              ; preds = %460
  br i1 %62, label %675, label %709

675:                                              ; preds = %674
  %676 = load i32, ptr %17, align 8, !tbaa !11
  %677 = icmp eq i32 %676, 0
  %678 = load i32, ptr %10, align 8
  %679 = zext i32 %678 to i64
  %680 = load i32, ptr %6, align 4
  %681 = zext i32 %680 to i64
  %682 = load i32, ptr %3, align 8
  %683 = zext i32 %682 to i64
  %684 = load i32, ptr %74, align 8, !tbaa !7
  %685 = zext i32 %684 to i64
  %686 = load i32, ptr %75, align 4, !tbaa !7
  %687 = zext i32 %686 to i64
  %688 = mul i64 %217, %687
  %689 = load i32, ptr %76, align 8, !tbaa !7
  %690 = zext i32 %689 to i64
  %691 = load i32, ptr %77, align 4, !tbaa !7
  %692 = zext i32 %691 to i64
  %693 = load i32, ptr %78, align 8, !tbaa !7
  %694 = zext i32 %693 to i64
  %695 = getelementptr float, ptr %30, i64 %688
  %696 = load i32, ptr %63, align 4, !tbaa !7
  %697 = zext i32 %696 to i64
  %698 = load i32, ptr %64, align 8, !tbaa !7
  %699 = zext i32 %698 to i64
  %700 = mul i64 %217, %699
  %701 = load i32, ptr %65, align 4, !tbaa !7
  %702 = zext i32 %701 to i64
  %703 = load i32, ptr %66, align 8, !tbaa !7
  %704 = zext i32 %703 to i64
  %705 = load i32, ptr %67, align 4, !tbaa !7
  %706 = zext i32 %705 to i64
  %707 = getelementptr float, ptr %27, i64 %700
  %708 = fpext float %463 to double
  br label %784

709:                                              ; preds = %802, %674
  %710 = phi double [ 0.000000e+00, %674 ], [ %833, %802 ]
  %711 = phi double [ 0.000000e+00, %674 ], [ %832, %802 ]
  store double %711, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %148, label %712, label %716

712:                                              ; preds = %709
  %713 = load double, ptr %151, align 8, !tbaa !25
  %714 = load double, ptr %70, align 8, !tbaa !25
  %715 = fadd double %713, %714
  store double %715, ptr %70, align 8, !tbaa !25
  br label %716

716:                                              ; preds = %712, %709
  tail call void @llvm.nvvm.barrier0()
  br i1 %152, label %717, label %721

717:                                              ; preds = %716
  %718 = load double, ptr %155, align 8, !tbaa !25
  %719 = load double, ptr %70, align 8, !tbaa !25
  %720 = fadd double %718, %719
  store double %720, ptr %70, align 8, !tbaa !25
  br label %721

721:                                              ; preds = %717, %716
  tail call void @llvm.nvvm.barrier0()
  br i1 %156, label %722, label %726

722:                                              ; preds = %721
  %723 = load double, ptr %159, align 8, !tbaa !25
  %724 = load double, ptr %70, align 8, !tbaa !25
  %725 = fadd double %723, %724
  store double %725, ptr %70, align 8, !tbaa !25
  br label %726

726:                                              ; preds = %722, %721
  tail call void @llvm.nvvm.barrier0()
  br i1 %160, label %727, label %731

727:                                              ; preds = %726
  %728 = load double, ptr %163, align 8, !tbaa !25
  %729 = load double, ptr %70, align 8, !tbaa !25
  %730 = fadd double %728, %729
  store double %730, ptr %70, align 8, !tbaa !25
  br label %731

731:                                              ; preds = %727, %726
  tail call void @llvm.nvvm.barrier0()
  br i1 %164, label %732, label %736

732:                                              ; preds = %731
  %733 = load double, ptr %167, align 8, !tbaa !25
  %734 = load double, ptr %70, align 8, !tbaa !25
  %735 = fadd double %733, %734
  store double %735, ptr %70, align 8, !tbaa !25
  br label %736

736:                                              ; preds = %732, %731
  tail call void @llvm.nvvm.barrier0()
  br i1 %168, label %737, label %741

737:                                              ; preds = %736
  %738 = load double, ptr %171, align 8, !tbaa !25
  %739 = load double, ptr %70, align 8, !tbaa !25
  %740 = fadd double %738, %739
  store double %740, ptr %70, align 8, !tbaa !25
  br label %741

741:                                              ; preds = %737, %736
  tail call void @llvm.nvvm.barrier0()
  br i1 %172, label %742, label %746

742:                                              ; preds = %741
  %743 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 8), align 8, !tbaa !25
  %744 = load double, ptr %70, align 8, !tbaa !25
  %745 = fadd double %743, %744
  store double %745, ptr %70, align 8, !tbaa !25
  br label %746

746:                                              ; preds = %742, %741
  tail call void @llvm.nvvm.barrier0()
  %747 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  store double %710, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %148, label %748, label %752

748:                                              ; preds = %746
  %749 = load double, ptr %175, align 8, !tbaa !25
  %750 = load double, ptr %70, align 8, !tbaa !25
  %751 = fadd double %749, %750
  store double %751, ptr %70, align 8, !tbaa !25
  br label %752

752:                                              ; preds = %748, %746
  tail call void @llvm.nvvm.barrier0()
  br i1 %152, label %753, label %757

753:                                              ; preds = %752
  %754 = load double, ptr %178, align 8, !tbaa !25
  %755 = load double, ptr %70, align 8, !tbaa !25
  %756 = fadd double %754, %755
  store double %756, ptr %70, align 8, !tbaa !25
  br label %757

757:                                              ; preds = %753, %752
  tail call void @llvm.nvvm.barrier0()
  br i1 %156, label %758, label %762

758:                                              ; preds = %757
  %759 = load double, ptr %181, align 8, !tbaa !25
  %760 = load double, ptr %70, align 8, !tbaa !25
  %761 = fadd double %759, %760
  store double %761, ptr %70, align 8, !tbaa !25
  br label %762

762:                                              ; preds = %758, %757
  tail call void @llvm.nvvm.barrier0()
  br i1 %160, label %763, label %767

763:                                              ; preds = %762
  %764 = load double, ptr %184, align 8, !tbaa !25
  %765 = load double, ptr %70, align 8, !tbaa !25
  %766 = fadd double %764, %765
  store double %766, ptr %70, align 8, !tbaa !25
  br label %767

767:                                              ; preds = %763, %762
  tail call void @llvm.nvvm.barrier0()
  br i1 %164, label %768, label %772

768:                                              ; preds = %767
  %769 = load double, ptr %187, align 8, !tbaa !25
  %770 = load double, ptr %70, align 8, !tbaa !25
  %771 = fadd double %769, %770
  store double %771, ptr %70, align 8, !tbaa !25
  br label %772

772:                                              ; preds = %768, %767
  tail call void @llvm.nvvm.barrier0()
  br i1 %168, label %773, label %777

773:                                              ; preds = %772
  %774 = load double, ptr %190, align 8, !tbaa !25
  %775 = load double, ptr %70, align 8, !tbaa !25
  %776 = fadd double %774, %775
  store double %776, ptr %70, align 8, !tbaa !25
  br label %777

777:                                              ; preds = %773, %772
  tail call void @llvm.nvvm.barrier0()
  br i1 %172, label %778, label %782

778:                                              ; preds = %777
  %779 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), i64 8), align 8, !tbaa !25
  %780 = load double, ptr %70, align 8, !tbaa !25
  %781 = fadd double %779, %780
  store double %781, ptr %70, align 8, !tbaa !25
  br label %782

782:                                              ; preds = %778, %777
  tail call void @llvm.nvvm.barrier0()
  %783 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f32_v4E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %79, label %836, label %888

784:                                              ; preds = %675, %802
  %785 = phi double [ 0.000000e+00, %675 ], [ %832, %802 ]
  %786 = phi double [ 0.000000e+00, %675 ], [ %833, %802 ]
  %787 = phi i64 [ %61, %675 ], [ %834, %802 ]
  br i1 %677, label %802, label %788

788:                                              ; preds = %784
  %789 = freeze i64 %787
  %790 = freeze i64 %679
  %791 = udiv i64 %789, %790
  %792 = mul i64 %791, %790
  %793 = sub i64 %789, %792
  %794 = freeze i64 %681
  %795 = udiv i64 %791, %794
  %796 = mul i64 %795, %794
  %797 = sub i64 %791, %796
  %798 = freeze i64 %683
  %799 = udiv i64 %795, %798
  %800 = mul i64 %799, %798
  %801 = sub i64 %795, %800
  br label %802

802:                                              ; preds = %784, %788
  %803 = phi i64 [ %797, %788 ], [ %215, %784 ]
  %804 = phi i64 [ %801, %788 ], [ %216, %784 ]
  %805 = phi i64 [ %799, %788 ], [ %787, %784 ]
  %806 = phi i64 [ %793, %788 ], [ %214, %784 ]
  %807 = mul i64 %805, %685
  %808 = mul i64 %804, %690
  %809 = mul i64 %803, %692
  %810 = mul i64 %806, %694
  %811 = getelementptr float, ptr %695, i64 %807
  %812 = getelementptr float, ptr %811, i64 %808
  %813 = getelementptr float, ptr %812, i64 %809
  %814 = getelementptr float, ptr %813, i64 %810
  %815 = load float, ptr %814, align 4, !tbaa !24
  %816 = mul i64 %805, %697
  %817 = mul i64 %804, %702
  %818 = mul i64 %803, %704
  %819 = mul i64 %806, %706
  %820 = getelementptr float, ptr %707, i64 %816
  %821 = getelementptr float, ptr %820, i64 %817
  %822 = getelementptr float, ptr %821, i64 %818
  %823 = getelementptr float, ptr %822, i64 %819
  %824 = load float, ptr %823, align 4, !tbaa !24
  %825 = fpext float %824 to double
  %826 = fsub double %825, %462
  %827 = fmul double %826, %708
  %828 = fptrunc double %827 to float
  %829 = fpext float %815 to double
  %830 = fpext float %828 to double
  %831 = fmul double %829, %830
  %832 = fadd double %785, %831
  %833 = fadd double %786, %829
  %834 = add i64 %787, %69
  %835 = icmp ult i64 %834, %25
  br i1 %835, label %784, label %709, !llvm.loop !41

836:                                              ; preds = %782
  %837 = load i32, ptr %55, align 8, !tbaa !7
  %838 = zext i32 %837 to i64
  %839 = mul i64 %217, %838
  %840 = load i32, ptr %80, align 4, !tbaa !7
  %841 = zext i32 %840 to i64
  %842 = mul i64 %217, %841
  %843 = getelementptr float, ptr %39, i64 %232
  %844 = getelementptr float, ptr %843, i64 %839
  %845 = load i64, ptr %81, align 8, !tbaa !42
  %846 = inttoptr i64 %845 to ptr
  %847 = getelementptr float, ptr %846, i64 %232
  %848 = getelementptr float, ptr %847, i64 %842
  %849 = fptrunc double %747 to float
  %850 = load float, ptr %82, align 8, !tbaa !43
  %851 = load float, ptr %83, align 4, !tbaa !44
  %852 = fcmp oeq float %851, 0.000000e+00
  br i1 %852, label %856, label %853

853:                                              ; preds = %836
  %854 = load float, ptr %844, align 4, !tbaa !24
  %855 = fmul float %851, %854
  br label %856

856:                                              ; preds = %836, %853
  %857 = phi float [ %855, %853 ], [ 0.000000e+00, %836 ]
  %858 = fmul float %850, %849
  %859 = fadd float %858, %857
  store float %859, ptr %844, align 4, !tbaa !24
  %860 = fptrunc double %783 to float
  %861 = load float, ptr %82, align 8, !tbaa !43
  %862 = load float, ptr %83, align 4, !tbaa !44
  %863 = fcmp oeq float %862, 0.000000e+00
  br i1 %863, label %867, label %864

864:                                              ; preds = %856
  %865 = load float, ptr %848, align 4, !tbaa !24
  %866 = fmul float %862, %865
  br label %867

867:                                              ; preds = %856, %864
  %868 = phi float [ %866, %864 ], [ 0.000000e+00, %856 ]
  %869 = fmul float %861, %860
  %870 = fadd float %869, %868
  store float %870, ptr %848, align 4, !tbaa !24
  %871 = tail call float @llvm.fabs.f32(float %849)
  %872 = fcmp oeq float %871, 0x7FF0000000000000
  %873 = tail call float @llvm.fabs.f32(float %860)
  %874 = fcmp oeq float %873, 0x7FF0000000000000
  %875 = select i1 %872, i1 true, i1 %874
  br i1 %875, label %883, label %876

876:                                              ; preds = %867
  %877 = load float, ptr %844, align 4, !tbaa !24
  %878 = tail call float @llvm.fabs.f32(float %877)
  %879 = fcmp oeq float %878, 0x7FF0000000000000
  %880 = tail call float @llvm.fabs.f32(float %870)
  %881 = fcmp oeq float %880, 0x7FF0000000000000
  %882 = select i1 %879, i1 true, i1 %881
  br i1 %882, label %883, label %888

883:                                              ; preds = %876, %867
  %884 = load i64, ptr %73, align 8, !tbaa !31
  %885 = icmp eq i64 %884, 0
  br i1 %885, label %888, label %886

886:                                              ; preds = %883
  %887 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %884, i32 1007) #5, !srcloc !32
  br label %888

888:                                              ; preds = %886, %883, %876, %782
  %889 = fdiv double %747, %71
  %890 = fdiv double %783, %71
  br i1 %62, label %891, label %1025

891:                                              ; preds = %888
  %892 = fpext float %463 to double
  %893 = getelementptr inbounds float, ptr %36, i64 %236
  br label %894

894:                                              ; preds = %891, %1022
  %895 = phi i64 [ %61, %891 ], [ %1023, %1022 ]
  %896 = load i32, ptr %17, align 8, !tbaa !11
  %897 = icmp eq i32 %896, 0
  br i1 %897, label %918, label %898

898:                                              ; preds = %894
  %899 = load i32, ptr %10, align 8, !tbaa !7
  %900 = zext i32 %899 to i64
  %901 = freeze i64 %895
  %902 = freeze i64 %900
  %903 = udiv i64 %901, %902
  %904 = mul i64 %903, %902
  %905 = sub i64 %901, %904
  %906 = load i32, ptr %6, align 4, !tbaa !7
  %907 = zext i32 %906 to i64
  %908 = freeze i64 %907
  %909 = udiv i64 %903, %908
  %910 = mul i64 %909, %908
  %911 = sub i64 %903, %910
  %912 = load i32, ptr %3, align 8, !tbaa !7
  %913 = zext i32 %912 to i64
  %914 = freeze i64 %913
  %915 = udiv i64 %909, %914
  %916 = mul i64 %915, %914
  %917 = sub i64 %909, %916
  br label %918

918:                                              ; preds = %894, %898
  %919 = phi i64 [ %911, %898 ], [ %215, %894 ]
  %920 = phi i64 [ %917, %898 ], [ %216, %894 ]
  %921 = phi i64 [ %915, %898 ], [ %895, %894 ]
  %922 = phi i64 [ %905, %898 ], [ %214, %894 ]
  %923 = load i32, ptr %63, align 4, !tbaa !7
  %924 = zext i32 %923 to i64
  %925 = mul i64 %921, %924
  %926 = load i32, ptr %64, align 8, !tbaa !7
  %927 = zext i32 %926 to i64
  %928 = mul i64 %217, %927
  %929 = load i32, ptr %65, align 4, !tbaa !7
  %930 = zext i32 %929 to i64
  %931 = mul i64 %920, %930
  %932 = load i32, ptr %66, align 8, !tbaa !7
  %933 = zext i32 %932 to i64
  %934 = mul i64 %919, %933
  %935 = load i32, ptr %67, align 4, !tbaa !7
  %936 = zext i32 %935 to i64
  %937 = mul i64 %922, %936
  %938 = getelementptr float, ptr %27, i64 %925
  %939 = getelementptr float, ptr %938, i64 %928
  %940 = getelementptr float, ptr %939, i64 %931
  %941 = getelementptr float, ptr %940, i64 %934
  %942 = getelementptr float, ptr %941, i64 %937
  %943 = load float, ptr %942, align 4, !tbaa !24
  %944 = fpext float %943 to double
  %945 = fsub double %944, %462
  %946 = fmul double %945, %892
  %947 = fptrunc double %946 to float
  %948 = load i32, ptr %74, align 8, !tbaa !7
  %949 = zext i32 %948 to i64
  %950 = mul i64 %921, %949
  %951 = load i32, ptr %75, align 4, !tbaa !7
  %952 = zext i32 %951 to i64
  %953 = mul i64 %217, %952
  %954 = load i32, ptr %76, align 8, !tbaa !7
  %955 = zext i32 %954 to i64
  %956 = mul i64 %920, %955
  %957 = load i32, ptr %77, align 4, !tbaa !7
  %958 = zext i32 %957 to i64
  %959 = mul i64 %919, %958
  %960 = load i32, ptr %78, align 8, !tbaa !7
  %961 = zext i32 %960 to i64
  %962 = mul i64 %922, %961
  %963 = getelementptr float, ptr %30, i64 %950
  %964 = getelementptr float, ptr %963, i64 %953
  %965 = getelementptr float, ptr %964, i64 %956
  %966 = getelementptr float, ptr %965, i64 %959
  %967 = getelementptr float, ptr %966, i64 %962
  %968 = load float, ptr %967, align 4, !tbaa !24
  %969 = fpext float %968 to double
  %970 = fsub double %969, %890
  %971 = fpext float %947 to double
  %972 = fmul double %889, %971
  %973 = fsub double %970, %972
  %974 = load float, ptr %893, align 4, !tbaa !24
  %975 = fpext float %974 to double
  %976 = fmul double %892, %975
  %977 = fmul double %976, %973
  %978 = fptrunc double %977 to float
  %979 = load i32, ptr %84, align 4, !tbaa !7
  %980 = zext i32 %979 to i64
  %981 = mul i64 %921, %980
  %982 = load i32, ptr %85, align 8, !tbaa !7
  %983 = zext i32 %982 to i64
  %984 = mul i64 %217, %983
  %985 = load i32, ptr %86, align 4, !tbaa !7
  %986 = zext i32 %985 to i64
  %987 = mul i64 %920, %986
  %988 = load i32, ptr %87, align 8, !tbaa !7
  %989 = zext i32 %988 to i64
  %990 = mul i64 %919, %989
  %991 = load i32, ptr %88, align 4, !tbaa !7
  %992 = zext i32 %991 to i64
  %993 = mul i64 %922, %992
  %994 = getelementptr float, ptr %33, i64 %981
  %995 = getelementptr float, ptr %994, i64 %984
  %996 = getelementptr float, ptr %995, i64 %987
  %997 = getelementptr float, ptr %996, i64 %990
  %998 = getelementptr float, ptr %997, i64 %993
  %999 = load float, ptr %89, align 8, !tbaa !38
  %1000 = load float, ptr %90, align 4, !tbaa !39
  %1001 = fcmp oeq float %1000, 0.000000e+00
  br i1 %1001, label %1005, label %1002

1002:                                             ; preds = %918
  %1003 = load float, ptr %998, align 4, !tbaa !24
  %1004 = fmul float %1000, %1003
  br label %1005

1005:                                             ; preds = %918, %1002
  %1006 = phi float [ %1004, %1002 ], [ 0.000000e+00, %918 ]
  %1007 = fmul float %999, %978
  %1008 = fadd float %1007, %1006
  store float %1008, ptr %998, align 4, !tbaa !24
  %1009 = tail call float @llvm.fabs.f32(float %947)
  %1010 = fcmp oeq float %1009, 0x7FF0000000000000
  %1011 = tail call float @llvm.fabs.f32(float %978)
  %1012 = fcmp oeq float %1011, 0x7FF0000000000000
  %1013 = select i1 %1010, i1 true, i1 %1012
  %1014 = tail call float @llvm.fabs.f32(float %1008)
  %1015 = fcmp oeq float %1014, 0x7FF0000000000000
  %1016 = select i1 %1013, i1 true, i1 %1015
  br i1 %1016, label %1017, label %1022

1017:                                             ; preds = %1005
  %1018 = load i64, ptr %73, align 8, !tbaa !31
  %1019 = icmp eq i64 %1018, 0
  br i1 %1019, label %1022, label %1020

1020:                                             ; preds = %1017
  %1021 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %1018, i32 1007) #5, !srcloc !32
  br label %1022

1022:                                             ; preds = %1020, %1017, %1005
  %1023 = add i64 %895, %69
  %1024 = icmp ult i64 %1023, %25
  br i1 %1024, label %894, label %1025, !llvm.loop !45

1025:                                             ; preds = %1022, %671, %888, %564
  %1026 = add i64 %192, %104
  %1027 = icmp ult i64 %1026, %21
  br i1 %1027, label %191, label %1028, !llvm.loop !46

1028:                                             ; preds = %1025, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_batchnorm_training_f16_v1(ptr noundef readonly byval(%struct.nvk_cudnn_bn_training_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 96
  %3 = getelementptr inbounds i8, ptr %0, i64 104
  %4 = load i32, ptr %3, align 8, !tbaa !7
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds i8, ptr %0, i64 108
  %7 = load i32, ptr %6, align 4, !tbaa !7
  %8 = zext i32 %7 to i64
  %9 = mul nuw i64 %8, %5
  %10 = getelementptr inbounds i8, ptr %0, i64 112
  %11 = load i32, ptr %10, align 8, !tbaa !7
  %12 = zext i32 %11 to i64
  %13 = mul i64 %9, %12
  %14 = getelementptr inbounds i8, ptr %0, i64 100
  %15 = load i32, ptr %14, align 4, !tbaa !7
  %16 = zext i32 %15 to i64
  %17 = getelementptr inbounds i8, ptr %0, i64 264
  %18 = load i32, ptr %17, align 8, !tbaa !11
  %19 = icmp eq i32 %18, 0
  %20 = select i1 %19, i64 %13, i64 1
  %21 = mul i64 %20, %16
  %22 = load i32, ptr %2, align 8, !tbaa !7
  %23 = zext i32 %22 to i64
  %24 = select i1 %19, i64 1, i64 %13
  %25 = mul i64 %24, %23
  %26 = load i64, ptr %0, align 8, !tbaa !16
  %27 = inttoptr i64 %26 to ptr
  %28 = getelementptr inbounds i8, ptr %0, i64 8
  %29 = load i64, ptr %28, align 8, !tbaa !17
  %30 = inttoptr i64 %29 to ptr
  %31 = getelementptr inbounds i8, ptr %0, i64 16
  %32 = load i64, ptr %31, align 8, !tbaa !18
  %33 = inttoptr i64 %32 to ptr
  %34 = getelementptr inbounds i8, ptr %0, i64 24
  %35 = load i64, ptr %34, align 8, !tbaa !19
  %36 = inttoptr i64 %35 to ptr
  %37 = getelementptr inbounds i8, ptr %0, i64 32
  %38 = load i64, ptr %37, align 8, !tbaa !20
  %39 = inttoptr i64 %38 to ptr
  %40 = getelementptr inbounds i8, ptr %0, i64 64
  %41 = load i64, ptr %40, align 8, !tbaa !21
  %42 = inttoptr i64 %41 to ptr
  %43 = getelementptr inbounds i8, ptr %0, i64 72
  %44 = load i64, ptr %43, align 8, !tbaa !22
  %45 = inttoptr i64 %44 to ptr
  %46 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %47 = zext nneg i32 %46 to i64
  %48 = icmp ugt i64 %21, %47
  br i1 %48, label %49, label %1041

49:                                               ; preds = %1
  %50 = getelementptr inbounds i8, ptr %0, i64 180
  %51 = getelementptr inbounds i8, ptr %0, i64 184
  %52 = getelementptr inbounds i8, ptr %0, i64 188
  %53 = getelementptr inbounds i8, ptr %0, i64 192
  %54 = getelementptr inbounds i8, ptr %0, i64 196
  %55 = getelementptr inbounds i8, ptr %0, i64 200
  %56 = getelementptr inbounds i8, ptr %0, i64 204
  %57 = getelementptr inbounds i8, ptr %0, i64 208
  %58 = getelementptr inbounds i8, ptr %0, i64 268
  %59 = icmp ne i64 %41, 0
  %60 = tail call range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %61 = zext nneg i32 %60 to i64
  %62 = icmp ugt i64 %25, %61
  %63 = getelementptr inbounds i8, ptr %0, i64 116
  %64 = getelementptr inbounds i8, ptr %0, i64 120
  %65 = getelementptr inbounds i8, ptr %0, i64 124
  %66 = getelementptr inbounds i8, ptr %0, i64 128
  %67 = getelementptr inbounds i8, ptr %0, i64 132
  %68 = tail call range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %69 = zext nneg i32 %68 to i64
  %70 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %61
  %71 = uitofp i64 %25 to double
  %72 = getelementptr inbounds i8, ptr %0, i64 232
  %73 = getelementptr inbounds i8, ptr %0, i64 272
  %74 = getelementptr inbounds i8, ptr %0, i64 136
  %75 = getelementptr inbounds i8, ptr %0, i64 140
  %76 = getelementptr inbounds i8, ptr %0, i64 144
  %77 = getelementptr inbounds i8, ptr %0, i64 148
  %78 = getelementptr inbounds i8, ptr %0, i64 152
  %79 = icmp eq i32 %60, 0
  %80 = getelementptr inbounds i8, ptr %0, i64 212
  %81 = getelementptr inbounds i8, ptr %0, i64 40
  %82 = getelementptr inbounds i8, ptr %0, i64 256
  %83 = getelementptr inbounds i8, ptr %0, i64 260
  %84 = getelementptr inbounds i8, ptr %0, i64 156
  %85 = getelementptr inbounds i8, ptr %0, i64 160
  %86 = getelementptr inbounds i8, ptr %0, i64 164
  %87 = getelementptr inbounds i8, ptr %0, i64 168
  %88 = getelementptr inbounds i8, ptr %0, i64 172
  %89 = getelementptr inbounds i8, ptr %0, i64 248
  %90 = getelementptr inbounds i8, ptr %0, i64 252
  %91 = icmp eq i64 %44, 0
  %92 = getelementptr inbounds i8, ptr %0, i64 48
  %93 = icmp ugt i64 %25, 1
  %94 = add i64 %25, -1
  %95 = uitofp i64 %94 to double
  %96 = getelementptr inbounds i8, ptr %0, i64 220
  %97 = getelementptr inbounds i8, ptr %0, i64 56
  %98 = getelementptr inbounds i8, ptr %0, i64 224
  %99 = getelementptr inbounds i8, ptr %0, i64 80
  %100 = getelementptr inbounds i8, ptr %0, i64 88
  %101 = getelementptr inbounds i8, ptr %0, i64 216
  %102 = getelementptr inbounds i8, ptr %0, i64 240
  %103 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %104 = zext nneg i32 %103 to i64
  %105 = icmp ult i32 %60, 64
  %106 = or disjoint i32 %60, 64
  %107 = zext nneg i32 %106 to i64
  %108 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %107
  %109 = icmp ult i32 %60, 32
  %110 = or disjoint i32 %60, 32
  %111 = zext nneg i32 %110 to i64
  %112 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %111
  %113 = icmp ult i32 %60, 16
  %114 = or disjoint i32 %60, 16
  %115 = zext nneg i32 %114 to i64
  %116 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %115
  %117 = icmp ult i32 %60, 8
  %118 = or disjoint i32 %60, 8
  %119 = zext nneg i32 %118 to i64
  %120 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %119
  %121 = icmp ult i32 %60, 4
  %122 = or disjoint i32 %60, 4
  %123 = zext nneg i32 %122 to i64
  %124 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %123
  %125 = icmp ult i32 %60, 2
  %126 = or disjoint i32 %60, 2
  %127 = zext nneg i32 %126 to i64
  %128 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %127
  %129 = icmp eq i32 %60, 0
  %130 = or disjoint i32 %60, 64
  %131 = zext nneg i32 %130 to i64
  %132 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %131
  %133 = or disjoint i32 %60, 32
  %134 = zext nneg i32 %133 to i64
  %135 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %134
  %136 = or disjoint i32 %60, 16
  %137 = zext nneg i32 %136 to i64
  %138 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %137
  %139 = or disjoint i32 %60, 8
  %140 = zext nneg i32 %139 to i64
  %141 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %140
  %142 = or disjoint i32 %60, 4
  %143 = zext nneg i32 %142 to i64
  %144 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %143
  %145 = or disjoint i32 %60, 2
  %146 = zext nneg i32 %145 to i64
  %147 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %146
  %148 = icmp ult i32 %60, 64
  %149 = or disjoint i32 %60, 64
  %150 = zext nneg i32 %149 to i64
  %151 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %150
  %152 = icmp ult i32 %60, 32
  %153 = or disjoint i32 %60, 32
  %154 = zext nneg i32 %153 to i64
  %155 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %154
  %156 = icmp ult i32 %60, 16
  %157 = or disjoint i32 %60, 16
  %158 = zext nneg i32 %157 to i64
  %159 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %158
  %160 = icmp ult i32 %60, 8
  %161 = or disjoint i32 %60, 8
  %162 = zext nneg i32 %161 to i64
  %163 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %162
  %164 = icmp ult i32 %60, 4
  %165 = or disjoint i32 %60, 4
  %166 = zext nneg i32 %165 to i64
  %167 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %166
  %168 = icmp ult i32 %60, 2
  %169 = or disjoint i32 %60, 2
  %170 = zext nneg i32 %169 to i64
  %171 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %170
  %172 = icmp eq i32 %60, 0
  %173 = or disjoint i32 %60, 64
  %174 = zext nneg i32 %173 to i64
  %175 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %174
  %176 = or disjoint i32 %60, 32
  %177 = zext nneg i32 %176 to i64
  %178 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %177
  %179 = or disjoint i32 %60, 16
  %180 = zext nneg i32 %179 to i64
  %181 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %180
  %182 = or disjoint i32 %60, 8
  %183 = zext nneg i32 %182 to i64
  %184 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %183
  %185 = or disjoint i32 %60, 4
  %186 = zext nneg i32 %185 to i64
  %187 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %186
  %188 = or disjoint i32 %60, 2
  %189 = zext nneg i32 %188 to i64
  %190 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 %189
  br label %191

191:                                              ; preds = %49, %1038
  %192 = phi i64 [ %47, %49 ], [ %1039, %1038 ]
  %193 = load i32, ptr %17, align 8, !tbaa !11
  %194 = icmp eq i32 %193, 0
  br i1 %194, label %195, label %213

195:                                              ; preds = %191
  %196 = freeze i64 %192
  %197 = freeze i64 %13
  %198 = udiv i64 %196, %197
  %199 = mul i64 %198, %197
  %200 = sub i64 %196, %199
  %201 = load i32, ptr %10, align 8, !tbaa !7
  %202 = zext i32 %201 to i64
  %203 = freeze i64 %202
  %204 = udiv i64 %200, %203
  %205 = mul i64 %204, %203
  %206 = sub i64 %200, %205
  %207 = load i32, ptr %6, align 4, !tbaa !7
  %208 = zext i32 %207 to i64
  %209 = freeze i64 %208
  %210 = udiv i64 %204, %209
  %211 = mul i64 %210, %209
  %212 = sub i64 %204, %211
  br label %213

213:                                              ; preds = %195, %191
  %214 = phi i64 [ 0, %191 ], [ %206, %195 ]
  %215 = phi i64 [ 0, %191 ], [ %212, %195 ]
  %216 = phi i64 [ 0, %191 ], [ %210, %195 ]
  %217 = phi i64 [ %192, %191 ], [ %198, %195 ]
  %218 = load i32, ptr %50, align 4, !tbaa !7
  %219 = zext i32 %218 to i64
  %220 = mul i64 %217, %219
  %221 = load i32, ptr %51, align 8, !tbaa !7
  %222 = zext i32 %221 to i64
  %223 = mul i64 %216, %222
  %224 = add i64 %223, %220
  %225 = load i32, ptr %52, align 4, !tbaa !7
  %226 = zext i32 %225 to i64
  %227 = mul nuw i64 %215, %226
  %228 = add i64 %224, %227
  %229 = load i32, ptr %53, align 8, !tbaa !7
  %230 = zext i32 %229 to i64
  %231 = mul nuw i64 %214, %230
  %232 = add i64 %228, %231
  %233 = load i32, ptr %54, align 4, !tbaa !7
  %234 = zext i32 %233 to i64
  %235 = mul i64 %217, %234
  %236 = add i64 %232, %235
  %237 = load i32, ptr %55, align 8, !tbaa !7
  %238 = zext i32 %237 to i64
  %239 = mul i64 %217, %238
  %240 = load i32, ptr %56, align 4, !tbaa !7
  %241 = zext i32 %240 to i64
  %242 = mul i64 %217, %241
  %243 = add i64 %242, %232
  %244 = load i32, ptr %57, align 8, !tbaa !7
  %245 = zext i32 %244 to i64
  %246 = mul i64 %217, %245
  %247 = add i64 %246, %232
  %248 = load i32, ptr %58, align 4, !tbaa !23
  %249 = icmp ne i32 %248, 0
  %250 = select i1 %249, i1 %59, i1 false
  br i1 %250, label %251, label %257

251:                                              ; preds = %213
  %252 = getelementptr inbounds float, ptr %42, i64 %243
  %253 = load float, ptr %252, align 4, !tbaa !24
  %254 = fpext float %253 to double
  %255 = getelementptr inbounds float, ptr %45, i64 %247
  %256 = load float, ptr %255, align 4, !tbaa !24
  br label %462

257:                                              ; preds = %213
  br i1 %62, label %258, label %277

258:                                              ; preds = %257
  %259 = load i32, ptr %10, align 8
  %260 = zext i32 %259 to i64
  %261 = load i32, ptr %6, align 4
  %262 = zext i32 %261 to i64
  %263 = load i32, ptr %3, align 8
  %264 = zext i32 %263 to i64
  %265 = load i32, ptr %63, align 4, !tbaa !7
  %266 = zext i32 %265 to i64
  %267 = load i32, ptr %64, align 8, !tbaa !7
  %268 = zext i32 %267 to i64
  %269 = mul i64 %217, %268
  %270 = load i32, ptr %65, align 4, !tbaa !7
  %271 = zext i32 %270 to i64
  %272 = load i32, ptr %66, align 8, !tbaa !7
  %273 = zext i32 %272 to i64
  %274 = load i32, ptr %67, align 4, !tbaa !7
  %275 = zext i32 %274 to i64
  %276 = getelementptr i16, ptr %27, i64 %269
  br label %337

277:                                              ; preds = %354, %257
  %278 = phi double [ 0.000000e+00, %257 ], [ %370, %354 ]
  store double %278, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %105, label %279, label %283

279:                                              ; preds = %277
  %280 = load double, ptr %108, align 8, !tbaa !25
  %281 = load double, ptr %70, align 8, !tbaa !25
  %282 = fadd double %280, %281
  store double %282, ptr %70, align 8, !tbaa !25
  br label %283

283:                                              ; preds = %279, %277
  tail call void @llvm.nvvm.barrier0()
  br i1 %109, label %284, label %288

284:                                              ; preds = %283
  %285 = load double, ptr %112, align 8, !tbaa !25
  %286 = load double, ptr %70, align 8, !tbaa !25
  %287 = fadd double %285, %286
  store double %287, ptr %70, align 8, !tbaa !25
  br label %288

288:                                              ; preds = %284, %283
  tail call void @llvm.nvvm.barrier0()
  br i1 %113, label %289, label %293

289:                                              ; preds = %288
  %290 = load double, ptr %116, align 8, !tbaa !25
  %291 = load double, ptr %70, align 8, !tbaa !25
  %292 = fadd double %290, %291
  store double %292, ptr %70, align 8, !tbaa !25
  br label %293

293:                                              ; preds = %289, %288
  tail call void @llvm.nvvm.barrier0()
  br i1 %117, label %294, label %298

294:                                              ; preds = %293
  %295 = load double, ptr %120, align 8, !tbaa !25
  %296 = load double, ptr %70, align 8, !tbaa !25
  %297 = fadd double %295, %296
  store double %297, ptr %70, align 8, !tbaa !25
  br label %298

298:                                              ; preds = %294, %293
  tail call void @llvm.nvvm.barrier0()
  br i1 %121, label %299, label %303

299:                                              ; preds = %298
  %300 = load double, ptr %124, align 8, !tbaa !25
  %301 = load double, ptr %70, align 8, !tbaa !25
  %302 = fadd double %300, %301
  store double %302, ptr %70, align 8, !tbaa !25
  br label %303

303:                                              ; preds = %299, %298
  tail call void @llvm.nvvm.barrier0()
  br i1 %125, label %304, label %308

304:                                              ; preds = %303
  %305 = load double, ptr %128, align 8, !tbaa !25
  %306 = load double, ptr %70, align 8, !tbaa !25
  %307 = fadd double %305, %306
  store double %307, ptr %70, align 8, !tbaa !25
  br label %308

308:                                              ; preds = %304, %303
  tail call void @llvm.nvvm.barrier0()
  br i1 %129, label %309, label %313

309:                                              ; preds = %308
  %310 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %311 = load double, ptr %70, align 8, !tbaa !25
  %312 = fadd double %310, %311
  store double %312, ptr %70, align 8, !tbaa !25
  br label %313

313:                                              ; preds = %309, %308
  tail call void @llvm.nvvm.barrier0()
  %314 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  %315 = fdiv double %314, %71
  br i1 %62, label %316, label %373

316:                                              ; preds = %313
  %317 = load i32, ptr %17, align 8, !tbaa !11
  %318 = icmp eq i32 %317, 0
  %319 = load i32, ptr %10, align 8
  %320 = zext i32 %319 to i64
  %321 = load i32, ptr %6, align 4
  %322 = zext i32 %321 to i64
  %323 = load i32, ptr %3, align 8
  %324 = zext i32 %323 to i64
  %325 = load i32, ptr %63, align 4, !tbaa !7
  %326 = zext i32 %325 to i64
  %327 = load i32, ptr %64, align 8, !tbaa !7
  %328 = zext i32 %327 to i64
  %329 = mul i64 %217, %328
  %330 = load i32, ptr %65, align 4, !tbaa !7
  %331 = zext i32 %330 to i64
  %332 = load i32, ptr %66, align 8, !tbaa !7
  %333 = zext i32 %332 to i64
  %334 = load i32, ptr %67, align 4, !tbaa !7
  %335 = zext i32 %334 to i64
  %336 = getelementptr i16, ptr %27, i64 %329
  br label %419

337:                                              ; preds = %258, %354
  %338 = phi double [ 0.000000e+00, %258 ], [ %370, %354 ]
  %339 = phi i64 [ %61, %258 ], [ %371, %354 ]
  br i1 %194, label %354, label %340

340:                                              ; preds = %337
  %341 = freeze i64 %339
  %342 = freeze i64 %260
  %343 = udiv i64 %341, %342
  %344 = mul i64 %343, %342
  %345 = sub i64 %341, %344
  %346 = freeze i64 %262
  %347 = udiv i64 %343, %346
  %348 = mul i64 %347, %346
  %349 = sub i64 %343, %348
  %350 = freeze i64 %264
  %351 = udiv i64 %347, %350
  %352 = mul i64 %351, %350
  %353 = sub i64 %347, %352
  br label %354

354:                                              ; preds = %337, %340
  %355 = phi i64 [ %349, %340 ], [ %215, %337 ]
  %356 = phi i64 [ %353, %340 ], [ %216, %337 ]
  %357 = phi i64 [ %351, %340 ], [ %339, %337 ]
  %358 = phi i64 [ %345, %340 ], [ %214, %337 ]
  %359 = mul i64 %357, %266
  %360 = mul i64 %356, %271
  %361 = mul i64 %355, %273
  %362 = mul i64 %358, %275
  %363 = getelementptr i16, ptr %276, i64 %359
  %364 = getelementptr i16, ptr %363, i64 %360
  %365 = getelementptr i16, ptr %364, i64 %361
  %366 = getelementptr i16, ptr %365, i64 %362
  %367 = load i16, ptr %366, align 2, !tbaa !47
  %368 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %367) #4, !srcloc !49
  %369 = fpext float %368 to double
  %370 = fadd double %338, %369
  %371 = add i64 %339, %69
  %372 = icmp ult i64 %371, %25
  br i1 %372, label %337, label %277, !llvm.loop !50

373:                                              ; preds = %436, %313
  %374 = phi double [ 0.000000e+00, %313 ], [ %454, %436 ]
  store double %374, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %105, label %375, label %379

375:                                              ; preds = %373
  %376 = load double, ptr %132, align 8, !tbaa !25
  %377 = load double, ptr %70, align 8, !tbaa !25
  %378 = fadd double %376, %377
  store double %378, ptr %70, align 8, !tbaa !25
  br label %379

379:                                              ; preds = %375, %373
  tail call void @llvm.nvvm.barrier0()
  br i1 %109, label %380, label %384

380:                                              ; preds = %379
  %381 = load double, ptr %135, align 8, !tbaa !25
  %382 = load double, ptr %70, align 8, !tbaa !25
  %383 = fadd double %381, %382
  store double %383, ptr %70, align 8, !tbaa !25
  br label %384

384:                                              ; preds = %380, %379
  tail call void @llvm.nvvm.barrier0()
  br i1 %113, label %385, label %389

385:                                              ; preds = %384
  %386 = load double, ptr %138, align 8, !tbaa !25
  %387 = load double, ptr %70, align 8, !tbaa !25
  %388 = fadd double %386, %387
  store double %388, ptr %70, align 8, !tbaa !25
  br label %389

389:                                              ; preds = %385, %384
  tail call void @llvm.nvvm.barrier0()
  br i1 %117, label %390, label %394

390:                                              ; preds = %389
  %391 = load double, ptr %141, align 8, !tbaa !25
  %392 = load double, ptr %70, align 8, !tbaa !25
  %393 = fadd double %391, %392
  store double %393, ptr %70, align 8, !tbaa !25
  br label %394

394:                                              ; preds = %390, %389
  tail call void @llvm.nvvm.barrier0()
  br i1 %121, label %395, label %399

395:                                              ; preds = %394
  %396 = load double, ptr %144, align 8, !tbaa !25
  %397 = load double, ptr %70, align 8, !tbaa !25
  %398 = fadd double %396, %397
  store double %398, ptr %70, align 8, !tbaa !25
  br label %399

399:                                              ; preds = %395, %394
  tail call void @llvm.nvvm.barrier0()
  br i1 %125, label %400, label %404

400:                                              ; preds = %399
  %401 = load double, ptr %147, align 8, !tbaa !25
  %402 = load double, ptr %70, align 8, !tbaa !25
  %403 = fadd double %401, %402
  store double %403, ptr %70, align 8, !tbaa !25
  br label %404

404:                                              ; preds = %400, %399
  tail call void @llvm.nvvm.barrier0()
  br i1 %129, label %405, label %409

405:                                              ; preds = %404
  %406 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %407 = load double, ptr %70, align 8, !tbaa !25
  %408 = fadd double %406, %407
  store double %408, ptr %70, align 8, !tbaa !25
  br label %409

409:                                              ; preds = %405, %404
  tail call void @llvm.nvvm.barrier0()
  %410 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  %411 = fdiv double %410, %71
  %412 = load double, ptr %72, align 8, !tbaa !28
  %413 = fadd double %411, %412
  %414 = tail call double asm "sqrt.rn.f64 $0, $1;", "=d,d"(double %413) #4, !srcloc !29
  %415 = fdiv double 1.000000e+00, %414
  %416 = fptrunc double %415 to float
  %417 = tail call float @llvm.fabs.f32(float %416)
  %418 = fcmp oeq float %417, 0x7FF0000000000000
  br i1 %418, label %457, label %462

419:                                              ; preds = %316, %436
  %420 = phi double [ 0.000000e+00, %316 ], [ %454, %436 ]
  %421 = phi i64 [ %61, %316 ], [ %455, %436 ]
  br i1 %318, label %436, label %422

422:                                              ; preds = %419
  %423 = freeze i64 %421
  %424 = freeze i64 %320
  %425 = udiv i64 %423, %424
  %426 = mul i64 %425, %424
  %427 = sub i64 %423, %426
  %428 = freeze i64 %322
  %429 = udiv i64 %425, %428
  %430 = mul i64 %429, %428
  %431 = sub i64 %425, %430
  %432 = freeze i64 %324
  %433 = udiv i64 %429, %432
  %434 = mul i64 %433, %432
  %435 = sub i64 %429, %434
  br label %436

436:                                              ; preds = %419, %422
  %437 = phi i64 [ %431, %422 ], [ %215, %419 ]
  %438 = phi i64 [ %435, %422 ], [ %216, %419 ]
  %439 = phi i64 [ %433, %422 ], [ %421, %419 ]
  %440 = phi i64 [ %427, %422 ], [ %214, %419 ]
  %441 = mul i64 %439, %326
  %442 = mul i64 %438, %331
  %443 = mul i64 %437, %333
  %444 = mul i64 %440, %335
  %445 = getelementptr i16, ptr %336, i64 %441
  %446 = getelementptr i16, ptr %445, i64 %442
  %447 = getelementptr i16, ptr %446, i64 %443
  %448 = getelementptr i16, ptr %447, i64 %444
  %449 = load i16, ptr %448, align 2, !tbaa !47
  %450 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %449) #4, !srcloc !49
  %451 = fpext float %450 to double
  %452 = fsub double %451, %315
  %453 = fmul double %452, %452
  %454 = fadd double %420, %453
  %455 = add i64 %421, %69
  %456 = icmp ult i64 %455, %25
  br i1 %456, label %419, label %373, !llvm.loop !51

457:                                              ; preds = %409
  %458 = load i64, ptr %73, align 8, !tbaa !31
  %459 = icmp eq i64 %458, 0
  br i1 %459, label %462, label %460

460:                                              ; preds = %457
  %461 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %458, i32 1007) #5, !srcloc !32
  br label %462

462:                                              ; preds = %460, %457, %409, %251
  %463 = phi double [ 0.000000e+00, %251 ], [ %410, %409 ], [ %410, %457 ], [ %410, %460 ]
  %464 = phi double [ %254, %251 ], [ %315, %409 ], [ %315, %457 ], [ %315, %460 ]
  %465 = phi float [ %256, %251 ], [ %416, %409 ], [ %416, %457 ], [ %416, %460 ]
  %466 = load i32, ptr %58, align 4, !tbaa !23
  %467 = icmp eq i32 %466, 0
  br i1 %467, label %468, label %680

468:                                              ; preds = %462
  br i1 %79, label %469, label %566

469:                                              ; preds = %468
  br i1 %59, label %470, label %473

470:                                              ; preds = %469
  %471 = getelementptr inbounds float, ptr %42, i64 %243
  %472 = fptrunc double %464 to float
  store float %472, ptr %471, align 4, !tbaa !24
  br label %473

473:                                              ; preds = %470, %469
  br i1 %91, label %476, label %474

474:                                              ; preds = %473
  %475 = getelementptr inbounds float, ptr %45, i64 %247
  store float %465, ptr %475, align 4, !tbaa !24
  br label %476

476:                                              ; preds = %474, %473
  %477 = tail call float @llvm.fabs.f32(float %465)
  %478 = fcmp oeq float %477, 0x7FF0000000000000
  br i1 %478, label %479, label %484

479:                                              ; preds = %476
  %480 = load i64, ptr %73, align 8, !tbaa !31
  %481 = icmp eq i64 %480, 0
  br i1 %481, label %484, label %482

482:                                              ; preds = %479
  %483 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %480, i32 1007) #5, !srcloc !32
  br label %484

484:                                              ; preds = %482, %479, %476
  %485 = load i64, ptr %92, align 8, !tbaa !33
  %486 = icmp eq i64 %485, 0
  br i1 %486, label %566, label %487

487:                                              ; preds = %484
  %488 = fdiv double %463, %95
  %489 = select i1 %93, double %488, double 0.000000e+00
  %490 = inttoptr i64 %485 to ptr
  %491 = getelementptr inbounds float, ptr %490, i64 %232
  %492 = load i32, ptr %96, align 4, !tbaa !7
  %493 = zext i32 %492 to i64
  %494 = mul i64 %217, %493
  %495 = getelementptr inbounds float, ptr %491, i64 %494
  %496 = load i64, ptr %97, align 8, !tbaa !34
  %497 = inttoptr i64 %496 to ptr
  %498 = getelementptr inbounds float, ptr %497, i64 %232
  %499 = load i32, ptr %98, align 8, !tbaa !7
  %500 = zext i32 %499 to i64
  %501 = mul i64 %217, %500
  %502 = getelementptr inbounds float, ptr %498, i64 %501
  %503 = load i64, ptr %99, align 8, !tbaa !35
  %504 = icmp eq i64 %503, 0
  %505 = inttoptr i64 %503 to ptr
  %506 = getelementptr inbounds float, ptr %505, i64 %232
  %507 = load i32, ptr %80, align 4
  %508 = zext i32 %507 to i64
  %509 = mul i64 %217, %508
  %510 = getelementptr inbounds float, ptr %506, i64 %509
  %511 = select i1 %504, ptr %495, ptr %510
  %512 = load i64, ptr %100, align 8, !tbaa !36
  %513 = icmp eq i64 %512, 0
  %514 = inttoptr i64 %512 to ptr
  %515 = getelementptr inbounds float, ptr %514, i64 %232
  %516 = load i32, ptr %101, align 8
  %517 = zext i32 %516 to i64
  %518 = mul i64 %217, %517
  %519 = getelementptr inbounds float, ptr %515, i64 %518
  %520 = select i1 %513, ptr %502, ptr %519
  %521 = load double, ptr %102, align 8, !tbaa !37
  %522 = fcmp oeq double %521, 1.000000e+00
  br i1 %522, label %523, label %525

523:                                              ; preds = %487
  %524 = fptrunc double %464 to float
  br label %537

525:                                              ; preds = %487
  %526 = fcmp oeq double %521, 0.000000e+00
  br i1 %526, label %527, label %529

527:                                              ; preds = %525
  %528 = load float, ptr %511, align 4, !tbaa !24
  br label %537

529:                                              ; preds = %525
  %530 = fsub double 1.000000e+00, %521
  %531 = load float, ptr %511, align 4, !tbaa !24
  %532 = fpext float %531 to double
  %533 = fmul double %530, %532
  %534 = fmul double %464, %521
  %535 = fadd double %534, %533
  %536 = fptrunc double %535 to float
  br label %537

537:                                              ; preds = %523, %527, %529
  %538 = phi float [ %524, %523 ], [ %528, %527 ], [ %536, %529 ]
  store float %538, ptr %495, align 4, !tbaa !24
  br i1 %522, label %539, label %541

539:                                              ; preds = %537
  %540 = fptrunc double %489 to float
  br label %553

541:                                              ; preds = %537
  %542 = fcmp oeq double %521, 0.000000e+00
  br i1 %542, label %543, label %545

543:                                              ; preds = %541
  %544 = load float, ptr %520, align 4, !tbaa !24
  br label %553

545:                                              ; preds = %541
  %546 = fsub double 1.000000e+00, %521
  %547 = load float, ptr %520, align 4, !tbaa !24
  %548 = fpext float %547 to double
  %549 = fmul double %546, %548
  %550 = fmul double %489, %521
  %551 = fadd double %550, %549
  %552 = fptrunc double %551 to float
  br label %553

553:                                              ; preds = %539, %543, %545
  %554 = phi float [ %540, %539 ], [ %544, %543 ], [ %552, %545 ]
  store float %554, ptr %502, align 4, !tbaa !24
  %555 = load float, ptr %495, align 4, !tbaa !24
  %556 = tail call float @llvm.fabs.f32(float %555)
  %557 = fcmp oeq float %556, 0x7FF0000000000000
  %558 = tail call float @llvm.fabs.f32(float %554)
  %559 = fcmp oeq float %558, 0x7FF0000000000000
  %560 = select i1 %557, i1 true, i1 %559
  br i1 %560, label %561, label %566

561:                                              ; preds = %553
  %562 = load i64, ptr %73, align 8, !tbaa !31
  %563 = icmp eq i64 %562, 0
  br i1 %563, label %566, label %564

564:                                              ; preds = %561
  %565 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %562, i32 1007) #5, !srcloc !32
  br label %566

566:                                              ; preds = %553, %564, %561, %484, %468
  %567 = getelementptr float, ptr %39, i64 %232
  %568 = getelementptr float, ptr %567, i64 %239
  %569 = load float, ptr %568, align 4, !tbaa !24
  br i1 %62, label %570, label %1038

570:                                              ; preds = %566
  %571 = fpext float %465 to double
  %572 = getelementptr inbounds float, ptr %36, i64 %236
  br label %573

573:                                              ; preds = %570, %677
  %574 = phi i64 [ %61, %570 ], [ %678, %677 ]
  %575 = load i32, ptr %17, align 8, !tbaa !11
  %576 = icmp eq i32 %575, 0
  br i1 %576, label %597, label %577

577:                                              ; preds = %573
  %578 = load i32, ptr %10, align 8, !tbaa !7
  %579 = zext i32 %578 to i64
  %580 = freeze i64 %574
  %581 = freeze i64 %579
  %582 = udiv i64 %580, %581
  %583 = mul i64 %582, %581
  %584 = sub i64 %580, %583
  %585 = load i32, ptr %6, align 4, !tbaa !7
  %586 = zext i32 %585 to i64
  %587 = freeze i64 %586
  %588 = udiv i64 %582, %587
  %589 = mul i64 %588, %587
  %590 = sub i64 %582, %589
  %591 = load i32, ptr %3, align 8, !tbaa !7
  %592 = zext i32 %591 to i64
  %593 = freeze i64 %592
  %594 = udiv i64 %588, %593
  %595 = mul i64 %594, %593
  %596 = sub i64 %588, %595
  br label %597

597:                                              ; preds = %573, %577
  %598 = phi i64 [ %590, %577 ], [ %215, %573 ]
  %599 = phi i64 [ %596, %577 ], [ %216, %573 ]
  %600 = phi i64 [ %594, %577 ], [ %574, %573 ]
  %601 = phi i64 [ %584, %577 ], [ %214, %573 ]
  %602 = load i32, ptr %63, align 4, !tbaa !7
  %603 = zext i32 %602 to i64
  %604 = mul i64 %600, %603
  %605 = load i32, ptr %64, align 8, !tbaa !7
  %606 = zext i32 %605 to i64
  %607 = mul i64 %217, %606
  %608 = load i32, ptr %65, align 4, !tbaa !7
  %609 = zext i32 %608 to i64
  %610 = mul i64 %599, %609
  %611 = load i32, ptr %66, align 8, !tbaa !7
  %612 = zext i32 %611 to i64
  %613 = mul i64 %598, %612
  %614 = load i32, ptr %67, align 4, !tbaa !7
  %615 = zext i32 %614 to i64
  %616 = mul i64 %601, %615
  %617 = getelementptr i16, ptr %27, i64 %604
  %618 = getelementptr i16, ptr %617, i64 %607
  %619 = getelementptr i16, ptr %618, i64 %610
  %620 = getelementptr i16, ptr %619, i64 %613
  %621 = getelementptr i16, ptr %620, i64 %616
  %622 = load i16, ptr %621, align 2, !tbaa !47
  %623 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %622) #4, !srcloc !49
  %624 = fpext float %623 to double
  %625 = fsub double %624, %464
  %626 = fmul double %625, %571
  %627 = fptrunc double %626 to float
  %628 = load float, ptr %572, align 4, !tbaa !24
  %629 = fmul float %628, %627
  %630 = fadd float %569, %629
  %631 = load i32, ptr %84, align 4, !tbaa !7
  %632 = zext i32 %631 to i64
  %633 = mul i64 %600, %632
  %634 = load i32, ptr %85, align 8, !tbaa !7
  %635 = zext i32 %634 to i64
  %636 = mul i64 %217, %635
  %637 = load i32, ptr %86, align 4, !tbaa !7
  %638 = zext i32 %637 to i64
  %639 = mul i64 %599, %638
  %640 = load i32, ptr %87, align 8, !tbaa !7
  %641 = zext i32 %640 to i64
  %642 = mul i64 %598, %641
  %643 = load i32, ptr %88, align 4, !tbaa !7
  %644 = zext i32 %643 to i64
  %645 = mul i64 %601, %644
  %646 = getelementptr i16, ptr %33, i64 %633
  %647 = getelementptr i16, ptr %646, i64 %636
  %648 = getelementptr i16, ptr %647, i64 %639
  %649 = getelementptr i16, ptr %648, i64 %642
  %650 = getelementptr i16, ptr %649, i64 %645
  %651 = load float, ptr %89, align 8, !tbaa !38
  %652 = load float, ptr %90, align 4, !tbaa !39
  %653 = fcmp oeq float %652, 0.000000e+00
  br i1 %653, label %658, label %654

654:                                              ; preds = %597
  %655 = load i16, ptr %650, align 2, !tbaa !47
  %656 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %655) #4, !srcloc !49
  %657 = fmul float %652, %656
  br label %658

658:                                              ; preds = %597, %654
  %659 = phi float [ %657, %654 ], [ 0.000000e+00, %597 ]
  %660 = fmul float %630, %651
  %661 = fadd float %660, %659
  %662 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %661) #4, !srcloc !52
  store i16 %662, ptr %650, align 2, !tbaa !47
  %663 = tail call float @llvm.fabs.f32(float %627)
  %664 = fcmp oeq float %663, 0x7FF0000000000000
  %665 = tail call float @llvm.fabs.f32(float %630)
  %666 = fcmp oeq float %665, 0x7FF0000000000000
  %667 = select i1 %664, i1 true, i1 %666
  br i1 %667, label %672, label %668

668:                                              ; preds = %658
  %669 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %662) #4, !srcloc !49
  %670 = tail call float @llvm.fabs.f32(float %669)
  %671 = fcmp oeq float %670, 0x7FF0000000000000
  br i1 %671, label %672, label %677

672:                                              ; preds = %668, %658
  %673 = load i64, ptr %73, align 8, !tbaa !31
  %674 = icmp eq i64 %673, 0
  br i1 %674, label %677, label %675

675:                                              ; preds = %672
  %676 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %673, i32 1007) #5, !srcloc !32
  br label %677

677:                                              ; preds = %675, %672, %668
  %678 = add i64 %574, %69
  %679 = icmp ult i64 %678, %25
  br i1 %679, label %573, label %1038, !llvm.loop !53

680:                                              ; preds = %462
  br i1 %62, label %681, label %715

681:                                              ; preds = %680
  %682 = load i32, ptr %17, align 8, !tbaa !11
  %683 = icmp eq i32 %682, 0
  %684 = load i32, ptr %10, align 8
  %685 = zext i32 %684 to i64
  %686 = load i32, ptr %6, align 4
  %687 = zext i32 %686 to i64
  %688 = load i32, ptr %3, align 8
  %689 = zext i32 %688 to i64
  %690 = load i32, ptr %74, align 8, !tbaa !7
  %691 = zext i32 %690 to i64
  %692 = load i32, ptr %75, align 4, !tbaa !7
  %693 = zext i32 %692 to i64
  %694 = mul i64 %217, %693
  %695 = load i32, ptr %76, align 8, !tbaa !7
  %696 = zext i32 %695 to i64
  %697 = load i32, ptr %77, align 4, !tbaa !7
  %698 = zext i32 %697 to i64
  %699 = load i32, ptr %78, align 8, !tbaa !7
  %700 = zext i32 %699 to i64
  %701 = getelementptr i16, ptr %30, i64 %694
  %702 = load i32, ptr %63, align 4
  %703 = zext i32 %702 to i64
  %704 = load i32, ptr %64, align 8
  %705 = zext i32 %704 to i64
  %706 = mul i64 %217, %705
  %707 = load i32, ptr %65, align 4
  %708 = zext i32 %707 to i64
  %709 = load i32, ptr %66, align 8
  %710 = zext i32 %709 to i64
  %711 = load i32, ptr %67, align 4
  %712 = zext i32 %711 to i64
  %713 = getelementptr i16, ptr %27, i64 %706
  %714 = fpext float %465 to double
  br label %790

715:                                              ; preds = %808, %680
  %716 = phi double [ 0.000000e+00, %680 ], [ %841, %808 ]
  %717 = phi double [ 0.000000e+00, %680 ], [ %840, %808 ]
  store double %717, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %148, label %718, label %722

718:                                              ; preds = %715
  %719 = load double, ptr %151, align 8, !tbaa !25
  %720 = load double, ptr %70, align 8, !tbaa !25
  %721 = fadd double %719, %720
  store double %721, ptr %70, align 8, !tbaa !25
  br label %722

722:                                              ; preds = %718, %715
  tail call void @llvm.nvvm.barrier0()
  br i1 %152, label %723, label %727

723:                                              ; preds = %722
  %724 = load double, ptr %155, align 8, !tbaa !25
  %725 = load double, ptr %70, align 8, !tbaa !25
  %726 = fadd double %724, %725
  store double %726, ptr %70, align 8, !tbaa !25
  br label %727

727:                                              ; preds = %723, %722
  tail call void @llvm.nvvm.barrier0()
  br i1 %156, label %728, label %732

728:                                              ; preds = %727
  %729 = load double, ptr %159, align 8, !tbaa !25
  %730 = load double, ptr %70, align 8, !tbaa !25
  %731 = fadd double %729, %730
  store double %731, ptr %70, align 8, !tbaa !25
  br label %732

732:                                              ; preds = %728, %727
  tail call void @llvm.nvvm.barrier0()
  br i1 %160, label %733, label %737

733:                                              ; preds = %732
  %734 = load double, ptr %163, align 8, !tbaa !25
  %735 = load double, ptr %70, align 8, !tbaa !25
  %736 = fadd double %734, %735
  store double %736, ptr %70, align 8, !tbaa !25
  br label %737

737:                                              ; preds = %733, %732
  tail call void @llvm.nvvm.barrier0()
  br i1 %164, label %738, label %742

738:                                              ; preds = %737
  %739 = load double, ptr %167, align 8, !tbaa !25
  %740 = load double, ptr %70, align 8, !tbaa !25
  %741 = fadd double %739, %740
  store double %741, ptr %70, align 8, !tbaa !25
  br label %742

742:                                              ; preds = %738, %737
  tail call void @llvm.nvvm.barrier0()
  br i1 %168, label %743, label %747

743:                                              ; preds = %742
  %744 = load double, ptr %171, align 8, !tbaa !25
  %745 = load double, ptr %70, align 8, !tbaa !25
  %746 = fadd double %744, %745
  store double %746, ptr %70, align 8, !tbaa !25
  br label %747

747:                                              ; preds = %743, %742
  tail call void @llvm.nvvm.barrier0()
  br i1 %172, label %748, label %752

748:                                              ; preds = %747
  %749 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %750 = load double, ptr %70, align 8, !tbaa !25
  %751 = fadd double %749, %750
  store double %751, ptr %70, align 8, !tbaa !25
  br label %752

752:                                              ; preds = %748, %747
  tail call void @llvm.nvvm.barrier0()
  %753 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  store double %716, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %148, label %754, label %758

754:                                              ; preds = %752
  %755 = load double, ptr %175, align 8, !tbaa !25
  %756 = load double, ptr %70, align 8, !tbaa !25
  %757 = fadd double %755, %756
  store double %757, ptr %70, align 8, !tbaa !25
  br label %758

758:                                              ; preds = %754, %752
  tail call void @llvm.nvvm.barrier0()
  br i1 %152, label %759, label %763

759:                                              ; preds = %758
  %760 = load double, ptr %178, align 8, !tbaa !25
  %761 = load double, ptr %70, align 8, !tbaa !25
  %762 = fadd double %760, %761
  store double %762, ptr %70, align 8, !tbaa !25
  br label %763

763:                                              ; preds = %759, %758
  tail call void @llvm.nvvm.barrier0()
  br i1 %156, label %764, label %768

764:                                              ; preds = %763
  %765 = load double, ptr %181, align 8, !tbaa !25
  %766 = load double, ptr %70, align 8, !tbaa !25
  %767 = fadd double %765, %766
  store double %767, ptr %70, align 8, !tbaa !25
  br label %768

768:                                              ; preds = %764, %763
  tail call void @llvm.nvvm.barrier0()
  br i1 %160, label %769, label %773

769:                                              ; preds = %768
  %770 = load double, ptr %184, align 8, !tbaa !25
  %771 = load double, ptr %70, align 8, !tbaa !25
  %772 = fadd double %770, %771
  store double %772, ptr %70, align 8, !tbaa !25
  br label %773

773:                                              ; preds = %769, %768
  tail call void @llvm.nvvm.barrier0()
  br i1 %164, label %774, label %778

774:                                              ; preds = %773
  %775 = load double, ptr %187, align 8, !tbaa !25
  %776 = load double, ptr %70, align 8, !tbaa !25
  %777 = fadd double %775, %776
  store double %777, ptr %70, align 8, !tbaa !25
  br label %778

778:                                              ; preds = %774, %773
  tail call void @llvm.nvvm.barrier0()
  br i1 %168, label %779, label %783

779:                                              ; preds = %778
  %780 = load double, ptr %190, align 8, !tbaa !25
  %781 = load double, ptr %70, align 8, !tbaa !25
  %782 = fadd double %780, %781
  store double %782, ptr %70, align 8, !tbaa !25
  br label %783

783:                                              ; preds = %779, %778
  tail call void @llvm.nvvm.barrier0()
  br i1 %172, label %784, label %788

784:                                              ; preds = %783
  %785 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %786 = load double, ptr %70, align 8, !tbaa !25
  %787 = fadd double %785, %786
  store double %787, ptr %70, align 8, !tbaa !25
  br label %788

788:                                              ; preds = %784, %783
  tail call void @llvm.nvvm.barrier0()
  %789 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ35nvk_cudnn_batchnorm_training_f16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %79, label %844, label %896

790:                                              ; preds = %681, %808
  %791 = phi double [ 0.000000e+00, %681 ], [ %840, %808 ]
  %792 = phi double [ 0.000000e+00, %681 ], [ %841, %808 ]
  %793 = phi i64 [ %61, %681 ], [ %842, %808 ]
  br i1 %683, label %808, label %794

794:                                              ; preds = %790
  %795 = freeze i64 %793
  %796 = freeze i64 %685
  %797 = udiv i64 %795, %796
  %798 = mul i64 %797, %796
  %799 = sub i64 %795, %798
  %800 = freeze i64 %687
  %801 = udiv i64 %797, %800
  %802 = mul i64 %801, %800
  %803 = sub i64 %797, %802
  %804 = freeze i64 %689
  %805 = udiv i64 %801, %804
  %806 = mul i64 %805, %804
  %807 = sub i64 %801, %806
  br label %808

808:                                              ; preds = %790, %794
  %809 = phi i64 [ %803, %794 ], [ %215, %790 ]
  %810 = phi i64 [ %807, %794 ], [ %216, %790 ]
  %811 = phi i64 [ %805, %794 ], [ %793, %790 ]
  %812 = phi i64 [ %799, %794 ], [ %214, %790 ]
  %813 = mul i64 %811, %691
  %814 = mul i64 %810, %696
  %815 = mul i64 %809, %698
  %816 = mul i64 %812, %700
  %817 = getelementptr i16, ptr %701, i64 %813
  %818 = getelementptr i16, ptr %817, i64 %814
  %819 = getelementptr i16, ptr %818, i64 %815
  %820 = getelementptr i16, ptr %819, i64 %816
  %821 = load i16, ptr %820, align 2, !tbaa !47
  %822 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %821) #4, !srcloc !49
  %823 = mul i64 %811, %703
  %824 = mul i64 %810, %708
  %825 = mul i64 %809, %710
  %826 = mul i64 %812, %712
  %827 = getelementptr i16, ptr %713, i64 %823
  %828 = getelementptr i16, ptr %827, i64 %824
  %829 = getelementptr i16, ptr %828, i64 %825
  %830 = getelementptr i16, ptr %829, i64 %826
  %831 = load i16, ptr %830, align 2, !tbaa !47
  %832 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %831) #4, !srcloc !49
  %833 = fpext float %832 to double
  %834 = fsub double %833, %464
  %835 = fmul double %834, %714
  %836 = fptrunc double %835 to float
  %837 = fpext float %822 to double
  %838 = fpext float %836 to double
  %839 = fmul double %837, %838
  %840 = fadd double %791, %839
  %841 = fadd double %792, %837
  %842 = add i64 %793, %69
  %843 = icmp ult i64 %842, %25
  br i1 %843, label %790, label %715, !llvm.loop !54

844:                                              ; preds = %788
  %845 = load i32, ptr %55, align 8, !tbaa !7
  %846 = zext i32 %845 to i64
  %847 = mul i64 %217, %846
  %848 = load i32, ptr %80, align 4, !tbaa !7
  %849 = zext i32 %848 to i64
  %850 = mul i64 %217, %849
  %851 = getelementptr float, ptr %39, i64 %232
  %852 = getelementptr float, ptr %851, i64 %847
  %853 = load i64, ptr %81, align 8, !tbaa !42
  %854 = inttoptr i64 %853 to ptr
  %855 = getelementptr float, ptr %854, i64 %232
  %856 = getelementptr float, ptr %855, i64 %850
  %857 = fptrunc double %753 to float
  %858 = load float, ptr %82, align 8, !tbaa !43
  %859 = load float, ptr %83, align 4, !tbaa !44
  %860 = fcmp oeq float %859, 0.000000e+00
  br i1 %860, label %864, label %861

861:                                              ; preds = %844
  %862 = load float, ptr %852, align 4, !tbaa !24
  %863 = fmul float %859, %862
  br label %864

864:                                              ; preds = %844, %861
  %865 = phi float [ %863, %861 ], [ 0.000000e+00, %844 ]
  %866 = fmul float %858, %857
  %867 = fadd float %866, %865
  store float %867, ptr %852, align 4, !tbaa !24
  %868 = fptrunc double %789 to float
  %869 = load float, ptr %82, align 8, !tbaa !43
  %870 = load float, ptr %83, align 4, !tbaa !44
  %871 = fcmp oeq float %870, 0.000000e+00
  br i1 %871, label %875, label %872

872:                                              ; preds = %864
  %873 = load float, ptr %856, align 4, !tbaa !24
  %874 = fmul float %870, %873
  br label %875

875:                                              ; preds = %864, %872
  %876 = phi float [ %874, %872 ], [ 0.000000e+00, %864 ]
  %877 = fmul float %869, %868
  %878 = fadd float %877, %876
  store float %878, ptr %856, align 4, !tbaa !24
  %879 = tail call float @llvm.fabs.f32(float %857)
  %880 = fcmp oeq float %879, 0x7FF0000000000000
  %881 = tail call float @llvm.fabs.f32(float %868)
  %882 = fcmp oeq float %881, 0x7FF0000000000000
  %883 = select i1 %880, i1 true, i1 %882
  br i1 %883, label %891, label %884

884:                                              ; preds = %875
  %885 = load float, ptr %852, align 4, !tbaa !24
  %886 = tail call float @llvm.fabs.f32(float %885)
  %887 = fcmp oeq float %886, 0x7FF0000000000000
  %888 = tail call float @llvm.fabs.f32(float %878)
  %889 = fcmp oeq float %888, 0x7FF0000000000000
  %890 = select i1 %887, i1 true, i1 %889
  br i1 %890, label %891, label %896

891:                                              ; preds = %884, %875
  %892 = load i64, ptr %73, align 8, !tbaa !31
  %893 = icmp eq i64 %892, 0
  br i1 %893, label %896, label %894

894:                                              ; preds = %891
  %895 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %892, i32 1007) #5, !srcloc !32
  br label %896

896:                                              ; preds = %894, %891, %884, %788
  %897 = fdiv double %753, %71
  %898 = fdiv double %789, %71
  br i1 %62, label %899, label %1038

899:                                              ; preds = %896
  %900 = fpext float %465 to double
  %901 = getelementptr inbounds float, ptr %36, i64 %236
  br label %902

902:                                              ; preds = %899, %1035
  %903 = phi i64 [ %61, %899 ], [ %1036, %1035 ]
  %904 = load i32, ptr %17, align 8, !tbaa !11
  %905 = icmp eq i32 %904, 0
  br i1 %905, label %926, label %906

906:                                              ; preds = %902
  %907 = load i32, ptr %10, align 8, !tbaa !7
  %908 = zext i32 %907 to i64
  %909 = freeze i64 %903
  %910 = freeze i64 %908
  %911 = udiv i64 %909, %910
  %912 = mul i64 %911, %910
  %913 = sub i64 %909, %912
  %914 = load i32, ptr %6, align 4, !tbaa !7
  %915 = zext i32 %914 to i64
  %916 = freeze i64 %915
  %917 = udiv i64 %911, %916
  %918 = mul i64 %917, %916
  %919 = sub i64 %911, %918
  %920 = load i32, ptr %3, align 8, !tbaa !7
  %921 = zext i32 %920 to i64
  %922 = freeze i64 %921
  %923 = udiv i64 %917, %922
  %924 = mul i64 %923, %922
  %925 = sub i64 %917, %924
  br label %926

926:                                              ; preds = %902, %906
  %927 = phi i64 [ %919, %906 ], [ %215, %902 ]
  %928 = phi i64 [ %925, %906 ], [ %216, %902 ]
  %929 = phi i64 [ %923, %906 ], [ %903, %902 ]
  %930 = phi i64 [ %913, %906 ], [ %214, %902 ]
  %931 = load i32, ptr %63, align 4, !tbaa !7
  %932 = zext i32 %931 to i64
  %933 = mul i64 %929, %932
  %934 = load i32, ptr %64, align 8, !tbaa !7
  %935 = zext i32 %934 to i64
  %936 = mul i64 %217, %935
  %937 = load i32, ptr %65, align 4, !tbaa !7
  %938 = zext i32 %937 to i64
  %939 = mul i64 %928, %938
  %940 = load i32, ptr %66, align 8, !tbaa !7
  %941 = zext i32 %940 to i64
  %942 = mul i64 %927, %941
  %943 = load i32, ptr %67, align 4, !tbaa !7
  %944 = zext i32 %943 to i64
  %945 = mul i64 %930, %944
  %946 = getelementptr i16, ptr %27, i64 %933
  %947 = getelementptr i16, ptr %946, i64 %936
  %948 = getelementptr i16, ptr %947, i64 %939
  %949 = getelementptr i16, ptr %948, i64 %942
  %950 = getelementptr i16, ptr %949, i64 %945
  %951 = load i16, ptr %950, align 2, !tbaa !47
  %952 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %951) #4, !srcloc !49
  %953 = fpext float %952 to double
  %954 = fsub double %953, %464
  %955 = fmul double %954, %900
  %956 = fptrunc double %955 to float
  %957 = load i32, ptr %74, align 8, !tbaa !7
  %958 = zext i32 %957 to i64
  %959 = mul i64 %929, %958
  %960 = load i32, ptr %75, align 4, !tbaa !7
  %961 = zext i32 %960 to i64
  %962 = mul i64 %217, %961
  %963 = load i32, ptr %76, align 8, !tbaa !7
  %964 = zext i32 %963 to i64
  %965 = mul i64 %928, %964
  %966 = load i32, ptr %77, align 4, !tbaa !7
  %967 = zext i32 %966 to i64
  %968 = mul i64 %927, %967
  %969 = load i32, ptr %78, align 8, !tbaa !7
  %970 = zext i32 %969 to i64
  %971 = mul i64 %930, %970
  %972 = getelementptr i16, ptr %30, i64 %959
  %973 = getelementptr i16, ptr %972, i64 %962
  %974 = getelementptr i16, ptr %973, i64 %965
  %975 = getelementptr i16, ptr %974, i64 %968
  %976 = getelementptr i16, ptr %975, i64 %971
  %977 = load i16, ptr %976, align 2, !tbaa !47
  %978 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %977) #4, !srcloc !49
  %979 = fpext float %978 to double
  %980 = fsub double %979, %898
  %981 = fpext float %956 to double
  %982 = fmul double %897, %981
  %983 = fsub double %980, %982
  %984 = load float, ptr %901, align 4, !tbaa !24
  %985 = fpext float %984 to double
  %986 = fmul double %900, %985
  %987 = fmul double %986, %983
  %988 = fptrunc double %987 to float
  %989 = load i32, ptr %84, align 4, !tbaa !7
  %990 = zext i32 %989 to i64
  %991 = mul i64 %929, %990
  %992 = load i32, ptr %85, align 8, !tbaa !7
  %993 = zext i32 %992 to i64
  %994 = mul i64 %217, %993
  %995 = load i32, ptr %86, align 4, !tbaa !7
  %996 = zext i32 %995 to i64
  %997 = mul i64 %928, %996
  %998 = load i32, ptr %87, align 8, !tbaa !7
  %999 = zext i32 %998 to i64
  %1000 = mul i64 %927, %999
  %1001 = load i32, ptr %88, align 4, !tbaa !7
  %1002 = zext i32 %1001 to i64
  %1003 = mul i64 %930, %1002
  %1004 = getelementptr i16, ptr %33, i64 %991
  %1005 = getelementptr i16, ptr %1004, i64 %994
  %1006 = getelementptr i16, ptr %1005, i64 %997
  %1007 = getelementptr i16, ptr %1006, i64 %1000
  %1008 = getelementptr i16, ptr %1007, i64 %1003
  %1009 = load float, ptr %89, align 8, !tbaa !38
  %1010 = load float, ptr %90, align 4, !tbaa !39
  %1011 = fcmp oeq float %1010, 0.000000e+00
  br i1 %1011, label %1016, label %1012

1012:                                             ; preds = %926
  %1013 = load i16, ptr %1008, align 2, !tbaa !47
  %1014 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %1013) #4, !srcloc !49
  %1015 = fmul float %1010, %1014
  br label %1016

1016:                                             ; preds = %926, %1012
  %1017 = phi float [ %1015, %1012 ], [ 0.000000e+00, %926 ]
  %1018 = fmul float %1009, %988
  %1019 = fadd float %1018, %1017
  %1020 = tail call i16 asm "cvt.rn.f16.f32 $0, $1;", "=h,f"(float %1019) #4, !srcloc !52
  store i16 %1020, ptr %1008, align 2, !tbaa !47
  %1021 = tail call float @llvm.fabs.f32(float %956)
  %1022 = fcmp oeq float %1021, 0x7FF0000000000000
  %1023 = tail call float @llvm.fabs.f32(float %988)
  %1024 = fcmp oeq float %1023, 0x7FF0000000000000
  %1025 = select i1 %1022, i1 true, i1 %1024
  br i1 %1025, label %1030, label %1026

1026:                                             ; preds = %1016
  %1027 = tail call noundef float asm "cvt.f32.f16 $0, $1;", "=f,h"(i16 %1020) #4, !srcloc !49
  %1028 = tail call float @llvm.fabs.f32(float %1027)
  %1029 = fcmp oeq float %1028, 0x7FF0000000000000
  br i1 %1029, label %1030, label %1035

1030:                                             ; preds = %1026, %1016
  %1031 = load i64, ptr %73, align 8, !tbaa !31
  %1032 = icmp eq i64 %1031, 0
  br i1 %1032, label %1035, label %1033

1033:                                             ; preds = %1030
  %1034 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %1031, i32 1007) #5, !srcloc !32
  br label %1035

1035:                                             ; preds = %1033, %1030, %1026
  %1036 = add i64 %903, %69
  %1037 = icmp ult i64 %1036, %25
  br i1 %1037, label %902, label %1038, !llvm.loop !55

1038:                                             ; preds = %1035, %677, %896, %566
  %1039 = add i64 %192, %104
  %1040 = icmp ult i64 %1039, %21
  br i1 %1040, label %191, label %1041, !llvm.loop !56

1041:                                             ; preds = %1038, %1
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_batchnorm_training_bf16_v1(ptr noundef readonly byval(%struct.nvk_cudnn_bn_training_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 96
  %3 = getelementptr inbounds i8, ptr %0, i64 104
  %4 = load i32, ptr %3, align 8, !tbaa !7
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds i8, ptr %0, i64 108
  %7 = load i32, ptr %6, align 4, !tbaa !7
  %8 = zext i32 %7 to i64
  %9 = mul nuw i64 %8, %5
  %10 = getelementptr inbounds i8, ptr %0, i64 112
  %11 = load i32, ptr %10, align 8, !tbaa !7
  %12 = zext i32 %11 to i64
  %13 = mul i64 %9, %12
  %14 = getelementptr inbounds i8, ptr %0, i64 100
  %15 = load i32, ptr %14, align 4, !tbaa !7
  %16 = zext i32 %15 to i64
  %17 = getelementptr inbounds i8, ptr %0, i64 264
  %18 = load i32, ptr %17, align 8, !tbaa !11
  %19 = icmp eq i32 %18, 0
  %20 = select i1 %19, i64 %13, i64 1
  %21 = mul i64 %20, %16
  %22 = load i32, ptr %2, align 8, !tbaa !7
  %23 = zext i32 %22 to i64
  %24 = select i1 %19, i64 1, i64 %13
  %25 = mul i64 %24, %23
  %26 = load i64, ptr %0, align 8, !tbaa !16
  %27 = inttoptr i64 %26 to ptr
  %28 = getelementptr inbounds i8, ptr %0, i64 8
  %29 = load i64, ptr %28, align 8, !tbaa !17
  %30 = inttoptr i64 %29 to ptr
  %31 = getelementptr inbounds i8, ptr %0, i64 16
  %32 = load i64, ptr %31, align 8, !tbaa !18
  %33 = inttoptr i64 %32 to ptr
  %34 = getelementptr inbounds i8, ptr %0, i64 24
  %35 = load i64, ptr %34, align 8, !tbaa !19
  %36 = inttoptr i64 %35 to ptr
  %37 = getelementptr inbounds i8, ptr %0, i64 32
  %38 = load i64, ptr %37, align 8, !tbaa !20
  %39 = inttoptr i64 %38 to ptr
  %40 = getelementptr inbounds i8, ptr %0, i64 64
  %41 = load i64, ptr %40, align 8, !tbaa !21
  %42 = inttoptr i64 %41 to ptr
  %43 = getelementptr inbounds i8, ptr %0, i64 72
  %44 = load i64, ptr %43, align 8, !tbaa !22
  %45 = inttoptr i64 %44 to ptr
  %46 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %47 = zext nneg i32 %46 to i64
  %48 = icmp ugt i64 %21, %47
  br i1 %48, label %49, label %1073

49:                                               ; preds = %1
  %50 = getelementptr inbounds i8, ptr %0, i64 180
  %51 = getelementptr inbounds i8, ptr %0, i64 184
  %52 = getelementptr inbounds i8, ptr %0, i64 188
  %53 = getelementptr inbounds i8, ptr %0, i64 192
  %54 = getelementptr inbounds i8, ptr %0, i64 196
  %55 = getelementptr inbounds i8, ptr %0, i64 200
  %56 = getelementptr inbounds i8, ptr %0, i64 204
  %57 = getelementptr inbounds i8, ptr %0, i64 208
  %58 = getelementptr inbounds i8, ptr %0, i64 268
  %59 = icmp ne i64 %41, 0
  %60 = tail call range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %61 = zext nneg i32 %60 to i64
  %62 = icmp ugt i64 %25, %61
  %63 = getelementptr inbounds i8, ptr %0, i64 116
  %64 = getelementptr inbounds i8, ptr %0, i64 120
  %65 = getelementptr inbounds i8, ptr %0, i64 124
  %66 = getelementptr inbounds i8, ptr %0, i64 128
  %67 = getelementptr inbounds i8, ptr %0, i64 132
  %68 = tail call range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %69 = zext nneg i32 %68 to i64
  %70 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %61
  %71 = uitofp i64 %25 to double
  %72 = getelementptr inbounds i8, ptr %0, i64 232
  %73 = getelementptr inbounds i8, ptr %0, i64 272
  %74 = getelementptr inbounds i8, ptr %0, i64 136
  %75 = getelementptr inbounds i8, ptr %0, i64 140
  %76 = getelementptr inbounds i8, ptr %0, i64 144
  %77 = getelementptr inbounds i8, ptr %0, i64 148
  %78 = getelementptr inbounds i8, ptr %0, i64 152
  %79 = icmp eq i32 %60, 0
  %80 = getelementptr inbounds i8, ptr %0, i64 212
  %81 = getelementptr inbounds i8, ptr %0, i64 40
  %82 = getelementptr inbounds i8, ptr %0, i64 256
  %83 = getelementptr inbounds i8, ptr %0, i64 260
  %84 = getelementptr inbounds i8, ptr %0, i64 156
  %85 = getelementptr inbounds i8, ptr %0, i64 160
  %86 = getelementptr inbounds i8, ptr %0, i64 164
  %87 = getelementptr inbounds i8, ptr %0, i64 168
  %88 = getelementptr inbounds i8, ptr %0, i64 172
  %89 = getelementptr inbounds i8, ptr %0, i64 248
  %90 = getelementptr inbounds i8, ptr %0, i64 252
  %91 = icmp eq i64 %44, 0
  %92 = getelementptr inbounds i8, ptr %0, i64 48
  %93 = icmp ugt i64 %25, 1
  %94 = add i64 %25, -1
  %95 = uitofp i64 %94 to double
  %96 = getelementptr inbounds i8, ptr %0, i64 220
  %97 = getelementptr inbounds i8, ptr %0, i64 56
  %98 = getelementptr inbounds i8, ptr %0, i64 224
  %99 = getelementptr inbounds i8, ptr %0, i64 80
  %100 = getelementptr inbounds i8, ptr %0, i64 88
  %101 = getelementptr inbounds i8, ptr %0, i64 216
  %102 = getelementptr inbounds i8, ptr %0, i64 240
  %103 = tail call range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %104 = zext nneg i32 %103 to i64
  %105 = icmp ult i32 %60, 64
  %106 = or disjoint i32 %60, 64
  %107 = zext nneg i32 %106 to i64
  %108 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %107
  %109 = icmp ult i32 %60, 32
  %110 = or disjoint i32 %60, 32
  %111 = zext nneg i32 %110 to i64
  %112 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %111
  %113 = icmp ult i32 %60, 16
  %114 = or disjoint i32 %60, 16
  %115 = zext nneg i32 %114 to i64
  %116 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %115
  %117 = icmp ult i32 %60, 8
  %118 = or disjoint i32 %60, 8
  %119 = zext nneg i32 %118 to i64
  %120 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %119
  %121 = icmp ult i32 %60, 4
  %122 = or disjoint i32 %60, 4
  %123 = zext nneg i32 %122 to i64
  %124 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %123
  %125 = icmp ult i32 %60, 2
  %126 = or disjoint i32 %60, 2
  %127 = zext nneg i32 %126 to i64
  %128 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %127
  %129 = icmp eq i32 %60, 0
  %130 = or disjoint i32 %60, 64
  %131 = zext nneg i32 %130 to i64
  %132 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %131
  %133 = or disjoint i32 %60, 32
  %134 = zext nneg i32 %133 to i64
  %135 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %134
  %136 = or disjoint i32 %60, 16
  %137 = zext nneg i32 %136 to i64
  %138 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %137
  %139 = or disjoint i32 %60, 8
  %140 = zext nneg i32 %139 to i64
  %141 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %140
  %142 = or disjoint i32 %60, 4
  %143 = zext nneg i32 %142 to i64
  %144 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %143
  %145 = or disjoint i32 %60, 2
  %146 = zext nneg i32 %145 to i64
  %147 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %146
  %148 = icmp ult i32 %60, 64
  %149 = or disjoint i32 %60, 64
  %150 = zext nneg i32 %149 to i64
  %151 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %150
  %152 = icmp ult i32 %60, 32
  %153 = or disjoint i32 %60, 32
  %154 = zext nneg i32 %153 to i64
  %155 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %154
  %156 = icmp ult i32 %60, 16
  %157 = or disjoint i32 %60, 16
  %158 = zext nneg i32 %157 to i64
  %159 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %158
  %160 = icmp ult i32 %60, 8
  %161 = or disjoint i32 %60, 8
  %162 = zext nneg i32 %161 to i64
  %163 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %162
  %164 = icmp ult i32 %60, 4
  %165 = or disjoint i32 %60, 4
  %166 = zext nneg i32 %165 to i64
  %167 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %166
  %168 = icmp ult i32 %60, 2
  %169 = or disjoint i32 %60, 2
  %170 = zext nneg i32 %169 to i64
  %171 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %170
  %172 = icmp eq i32 %60, 0
  %173 = or disjoint i32 %60, 64
  %174 = zext nneg i32 %173 to i64
  %175 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %174
  %176 = or disjoint i32 %60, 32
  %177 = zext nneg i32 %176 to i64
  %178 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %177
  %179 = or disjoint i32 %60, 16
  %180 = zext nneg i32 %179 to i64
  %181 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %180
  %182 = or disjoint i32 %60, 8
  %183 = zext nneg i32 %182 to i64
  %184 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %183
  %185 = or disjoint i32 %60, 4
  %186 = zext nneg i32 %185 to i64
  %187 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %186
  %188 = or disjoint i32 %60, 2
  %189 = zext nneg i32 %188 to i64
  %190 = getelementptr inbounds double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 %189
  br label %191

191:                                              ; preds = %49, %1070
  %192 = phi i64 [ %47, %49 ], [ %1071, %1070 ]
  %193 = load i32, ptr %17, align 8, !tbaa !11
  %194 = icmp eq i32 %193, 0
  br i1 %194, label %195, label %213

195:                                              ; preds = %191
  %196 = freeze i64 %192
  %197 = freeze i64 %13
  %198 = udiv i64 %196, %197
  %199 = mul i64 %198, %197
  %200 = sub i64 %196, %199
  %201 = load i32, ptr %10, align 8, !tbaa !7
  %202 = zext i32 %201 to i64
  %203 = freeze i64 %202
  %204 = udiv i64 %200, %203
  %205 = mul i64 %204, %203
  %206 = sub i64 %200, %205
  %207 = load i32, ptr %6, align 4, !tbaa !7
  %208 = zext i32 %207 to i64
  %209 = freeze i64 %208
  %210 = udiv i64 %204, %209
  %211 = mul i64 %210, %209
  %212 = sub i64 %204, %211
  br label %213

213:                                              ; preds = %195, %191
  %214 = phi i64 [ 0, %191 ], [ %206, %195 ]
  %215 = phi i64 [ 0, %191 ], [ %212, %195 ]
  %216 = phi i64 [ 0, %191 ], [ %210, %195 ]
  %217 = phi i64 [ %192, %191 ], [ %198, %195 ]
  %218 = load i32, ptr %50, align 4, !tbaa !7
  %219 = zext i32 %218 to i64
  %220 = mul i64 %217, %219
  %221 = load i32, ptr %51, align 8, !tbaa !7
  %222 = zext i32 %221 to i64
  %223 = mul i64 %216, %222
  %224 = add i64 %223, %220
  %225 = load i32, ptr %52, align 4, !tbaa !7
  %226 = zext i32 %225 to i64
  %227 = mul nuw i64 %215, %226
  %228 = add i64 %224, %227
  %229 = load i32, ptr %53, align 8, !tbaa !7
  %230 = zext i32 %229 to i64
  %231 = mul nuw i64 %214, %230
  %232 = add i64 %228, %231
  %233 = load i32, ptr %54, align 4, !tbaa !7
  %234 = zext i32 %233 to i64
  %235 = mul i64 %217, %234
  %236 = add i64 %232, %235
  %237 = load i32, ptr %55, align 8, !tbaa !7
  %238 = zext i32 %237 to i64
  %239 = mul i64 %217, %238
  %240 = load i32, ptr %56, align 4, !tbaa !7
  %241 = zext i32 %240 to i64
  %242 = mul i64 %217, %241
  %243 = add i64 %242, %232
  %244 = load i32, ptr %57, align 8, !tbaa !7
  %245 = zext i32 %244 to i64
  %246 = mul i64 %217, %245
  %247 = add i64 %246, %232
  %248 = load i32, ptr %58, align 4, !tbaa !23
  %249 = icmp ne i32 %248, 0
  %250 = select i1 %249, i1 %59, i1 false
  br i1 %250, label %251, label %257

251:                                              ; preds = %213
  %252 = getelementptr inbounds float, ptr %42, i64 %243
  %253 = load float, ptr %252, align 4, !tbaa !24
  %254 = fpext float %253 to double
  %255 = getelementptr inbounds float, ptr %45, i64 %247
  %256 = load float, ptr %255, align 4, !tbaa !24
  br label %466

257:                                              ; preds = %213
  br i1 %62, label %258, label %277

258:                                              ; preds = %257
  %259 = load i32, ptr %10, align 8
  %260 = zext i32 %259 to i64
  %261 = load i32, ptr %6, align 4
  %262 = zext i32 %261 to i64
  %263 = load i32, ptr %3, align 8
  %264 = zext i32 %263 to i64
  %265 = load i32, ptr %63, align 4, !tbaa !7
  %266 = zext i32 %265 to i64
  %267 = load i32, ptr %64, align 8, !tbaa !7
  %268 = zext i32 %267 to i64
  %269 = mul i64 %217, %268
  %270 = load i32, ptr %65, align 4, !tbaa !7
  %271 = zext i32 %270 to i64
  %272 = load i32, ptr %66, align 8, !tbaa !7
  %273 = zext i32 %272 to i64
  %274 = load i32, ptr %67, align 4, !tbaa !7
  %275 = zext i32 %274 to i64
  %276 = getelementptr %struct.Bfloat16, ptr %27, i64 %269
  br label %337

277:                                              ; preds = %354, %257
  %278 = phi double [ 0.000000e+00, %257 ], [ %372, %354 ]
  store double %278, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %105, label %279, label %283

279:                                              ; preds = %277
  %280 = load double, ptr %108, align 8, !tbaa !25
  %281 = load double, ptr %70, align 8, !tbaa !25
  %282 = fadd double %280, %281
  store double %282, ptr %70, align 8, !tbaa !25
  br label %283

283:                                              ; preds = %279, %277
  tail call void @llvm.nvvm.barrier0()
  br i1 %109, label %284, label %288

284:                                              ; preds = %283
  %285 = load double, ptr %112, align 8, !tbaa !25
  %286 = load double, ptr %70, align 8, !tbaa !25
  %287 = fadd double %285, %286
  store double %287, ptr %70, align 8, !tbaa !25
  br label %288

288:                                              ; preds = %284, %283
  tail call void @llvm.nvvm.barrier0()
  br i1 %113, label %289, label %293

289:                                              ; preds = %288
  %290 = load double, ptr %116, align 8, !tbaa !25
  %291 = load double, ptr %70, align 8, !tbaa !25
  %292 = fadd double %290, %291
  store double %292, ptr %70, align 8, !tbaa !25
  br label %293

293:                                              ; preds = %289, %288
  tail call void @llvm.nvvm.barrier0()
  br i1 %117, label %294, label %298

294:                                              ; preds = %293
  %295 = load double, ptr %120, align 8, !tbaa !25
  %296 = load double, ptr %70, align 8, !tbaa !25
  %297 = fadd double %295, %296
  store double %297, ptr %70, align 8, !tbaa !25
  br label %298

298:                                              ; preds = %294, %293
  tail call void @llvm.nvvm.barrier0()
  br i1 %121, label %299, label %303

299:                                              ; preds = %298
  %300 = load double, ptr %124, align 8, !tbaa !25
  %301 = load double, ptr %70, align 8, !tbaa !25
  %302 = fadd double %300, %301
  store double %302, ptr %70, align 8, !tbaa !25
  br label %303

303:                                              ; preds = %299, %298
  tail call void @llvm.nvvm.barrier0()
  br i1 %125, label %304, label %308

304:                                              ; preds = %303
  %305 = load double, ptr %128, align 8, !tbaa !25
  %306 = load double, ptr %70, align 8, !tbaa !25
  %307 = fadd double %305, %306
  store double %307, ptr %70, align 8, !tbaa !25
  br label %308

308:                                              ; preds = %304, %303
  tail call void @llvm.nvvm.barrier0()
  br i1 %129, label %309, label %313

309:                                              ; preds = %308
  %310 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %311 = load double, ptr %70, align 8, !tbaa !25
  %312 = fadd double %310, %311
  store double %312, ptr %70, align 8, !tbaa !25
  br label %313

313:                                              ; preds = %309, %308
  tail call void @llvm.nvvm.barrier0()
  %314 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  %315 = fdiv double %314, %71
  br i1 %62, label %316, label %375

316:                                              ; preds = %313
  %317 = load i32, ptr %17, align 8, !tbaa !11
  %318 = icmp eq i32 %317, 0
  %319 = load i32, ptr %10, align 8
  %320 = zext i32 %319 to i64
  %321 = load i32, ptr %6, align 4
  %322 = zext i32 %321 to i64
  %323 = load i32, ptr %3, align 8
  %324 = zext i32 %323 to i64
  %325 = load i32, ptr %63, align 4, !tbaa !7
  %326 = zext i32 %325 to i64
  %327 = load i32, ptr %64, align 8, !tbaa !7
  %328 = zext i32 %327 to i64
  %329 = mul i64 %217, %328
  %330 = load i32, ptr %65, align 4, !tbaa !7
  %331 = zext i32 %330 to i64
  %332 = load i32, ptr %66, align 8, !tbaa !7
  %333 = zext i32 %332 to i64
  %334 = load i32, ptr %67, align 4, !tbaa !7
  %335 = zext i32 %334 to i64
  %336 = getelementptr %struct.Bfloat16, ptr %27, i64 %329
  br label %421

337:                                              ; preds = %258, %354
  %338 = phi double [ 0.000000e+00, %258 ], [ %372, %354 ]
  %339 = phi i64 [ %61, %258 ], [ %373, %354 ]
  br i1 %194, label %354, label %340

340:                                              ; preds = %337
  %341 = freeze i64 %339
  %342 = freeze i64 %260
  %343 = udiv i64 %341, %342
  %344 = mul i64 %343, %342
  %345 = sub i64 %341, %344
  %346 = freeze i64 %262
  %347 = udiv i64 %343, %346
  %348 = mul i64 %347, %346
  %349 = sub i64 %343, %348
  %350 = freeze i64 %264
  %351 = udiv i64 %347, %350
  %352 = mul i64 %351, %350
  %353 = sub i64 %347, %352
  br label %354

354:                                              ; preds = %337, %340
  %355 = phi i64 [ %349, %340 ], [ %215, %337 ]
  %356 = phi i64 [ %353, %340 ], [ %216, %337 ]
  %357 = phi i64 [ %351, %340 ], [ %339, %337 ]
  %358 = phi i64 [ %345, %340 ], [ %214, %337 ]
  %359 = mul i64 %357, %266
  %360 = mul i64 %356, %271
  %361 = mul i64 %355, %273
  %362 = mul i64 %358, %275
  %363 = getelementptr %struct.Bfloat16, ptr %276, i64 %359
  %364 = getelementptr %struct.Bfloat16, ptr %363, i64 %360
  %365 = getelementptr %struct.Bfloat16, ptr %364, i64 %361
  %366 = getelementptr %struct.Bfloat16, ptr %365, i64 %362
  %367 = load i16, ptr %366, align 2, !tbaa !47
  %368 = zext i16 %367 to i32
  %369 = shl nuw i32 %368, 16
  %370 = bitcast i32 %369 to float
  %371 = fpext float %370 to double
  %372 = fadd double %338, %371
  %373 = add i64 %339, %69
  %374 = icmp ult i64 %373, %25
  br i1 %374, label %337, label %277, !llvm.loop !57

375:                                              ; preds = %438, %313
  %376 = phi double [ 0.000000e+00, %313 ], [ %458, %438 ]
  store double %376, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %105, label %377, label %381

377:                                              ; preds = %375
  %378 = load double, ptr %132, align 8, !tbaa !25
  %379 = load double, ptr %70, align 8, !tbaa !25
  %380 = fadd double %378, %379
  store double %380, ptr %70, align 8, !tbaa !25
  br label %381

381:                                              ; preds = %377, %375
  tail call void @llvm.nvvm.barrier0()
  br i1 %109, label %382, label %386

382:                                              ; preds = %381
  %383 = load double, ptr %135, align 8, !tbaa !25
  %384 = load double, ptr %70, align 8, !tbaa !25
  %385 = fadd double %383, %384
  store double %385, ptr %70, align 8, !tbaa !25
  br label %386

386:                                              ; preds = %382, %381
  tail call void @llvm.nvvm.barrier0()
  br i1 %113, label %387, label %391

387:                                              ; preds = %386
  %388 = load double, ptr %138, align 8, !tbaa !25
  %389 = load double, ptr %70, align 8, !tbaa !25
  %390 = fadd double %388, %389
  store double %390, ptr %70, align 8, !tbaa !25
  br label %391

391:                                              ; preds = %387, %386
  tail call void @llvm.nvvm.barrier0()
  br i1 %117, label %392, label %396

392:                                              ; preds = %391
  %393 = load double, ptr %141, align 8, !tbaa !25
  %394 = load double, ptr %70, align 8, !tbaa !25
  %395 = fadd double %393, %394
  store double %395, ptr %70, align 8, !tbaa !25
  br label %396

396:                                              ; preds = %392, %391
  tail call void @llvm.nvvm.barrier0()
  br i1 %121, label %397, label %401

397:                                              ; preds = %396
  %398 = load double, ptr %144, align 8, !tbaa !25
  %399 = load double, ptr %70, align 8, !tbaa !25
  %400 = fadd double %398, %399
  store double %400, ptr %70, align 8, !tbaa !25
  br label %401

401:                                              ; preds = %397, %396
  tail call void @llvm.nvvm.barrier0()
  br i1 %125, label %402, label %406

402:                                              ; preds = %401
  %403 = load double, ptr %147, align 8, !tbaa !25
  %404 = load double, ptr %70, align 8, !tbaa !25
  %405 = fadd double %403, %404
  store double %405, ptr %70, align 8, !tbaa !25
  br label %406

406:                                              ; preds = %402, %401
  tail call void @llvm.nvvm.barrier0()
  br i1 %129, label %407, label %411

407:                                              ; preds = %406
  %408 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %409 = load double, ptr %70, align 8, !tbaa !25
  %410 = fadd double %408, %409
  store double %410, ptr %70, align 8, !tbaa !25
  br label %411

411:                                              ; preds = %407, %406
  tail call void @llvm.nvvm.barrier0()
  %412 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  %413 = fdiv double %412, %71
  %414 = load double, ptr %72, align 8, !tbaa !28
  %415 = fadd double %413, %414
  %416 = tail call double asm "sqrt.rn.f64 $0, $1;", "=d,d"(double %415) #4, !srcloc !29
  %417 = fdiv double 1.000000e+00, %416
  %418 = fptrunc double %417 to float
  %419 = tail call float @llvm.fabs.f32(float %418)
  %420 = fcmp oeq float %419, 0x7FF0000000000000
  br i1 %420, label %461, label %466

421:                                              ; preds = %316, %438
  %422 = phi double [ 0.000000e+00, %316 ], [ %458, %438 ]
  %423 = phi i64 [ %61, %316 ], [ %459, %438 ]
  br i1 %318, label %438, label %424

424:                                              ; preds = %421
  %425 = freeze i64 %423
  %426 = freeze i64 %320
  %427 = udiv i64 %425, %426
  %428 = mul i64 %427, %426
  %429 = sub i64 %425, %428
  %430 = freeze i64 %322
  %431 = udiv i64 %427, %430
  %432 = mul i64 %431, %430
  %433 = sub i64 %427, %432
  %434 = freeze i64 %324
  %435 = udiv i64 %431, %434
  %436 = mul i64 %435, %434
  %437 = sub i64 %431, %436
  br label %438

438:                                              ; preds = %421, %424
  %439 = phi i64 [ %433, %424 ], [ %215, %421 ]
  %440 = phi i64 [ %437, %424 ], [ %216, %421 ]
  %441 = phi i64 [ %435, %424 ], [ %423, %421 ]
  %442 = phi i64 [ %429, %424 ], [ %214, %421 ]
  %443 = mul i64 %441, %326
  %444 = mul i64 %440, %331
  %445 = mul i64 %439, %333
  %446 = mul i64 %442, %335
  %447 = getelementptr %struct.Bfloat16, ptr %336, i64 %443
  %448 = getelementptr %struct.Bfloat16, ptr %447, i64 %444
  %449 = getelementptr %struct.Bfloat16, ptr %448, i64 %445
  %450 = getelementptr %struct.Bfloat16, ptr %449, i64 %446
  %451 = load i16, ptr %450, align 2, !tbaa !47
  %452 = zext i16 %451 to i32
  %453 = shl nuw i32 %452, 16
  %454 = bitcast i32 %453 to float
  %455 = fpext float %454 to double
  %456 = fsub double %455, %315
  %457 = fmul double %456, %456
  %458 = fadd double %422, %457
  %459 = add i64 %423, %69
  %460 = icmp ult i64 %459, %25
  br i1 %460, label %421, label %375, !llvm.loop !58

461:                                              ; preds = %411
  %462 = load i64, ptr %73, align 8, !tbaa !31
  %463 = icmp eq i64 %462, 0
  br i1 %463, label %466, label %464

464:                                              ; preds = %461
  %465 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %462, i32 1007) #5, !srcloc !32
  br label %466

466:                                              ; preds = %464, %461, %411, %251
  %467 = phi double [ 0.000000e+00, %251 ], [ %412, %411 ], [ %412, %461 ], [ %412, %464 ]
  %468 = phi double [ %254, %251 ], [ %315, %411 ], [ %315, %461 ], [ %315, %464 ]
  %469 = phi float [ %256, %251 ], [ %418, %411 ], [ %418, %461 ], [ %418, %464 ]
  %470 = load i32, ptr %58, align 4, !tbaa !23
  %471 = icmp eq i32 %470, 0
  br i1 %471, label %472, label %695

472:                                              ; preds = %466
  br i1 %79, label %473, label %570

473:                                              ; preds = %472
  br i1 %59, label %474, label %477

474:                                              ; preds = %473
  %475 = getelementptr inbounds float, ptr %42, i64 %243
  %476 = fptrunc double %468 to float
  store float %476, ptr %475, align 4, !tbaa !24
  br label %477

477:                                              ; preds = %474, %473
  br i1 %91, label %480, label %478

478:                                              ; preds = %477
  %479 = getelementptr inbounds float, ptr %45, i64 %247
  store float %469, ptr %479, align 4, !tbaa !24
  br label %480

480:                                              ; preds = %478, %477
  %481 = tail call float @llvm.fabs.f32(float %469)
  %482 = fcmp oeq float %481, 0x7FF0000000000000
  br i1 %482, label %483, label %488

483:                                              ; preds = %480
  %484 = load i64, ptr %73, align 8, !tbaa !31
  %485 = icmp eq i64 %484, 0
  br i1 %485, label %488, label %486

486:                                              ; preds = %483
  %487 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %484, i32 1007) #5, !srcloc !32
  br label %488

488:                                              ; preds = %486, %483, %480
  %489 = load i64, ptr %92, align 8, !tbaa !33
  %490 = icmp eq i64 %489, 0
  br i1 %490, label %570, label %491

491:                                              ; preds = %488
  %492 = fdiv double %467, %95
  %493 = select i1 %93, double %492, double 0.000000e+00
  %494 = inttoptr i64 %489 to ptr
  %495 = getelementptr inbounds float, ptr %494, i64 %232
  %496 = load i32, ptr %96, align 4, !tbaa !7
  %497 = zext i32 %496 to i64
  %498 = mul i64 %217, %497
  %499 = getelementptr inbounds float, ptr %495, i64 %498
  %500 = load i64, ptr %97, align 8, !tbaa !34
  %501 = inttoptr i64 %500 to ptr
  %502 = getelementptr inbounds float, ptr %501, i64 %232
  %503 = load i32, ptr %98, align 8, !tbaa !7
  %504 = zext i32 %503 to i64
  %505 = mul i64 %217, %504
  %506 = getelementptr inbounds float, ptr %502, i64 %505
  %507 = load i64, ptr %99, align 8, !tbaa !35
  %508 = icmp eq i64 %507, 0
  %509 = inttoptr i64 %507 to ptr
  %510 = getelementptr inbounds float, ptr %509, i64 %232
  %511 = load i32, ptr %80, align 4
  %512 = zext i32 %511 to i64
  %513 = mul i64 %217, %512
  %514 = getelementptr inbounds float, ptr %510, i64 %513
  %515 = select i1 %508, ptr %499, ptr %514
  %516 = load i64, ptr %100, align 8, !tbaa !36
  %517 = icmp eq i64 %516, 0
  %518 = inttoptr i64 %516 to ptr
  %519 = getelementptr inbounds float, ptr %518, i64 %232
  %520 = load i32, ptr %101, align 8
  %521 = zext i32 %520 to i64
  %522 = mul i64 %217, %521
  %523 = getelementptr inbounds float, ptr %519, i64 %522
  %524 = select i1 %517, ptr %506, ptr %523
  %525 = load double, ptr %102, align 8, !tbaa !37
  %526 = fcmp oeq double %525, 1.000000e+00
  br i1 %526, label %527, label %529

527:                                              ; preds = %491
  %528 = fptrunc double %468 to float
  br label %541

529:                                              ; preds = %491
  %530 = fcmp oeq double %525, 0.000000e+00
  br i1 %530, label %531, label %533

531:                                              ; preds = %529
  %532 = load float, ptr %515, align 4, !tbaa !24
  br label %541

533:                                              ; preds = %529
  %534 = fsub double 1.000000e+00, %525
  %535 = load float, ptr %515, align 4, !tbaa !24
  %536 = fpext float %535 to double
  %537 = fmul double %534, %536
  %538 = fmul double %468, %525
  %539 = fadd double %538, %537
  %540 = fptrunc double %539 to float
  br label %541

541:                                              ; preds = %527, %531, %533
  %542 = phi float [ %528, %527 ], [ %532, %531 ], [ %540, %533 ]
  store float %542, ptr %499, align 4, !tbaa !24
  br i1 %526, label %543, label %545

543:                                              ; preds = %541
  %544 = fptrunc double %493 to float
  br label %557

545:                                              ; preds = %541
  %546 = fcmp oeq double %525, 0.000000e+00
  br i1 %546, label %547, label %549

547:                                              ; preds = %545
  %548 = load float, ptr %524, align 4, !tbaa !24
  br label %557

549:                                              ; preds = %545
  %550 = fsub double 1.000000e+00, %525
  %551 = load float, ptr %524, align 4, !tbaa !24
  %552 = fpext float %551 to double
  %553 = fmul double %550, %552
  %554 = fmul double %493, %525
  %555 = fadd double %554, %553
  %556 = fptrunc double %555 to float
  br label %557

557:                                              ; preds = %543, %547, %549
  %558 = phi float [ %544, %543 ], [ %548, %547 ], [ %556, %549 ]
  store float %558, ptr %506, align 4, !tbaa !24
  %559 = load float, ptr %499, align 4, !tbaa !24
  %560 = tail call float @llvm.fabs.f32(float %559)
  %561 = fcmp oeq float %560, 0x7FF0000000000000
  %562 = tail call float @llvm.fabs.f32(float %558)
  %563 = fcmp oeq float %562, 0x7FF0000000000000
  %564 = select i1 %561, i1 true, i1 %563
  br i1 %564, label %565, label %570

565:                                              ; preds = %557
  %566 = load i64, ptr %73, align 8, !tbaa !31
  %567 = icmp eq i64 %566, 0
  br i1 %567, label %570, label %568

568:                                              ; preds = %565
  %569 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %566, i32 1007) #5, !srcloc !32
  br label %570

570:                                              ; preds = %557, %568, %565, %488, %472
  %571 = getelementptr float, ptr %39, i64 %232
  %572 = getelementptr float, ptr %571, i64 %239
  %573 = load float, ptr %572, align 4, !tbaa !24
  br i1 %62, label %574, label %1070

574:                                              ; preds = %570
  %575 = fpext float %469 to double
  %576 = getelementptr inbounds float, ptr %36, i64 %236
  br label %577

577:                                              ; preds = %574, %692
  %578 = phi i64 [ %61, %574 ], [ %693, %692 ]
  %579 = load i32, ptr %17, align 8, !tbaa !11
  %580 = icmp eq i32 %579, 0
  br i1 %580, label %601, label %581

581:                                              ; preds = %577
  %582 = load i32, ptr %10, align 8, !tbaa !7
  %583 = zext i32 %582 to i64
  %584 = freeze i64 %578
  %585 = freeze i64 %583
  %586 = udiv i64 %584, %585
  %587 = mul i64 %586, %585
  %588 = sub i64 %584, %587
  %589 = load i32, ptr %6, align 4, !tbaa !7
  %590 = zext i32 %589 to i64
  %591 = freeze i64 %590
  %592 = udiv i64 %586, %591
  %593 = mul i64 %592, %591
  %594 = sub i64 %586, %593
  %595 = load i32, ptr %3, align 8, !tbaa !7
  %596 = zext i32 %595 to i64
  %597 = freeze i64 %596
  %598 = udiv i64 %592, %597
  %599 = mul i64 %598, %597
  %600 = sub i64 %592, %599
  br label %601

601:                                              ; preds = %577, %581
  %602 = phi i64 [ %594, %581 ], [ %215, %577 ]
  %603 = phi i64 [ %600, %581 ], [ %216, %577 ]
  %604 = phi i64 [ %598, %581 ], [ %578, %577 ]
  %605 = phi i64 [ %588, %581 ], [ %214, %577 ]
  %606 = load i32, ptr %63, align 4, !tbaa !7
  %607 = zext i32 %606 to i64
  %608 = mul i64 %604, %607
  %609 = load i32, ptr %64, align 8, !tbaa !7
  %610 = zext i32 %609 to i64
  %611 = mul i64 %217, %610
  %612 = load i32, ptr %65, align 4, !tbaa !7
  %613 = zext i32 %612 to i64
  %614 = mul i64 %603, %613
  %615 = load i32, ptr %66, align 8, !tbaa !7
  %616 = zext i32 %615 to i64
  %617 = mul i64 %602, %616
  %618 = load i32, ptr %67, align 4, !tbaa !7
  %619 = zext i32 %618 to i64
  %620 = mul i64 %605, %619
  %621 = getelementptr %struct.Bfloat16, ptr %27, i64 %608
  %622 = getelementptr %struct.Bfloat16, ptr %621, i64 %611
  %623 = getelementptr %struct.Bfloat16, ptr %622, i64 %614
  %624 = getelementptr %struct.Bfloat16, ptr %623, i64 %617
  %625 = getelementptr %struct.Bfloat16, ptr %624, i64 %620
  %626 = load i16, ptr %625, align 2, !tbaa !47
  %627 = zext i16 %626 to i32
  %628 = shl nuw i32 %627, 16
  %629 = bitcast i32 %628 to float
  %630 = fpext float %629 to double
  %631 = fsub double %630, %468
  %632 = fmul double %631, %575
  %633 = fptrunc double %632 to float
  %634 = load float, ptr %576, align 4, !tbaa !24
  %635 = fmul float %634, %633
  %636 = fadd float %573, %635
  %637 = load i32, ptr %84, align 4, !tbaa !7
  %638 = zext i32 %637 to i64
  %639 = mul i64 %604, %638
  %640 = load i32, ptr %85, align 8, !tbaa !7
  %641 = zext i32 %640 to i64
  %642 = mul i64 %217, %641
  %643 = load i32, ptr %86, align 4, !tbaa !7
  %644 = zext i32 %643 to i64
  %645 = mul i64 %603, %644
  %646 = load i32, ptr %87, align 8, !tbaa !7
  %647 = zext i32 %646 to i64
  %648 = mul i64 %602, %647
  %649 = load i32, ptr %88, align 4, !tbaa !7
  %650 = zext i32 %649 to i64
  %651 = mul i64 %605, %650
  %652 = getelementptr %struct.Bfloat16, ptr %33, i64 %639
  %653 = getelementptr %struct.Bfloat16, ptr %652, i64 %642
  %654 = getelementptr %struct.Bfloat16, ptr %653, i64 %645
  %655 = getelementptr %struct.Bfloat16, ptr %654, i64 %648
  %656 = getelementptr %struct.Bfloat16, ptr %655, i64 %651
  %657 = load float, ptr %89, align 8, !tbaa !38
  %658 = load float, ptr %90, align 4, !tbaa !39
  %659 = fcmp oeq float %658, 0.000000e+00
  br i1 %659, label %666, label %660

660:                                              ; preds = %601
  %661 = load i16, ptr %656, align 2, !tbaa !47
  %662 = zext i16 %661 to i32
  %663 = shl nuw i32 %662, 16
  %664 = bitcast i32 %663 to float
  %665 = fmul float %658, %664
  br label %666

666:                                              ; preds = %601, %660
  %667 = phi float [ %665, %660 ], [ 0.000000e+00, %601 ]
  %668 = fmul float %657, %636
  %669 = fadd float %668, %667
  %670 = bitcast float %669 to i32
  %671 = add i32 %670, 32767
  %672 = lshr i32 %670, 16
  %673 = and i32 %672, 1
  %674 = add i32 %671, %673
  %675 = lshr i32 %674, 16
  %676 = trunc nuw i32 %675 to i16
  store i16 %676, ptr %656, align 2, !tbaa !59
  %677 = tail call float @llvm.fabs.f32(float %633)
  %678 = fcmp oeq float %677, 0x7FF0000000000000
  %679 = tail call float @llvm.fabs.f32(float %636)
  %680 = fcmp oeq float %679, 0x7FF0000000000000
  %681 = select i1 %678, i1 true, i1 %680
  br i1 %681, label %687, label %682

682:                                              ; preds = %666
  %683 = and i32 %674, -65536
  %684 = bitcast i32 %683 to float
  %685 = tail call float @llvm.fabs.f32(float %684)
  %686 = fcmp oeq float %685, 0x7FF0000000000000
  br i1 %686, label %687, label %692

687:                                              ; preds = %682, %666
  %688 = load i64, ptr %73, align 8, !tbaa !31
  %689 = icmp eq i64 %688, 0
  br i1 %689, label %692, label %690

690:                                              ; preds = %687
  %691 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %688, i32 1007) #5, !srcloc !32
  br label %692

692:                                              ; preds = %690, %687, %682
  %693 = add i64 %578, %69
  %694 = icmp ult i64 %693, %25
  br i1 %694, label %577, label %1070, !llvm.loop !61

695:                                              ; preds = %466
  br i1 %62, label %696, label %730

696:                                              ; preds = %695
  %697 = load i32, ptr %17, align 8, !tbaa !11
  %698 = icmp eq i32 %697, 0
  %699 = load i32, ptr %10, align 8
  %700 = zext i32 %699 to i64
  %701 = load i32, ptr %6, align 4
  %702 = zext i32 %701 to i64
  %703 = load i32, ptr %3, align 8
  %704 = zext i32 %703 to i64
  %705 = load i32, ptr %74, align 8, !tbaa !7
  %706 = zext i32 %705 to i64
  %707 = load i32, ptr %75, align 4, !tbaa !7
  %708 = zext i32 %707 to i64
  %709 = mul i64 %217, %708
  %710 = load i32, ptr %76, align 8, !tbaa !7
  %711 = zext i32 %710 to i64
  %712 = load i32, ptr %77, align 4, !tbaa !7
  %713 = zext i32 %712 to i64
  %714 = load i32, ptr %78, align 8, !tbaa !7
  %715 = zext i32 %714 to i64
  %716 = getelementptr %struct.Bfloat16, ptr %30, i64 %709
  %717 = load i32, ptr %63, align 4, !tbaa !7
  %718 = zext i32 %717 to i64
  %719 = load i32, ptr %64, align 8, !tbaa !7
  %720 = zext i32 %719 to i64
  %721 = mul i64 %217, %720
  %722 = load i32, ptr %65, align 4, !tbaa !7
  %723 = zext i32 %722 to i64
  %724 = load i32, ptr %66, align 8, !tbaa !7
  %725 = zext i32 %724 to i64
  %726 = load i32, ptr %67, align 4, !tbaa !7
  %727 = zext i32 %726 to i64
  %728 = getelementptr %struct.Bfloat16, ptr %27, i64 %721
  %729 = fpext float %469 to double
  br label %805

730:                                              ; preds = %823, %695
  %731 = phi double [ 0.000000e+00, %695 ], [ %860, %823 ]
  %732 = phi double [ 0.000000e+00, %695 ], [ %859, %823 ]
  store double %732, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %148, label %733, label %737

733:                                              ; preds = %730
  %734 = load double, ptr %151, align 8, !tbaa !25
  %735 = load double, ptr %70, align 8, !tbaa !25
  %736 = fadd double %734, %735
  store double %736, ptr %70, align 8, !tbaa !25
  br label %737

737:                                              ; preds = %733, %730
  tail call void @llvm.nvvm.barrier0()
  br i1 %152, label %738, label %742

738:                                              ; preds = %737
  %739 = load double, ptr %155, align 8, !tbaa !25
  %740 = load double, ptr %70, align 8, !tbaa !25
  %741 = fadd double %739, %740
  store double %741, ptr %70, align 8, !tbaa !25
  br label %742

742:                                              ; preds = %738, %737
  tail call void @llvm.nvvm.barrier0()
  br i1 %156, label %743, label %747

743:                                              ; preds = %742
  %744 = load double, ptr %159, align 8, !tbaa !25
  %745 = load double, ptr %70, align 8, !tbaa !25
  %746 = fadd double %744, %745
  store double %746, ptr %70, align 8, !tbaa !25
  br label %747

747:                                              ; preds = %743, %742
  tail call void @llvm.nvvm.barrier0()
  br i1 %160, label %748, label %752

748:                                              ; preds = %747
  %749 = load double, ptr %163, align 8, !tbaa !25
  %750 = load double, ptr %70, align 8, !tbaa !25
  %751 = fadd double %749, %750
  store double %751, ptr %70, align 8, !tbaa !25
  br label %752

752:                                              ; preds = %748, %747
  tail call void @llvm.nvvm.barrier0()
  br i1 %164, label %753, label %757

753:                                              ; preds = %752
  %754 = load double, ptr %167, align 8, !tbaa !25
  %755 = load double, ptr %70, align 8, !tbaa !25
  %756 = fadd double %754, %755
  store double %756, ptr %70, align 8, !tbaa !25
  br label %757

757:                                              ; preds = %753, %752
  tail call void @llvm.nvvm.barrier0()
  br i1 %168, label %758, label %762

758:                                              ; preds = %757
  %759 = load double, ptr %171, align 8, !tbaa !25
  %760 = load double, ptr %70, align 8, !tbaa !25
  %761 = fadd double %759, %760
  store double %761, ptr %70, align 8, !tbaa !25
  br label %762

762:                                              ; preds = %758, %757
  tail call void @llvm.nvvm.barrier0()
  br i1 %172, label %763, label %767

763:                                              ; preds = %762
  %764 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %765 = load double, ptr %70, align 8, !tbaa !25
  %766 = fadd double %764, %765
  store double %766, ptr %70, align 8, !tbaa !25
  br label %767

767:                                              ; preds = %763, %762
  tail call void @llvm.nvvm.barrier0()
  %768 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  store double %731, ptr %70, align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %148, label %769, label %773

769:                                              ; preds = %767
  %770 = load double, ptr %175, align 8, !tbaa !25
  %771 = load double, ptr %70, align 8, !tbaa !25
  %772 = fadd double %770, %771
  store double %772, ptr %70, align 8, !tbaa !25
  br label %773

773:                                              ; preds = %769, %767
  tail call void @llvm.nvvm.barrier0()
  br i1 %152, label %774, label %778

774:                                              ; preds = %773
  %775 = load double, ptr %178, align 8, !tbaa !25
  %776 = load double, ptr %70, align 8, !tbaa !25
  %777 = fadd double %775, %776
  store double %777, ptr %70, align 8, !tbaa !25
  br label %778

778:                                              ; preds = %774, %773
  tail call void @llvm.nvvm.barrier0()
  br i1 %156, label %779, label %783

779:                                              ; preds = %778
  %780 = load double, ptr %181, align 8, !tbaa !25
  %781 = load double, ptr %70, align 8, !tbaa !25
  %782 = fadd double %780, %781
  store double %782, ptr %70, align 8, !tbaa !25
  br label %783

783:                                              ; preds = %779, %778
  tail call void @llvm.nvvm.barrier0()
  br i1 %160, label %784, label %788

784:                                              ; preds = %783
  %785 = load double, ptr %184, align 8, !tbaa !25
  %786 = load double, ptr %70, align 8, !tbaa !25
  %787 = fadd double %785, %786
  store double %787, ptr %70, align 8, !tbaa !25
  br label %788

788:                                              ; preds = %784, %783
  tail call void @llvm.nvvm.barrier0()
  br i1 %164, label %789, label %793

789:                                              ; preds = %788
  %790 = load double, ptr %187, align 8, !tbaa !25
  %791 = load double, ptr %70, align 8, !tbaa !25
  %792 = fadd double %790, %791
  store double %792, ptr %70, align 8, !tbaa !25
  br label %793

793:                                              ; preds = %789, %788
  tail call void @llvm.nvvm.barrier0()
  br i1 %168, label %794, label %798

794:                                              ; preds = %793
  %795 = load double, ptr %190, align 8, !tbaa !25
  %796 = load double, ptr %70, align 8, !tbaa !25
  %797 = fadd double %795, %796
  store double %797, ptr %70, align 8, !tbaa !25
  br label %798

798:                                              ; preds = %794, %793
  tail call void @llvm.nvvm.barrier0()
  br i1 %172, label %799, label %803

799:                                              ; preds = %798
  %800 = load double, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), i64 8), align 8, !tbaa !25
  %801 = load double, ptr %70, align 8, !tbaa !25
  %802 = fadd double %800, %801
  store double %802, ptr %70, align 8, !tbaa !25
  br label %803

803:                                              ; preds = %799, %798
  tail call void @llvm.nvvm.barrier0()
  %804 = load double, ptr addrspacecast (ptr addrspace(3) @_ZZ36nvk_cudnn_batchnorm_training_bf16_v1E7scratch to ptr), align 8, !tbaa !25
  tail call void @llvm.nvvm.barrier0()
  br i1 %79, label %863, label %915

805:                                              ; preds = %696, %823
  %806 = phi double [ 0.000000e+00, %696 ], [ %859, %823 ]
  %807 = phi double [ 0.000000e+00, %696 ], [ %860, %823 ]
  %808 = phi i64 [ %61, %696 ], [ %861, %823 ]
  br i1 %698, label %823, label %809

809:                                              ; preds = %805
  %810 = freeze i64 %808
  %811 = freeze i64 %700
  %812 = udiv i64 %810, %811
  %813 = mul i64 %812, %811
  %814 = sub i64 %810, %813
  %815 = freeze i64 %702
  %816 = udiv i64 %812, %815
  %817 = mul i64 %816, %815
  %818 = sub i64 %812, %817
  %819 = freeze i64 %704
  %820 = udiv i64 %816, %819
  %821 = mul i64 %820, %819
  %822 = sub i64 %816, %821
  br label %823

823:                                              ; preds = %805, %809
  %824 = phi i64 [ %818, %809 ], [ %215, %805 ]
  %825 = phi i64 [ %822, %809 ], [ %216, %805 ]
  %826 = phi i64 [ %820, %809 ], [ %808, %805 ]
  %827 = phi i64 [ %814, %809 ], [ %214, %805 ]
  %828 = mul i64 %826, %706
  %829 = mul i64 %825, %711
  %830 = mul i64 %824, %713
  %831 = mul i64 %827, %715
  %832 = getelementptr %struct.Bfloat16, ptr %716, i64 %828
  %833 = getelementptr %struct.Bfloat16, ptr %832, i64 %829
  %834 = getelementptr %struct.Bfloat16, ptr %833, i64 %830
  %835 = getelementptr %struct.Bfloat16, ptr %834, i64 %831
  %836 = load i16, ptr %835, align 2, !tbaa !47
  %837 = zext i16 %836 to i32
  %838 = shl nuw i32 %837, 16
  %839 = bitcast i32 %838 to float
  %840 = mul i64 %826, %718
  %841 = mul i64 %825, %723
  %842 = mul i64 %824, %725
  %843 = mul i64 %827, %727
  %844 = getelementptr %struct.Bfloat16, ptr %728, i64 %840
  %845 = getelementptr %struct.Bfloat16, ptr %844, i64 %841
  %846 = getelementptr %struct.Bfloat16, ptr %845, i64 %842
  %847 = getelementptr %struct.Bfloat16, ptr %846, i64 %843
  %848 = load i16, ptr %847, align 2, !tbaa !47
  %849 = zext i16 %848 to i32
  %850 = shl nuw i32 %849, 16
  %851 = bitcast i32 %850 to float
  %852 = fpext float %851 to double
  %853 = fsub double %852, %468
  %854 = fmul double %853, %729
  %855 = fptrunc double %854 to float
  %856 = fpext float %839 to double
  %857 = fpext float %855 to double
  %858 = fmul double %856, %857
  %859 = fadd double %806, %858
  %860 = fadd double %807, %856
  %861 = add i64 %808, %69
  %862 = icmp ult i64 %861, %25
  br i1 %862, label %805, label %730, !llvm.loop !62

863:                                              ; preds = %803
  %864 = load i32, ptr %55, align 8, !tbaa !7
  %865 = zext i32 %864 to i64
  %866 = mul i64 %217, %865
  %867 = load i32, ptr %80, align 4, !tbaa !7
  %868 = zext i32 %867 to i64
  %869 = mul i64 %217, %868
  %870 = getelementptr float, ptr %39, i64 %232
  %871 = getelementptr float, ptr %870, i64 %866
  %872 = load i64, ptr %81, align 8, !tbaa !42
  %873 = inttoptr i64 %872 to ptr
  %874 = getelementptr float, ptr %873, i64 %232
  %875 = getelementptr float, ptr %874, i64 %869
  %876 = fptrunc double %768 to float
  %877 = load float, ptr %82, align 8, !tbaa !43
  %878 = load float, ptr %83, align 4, !tbaa !44
  %879 = fcmp oeq float %878, 0.000000e+00
  br i1 %879, label %883, label %880

880:                                              ; preds = %863
  %881 = load float, ptr %871, align 4, !tbaa !24
  %882 = fmul float %878, %881
  br label %883

883:                                              ; preds = %863, %880
  %884 = phi float [ %882, %880 ], [ 0.000000e+00, %863 ]
  %885 = fmul float %877, %876
  %886 = fadd float %885, %884
  store float %886, ptr %871, align 4, !tbaa !24
  %887 = fptrunc double %804 to float
  %888 = load float, ptr %82, align 8, !tbaa !43
  %889 = load float, ptr %83, align 4, !tbaa !44
  %890 = fcmp oeq float %889, 0.000000e+00
  br i1 %890, label %894, label %891

891:                                              ; preds = %883
  %892 = load float, ptr %875, align 4, !tbaa !24
  %893 = fmul float %889, %892
  br label %894

894:                                              ; preds = %883, %891
  %895 = phi float [ %893, %891 ], [ 0.000000e+00, %883 ]
  %896 = fmul float %888, %887
  %897 = fadd float %896, %895
  store float %897, ptr %875, align 4, !tbaa !24
  %898 = tail call float @llvm.fabs.f32(float %876)
  %899 = fcmp oeq float %898, 0x7FF0000000000000
  %900 = tail call float @llvm.fabs.f32(float %887)
  %901 = fcmp oeq float %900, 0x7FF0000000000000
  %902 = select i1 %899, i1 true, i1 %901
  br i1 %902, label %910, label %903

903:                                              ; preds = %894
  %904 = load float, ptr %871, align 4, !tbaa !24
  %905 = tail call float @llvm.fabs.f32(float %904)
  %906 = fcmp oeq float %905, 0x7FF0000000000000
  %907 = tail call float @llvm.fabs.f32(float %897)
  %908 = fcmp oeq float %907, 0x7FF0000000000000
  %909 = select i1 %906, i1 true, i1 %908
  br i1 %909, label %910, label %915

910:                                              ; preds = %903, %894
  %911 = load i64, ptr %73, align 8, !tbaa !31
  %912 = icmp eq i64 %911, 0
  br i1 %912, label %915, label %913

913:                                              ; preds = %910
  %914 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %911, i32 1007) #5, !srcloc !32
  br label %915

915:                                              ; preds = %913, %910, %903, %803
  %916 = fdiv double %768, %71
  %917 = fdiv double %804, %71
  br i1 %62, label %918, label %1070

918:                                              ; preds = %915
  %919 = fpext float %469 to double
  %920 = getelementptr inbounds float, ptr %36, i64 %236
  br label %921

921:                                              ; preds = %918, %1067
  %922 = phi i64 [ %61, %918 ], [ %1068, %1067 ]
  %923 = load i32, ptr %17, align 8, !tbaa !11
  %924 = icmp eq i32 %923, 0
  br i1 %924, label %945, label %925

925:                                              ; preds = %921
  %926 = load i32, ptr %10, align 8, !tbaa !7
  %927 = zext i32 %926 to i64
  %928 = freeze i64 %922
  %929 = freeze i64 %927
  %930 = udiv i64 %928, %929
  %931 = mul i64 %930, %929
  %932 = sub i64 %928, %931
  %933 = load i32, ptr %6, align 4, !tbaa !7
  %934 = zext i32 %933 to i64
  %935 = freeze i64 %934
  %936 = udiv i64 %930, %935
  %937 = mul i64 %936, %935
  %938 = sub i64 %930, %937
  %939 = load i32, ptr %3, align 8, !tbaa !7
  %940 = zext i32 %939 to i64
  %941 = freeze i64 %940
  %942 = udiv i64 %936, %941
  %943 = mul i64 %942, %941
  %944 = sub i64 %936, %943
  br label %945

945:                                              ; preds = %921, %925
  %946 = phi i64 [ %938, %925 ], [ %215, %921 ]
  %947 = phi i64 [ %944, %925 ], [ %216, %921 ]
  %948 = phi i64 [ %942, %925 ], [ %922, %921 ]
  %949 = phi i64 [ %932, %925 ], [ %214, %921 ]
  %950 = load i32, ptr %63, align 4, !tbaa !7
  %951 = zext i32 %950 to i64
  %952 = mul i64 %948, %951
  %953 = load i32, ptr %64, align 8, !tbaa !7
  %954 = zext i32 %953 to i64
  %955 = mul i64 %217, %954
  %956 = load i32, ptr %65, align 4, !tbaa !7
  %957 = zext i32 %956 to i64
  %958 = mul i64 %947, %957
  %959 = load i32, ptr %66, align 8, !tbaa !7
  %960 = zext i32 %959 to i64
  %961 = mul i64 %946, %960
  %962 = load i32, ptr %67, align 4, !tbaa !7
  %963 = zext i32 %962 to i64
  %964 = mul i64 %949, %963
  %965 = getelementptr %struct.Bfloat16, ptr %27, i64 %952
  %966 = getelementptr %struct.Bfloat16, ptr %965, i64 %955
  %967 = getelementptr %struct.Bfloat16, ptr %966, i64 %958
  %968 = getelementptr %struct.Bfloat16, ptr %967, i64 %961
  %969 = getelementptr %struct.Bfloat16, ptr %968, i64 %964
  %970 = load i16, ptr %969, align 2, !tbaa !47
  %971 = zext i16 %970 to i32
  %972 = shl nuw i32 %971, 16
  %973 = bitcast i32 %972 to float
  %974 = fpext float %973 to double
  %975 = fsub double %974, %468
  %976 = fmul double %975, %919
  %977 = fptrunc double %976 to float
  %978 = load i32, ptr %74, align 8, !tbaa !7
  %979 = zext i32 %978 to i64
  %980 = mul i64 %948, %979
  %981 = load i32, ptr %75, align 4, !tbaa !7
  %982 = zext i32 %981 to i64
  %983 = mul i64 %217, %982
  %984 = load i32, ptr %76, align 8, !tbaa !7
  %985 = zext i32 %984 to i64
  %986 = mul i64 %947, %985
  %987 = load i32, ptr %77, align 4, !tbaa !7
  %988 = zext i32 %987 to i64
  %989 = mul i64 %946, %988
  %990 = load i32, ptr %78, align 8, !tbaa !7
  %991 = zext i32 %990 to i64
  %992 = mul i64 %949, %991
  %993 = getelementptr %struct.Bfloat16, ptr %30, i64 %980
  %994 = getelementptr %struct.Bfloat16, ptr %993, i64 %983
  %995 = getelementptr %struct.Bfloat16, ptr %994, i64 %986
  %996 = getelementptr %struct.Bfloat16, ptr %995, i64 %989
  %997 = getelementptr %struct.Bfloat16, ptr %996, i64 %992
  %998 = load i16, ptr %997, align 2, !tbaa !47
  %999 = zext i16 %998 to i32
  %1000 = shl nuw i32 %999, 16
  %1001 = bitcast i32 %1000 to float
  %1002 = fpext float %1001 to double
  %1003 = fsub double %1002, %917
  %1004 = fpext float %977 to double
  %1005 = fmul double %916, %1004
  %1006 = fsub double %1003, %1005
  %1007 = load float, ptr %920, align 4, !tbaa !24
  %1008 = fpext float %1007 to double
  %1009 = fmul double %919, %1008
  %1010 = fmul double %1009, %1006
  %1011 = fptrunc double %1010 to float
  %1012 = load i32, ptr %84, align 4, !tbaa !7
  %1013 = zext i32 %1012 to i64
  %1014 = mul i64 %948, %1013
  %1015 = load i32, ptr %85, align 8, !tbaa !7
  %1016 = zext i32 %1015 to i64
  %1017 = mul i64 %217, %1016
  %1018 = load i32, ptr %86, align 4, !tbaa !7
  %1019 = zext i32 %1018 to i64
  %1020 = mul i64 %947, %1019
  %1021 = load i32, ptr %87, align 8, !tbaa !7
  %1022 = zext i32 %1021 to i64
  %1023 = mul i64 %946, %1022
  %1024 = load i32, ptr %88, align 4, !tbaa !7
  %1025 = zext i32 %1024 to i64
  %1026 = mul i64 %949, %1025
  %1027 = getelementptr %struct.Bfloat16, ptr %33, i64 %1014
  %1028 = getelementptr %struct.Bfloat16, ptr %1027, i64 %1017
  %1029 = getelementptr %struct.Bfloat16, ptr %1028, i64 %1020
  %1030 = getelementptr %struct.Bfloat16, ptr %1029, i64 %1023
  %1031 = getelementptr %struct.Bfloat16, ptr %1030, i64 %1026
  %1032 = load float, ptr %89, align 8, !tbaa !38
  %1033 = load float, ptr %90, align 4, !tbaa !39
  %1034 = fcmp oeq float %1033, 0.000000e+00
  br i1 %1034, label %1041, label %1035

1035:                                             ; preds = %945
  %1036 = load i16, ptr %1031, align 2, !tbaa !47
  %1037 = zext i16 %1036 to i32
  %1038 = shl nuw i32 %1037, 16
  %1039 = bitcast i32 %1038 to float
  %1040 = fmul float %1033, %1039
  br label %1041

1041:                                             ; preds = %945, %1035
  %1042 = phi float [ %1040, %1035 ], [ 0.000000e+00, %945 ]
  %1043 = fmul float %1032, %1011
  %1044 = fadd float %1043, %1042
  %1045 = bitcast float %1044 to i32
  %1046 = add i32 %1045, 32767
  %1047 = lshr i32 %1045, 16
  %1048 = and i32 %1047, 1
  %1049 = add i32 %1046, %1048
  %1050 = lshr i32 %1049, 16
  %1051 = trunc nuw i32 %1050 to i16
  store i16 %1051, ptr %1031, align 2, !tbaa !59
  %1052 = tail call float @llvm.fabs.f32(float %977)
  %1053 = fcmp oeq float %1052, 0x7FF0000000000000
  %1054 = tail call float @llvm.fabs.f32(float %1011)
  %1055 = fcmp oeq float %1054, 0x7FF0000000000000
  %1056 = select i1 %1053, i1 true, i1 %1055
  br i1 %1056, label %1062, label %1057

1057:                                             ; preds = %1041
  %1058 = and i32 %1049, -65536
  %1059 = bitcast i32 %1058 to float
  %1060 = tail call float @llvm.fabs.f32(float %1059)
  %1061 = fcmp oeq float %1060, 0x7FF0000000000000
  br i1 %1061, label %1062, label %1067

1062:                                             ; preds = %1057, %1041
  %1063 = load i64, ptr %73, align 8, !tbaa !31
  %1064 = icmp eq i64 %1063, 0
  br i1 %1064, label %1067, label %1065

1065:                                             ; preds = %1062
  %1066 = tail call i32 asm sideeffect "atom.global.exch.b32 $0, [$1], $2;", "=r,l,r,~{memory}"(i64 %1063, i32 1007) #5, !srcloc !32
  br label %1067

1067:                                             ; preds = %1065, %1062, %1057
  %1068 = add i64 %922, %69
  %1069 = icmp ult i64 %1068, %25
  br i1 %1069, label %921, label %1070, !llvm.loop !63

1070:                                             ; preds = %1067, %692, %915, %570
  %1071 = add i64 %192, %104
  %1072 = icmp ult i64 %1071, %21
  br i1 %1072, label %191, label %1073, !llvm.loop !64

1073:                                             ; preds = %1070, %1
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #1

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier0() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #3

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nounwind }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind memory(none) }
attributes #5 = { convergent nounwind }

!nvvm.annotations = !{!0, !1, !2}
!llvm.module.flags = !{!3, !4, !5}
!llvm.ident = !{!6}

!0 = !{ptr @nvk_cudnn_batchnorm_training_f32_v4, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_batchnorm_training_f16_v1, !"kernel", i32 1}
!2 = !{ptr @nvk_cudnn_batchnorm_training_bf16_v1, !"kernel", i32 1}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!5 = !{i32 7, !"frame-pointer", i32 2}
!6 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!7 = !{!8, !8, i64 0}
!8 = !{!"int", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!12, !8, i64 264}
!12 = !{!"_ZTS28nvk_cudnn_bn_training_params", !13, i64 0, !13, i64 8, !13, i64 16, !13, i64 24, !13, i64 32, !13, i64 40, !13, i64 48, !13, i64 56, !13, i64 64, !13, i64 72, !13, i64 80, !13, i64 88, !9, i64 96, !9, i64 116, !9, i64 136, !9, i64 156, !9, i64 176, !9, i64 196, !14, i64 232, !14, i64 240, !15, i64 248, !15, i64 252, !15, i64 256, !15, i64 260, !8, i64 264, !8, i64 268, !13, i64 272}
!13 = !{!"long long", !9, i64 0}
!14 = !{!"double", !9, i64 0}
!15 = !{!"float", !9, i64 0}
!16 = !{!12, !13, i64 0}
!17 = !{!12, !13, i64 8}
!18 = !{!12, !13, i64 16}
!19 = !{!12, !13, i64 24}
!20 = !{!12, !13, i64 32}
!21 = !{!12, !13, i64 64}
!22 = !{!12, !13, i64 72}
!23 = !{!12, !8, i64 268}
!24 = !{!15, !15, i64 0}
!25 = !{!14, !14, i64 0}
!26 = distinct !{!26, !27}
!27 = !{!"llvm.loop.mustprogress"}
!28 = !{!12, !14, i64 232}
!29 = !{i64 6033}
!30 = distinct !{!30, !27}
!31 = !{!12, !13, i64 272}
!32 = !{i64 3001}
!33 = !{!12, !13, i64 48}
!34 = !{!12, !13, i64 56}
!35 = !{!12, !13, i64 80}
!36 = !{!12, !13, i64 88}
!37 = !{!12, !14, i64 240}
!38 = !{!12, !15, i64 248}
!39 = !{!12, !15, i64 252}
!40 = distinct !{!40, !27}
!41 = distinct !{!41, !27}
!42 = !{!12, !13, i64 40}
!43 = !{!12, !15, i64 256}
!44 = !{!12, !15, i64 260}
!45 = distinct !{!45, !27}
!46 = distinct !{!46, !27}
!47 = !{!48, !48, i64 0}
!48 = !{!"short", !9, i64 0}
!49 = !{i64 1492}
!50 = distinct !{!50, !27}
!51 = distinct !{!51, !27}
!52 = !{i64 2102}
!53 = distinct !{!53, !27}
!54 = distinct !{!54, !27}
!55 = distinct !{!55, !27}
!56 = distinct !{!56, !27}
!57 = distinct !{!57, !27}
!58 = distinct !{!58, !27}
!59 = !{!60, !48, i64 0}
!60 = !{!"_ZTS8Bfloat16", !48, i64 0}
!61 = distinct !{!61, !27}
!62 = distinct !{!62, !27}
!63 = distinct !{!63, !27}
!64 = distinct !{!64, !27}
