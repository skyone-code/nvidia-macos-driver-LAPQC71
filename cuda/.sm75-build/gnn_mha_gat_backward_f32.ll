; ModuleID = 'gnn_mha_gat_backward_f32.cu'
source_filename = "gnn_mha_gat_backward_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_gnn_mha_gat_backward_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, float }

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(write, argmem: readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_backward_zero_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 160
  %3 = load i64, ptr %2, align 8, !tbaa !9
  %4 = inttoptr i64 %3 to ptr
  %5 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %6 = zext nneg i32 %5 to i64
  %7 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %8 = zext nneg i32 %7 to i64
  %9 = mul nuw nsw i64 %6, %8
  %10 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %11, %8
  %13 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %14 = zext nneg i32 %13 to i64
  %15 = add nuw nsw i64 %12, %14
  %16 = getelementptr inbounds i8, ptr %0, i64 168
  %17 = load i64, ptr %16, align 8, !tbaa !16
  %18 = icmp ult i64 %15, %17
  br i1 %18, label %20, label %19

19:                                               ; preds = %20, %1
  ret void

20:                                               ; preds = %1, %20
  %21 = phi i64 [ %23, %20 ], [ %15, %1 ]
  %22 = getelementptr inbounds float, ptr %4, i64 %21
  store float 0.000000e+00, ptr %22, align 4, !tbaa !17
  %23 = add i64 %21, %9
  %24 = icmp ult i64 %23, %17
  br i1 %24, label %20, label %19, !llvm.loop !18
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_backward_scores_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 184
  %3 = load i64, ptr %2, align 8, !tbaa !20
  %4 = getelementptr inbounds i8, ptr %0, i64 208
  %5 = load i32, ptr %4, align 8, !tbaa !21
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 88
  %14 = load i64, ptr %13, align 8, !tbaa !22
  %15 = inttoptr i64 %14 to ptr
  %16 = getelementptr inbounds i8, ptr %0, i64 96
  %17 = load i64, ptr %16, align 8, !tbaa !23
  %18 = inttoptr i64 %17 to ptr
  %19 = getelementptr inbounds i8, ptr %0, i64 40
  %20 = load i64, ptr %19, align 8, !tbaa !24
  %21 = inttoptr i64 %20 to ptr
  %22 = getelementptr inbounds i8, ptr %0, i64 48
  %23 = load i64, ptr %22, align 8, !tbaa !25
  %24 = inttoptr i64 %23 to ptr
  %25 = getelementptr inbounds i8, ptr %0, i64 136
  %26 = load i64, ptr %25, align 8, !tbaa !26
  %27 = inttoptr i64 %26 to ptr
  %28 = getelementptr inbounds i8, ptr %0, i64 192
  %29 = load i64, ptr %28, align 8
  %30 = getelementptr inbounds i8, ptr %0, i64 228
  %31 = load i32, ptr %30, align 4, !tbaa !27
  %32 = icmp eq i32 %31, 0
  %33 = uitofp i32 %5 to float
  %34 = fdiv float 1.000000e+00, %33
  %35 = select i1 %32, float %34, float 1.000000e+00
  %36 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %37 = zext nneg i32 %36 to i64
  %38 = mul nuw nsw i64 %37, %11
  %39 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %40 = zext nneg i32 %39 to i64
  %41 = add nuw nsw i64 %38, %40
  %42 = icmp ult i64 %41, %7
  br i1 %42, label %43, label %84

43:                                               ; preds = %1
  %44 = getelementptr inbounds i8, ptr %0, i64 80
  %45 = load i64, ptr %44, align 8, !tbaa !28
  %46 = inttoptr i64 %45 to ptr
  %47 = load i64, ptr %0, align 8, !tbaa !29
  %48 = getelementptr inbounds i8, ptr %0, i64 216
  %49 = load i32, ptr %48, align 8, !tbaa !30
  %50 = icmp eq i32 %49, 4
  %51 = inttoptr i64 %47 to ptr
  %52 = getelementptr inbounds i8, ptr %0, i64 8
  %53 = load i64, ptr %52, align 8
  %54 = inttoptr i64 %53 to ptr
  %55 = getelementptr inbounds i8, ptr %0, i64 16
  %56 = load i64, ptr %55, align 8
  %57 = icmp eq i64 %56, 0
  %58 = inttoptr i64 %56 to ptr
  %59 = getelementptr inbounds i8, ptr %0, i64 176
  %60 = load i64, ptr %59, align 8
  %61 = mul i64 %29, %6
  %62 = getelementptr float, ptr %46, i64 %61
  %63 = icmp eq i64 %14, 0
  %64 = getelementptr inbounds i8, ptr %0, i64 212
  %65 = load i32, ptr %64, align 4
  %66 = icmp eq i32 %65, 0
  %67 = getelementptr inbounds i8, ptr %0, i64 220
  %68 = load i32, ptr %67, align 4
  %69 = zext i32 %68 to i64
  %70 = getelementptr inbounds i8, ptr %0, i64 200
  %71 = load i32, ptr %70, align 8
  %72 = zext i32 %71 to i64
  %73 = icmp eq i64 %17, 0
  %74 = getelementptr float, ptr %27, i64 %61
  %75 = add i32 %65, -1
  %76 = and i32 %65, 1
  %77 = icmp eq i32 %75, 0
  %78 = and i32 %65, -2
  %79 = icmp eq i32 %76, 0
  %80 = and i32 %65, 1
  %81 = icmp eq i32 %75, 0
  %82 = and i32 %65, -2
  %83 = icmp eq i32 %80, 0
  br label %85

84:                                               ; preds = %331, %1
  ret void

85:                                               ; preds = %43, %331
  %86 = phi i64 [ %41, %43 ], [ %332, %331 ]
  %87 = freeze i64 %86
  %88 = freeze i64 %6
  %89 = udiv i64 %87, %88
  %90 = mul i64 %89, %88
  %91 = sub i64 %87, %90
  %92 = trunc nuw i64 %91 to i32
  br i1 %50, label %93, label %97

93:                                               ; preds = %85
  %94 = getelementptr inbounds i32, ptr %51, i64 %89
  %95 = load i32, ptr %94, align 4, !tbaa !31
  %96 = sext i32 %95 to i64
  br label %100

97:                                               ; preds = %85
  %98 = getelementptr inbounds i64, ptr %51, i64 %89
  %99 = load i64, ptr %98, align 8, !tbaa !32
  br label %100

100:                                              ; preds = %93, %97
  %101 = phi i64 [ %96, %93 ], [ %99, %97 ]
  %102 = add nuw i64 %89, 1
  br i1 %50, label %103, label %107

103:                                              ; preds = %100
  %104 = getelementptr inbounds i32, ptr %51, i64 %102
  %105 = load i32, ptr %104, align 4, !tbaa !31
  %106 = sext i32 %105 to i64
  br label %110

107:                                              ; preds = %100
  %108 = getelementptr inbounds i64, ptr %51, i64 %102
  %109 = load i64, ptr %108, align 8, !tbaa !32
  br label %110

110:                                              ; preds = %103, %107
  %111 = phi i64 [ %106, %103 ], [ %109, %107 ]
  %112 = icmp slt i64 %101, 0
  %113 = icmp slt i64 %111, %101
  %114 = or i1 %112, %113
  %115 = icmp ugt i64 %111, %29
  %116 = select i1 %114, i1 true, i1 %115
  br i1 %116, label %331, label %117

117:                                              ; preds = %110
  %118 = icmp slt i64 %101, %111
  br i1 %118, label %119, label %124

119:                                              ; preds = %117
  %120 = mul i64 %91, %29
  %121 = mul i32 %65, %92
  %122 = mul i64 %89, %69
  %123 = getelementptr float, ptr %21, i64 %122
  br label %131

124:                                              ; preds = %227, %117
  %125 = phi float [ 0.000000e+00, %117 ], [ %228, %227 ]
  br i1 %118, label %126, label %331

126:                                              ; preds = %124
  %127 = mul i64 %91, %29
  %128 = mul i32 %65, %92
  %129 = mul i64 %89, %69
  %130 = getelementptr float, ptr %21, i64 %129
  br label %231

131:                                              ; preds = %119, %227
  %132 = phi float [ 0.000000e+00, %119 ], [ %228, %227 ]
  %133 = phi i64 [ %101, %119 ], [ %229, %227 ]
  br i1 %50, label %134, label %138

134:                                              ; preds = %131
  %135 = getelementptr inbounds i32, ptr %54, i64 %133
  %136 = load i32, ptr %135, align 4, !tbaa !31
  %137 = sext i32 %136 to i64
  br label %141

138:                                              ; preds = %131
  %139 = getelementptr inbounds i64, ptr %54, i64 %133
  %140 = load i64, ptr %139, align 8, !tbaa !32
  br label %141

141:                                              ; preds = %134, %138
  %142 = phi i64 [ %137, %134 ], [ %140, %138 ]
  br i1 %57, label %151, label %143

143:                                              ; preds = %141
  br i1 %50, label %144, label %148

144:                                              ; preds = %143
  %145 = getelementptr inbounds i32, ptr %58, i64 %133
  %146 = load i32, ptr %145, align 4, !tbaa !31
  %147 = sext i32 %146 to i64
  br label %151

148:                                              ; preds = %143
  %149 = getelementptr inbounds i64, ptr %58, i64 %133
  %150 = load i64, ptr %149, align 8, !tbaa !32
  br label %151

151:                                              ; preds = %144, %148, %141
  %152 = phi i64 [ %133, %141 ], [ %147, %144 ], [ %150, %148 ]
  %153 = icmp slt i64 %142, 0
  br i1 %153, label %227, label %154

154:                                              ; preds = %151
  %155 = icmp slt i64 %142, %60
  %156 = icmp sgt i64 %152, -1
  %157 = and i1 %156, %155
  %158 = icmp slt i64 %152, %29
  %159 = select i1 %157, i1 %158, i1 false
  br i1 %159, label %160, label %227

160:                                              ; preds = %154
  %161 = add i64 %152, %120
  %162 = getelementptr float, ptr %62, i64 %161
  %163 = load float, ptr %162, align 4, !tbaa !17
  br i1 %63, label %167, label %164

164:                                              ; preds = %160
  %165 = getelementptr inbounds float, ptr %15, i64 %161
  %166 = load float, ptr %165, align 4, !tbaa !17
  br label %167

167:                                              ; preds = %160, %164
  %168 = phi float [ %166, %164 ], [ 1.000000e+00, %160 ]
  br i1 %66, label %187, label %169

169:                                              ; preds = %167
  %170 = mul i64 %142, %72
  %171 = getelementptr float, ptr %24, i64 %170
  br i1 %77, label %172, label %190

172:                                              ; preds = %190, %169
  %173 = phi float [ poison, %169 ], [ %214, %190 ]
  %174 = phi float [ 0.000000e+00, %169 ], [ %214, %190 ]
  %175 = phi i32 [ 0, %169 ], [ %215, %190 ]
  br i1 %79, label %187, label %176

176:                                              ; preds = %172
  %177 = add i32 %121, %175
  %178 = select i1 %32, i32 %175, i32 %177
  %179 = zext i32 %178 to i64
  %180 = getelementptr float, ptr %123, i64 %179
  %181 = load float, ptr %180, align 4, !tbaa !17
  %182 = zext i32 %177 to i64
  %183 = getelementptr float, ptr %171, i64 %182
  %184 = load float, ptr %183, align 4, !tbaa !17
  %185 = fmul float %181, %184
  %186 = fadd float %174, %185
  br label %187

187:                                              ; preds = %176, %172, %167
  %188 = phi float [ 0.000000e+00, %167 ], [ %173, %172 ], [ %186, %176 ]
  %189 = fmul float %35, %188
  br i1 %73, label %221, label %218

190:                                              ; preds = %169, %190
  %191 = phi float [ %214, %190 ], [ 0.000000e+00, %169 ]
  %192 = phi i32 [ %215, %190 ], [ 0, %169 ]
  %193 = phi i32 [ %216, %190 ], [ 0, %169 ]
  %194 = add i32 %121, %192
  %195 = select i1 %32, i32 %192, i32 %194
  %196 = zext i32 %195 to i64
  %197 = getelementptr float, ptr %123, i64 %196
  %198 = load float, ptr %197, align 4, !tbaa !17
  %199 = zext i32 %194 to i64
  %200 = getelementptr float, ptr %171, i64 %199
  %201 = load float, ptr %200, align 4, !tbaa !17
  %202 = fmul float %198, %201
  %203 = fadd float %191, %202
  %204 = or disjoint i32 %192, 1
  %205 = add i32 %121, %204
  %206 = select i1 %32, i32 %204, i32 %205
  %207 = zext i32 %206 to i64
  %208 = getelementptr float, ptr %123, i64 %207
  %209 = load float, ptr %208, align 4, !tbaa !17
  %210 = zext i32 %205 to i64
  %211 = getelementptr float, ptr %171, i64 %210
  %212 = load float, ptr %211, align 4, !tbaa !17
  %213 = fmul float %209, %212
  %214 = fadd float %203, %213
  %215 = add nuw i32 %192, 2
  %216 = add i32 %193, 2
  %217 = icmp eq i32 %216, %78
  br i1 %217, label %172, label %190, !llvm.loop !33

218:                                              ; preds = %187
  %219 = getelementptr inbounds float, ptr %18, i64 %161
  %220 = load float, ptr %219, align 4, !tbaa !17
  br label %221

221:                                              ; preds = %187, %218
  %222 = phi float [ %220, %218 ], [ 0.000000e+00, %187 ]
  %223 = fadd float %189, %222
  %224 = fmul float %168, %223
  %225 = fmul float %163, %224
  %226 = fadd float %132, %225
  br label %227

227:                                              ; preds = %151, %154, %221
  %228 = phi float [ %226, %221 ], [ %132, %154 ], [ %132, %151 ]
  %229 = add nuw nsw i64 %133, 1
  %230 = icmp slt i64 %229, %111
  br i1 %230, label %131, label %124, !llvm.loop !34

231:                                              ; preds = %126, %328
  %232 = phi i64 [ %101, %126 ], [ %329, %328 ]
  br i1 %50, label %233, label %237

233:                                              ; preds = %231
  %234 = getelementptr inbounds i32, ptr %54, i64 %232
  %235 = load i32, ptr %234, align 4, !tbaa !31
  %236 = sext i32 %235 to i64
  br label %240

237:                                              ; preds = %231
  %238 = getelementptr inbounds i64, ptr %54, i64 %232
  %239 = load i64, ptr %238, align 8, !tbaa !32
  br label %240

240:                                              ; preds = %233, %237
  %241 = phi i64 [ %236, %233 ], [ %239, %237 ]
  br i1 %57, label %250, label %242

242:                                              ; preds = %240
  br i1 %50, label %243, label %247

243:                                              ; preds = %242
  %244 = getelementptr inbounds i32, ptr %58, i64 %232
  %245 = load i32, ptr %244, align 4, !tbaa !31
  %246 = sext i32 %245 to i64
  br label %250

247:                                              ; preds = %242
  %248 = getelementptr inbounds i64, ptr %58, i64 %232
  %249 = load i64, ptr %248, align 8, !tbaa !32
  br label %250

250:                                              ; preds = %243, %247, %240
  %251 = phi i64 [ %232, %240 ], [ %246, %243 ], [ %249, %247 ]
  %252 = icmp slt i64 %241, 0
  br i1 %252, label %328, label %253

253:                                              ; preds = %250
  %254 = icmp slt i64 %241, %60
  %255 = icmp sgt i64 %251, -1
  %256 = and i1 %255, %254
  %257 = icmp slt i64 %251, %29
  %258 = select i1 %256, i1 %257, i1 false
  br i1 %258, label %259, label %328

259:                                              ; preds = %253
  %260 = add i64 %251, %127
  %261 = getelementptr float, ptr %62, i64 %260
  %262 = load float, ptr %261, align 4, !tbaa !17
  br i1 %63, label %266, label %263

263:                                              ; preds = %259
  %264 = getelementptr inbounds float, ptr %15, i64 %260
  %265 = load float, ptr %264, align 4, !tbaa !17
  br label %266

266:                                              ; preds = %259, %263
  %267 = phi float [ %265, %263 ], [ 1.000000e+00, %259 ]
  br i1 %66, label %286, label %268

268:                                              ; preds = %266
  %269 = mul i64 %241, %72
  %270 = getelementptr float, ptr %24, i64 %269
  br i1 %81, label %271, label %289

271:                                              ; preds = %289, %268
  %272 = phi float [ poison, %268 ], [ %313, %289 ]
  %273 = phi i32 [ 0, %268 ], [ %314, %289 ]
  %274 = phi float [ 0.000000e+00, %268 ], [ %313, %289 ]
  br i1 %83, label %286, label %275

275:                                              ; preds = %271
  %276 = add i32 %128, %273
  %277 = select i1 %32, i32 %273, i32 %276
  %278 = zext i32 %277 to i64
  %279 = getelementptr float, ptr %130, i64 %278
  %280 = load float, ptr %279, align 4, !tbaa !17
  %281 = zext i32 %276 to i64
  %282 = getelementptr float, ptr %270, i64 %281
  %283 = load float, ptr %282, align 4, !tbaa !17
  %284 = fmul float %280, %283
  %285 = fadd float %274, %284
  br label %286

286:                                              ; preds = %275, %271, %266
  %287 = phi float [ 0.000000e+00, %266 ], [ %272, %271 ], [ %285, %275 ]
  %288 = fmul float %35, %287
  br i1 %73, label %320, label %317

289:                                              ; preds = %268, %289
  %290 = phi i32 [ %314, %289 ], [ 0, %268 ]
  %291 = phi float [ %313, %289 ], [ 0.000000e+00, %268 ]
  %292 = phi i32 [ %315, %289 ], [ 0, %268 ]
  %293 = add i32 %128, %290
  %294 = select i1 %32, i32 %290, i32 %293
  %295 = zext i32 %294 to i64
  %296 = getelementptr float, ptr %130, i64 %295
  %297 = load float, ptr %296, align 4, !tbaa !17
  %298 = zext i32 %293 to i64
  %299 = getelementptr float, ptr %270, i64 %298
  %300 = load float, ptr %299, align 4, !tbaa !17
  %301 = fmul float %297, %300
  %302 = fadd float %291, %301
  %303 = or disjoint i32 %290, 1
  %304 = add i32 %128, %303
  %305 = select i1 %32, i32 %303, i32 %304
  %306 = zext i32 %305 to i64
  %307 = getelementptr float, ptr %130, i64 %306
  %308 = load float, ptr %307, align 4, !tbaa !17
  %309 = zext i32 %304 to i64
  %310 = getelementptr float, ptr %270, i64 %309
  %311 = load float, ptr %310, align 4, !tbaa !17
  %312 = fmul float %308, %311
  %313 = fadd float %302, %312
  %314 = add nuw i32 %290, 2
  %315 = add i32 %292, 2
  %316 = icmp eq i32 %315, %82
  br i1 %316, label %271, label %289, !llvm.loop !35

317:                                              ; preds = %286
  %318 = getelementptr inbounds float, ptr %18, i64 %260
  %319 = load float, ptr %318, align 4, !tbaa !17
  br label %320

320:                                              ; preds = %286, %317
  %321 = phi float [ %319, %317 ], [ 0.000000e+00, %286 ]
  %322 = fadd float %288, %321
  %323 = fmul float %267, %322
  %324 = fsub float %323, %125
  %325 = fmul float %262, %324
  %326 = getelementptr inbounds float, ptr %27, i64 %260
  store float %325, ptr %326, align 4, !tbaa !17
  %327 = getelementptr float, ptr %74, i64 %260
  store float %323, ptr %327, align 4, !tbaa !17
  br label %328

328:                                              ; preds = %250, %253, %320
  %329 = add nuw nsw i64 %232, 1
  %330 = icmp slt i64 %329, %111
  br i1 %330, label %231, label %331, !llvm.loop !36

331:                                              ; preds = %328, %124, %110
  %332 = add i64 %86, %12
  %333 = icmp ult i64 %332, %7
  br i1 %333, label %85, label %84, !llvm.loop !37
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_gnn_mha_gat_backward_features_f32_v1(ptr noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_backward_params) align 8 %0) local_unnamed_addr #2 {
  %2 = getelementptr inbounds i8, ptr %0, i64 184
  %3 = load i64, ptr %2, align 8, !tbaa !20
  %4 = getelementptr inbounds i8, ptr %0, i64 200
  %5 = load i32, ptr %4, align 8, !tbaa !38
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 192
  %14 = load i64, ptr %13, align 8, !tbaa !39
  %15 = getelementptr inbounds i8, ptr %0, i64 80
  %16 = load i64, ptr %15, align 8, !tbaa !28
  %17 = inttoptr i64 %16 to ptr
  %18 = getelementptr inbounds i8, ptr %0, i64 136
  %19 = load i64, ptr %18, align 8, !tbaa !26
  %20 = inttoptr i64 %19 to ptr
  %21 = getelementptr inbounds i8, ptr %0, i64 40
  %22 = load i64, ptr %21, align 8, !tbaa !24
  %23 = inttoptr i64 %22 to ptr
  %24 = getelementptr inbounds i8, ptr %0, i64 48
  %25 = load i64, ptr %24, align 8, !tbaa !25
  %26 = inttoptr i64 %25 to ptr
  %27 = getelementptr inbounds i8, ptr %0, i64 56
  %28 = load i64, ptr %27, align 8, !tbaa !40
  %29 = inttoptr i64 %28 to ptr
  %30 = getelementptr inbounds i8, ptr %0, i64 64
  %31 = load i64, ptr %30, align 8, !tbaa !41
  %32 = inttoptr i64 %31 to ptr
  %33 = getelementptr inbounds i8, ptr %0, i64 72
  %34 = load i64, ptr %33, align 8, !tbaa !42
  %35 = inttoptr i64 %34 to ptr
  %36 = getelementptr inbounds i8, ptr %0, i64 104
  %37 = load i64, ptr %36, align 8, !tbaa !43
  %38 = inttoptr i64 %37 to ptr
  %39 = getelementptr inbounds i8, ptr %0, i64 112
  %40 = load i64, ptr %39, align 8, !tbaa !44
  %41 = inttoptr i64 %40 to ptr
  %42 = getelementptr inbounds i8, ptr %0, i64 120
  %43 = load i64, ptr %42, align 8, !tbaa !45
  %44 = inttoptr i64 %43 to ptr
  %45 = getelementptr inbounds i8, ptr %0, i64 128
  %46 = load i64, ptr %45, align 8, !tbaa !46
  %47 = inttoptr i64 %46 to ptr
  %48 = getelementptr inbounds i8, ptr %0, i64 144
  %49 = load i64, ptr %48, align 8, !tbaa !47
  %50 = inttoptr i64 %49 to ptr
  %51 = getelementptr inbounds i8, ptr %0, i64 152
  %52 = load i64, ptr %51, align 8, !tbaa !48
  %53 = inttoptr i64 %52 to ptr
  %54 = shl i32 %5, 1
  %55 = getelementptr inbounds i8, ptr %0, i64 204
  %56 = load i32, ptr %55, align 4, !tbaa !49
  %57 = add i32 %56, %54
  %58 = getelementptr inbounds i8, ptr %0, i64 228
  %59 = load i32, ptr %58, align 4, !tbaa !27
  %60 = icmp eq i32 %59, 0
  %61 = getelementptr inbounds i8, ptr %0, i64 208
  %62 = load i32, ptr %61, align 8, !tbaa !21
  br i1 %60, label %63, label %66

63:                                               ; preds = %1
  %64 = uitofp i32 %62 to float
  %65 = fdiv float 1.000000e+00, %64
  br label %66

66:                                               ; preds = %1, %63
  %67 = phi float [ %65, %63 ], [ 1.000000e+00, %1 ]
  %68 = getelementptr inbounds i8, ptr %0, i64 208
  %69 = udiv i32 %56, %62
  %70 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %71 = zext nneg i32 %70 to i64
  %72 = mul nuw nsw i64 %71, %11
  %73 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %74 = zext nneg i32 %73 to i64
  %75 = add nuw nsw i64 %72, %74
  %76 = icmp ult i64 %75, %7
  br i1 %76, label %77, label %91

77:                                               ; preds = %66
  %78 = getelementptr inbounds i8, ptr %0, i64 212
  %79 = getelementptr inbounds i8, ptr %0, i64 220
  %80 = getelementptr inbounds i8, ptr %0, i64 216
  %81 = getelementptr inbounds i8, ptr %0, i64 8
  %82 = getelementptr inbounds i8, ptr %0, i64 16
  %83 = getelementptr inbounds i8, ptr %0, i64 176
  %84 = getelementptr inbounds i8, ptr %0, i64 224
  %85 = getelementptr inbounds i8, ptr %0, i64 240
  %86 = getelementptr inbounds i8, ptr %0, i64 88
  %87 = getelementptr inbounds i8, ptr %0, i64 232
  %88 = getelementptr inbounds i8, ptr %0, i64 236
  %89 = zext i32 %57 to i64
  %90 = icmp ugt i32 %62, %56
  br label %92

91:                                               ; preds = %793, %66
  ret void

92:                                               ; preds = %77, %793
  %93 = phi i64 [ %75, %77 ], [ %794, %793 ]
  %94 = load i32, ptr %4, align 8, !tbaa !38
  %95 = zext i32 %94 to i64
  %96 = freeze i64 %93
  %97 = freeze i64 %95
  %98 = udiv i64 %96, %97
  %99 = mul i64 %98, %97
  %100 = sub i64 %96, %99
  %101 = trunc nuw i64 %100 to i32
  %102 = load i32, ptr %78, align 4, !tbaa !50
  %103 = freeze i32 %102
  %104 = udiv i32 %101, %103
  %105 = mul i32 %104, %103
  %106 = sub i32 %101, %105
  %107 = load i32, ptr %58, align 4, !tbaa !27
  %108 = icmp eq i32 %107, 0
  %109 = select i1 %108, i32 %106, i32 %101
  %110 = load i32, ptr %79, align 4, !tbaa !51
  %111 = zext i32 %110 to i64
  %112 = mul i64 %98, %111
  %113 = zext i32 %109 to i64
  %114 = getelementptr float, ptr %23, i64 %112
  %115 = getelementptr float, ptr %114, i64 %113
  %116 = load float, ptr %115, align 4, !tbaa !17
  %117 = load i64, ptr %0, align 8, !tbaa !29
  %118 = load i32, ptr %80, align 8, !tbaa !30
  %119 = icmp eq i32 %118, 4
  %120 = inttoptr i64 %117 to ptr
  br i1 %119, label %121, label %125

121:                                              ; preds = %92
  %122 = getelementptr inbounds i32, ptr %120, i64 %98
  %123 = load i32, ptr %122, align 4, !tbaa !31
  %124 = sext i32 %123 to i64
  br label %128

125:                                              ; preds = %92
  %126 = getelementptr inbounds i64, ptr %120, i64 %98
  %127 = load i64, ptr %126, align 8, !tbaa !32
  br label %128

128:                                              ; preds = %121, %125
  %129 = phi i64 [ %124, %121 ], [ %127, %125 ]
  %130 = add nuw i64 %98, 1
  %131 = inttoptr i64 %117 to ptr
  br i1 %119, label %132, label %136

132:                                              ; preds = %128
  %133 = getelementptr inbounds i32, ptr %131, i64 %130
  %134 = load i32, ptr %133, align 4, !tbaa !31
  %135 = sext i32 %134 to i64
  br label %139

136:                                              ; preds = %128
  %137 = getelementptr inbounds i64, ptr %131, i64 %130
  %138 = load i64, ptr %137, align 8, !tbaa !32
  br label %139

139:                                              ; preds = %132, %136
  %140 = phi i64 [ %135, %132 ], [ %138, %136 ]
  %141 = icmp slt i64 %129, 0
  %142 = icmp slt i64 %140, %129
  %143 = or i1 %141, %142
  %144 = icmp ugt i64 %140, %14
  %145 = select i1 %143, i1 true, i1 %144
  br i1 %145, label %793, label %146

146:                                              ; preds = %139
  %147 = getelementptr float, ptr %26, i64 %100
  %148 = getelementptr float, ptr %29, i64 %100
  %149 = getelementptr float, ptr %50, i64 %100
  %150 = getelementptr float, ptr %38, i64 %100
  %151 = icmp slt i64 %129, %140
  br i1 %151, label %152, label %155

152:                                              ; preds = %146
  %153 = zext i32 %104 to i64
  %154 = getelementptr inbounds float, ptr %35, i64 %100
  br label %162

155:                                              ; preds = %457, %146
  %156 = phi i32 [ %94, %146 ], [ %458, %457 ]
  %157 = phi float [ 0.000000e+00, %146 ], [ %459, %457 ]
  %158 = phi float [ 0.000000e+00, %146 ], [ %460, %457 ]
  %159 = phi float [ 0.000000e+00, %146 ], [ %461, %457 ]
  %160 = load i32, ptr %88, align 4, !tbaa !52
  %161 = icmp eq i32 %160, 0
  br i1 %161, label %474, label %464

162:                                              ; preds = %152, %457
  %163 = phi i32 [ %94, %152 ], [ %458, %457 ]
  %164 = phi float [ 0.000000e+00, %152 ], [ %461, %457 ]
  %165 = phi float [ 0.000000e+00, %152 ], [ %460, %457 ]
  %166 = phi float [ 0.000000e+00, %152 ], [ %459, %457 ]
  %167 = phi i64 [ %129, %152 ], [ %462, %457 ]
  %168 = load i64, ptr %81, align 8, !tbaa !53
  %169 = load i32, ptr %80, align 8, !tbaa !30
  %170 = icmp eq i32 %169, 4
  %171 = inttoptr i64 %168 to ptr
  br i1 %170, label %172, label %176

172:                                              ; preds = %162
  %173 = getelementptr inbounds i32, ptr %171, i64 %167
  %174 = load i32, ptr %173, align 4, !tbaa !31
  %175 = sext i32 %174 to i64
  br label %179

176:                                              ; preds = %162
  %177 = getelementptr inbounds i64, ptr %171, i64 %167
  %178 = load i64, ptr %177, align 8, !tbaa !32
  br label %179

179:                                              ; preds = %172, %176
  %180 = phi i64 [ %175, %172 ], [ %178, %176 ]
  %181 = load i64, ptr %82, align 8, !tbaa !54
  %182 = icmp eq i64 %181, 0
  br i1 %182, label %192, label %183

183:                                              ; preds = %179
  %184 = inttoptr i64 %181 to ptr
  br i1 %170, label %185, label %189

185:                                              ; preds = %183
  %186 = getelementptr inbounds i32, ptr %184, i64 %167
  %187 = load i32, ptr %186, align 4, !tbaa !31
  %188 = sext i32 %187 to i64
  br label %192

189:                                              ; preds = %183
  %190 = getelementptr inbounds i64, ptr %184, i64 %167
  %191 = load i64, ptr %190, align 8, !tbaa !32
  br label %192

192:                                              ; preds = %185, %189, %179
  %193 = phi i64 [ %167, %179 ], [ %188, %185 ], [ %191, %189 ]
  %194 = icmp slt i64 %180, 0
  br i1 %194, label %457, label %195

195:                                              ; preds = %192
  %196 = load i64, ptr %83, align 8, !tbaa !55
  %197 = icmp slt i64 %180, %196
  %198 = icmp sgt i64 %193, -1
  %199 = and i1 %198, %197
  %200 = load i64, ptr %13, align 8
  %201 = icmp slt i64 %193, %200
  %202 = select i1 %199, i1 %201, i1 false
  br i1 %202, label %203, label %457

203:                                              ; preds = %195
  %204 = mul i64 %200, %153
  %205 = add i64 %204, %193
  %206 = getelementptr inbounds float, ptr %20, i64 %205
  %207 = load float, ptr %206, align 4, !tbaa !17
  %208 = load i64, ptr %30, align 8, !tbaa !41
  %209 = inttoptr i64 %208 to ptr
  %210 = load i64, ptr %33, align 8, !tbaa !42
  %211 = inttoptr i64 %210 to ptr
  %212 = load i32, ptr %78, align 4, !tbaa !50
  %213 = icmp eq i32 %212, 0
  br i1 %213, label %251, label %214

214:                                              ; preds = %203
  %215 = load i64, ptr %27, align 8, !tbaa !40
  %216 = inttoptr i64 %215 to ptr
  %217 = load i64, ptr %24, align 8, !tbaa !25
  %218 = inttoptr i64 %217 to ptr
  %219 = mul i32 %212, %104
  %220 = zext i32 %163 to i64
  %221 = mul i64 %180, %220
  %222 = getelementptr float, ptr %218, i64 %221
  %223 = mul i64 %98, %220
  %224 = getelementptr float, ptr %216, i64 %223
  %225 = and i32 %212, 1
  %226 = icmp eq i32 %212, 1
  br i1 %226, label %229, label %227

227:                                              ; preds = %214
  %228 = and i32 %212, -2
  br label %255

229:                                              ; preds = %255, %214
  %230 = phi float [ poison, %214 ], [ %291, %255 ]
  %231 = phi float [ 0.000000e+00, %214 ], [ %291, %255 ]
  %232 = phi i32 [ 0, %214 ], [ %292, %255 ]
  %233 = icmp eq i32 %225, 0
  br i1 %233, label %251, label %234

234:                                              ; preds = %229
  %235 = add i32 %219, %232
  %236 = zext i32 %235 to i64
  %237 = getelementptr float, ptr %222, i64 %236
  %238 = load float, ptr %237, align 4, !tbaa !17
  %239 = getelementptr inbounds float, ptr %211, i64 %236
  %240 = load float, ptr %239, align 4, !tbaa !17
  %241 = fmul float %238, %240
  %242 = fadd float %231, %241
  %243 = getelementptr float, ptr %224, i64 %236
  %244 = load float, ptr %243, align 4, !tbaa !17
  %245 = add i32 %163, %235
  %246 = zext i32 %245 to i64
  %247 = getelementptr inbounds float, ptr %211, i64 %246
  %248 = load float, ptr %247, align 4, !tbaa !17
  %249 = fmul float %244, %248
  %250 = fadd float %242, %249
  br label %251

251:                                              ; preds = %234, %229, %203
  %252 = phi float [ 0.000000e+00, %203 ], [ %230, %229 ], [ %250, %234 ]
  %253 = load i32, ptr %55, align 4, !tbaa !49
  %254 = icmp eq i32 %253, 0
  br i1 %254, label %372, label %295

255:                                              ; preds = %255, %227
  %256 = phi float [ 0.000000e+00, %227 ], [ %291, %255 ]
  %257 = phi i32 [ 0, %227 ], [ %292, %255 ]
  %258 = phi i32 [ 0, %227 ], [ %293, %255 ]
  %259 = add i32 %219, %257
  %260 = zext i32 %259 to i64
  %261 = getelementptr float, ptr %222, i64 %260
  %262 = load float, ptr %261, align 4, !tbaa !17
  %263 = getelementptr inbounds float, ptr %211, i64 %260
  %264 = load float, ptr %263, align 4, !tbaa !17
  %265 = fmul float %262, %264
  %266 = fadd float %256, %265
  %267 = getelementptr float, ptr %224, i64 %260
  %268 = load float, ptr %267, align 4, !tbaa !17
  %269 = add i32 %163, %259
  %270 = zext i32 %269 to i64
  %271 = getelementptr inbounds float, ptr %211, i64 %270
  %272 = load float, ptr %271, align 4, !tbaa !17
  %273 = fmul float %268, %272
  %274 = fadd float %266, %273
  %275 = or disjoint i32 %257, 1
  %276 = add i32 %219, %275
  %277 = zext i32 %276 to i64
  %278 = getelementptr float, ptr %222, i64 %277
  %279 = load float, ptr %278, align 4, !tbaa !17
  %280 = getelementptr inbounds float, ptr %211, i64 %277
  %281 = load float, ptr %280, align 4, !tbaa !17
  %282 = fmul float %279, %281
  %283 = fadd float %274, %282
  %284 = getelementptr float, ptr %224, i64 %277
  %285 = load float, ptr %284, align 4, !tbaa !17
  %286 = add i32 %163, %276
  %287 = zext i32 %286 to i64
  %288 = getelementptr inbounds float, ptr %211, i64 %287
  %289 = load float, ptr %288, align 4, !tbaa !17
  %290 = fmul float %285, %289
  %291 = fadd float %283, %290
  %292 = add nuw i32 %257, 2
  %293 = add i32 %258, 2
  %294 = icmp eq i32 %293, %228
  br i1 %294, label %229, label %255, !llvm.loop !56

295:                                              ; preds = %251
  %296 = load i32, ptr %68, align 8, !tbaa !21
  %297 = icmp ugt i32 %296, %253
  br i1 %297, label %372, label %298

298:                                              ; preds = %295
  %299 = udiv i32 %253, %296
  %300 = mul i32 %299, %104
  %301 = zext i32 %300 to i64
  %302 = getelementptr inbounds float, ptr %211, i64 %301
  %303 = getelementptr float, ptr %209, i64 %301
  %304 = zext i32 %163 to i64
  %305 = zext i32 %253 to i64
  %306 = mul i64 %193, %305
  %307 = getelementptr float, ptr %303, i64 %306
  %308 = shl nuw nsw i64 %304, 3
  %309 = getelementptr inbounds i8, ptr %302, i64 %308
  %310 = tail call i32 @llvm.umax.i32(i32 %299, i32 1)
  %311 = and i32 %310, 3
  %312 = icmp ult i32 %299, 4
  br i1 %312, label %353, label %313

313:                                              ; preds = %298
  %314 = and i32 %310, -4
  br label %315

315:                                              ; preds = %315, %313
  %316 = phi i32 [ 0, %313 ], [ %350, %315 ]
  %317 = phi float [ %252, %313 ], [ %349, %315 ]
  %318 = phi i32 [ 0, %313 ], [ %351, %315 ]
  %319 = zext i32 %316 to i64
  %320 = getelementptr float, ptr %307, i64 %319
  %321 = load float, ptr %320, align 4, !tbaa !17
  %322 = getelementptr inbounds float, ptr %309, i64 %319
  %323 = load float, ptr %322, align 4, !tbaa !17
  %324 = fmul float %321, %323
  %325 = fadd float %317, %324
  %326 = or disjoint i32 %316, 1
  %327 = zext i32 %326 to i64
  %328 = getelementptr float, ptr %307, i64 %327
  %329 = load float, ptr %328, align 4, !tbaa !17
  %330 = getelementptr inbounds float, ptr %309, i64 %327
  %331 = load float, ptr %330, align 4, !tbaa !17
  %332 = fmul float %329, %331
  %333 = fadd float %325, %332
  %334 = or disjoint i32 %316, 2
  %335 = zext i32 %334 to i64
  %336 = getelementptr float, ptr %307, i64 %335
  %337 = load float, ptr %336, align 4, !tbaa !17
  %338 = getelementptr inbounds float, ptr %309, i64 %335
  %339 = load float, ptr %338, align 4, !tbaa !17
  %340 = fmul float %337, %339
  %341 = fadd float %333, %340
  %342 = or disjoint i32 %316, 3
  %343 = zext i32 %342 to i64
  %344 = getelementptr float, ptr %307, i64 %343
  %345 = load float, ptr %344, align 4, !tbaa !17
  %346 = getelementptr inbounds float, ptr %309, i64 %343
  %347 = load float, ptr %346, align 4, !tbaa !17
  %348 = fmul float %345, %347
  %349 = fadd float %341, %348
  %350 = add nuw i32 %316, 4
  %351 = add i32 %318, 4
  %352 = icmp eq i32 %351, %314
  br i1 %352, label %353, label %315, !llvm.loop !57

353:                                              ; preds = %315, %298
  %354 = phi float [ poison, %298 ], [ %349, %315 ]
  %355 = phi i32 [ 0, %298 ], [ %350, %315 ]
  %356 = phi float [ %252, %298 ], [ %349, %315 ]
  %357 = icmp eq i32 %311, 0
  br i1 %357, label %372, label %358

358:                                              ; preds = %353, %358
  %359 = phi i32 [ %369, %358 ], [ %355, %353 ]
  %360 = phi float [ %368, %358 ], [ %356, %353 ]
  %361 = phi i32 [ %370, %358 ], [ 0, %353 ]
  %362 = zext i32 %359 to i64
  %363 = getelementptr float, ptr %307, i64 %362
  %364 = load float, ptr %363, align 4, !tbaa !17
  %365 = getelementptr inbounds float, ptr %309, i64 %362
  %366 = load float, ptr %365, align 4, !tbaa !17
  %367 = fmul float %364, %366
  %368 = fadd float %360, %367
  %369 = add nuw i32 %359, 1
  %370 = add i32 %361, 1
  %371 = icmp eq i32 %370, %311
  br i1 %371, label %372, label %358, !llvm.loop !58

372:                                              ; preds = %353, %358, %295, %251
  %373 = phi float [ %252, %251 ], [ %252, %295 ], [ %354, %353 ], [ %368, %358 ]
  %374 = load i32, ptr %84, align 8, !tbaa !60
  switch i32 %374, label %405 [
    i32 1, label %375
    i32 2, label %378
    i32 3, label %385
    i32 4, label %394
    i32 5, label %399
    i32 6, label %401
  ]

375:                                              ; preds = %372
  %376 = fcmp ogt float %373, 0.000000e+00
  %377 = select i1 %376, float 1.000000e+00, float 0.000000e+00
  br label %405

378:                                              ; preds = %372
  %379 = fmul float %373, 0xBFF7154760000000
  %380 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %379) #5, !srcloc !61
  %381 = fadd float %380, 1.000000e+00
  %382 = fdiv float 1.000000e+00, %381
  %383 = fsub float 1.000000e+00, %382
  %384 = fmul float %382, %383
  br label %405

385:                                              ; preds = %372
  %386 = fmul float %373, -2.000000e+00
  %387 = fmul float %386, 0x3FF7154760000000
  %388 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %387) #5, !srcloc !61
  %389 = fadd float %388, 1.000000e+00
  %390 = fdiv float 2.000000e+00, %389
  %391 = fadd float %390, -1.000000e+00
  %392 = fmul float %391, %391
  %393 = fsub float 1.000000e+00, %392
  br label %405

394:                                              ; preds = %372
  %395 = fcmp ult float %373, 0.000000e+00
  br i1 %395, label %396, label %405

396:                                              ; preds = %394
  %397 = fmul float %373, 0x3FF7154760000000
  %398 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %397) #5, !srcloc !61
  br label %405

399:                                              ; preds = %372
  %400 = load float, ptr %85, align 8, !tbaa !62
  br label %405

401:                                              ; preds = %372
  %402 = fcmp ult float %373, 0.000000e+00
  br i1 %402, label %403, label %405

403:                                              ; preds = %401
  %404 = load float, ptr %85, align 8, !tbaa !62
  br label %405

405:                                              ; preds = %372, %375, %378, %385, %394, %396, %399, %401, %403
  %406 = phi float [ %400, %399 ], [ %393, %385 ], [ %384, %378 ], [ %377, %375 ], [ %398, %396 ], [ 1.000000e+00, %394 ], [ %404, %403 ], [ 1.000000e+00, %401 ], [ 1.000000e+00, %372 ]
  %407 = fmul float %207, %406
  %408 = load i32, ptr %4, align 8, !tbaa !38
  %409 = zext i32 %408 to i64
  %410 = mul i64 %180, %409
  %411 = getelementptr float, ptr %147, i64 %410
  %412 = load float, ptr %411, align 4, !tbaa !17
  %413 = mul i64 %98, %409
  %414 = getelementptr float, ptr %148, i64 %413
  %415 = load float, ptr %414, align 4, !tbaa !17
  %416 = load i32, ptr %68, align 8, !tbaa !21
  %417 = zext i32 %416 to i64
  %418 = mul i64 %14, %417
  %419 = getelementptr float, ptr %17, i64 %418
  %420 = getelementptr float, ptr %419, i64 %205
  %421 = load float, ptr %420, align 4, !tbaa !17
  %422 = load i64, ptr %86, align 8, !tbaa !22
  %423 = icmp eq i64 %422, 0
  br i1 %423, label %428, label %424

424:                                              ; preds = %405
  %425 = inttoptr i64 %422 to ptr
  %426 = getelementptr inbounds float, ptr %425, i64 %205
  %427 = load float, ptr %426, align 4, !tbaa !17
  br label %428

428:                                              ; preds = %405, %424
  %429 = phi float [ %427, %424 ], [ 1.000000e+00, %405 ]
  %430 = fmul float %421, %429
  %431 = fmul float %67, %430
  %432 = fmul float %116, %431
  %433 = load float, ptr %154, align 4, !tbaa !17
  %434 = fmul float %407, %433
  %435 = fadd float %434, %432
  %436 = load i32, ptr %87, align 8, !tbaa !63
  %437 = icmp eq i32 %436, 0
  br i1 %437, label %441, label %438

438:                                              ; preds = %428
  %439 = mul i64 %193, %409
  %440 = getelementptr float, ptr %149, i64 %439
  store float %435, ptr %440, align 4, !tbaa !17
  br label %445

441:                                              ; preds = %428
  %442 = getelementptr float, ptr %150, i64 %410
  %443 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %442, float %435) #5, !srcloc !64
  %444 = load i32, ptr %4, align 8, !tbaa !38
  br label %445

445:                                              ; preds = %441, %438
  %446 = phi i32 [ %444, %441 ], [ %408, %438 ]
  %447 = add i32 %446, %101
  %448 = zext i32 %447 to i64
  %449 = getelementptr inbounds float, ptr %35, i64 %448
  %450 = load float, ptr %449, align 4, !tbaa !17
  %451 = fmul float %407, %450
  %452 = fadd float %164, %451
  %453 = fmul float %407, %412
  %454 = fadd float %165, %453
  %455 = fmul float %407, %415
  %456 = fadd float %166, %455
  br label %457

457:                                              ; preds = %192, %195, %445
  %458 = phi i32 [ %446, %445 ], [ %163, %195 ], [ %163, %192 ]
  %459 = phi float [ %456, %445 ], [ %166, %195 ], [ %166, %192 ]
  %460 = phi float [ %454, %445 ], [ %165, %195 ], [ %165, %192 ]
  %461 = phi float [ %452, %445 ], [ %164, %195 ], [ %164, %192 ]
  %462 = add nuw nsw i64 %167, 1
  %463 = icmp slt i64 %462, %140
  br i1 %463, label %162, label %155, !llvm.loop !65

464:                                              ; preds = %155
  %465 = load i32, ptr %87, align 8, !tbaa !63
  %466 = icmp eq i32 %465, 0
  %467 = zext i32 %156 to i64
  %468 = mul i64 %98, %467
  %469 = getelementptr float, ptr %41, i64 %468
  %470 = getelementptr float, ptr %469, i64 %100
  br i1 %466, label %472, label %471

471:                                              ; preds = %464
  store float %159, ptr %470, align 4, !tbaa !17
  br label %479

472:                                              ; preds = %464
  %473 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %470, float %159) #5, !srcloc !64
  br label %479

474:                                              ; preds = %155
  %475 = zext i32 %156 to i64
  %476 = mul i64 %98, %475
  %477 = getelementptr float, ptr %41, i64 %476
  %478 = getelementptr float, ptr %477, i64 %100
  store float %159, ptr %478, align 4, !tbaa !17
  br label %479

479:                                              ; preds = %471, %472, %474
  %480 = load i32, ptr %87, align 8, !tbaa !63
  %481 = icmp eq i32 %480, 0
  br i1 %481, label %490, label %482

482:                                              ; preds = %479
  %483 = mul i64 %98, %89
  %484 = getelementptr float, ptr %53, i64 %483
  %485 = getelementptr float, ptr %484, i64 %100
  store float %158, ptr %485, align 4, !tbaa !17
  %486 = load i32, ptr %4, align 8, !tbaa !38
  %487 = zext i32 %486 to i64
  %488 = getelementptr float, ptr %484, i64 %487
  %489 = getelementptr float, ptr %488, i64 %100
  store float %157, ptr %489, align 4, !tbaa !17
  br label %498

490:                                              ; preds = %479
  %491 = getelementptr inbounds float, ptr %47, i64 %100
  %492 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %491, float %158) #5, !srcloc !64
  %493 = load i32, ptr %4, align 8, !tbaa !38
  %494 = zext i32 %493 to i64
  %495 = getelementptr inbounds float, ptr %47, i64 %494
  %496 = getelementptr inbounds float, ptr %495, i64 %100
  %497 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %496, float %157) #5, !srcloc !64
  br label %498

498:                                              ; preds = %490, %482
  %499 = icmp ne i32 %106, 0
  %500 = select i1 %499, i1 true, i1 %90
  br i1 %500, label %793, label %501

501:                                              ; preds = %498
  %502 = mul i32 %104, %69
  %503 = zext i32 %104 to i64
  %504 = mul i64 %98, %89
  %505 = getelementptr float, ptr %53, i64 %504
  br label %506

506:                                              ; preds = %501, %790
  %507 = phi i32 [ 0, %501 ], [ %791, %790 ]
  %508 = add i32 %507, %502
  br i1 %151, label %509, label %514

509:                                              ; preds = %506
  %510 = zext i32 %508 to i64
  %511 = getelementptr inbounds float, ptr %35, i64 %510
  %512 = getelementptr float, ptr %44, i64 %510
  %513 = getelementptr float, ptr %32, i64 %510
  br label %522

514:                                              ; preds = %781, %506
  %515 = phi float [ 0.000000e+00, %506 ], [ %782, %781 ]
  %516 = load i32, ptr %4, align 8, !tbaa !38
  %517 = shl i32 %516, 1
  %518 = add i32 %517, %508
  %519 = load i32, ptr %87, align 8, !tbaa !63
  %520 = icmp eq i32 %519, 0
  %521 = zext i32 %518 to i64
  br i1 %520, label %787, label %785

522:                                              ; preds = %509, %781
  %523 = phi i64 [ %129, %509 ], [ %783, %781 ]
  %524 = phi float [ 0.000000e+00, %509 ], [ %782, %781 ]
  %525 = load i64, ptr %81, align 8, !tbaa !53
  %526 = load i32, ptr %80, align 8, !tbaa !30
  %527 = icmp eq i32 %526, 4
  %528 = inttoptr i64 %525 to ptr
  br i1 %527, label %529, label %533

529:                                              ; preds = %522
  %530 = getelementptr inbounds i32, ptr %528, i64 %523
  %531 = load i32, ptr %530, align 4, !tbaa !31
  %532 = sext i32 %531 to i64
  br label %536

533:                                              ; preds = %522
  %534 = getelementptr inbounds i64, ptr %528, i64 %523
  %535 = load i64, ptr %534, align 8, !tbaa !32
  br label %536

536:                                              ; preds = %529, %533
  %537 = phi i64 [ %532, %529 ], [ %535, %533 ]
  %538 = load i64, ptr %82, align 8, !tbaa !54
  %539 = icmp eq i64 %538, 0
  br i1 %539, label %549, label %540

540:                                              ; preds = %536
  %541 = inttoptr i64 %538 to ptr
  br i1 %527, label %542, label %546

542:                                              ; preds = %540
  %543 = getelementptr inbounds i32, ptr %541, i64 %523
  %544 = load i32, ptr %543, align 4, !tbaa !31
  %545 = sext i32 %544 to i64
  br label %549

546:                                              ; preds = %540
  %547 = getelementptr inbounds i64, ptr %541, i64 %523
  %548 = load i64, ptr %547, align 8, !tbaa !32
  br label %549

549:                                              ; preds = %542, %546, %536
  %550 = phi i64 [ %523, %536 ], [ %545, %542 ], [ %548, %546 ]
  %551 = icmp slt i64 %537, 0
  br i1 %551, label %781, label %552

552:                                              ; preds = %549
  %553 = load i64, ptr %83, align 8, !tbaa !55
  %554 = icmp slt i64 %537, %553
  %555 = icmp sgt i64 %550, -1
  %556 = and i1 %555, %554
  %557 = load i64, ptr %13, align 8
  %558 = icmp slt i64 %550, %557
  %559 = select i1 %556, i1 %558, i1 false
  br i1 %559, label %560, label %781

560:                                              ; preds = %552
  %561 = mul i64 %557, %503
  %562 = load i64, ptr %30, align 8, !tbaa !41
  %563 = inttoptr i64 %562 to ptr
  %564 = load i64, ptr %33, align 8, !tbaa !42
  %565 = inttoptr i64 %564 to ptr
  %566 = load i32, ptr %78, align 4, !tbaa !50
  %567 = icmp eq i32 %566, 0
  br i1 %567, label %606, label %568

568:                                              ; preds = %560
  %569 = load i64, ptr %27, align 8, !tbaa !40
  %570 = inttoptr i64 %569 to ptr
  %571 = load i64, ptr %24, align 8, !tbaa !25
  %572 = inttoptr i64 %571 to ptr
  %573 = mul i32 %566, %104
  %574 = load i32, ptr %4, align 8, !tbaa !38
  %575 = zext i32 %574 to i64
  %576 = mul i64 %537, %575
  %577 = getelementptr float, ptr %572, i64 %576
  %578 = mul i64 %98, %575
  %579 = getelementptr float, ptr %570, i64 %578
  %580 = and i32 %566, 1
  %581 = icmp eq i32 %566, 1
  br i1 %581, label %584, label %582

582:                                              ; preds = %568
  %583 = and i32 %566, -2
  br label %610

584:                                              ; preds = %610, %568
  %585 = phi float [ poison, %568 ], [ %646, %610 ]
  %586 = phi float [ 0.000000e+00, %568 ], [ %646, %610 ]
  %587 = phi i32 [ 0, %568 ], [ %647, %610 ]
  %588 = icmp eq i32 %580, 0
  br i1 %588, label %606, label %589

589:                                              ; preds = %584
  %590 = add i32 %573, %587
  %591 = zext i32 %590 to i64
  %592 = getelementptr float, ptr %577, i64 %591
  %593 = load float, ptr %592, align 4, !tbaa !17
  %594 = getelementptr inbounds float, ptr %565, i64 %591
  %595 = load float, ptr %594, align 4, !tbaa !17
  %596 = fmul float %593, %595
  %597 = fadd float %586, %596
  %598 = getelementptr float, ptr %579, i64 %591
  %599 = load float, ptr %598, align 4, !tbaa !17
  %600 = add i32 %574, %590
  %601 = zext i32 %600 to i64
  %602 = getelementptr inbounds float, ptr %565, i64 %601
  %603 = load float, ptr %602, align 4, !tbaa !17
  %604 = fmul float %599, %603
  %605 = fadd float %597, %604
  br label %606

606:                                              ; preds = %589, %584, %560
  %607 = phi float [ 0.000000e+00, %560 ], [ %585, %584 ], [ %605, %589 ]
  %608 = load i32, ptr %55, align 4, !tbaa !49
  %609 = icmp eq i32 %608, 0
  br i1 %609, label %728, label %650

610:                                              ; preds = %610, %582
  %611 = phi float [ 0.000000e+00, %582 ], [ %646, %610 ]
  %612 = phi i32 [ 0, %582 ], [ %647, %610 ]
  %613 = phi i32 [ 0, %582 ], [ %648, %610 ]
  %614 = add i32 %573, %612
  %615 = zext i32 %614 to i64
  %616 = getelementptr float, ptr %577, i64 %615
  %617 = load float, ptr %616, align 4, !tbaa !17
  %618 = getelementptr inbounds float, ptr %565, i64 %615
  %619 = load float, ptr %618, align 4, !tbaa !17
  %620 = fmul float %617, %619
  %621 = fadd float %611, %620
  %622 = getelementptr float, ptr %579, i64 %615
  %623 = load float, ptr %622, align 4, !tbaa !17
  %624 = add i32 %574, %614
  %625 = zext i32 %624 to i64
  %626 = getelementptr inbounds float, ptr %565, i64 %625
  %627 = load float, ptr %626, align 4, !tbaa !17
  %628 = fmul float %623, %627
  %629 = fadd float %621, %628
  %630 = or disjoint i32 %612, 1
  %631 = add i32 %573, %630
  %632 = zext i32 %631 to i64
  %633 = getelementptr float, ptr %577, i64 %632
  %634 = load float, ptr %633, align 4, !tbaa !17
  %635 = getelementptr inbounds float, ptr %565, i64 %632
  %636 = load float, ptr %635, align 4, !tbaa !17
  %637 = fmul float %634, %636
  %638 = fadd float %629, %637
  %639 = getelementptr float, ptr %579, i64 %632
  %640 = load float, ptr %639, align 4, !tbaa !17
  %641 = add i32 %574, %631
  %642 = zext i32 %641 to i64
  %643 = getelementptr inbounds float, ptr %565, i64 %642
  %644 = load float, ptr %643, align 4, !tbaa !17
  %645 = fmul float %640, %644
  %646 = fadd float %638, %645
  %647 = add nuw i32 %612, 2
  %648 = add i32 %613, 2
  %649 = icmp eq i32 %648, %583
  br i1 %649, label %584, label %610, !llvm.loop !56

650:                                              ; preds = %606
  %651 = load i32, ptr %68, align 8, !tbaa !21
  %652 = icmp ugt i32 %651, %608
  br i1 %652, label %728, label %653

653:                                              ; preds = %650
  %654 = udiv i32 %608, %651
  %655 = mul i32 %654, %104
  %656 = zext i32 %655 to i64
  %657 = getelementptr inbounds float, ptr %565, i64 %656
  %658 = getelementptr float, ptr %563, i64 %656
  %659 = load i32, ptr %4, align 8, !tbaa !38
  %660 = zext i32 %659 to i64
  %661 = zext i32 %608 to i64
  %662 = mul i64 %550, %661
  %663 = getelementptr float, ptr %658, i64 %662
  %664 = shl nuw nsw i64 %660, 3
  %665 = getelementptr inbounds i8, ptr %657, i64 %664
  %666 = tail call i32 @llvm.umax.i32(i32 %654, i32 1)
  %667 = and i32 %666, 3
  %668 = icmp ult i32 %654, 4
  br i1 %668, label %709, label %669

669:                                              ; preds = %653
  %670 = and i32 %666, -4
  br label %671

671:                                              ; preds = %671, %669
  %672 = phi i32 [ 0, %669 ], [ %706, %671 ]
  %673 = phi float [ %607, %669 ], [ %705, %671 ]
  %674 = phi i32 [ 0, %669 ], [ %707, %671 ]
  %675 = zext i32 %672 to i64
  %676 = getelementptr float, ptr %663, i64 %675
  %677 = load float, ptr %676, align 4, !tbaa !17
  %678 = getelementptr inbounds float, ptr %665, i64 %675
  %679 = load float, ptr %678, align 4, !tbaa !17
  %680 = fmul float %677, %679
  %681 = fadd float %673, %680
  %682 = or disjoint i32 %672, 1
  %683 = zext i32 %682 to i64
  %684 = getelementptr float, ptr %663, i64 %683
  %685 = load float, ptr %684, align 4, !tbaa !17
  %686 = getelementptr inbounds float, ptr %665, i64 %683
  %687 = load float, ptr %686, align 4, !tbaa !17
  %688 = fmul float %685, %687
  %689 = fadd float %681, %688
  %690 = or disjoint i32 %672, 2
  %691 = zext i32 %690 to i64
  %692 = getelementptr float, ptr %663, i64 %691
  %693 = load float, ptr %692, align 4, !tbaa !17
  %694 = getelementptr inbounds float, ptr %665, i64 %691
  %695 = load float, ptr %694, align 4, !tbaa !17
  %696 = fmul float %693, %695
  %697 = fadd float %689, %696
  %698 = or disjoint i32 %672, 3
  %699 = zext i32 %698 to i64
  %700 = getelementptr float, ptr %663, i64 %699
  %701 = load float, ptr %700, align 4, !tbaa !17
  %702 = getelementptr inbounds float, ptr %665, i64 %699
  %703 = load float, ptr %702, align 4, !tbaa !17
  %704 = fmul float %701, %703
  %705 = fadd float %697, %704
  %706 = add nuw i32 %672, 4
  %707 = add i32 %674, 4
  %708 = icmp eq i32 %707, %670
  br i1 %708, label %709, label %671, !llvm.loop !57

709:                                              ; preds = %671, %653
  %710 = phi float [ poison, %653 ], [ %705, %671 ]
  %711 = phi i32 [ 0, %653 ], [ %706, %671 ]
  %712 = phi float [ %607, %653 ], [ %705, %671 ]
  %713 = icmp eq i32 %667, 0
  br i1 %713, label %728, label %714

714:                                              ; preds = %709, %714
  %715 = phi i32 [ %725, %714 ], [ %711, %709 ]
  %716 = phi float [ %724, %714 ], [ %712, %709 ]
  %717 = phi i32 [ %726, %714 ], [ 0, %709 ]
  %718 = zext i32 %715 to i64
  %719 = getelementptr float, ptr %663, i64 %718
  %720 = load float, ptr %719, align 4, !tbaa !17
  %721 = getelementptr inbounds float, ptr %665, i64 %718
  %722 = load float, ptr %721, align 4, !tbaa !17
  %723 = fmul float %720, %722
  %724 = fadd float %716, %723
  %725 = add nuw i32 %715, 1
  %726 = add i32 %717, 1
  %727 = icmp eq i32 %726, %667
  br i1 %727, label %728, label %714, !llvm.loop !66

728:                                              ; preds = %709, %714, %650, %606
  %729 = phi float [ %607, %606 ], [ %607, %650 ], [ %710, %709 ], [ %724, %714 ]
  %730 = getelementptr float, ptr %20, i64 %561
  %731 = getelementptr float, ptr %730, i64 %550
  %732 = load float, ptr %731, align 4, !tbaa !17
  %733 = load i32, ptr %84, align 8, !tbaa !60
  switch i32 %733, label %764 [
    i32 1, label %734
    i32 2, label %737
    i32 3, label %744
    i32 4, label %753
    i32 5, label %758
    i32 6, label %760
  ]

734:                                              ; preds = %728
  %735 = fcmp ogt float %729, 0.000000e+00
  %736 = select i1 %735, float 1.000000e+00, float 0.000000e+00
  br label %764

737:                                              ; preds = %728
  %738 = fmul float %729, 0xBFF7154760000000
  %739 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %738) #5, !srcloc !61
  %740 = fadd float %739, 1.000000e+00
  %741 = fdiv float 1.000000e+00, %740
  %742 = fsub float 1.000000e+00, %741
  %743 = fmul float %741, %742
  br label %764

744:                                              ; preds = %728
  %745 = fmul float %729, -2.000000e+00
  %746 = fmul float %745, 0x3FF7154760000000
  %747 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %746) #5, !srcloc !61
  %748 = fadd float %747, 1.000000e+00
  %749 = fdiv float 2.000000e+00, %748
  %750 = fadd float %749, -1.000000e+00
  %751 = fmul float %750, %750
  %752 = fsub float 1.000000e+00, %751
  br label %764

753:                                              ; preds = %728
  %754 = fcmp ult float %729, 0.000000e+00
  br i1 %754, label %755, label %764

755:                                              ; preds = %753
  %756 = fmul float %729, 0x3FF7154760000000
  %757 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %756) #5, !srcloc !61
  br label %764

758:                                              ; preds = %728
  %759 = load float, ptr %85, align 8, !tbaa !62
  br label %764

760:                                              ; preds = %728
  %761 = fcmp ult float %729, 0.000000e+00
  br i1 %761, label %762, label %764

762:                                              ; preds = %760
  %763 = load float, ptr %85, align 8, !tbaa !62
  br label %764

764:                                              ; preds = %728, %734, %737, %744, %753, %755, %758, %760, %762
  %765 = phi float [ %759, %758 ], [ %752, %744 ], [ %743, %737 ], [ %736, %734 ], [ %757, %755 ], [ 1.000000e+00, %753 ], [ %763, %762 ], [ 1.000000e+00, %760 ], [ 1.000000e+00, %728 ]
  %766 = fmul float %732, %765
  %767 = load i32, ptr %4, align 8, !tbaa !38
  %768 = zext i32 %767 to i64
  %769 = shl nuw nsw i64 %768, 3
  %770 = getelementptr inbounds i8, ptr %511, i64 %769
  %771 = load float, ptr %770, align 4, !tbaa !17
  %772 = fmul float %766, %771
  %773 = load i32, ptr %55, align 4, !tbaa !49
  %774 = zext i32 %773 to i64
  %775 = mul i64 %550, %774
  %776 = getelementptr float, ptr %512, i64 %775
  store float %772, ptr %776, align 4, !tbaa !17
  %777 = getelementptr float, ptr %513, i64 %775
  %778 = load float, ptr %777, align 4, !tbaa !17
  %779 = fmul float %766, %778
  %780 = fadd float %524, %779
  br label %781

781:                                              ; preds = %549, %552, %764
  %782 = phi float [ %780, %764 ], [ %524, %552 ], [ %524, %549 ]
  %783 = add nuw nsw i64 %523, 1
  %784 = icmp slt i64 %783, %140
  br i1 %784, label %522, label %514, !llvm.loop !67

785:                                              ; preds = %514
  %786 = getelementptr float, ptr %505, i64 %521
  store float %515, ptr %786, align 4, !tbaa !17
  br label %790

787:                                              ; preds = %514
  %788 = getelementptr inbounds float, ptr %47, i64 %521
  %789 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %788, float %515) #5, !srcloc !64
  br label %790

790:                                              ; preds = %787, %785
  %791 = add nuw i32 %507, 1
  %792 = icmp ult i32 %791, %69
  br i1 %792, label %506, label %793, !llvm.loop !68

793:                                              ; preds = %790, %498, %139
  %794 = add i64 %93, %12
  %795 = icmp ult i64 %794, %7
  br i1 %795, label %92, label %91, !llvm.loop !69
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_backward_reduce_source_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 176
  %3 = load i64, ptr %2, align 8, !tbaa !55
  %4 = getelementptr inbounds i8, ptr %0, i64 200
  %5 = load i32, ptr %4, align 8, !tbaa !38
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 144
  %14 = load i64, ptr %13, align 8, !tbaa !47
  %15 = inttoptr i64 %14 to ptr
  %16 = getelementptr inbounds i8, ptr %0, i64 104
  %17 = load i64, ptr %16, align 8, !tbaa !43
  %18 = inttoptr i64 %17 to ptr
  %19 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %20 = zext nneg i32 %19 to i64
  %21 = mul nuw nsw i64 %20, %11
  %22 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %23 = zext nneg i32 %22 to i64
  %24 = add nuw nsw i64 %21, %23
  %25 = icmp ult i64 %24, %7
  br i1 %25, label %26, label %41

26:                                               ; preds = %1
  %27 = getelementptr inbounds i8, ptr %0, i64 24
  %28 = load i64, ptr %27, align 8, !tbaa !70
  %29 = getelementptr inbounds i8, ptr %0, i64 216
  %30 = load i32, ptr %29, align 8, !tbaa !30
  %31 = icmp eq i32 %30, 4
  %32 = inttoptr i64 %28 to ptr
  %33 = getelementptr inbounds i8, ptr %0, i64 192
  %34 = load i64, ptr %33, align 8
  %35 = getelementptr inbounds i8, ptr %0, i64 32
  %36 = load i64, ptr %35, align 8
  %37 = inttoptr i64 %36 to ptr
  %38 = getelementptr inbounds i8, ptr %0, i64 236
  %39 = load i32, ptr %38, align 4
  %40 = icmp eq i32 %39, 0
  br label %42

41:                                               ; preds = %109, %1
  ret void

42:                                               ; preds = %26, %109
  %43 = phi i64 [ %24, %26 ], [ %110, %109 ]
  %44 = freeze i64 %43
  %45 = freeze i64 %6
  %46 = udiv i64 %44, %45
  %47 = mul i64 %46, %45
  %48 = sub i64 %44, %47
  br i1 %31, label %49, label %53

49:                                               ; preds = %42
  %50 = getelementptr inbounds i32, ptr %32, i64 %46
  %51 = load i32, ptr %50, align 4, !tbaa !31
  %52 = sext i32 %51 to i64
  br label %56

53:                                               ; preds = %42
  %54 = getelementptr inbounds i64, ptr %32, i64 %46
  %55 = load i64, ptr %54, align 8, !tbaa !32
  br label %56

56:                                               ; preds = %49, %53
  %57 = phi i64 [ %52, %49 ], [ %55, %53 ]
  %58 = add nuw i64 %46, 1
  br i1 %31, label %59, label %63

59:                                               ; preds = %56
  %60 = getelementptr inbounds i32, ptr %32, i64 %58
  %61 = load i32, ptr %60, align 4, !tbaa !31
  %62 = sext i32 %61 to i64
  br label %66

63:                                               ; preds = %56
  %64 = getelementptr inbounds i64, ptr %32, i64 %58
  %65 = load i64, ptr %64, align 8, !tbaa !32
  br label %66

66:                                               ; preds = %59, %63
  %67 = phi i64 [ %62, %59 ], [ %65, %63 ]
  %68 = icmp slt i64 %57, 0
  %69 = icmp slt i64 %67, %57
  %70 = or i1 %68, %69
  %71 = icmp ugt i64 %67, %34
  %72 = select i1 %70, i1 true, i1 %71
  br i1 %72, label %109, label %73

73:                                               ; preds = %66
  %74 = getelementptr float, ptr %15, i64 %48
  %75 = icmp slt i64 %57, %67
  br i1 %75, label %78, label %76

76:                                               ; preds = %98, %73
  %77 = phi float [ 0.000000e+00, %73 ], [ %99, %98 ]
  br i1 %40, label %106, label %102

78:                                               ; preds = %73, %98
  %79 = phi i64 [ %100, %98 ], [ %57, %73 ]
  %80 = phi float [ %99, %98 ], [ 0.000000e+00, %73 ]
  br i1 %31, label %81, label %85

81:                                               ; preds = %78
  %82 = getelementptr inbounds i32, ptr %37, i64 %79
  %83 = load i32, ptr %82, align 4, !tbaa !31
  %84 = sext i32 %83 to i64
  br label %88

85:                                               ; preds = %78
  %86 = getelementptr inbounds i64, ptr %37, i64 %79
  %87 = load i64, ptr %86, align 8, !tbaa !32
  br label %88

88:                                               ; preds = %81, %85
  %89 = phi i64 [ %84, %81 ], [ %87, %85 ]
  %90 = icmp sgt i64 %89, -1
  %91 = icmp slt i64 %89, %34
  %92 = and i1 %90, %91
  br i1 %92, label %93, label %98

93:                                               ; preds = %88
  %94 = mul i64 %89, %6
  %95 = getelementptr float, ptr %74, i64 %94
  %96 = load float, ptr %95, align 4, !tbaa !17
  %97 = fadd float %80, %96
  br label %98

98:                                               ; preds = %88, %93
  %99 = phi float [ %97, %93 ], [ %80, %88 ]
  %100 = add nuw nsw i64 %79, 1
  %101 = icmp slt i64 %100, %67
  br i1 %101, label %78, label %76, !llvm.loop !71

102:                                              ; preds = %76
  %103 = getelementptr inbounds float, ptr %18, i64 %43
  %104 = load float, ptr %103, align 4, !tbaa !17
  %105 = fadd float %77, %104
  br label %106

106:                                              ; preds = %102, %76
  %107 = phi float [ %105, %102 ], [ %77, %76 ]
  %108 = getelementptr inbounds float, ptr %18, i64 %43
  store float %107, ptr %108, align 4, !tbaa !17
  br label %109

109:                                              ; preds = %66, %106
  %110 = add i64 %43, %12
  %111 = icmp ult i64 %110, %7
  br i1 %111, label %42, label %41, !llvm.loop !72
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_backward_reduce_weights_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 200
  %3 = load i32, ptr %2, align 8, !tbaa !38
  %4 = shl i32 %3, 1
  %5 = getelementptr inbounds i8, ptr %0, i64 204
  %6 = load i32, ptr %5, align 4, !tbaa !49
  %7 = add i32 %4, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 152
  %14 = load i64, ptr %13, align 8, !tbaa !48
  %15 = inttoptr i64 %14 to ptr
  %16 = getelementptr inbounds i8, ptr %0, i64 128
  %17 = load i64, ptr %16, align 8, !tbaa !46
  %18 = inttoptr i64 %17 to ptr
  %19 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %20 = zext nneg i32 %19 to i64
  %21 = mul nuw nsw i64 %20, %11
  %22 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %23 = zext nneg i32 %22 to i64
  %24 = add nuw nsw i64 %21, %23
  %25 = zext i32 %7 to i64
  %26 = icmp ult i64 %24, %25
  br i1 %26, label %27, label %39

27:                                               ; preds = %1
  %28 = getelementptr inbounds i8, ptr %0, i64 184
  %29 = load i64, ptr %28, align 8, !tbaa !20
  %30 = icmp sgt i64 %29, 0
  %31 = and i64 %29, 3
  %32 = icmp ult i64 %29, 4
  %33 = and i64 %29, 9223372036854775804
  %34 = icmp eq i64 %31, 0
  br label %35

35:                                               ; preds = %27, %55
  %36 = phi i64 [ %24, %27 ], [ %58, %55 ]
  %37 = getelementptr float, ptr %15, i64 %36
  br i1 %30, label %38, label %55

38:                                               ; preds = %35
  br i1 %32, label %40, label %60

39:                                               ; preds = %55, %1
  ret void

40:                                               ; preds = %60, %38
  %41 = phi float [ poison, %38 ], [ %82, %60 ]
  %42 = phi i64 [ 0, %38 ], [ %83, %60 ]
  %43 = phi float [ 0.000000e+00, %38 ], [ %82, %60 ]
  br i1 %34, label %55, label %44

44:                                               ; preds = %40, %44
  %45 = phi i64 [ %52, %44 ], [ %42, %40 ]
  %46 = phi float [ %51, %44 ], [ %43, %40 ]
  %47 = phi i64 [ %53, %44 ], [ 0, %40 ]
  %48 = mul i64 %45, %25
  %49 = getelementptr float, ptr %37, i64 %48
  %50 = load float, ptr %49, align 4, !tbaa !17
  %51 = fadd float %46, %50
  %52 = add nuw nsw i64 %45, 1
  %53 = add i64 %47, 1
  %54 = icmp eq i64 %53, %31
  br i1 %54, label %55, label %44, !llvm.loop !73

55:                                               ; preds = %40, %44, %35
  %56 = phi float [ 0.000000e+00, %35 ], [ %41, %40 ], [ %51, %44 ]
  %57 = getelementptr inbounds float, ptr %18, i64 %36
  store float %56, ptr %57, align 4, !tbaa !17
  %58 = add nuw i64 %36, %12
  %59 = icmp ult i64 %58, %25
  br i1 %59, label %35, label %39, !llvm.loop !74

60:                                               ; preds = %38, %60
  %61 = phi i64 [ %83, %60 ], [ 0, %38 ]
  %62 = phi float [ %82, %60 ], [ 0.000000e+00, %38 ]
  %63 = phi i64 [ %84, %60 ], [ 0, %38 ]
  %64 = mul i64 %61, %25
  %65 = getelementptr float, ptr %37, i64 %64
  %66 = load float, ptr %65, align 4, !tbaa !17
  %67 = fadd float %62, %66
  %68 = or disjoint i64 %61, 1
  %69 = mul i64 %68, %25
  %70 = getelementptr float, ptr %37, i64 %69
  %71 = load float, ptr %70, align 4, !tbaa !17
  %72 = fadd float %67, %71
  %73 = or disjoint i64 %61, 2
  %74 = mul i64 %73, %25
  %75 = getelementptr float, ptr %37, i64 %74
  %76 = load float, ptr %75, align 4, !tbaa !17
  %77 = fadd float %72, %76
  %78 = or disjoint i64 %61, 3
  %79 = mul i64 %78, %25
  %80 = getelementptr float, ptr %37, i64 %79
  %81 = load float, ptr %80, align 4, !tbaa !17
  %82 = fadd float %77, %81
  %83 = add nuw nsw i64 %61, 4
  %84 = add i64 %63, 4
  %85 = icmp eq i64 %84, %33
  br i1 %85, label %40, label %60, !llvm.loop !75
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umax.i32(i32, i32) #4

attributes #0 = { mustprogress nofree norecurse nosync nounwind memory(write, argmem: readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #5 = { convergent nounwind }

!nvvm.annotations = !{!0, !1, !2, !3, !4}
!llvm.module.flags = !{!5, !6, !7}
!llvm.ident = !{!8}

!0 = !{ptr @nvk_cudnn_gnn_mha_gat_backward_zero_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_gnn_mha_gat_backward_scores_f32_v1, !"kernel", i32 1}
!2 = !{ptr @nvk_cudnn_gnn_mha_gat_backward_features_f32_v1, !"kernel", i32 1}
!3 = !{ptr @nvk_cudnn_gnn_mha_gat_backward_reduce_source_f32_v1, !"kernel", i32 1}
!4 = !{ptr @nvk_cudnn_gnn_mha_gat_backward_reduce_weights_f32_v1, !"kernel", i32 1}
!5 = !{i32 1, !"wchar_size", i32 4}
!6 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!7 = !{i32 7, !"frame-pointer", i32 2}
!8 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!9 = !{!10, !11, i64 160}
!10 = !{!"_ZTS37nvk_cudnn_gnn_mha_gat_backward_params", !11, i64 0, !11, i64 8, !11, i64 16, !11, i64 24, !11, i64 32, !11, i64 40, !11, i64 48, !11, i64 56, !11, i64 64, !11, i64 72, !11, i64 80, !11, i64 88, !11, i64 96, !11, i64 104, !11, i64 112, !11, i64 120, !11, i64 128, !11, i64 136, !11, i64 144, !11, i64 152, !11, i64 160, !11, i64 168, !11, i64 176, !11, i64 184, !11, i64 192, !14, i64 200, !14, i64 204, !14, i64 208, !14, i64 212, !14, i64 216, !14, i64 220, !14, i64 224, !14, i64 228, !14, i64 232, !14, i64 236, !15, i64 240}
!11 = !{!"long long", !12, i64 0}
!12 = !{!"omnipotent char", !13, i64 0}
!13 = !{!"Simple C++ TBAA"}
!14 = !{!"int", !12, i64 0}
!15 = !{!"float", !12, i64 0}
!16 = !{!10, !11, i64 168}
!17 = !{!15, !15, i64 0}
!18 = distinct !{!18, !19}
!19 = !{!"llvm.loop.mustprogress"}
!20 = !{!10, !11, i64 184}
!21 = !{!10, !14, i64 208}
!22 = !{!10, !11, i64 88}
!23 = !{!10, !11, i64 96}
!24 = !{!10, !11, i64 40}
!25 = !{!10, !11, i64 48}
!26 = !{!10, !11, i64 136}
!27 = !{!10, !14, i64 228}
!28 = !{!10, !11, i64 80}
!29 = !{!10, !11, i64 0}
!30 = !{!10, !14, i64 216}
!31 = !{!14, !14, i64 0}
!32 = !{!11, !11, i64 0}
!33 = distinct !{!33, !19}
!34 = distinct !{!34, !19}
!35 = distinct !{!35, !19}
!36 = distinct !{!36, !19}
!37 = distinct !{!37, !19}
!38 = !{!10, !14, i64 200}
!39 = !{!10, !11, i64 192}
!40 = !{!10, !11, i64 56}
!41 = !{!10, !11, i64 64}
!42 = !{!10, !11, i64 72}
!43 = !{!10, !11, i64 104}
!44 = !{!10, !11, i64 112}
!45 = !{!10, !11, i64 120}
!46 = !{!10, !11, i64 128}
!47 = !{!10, !11, i64 144}
!48 = !{!10, !11, i64 152}
!49 = !{!10, !14, i64 204}
!50 = !{!10, !14, i64 212}
!51 = !{!10, !14, i64 220}
!52 = !{!10, !14, i64 236}
!53 = !{!10, !11, i64 8}
!54 = !{!10, !11, i64 16}
!55 = !{!10, !11, i64 176}
!56 = distinct !{!56, !19}
!57 = distinct !{!57, !19}
!58 = distinct !{!58, !59}
!59 = !{!"llvm.loop.unroll.disable"}
!60 = !{!10, !14, i64 224}
!61 = !{i64 525}
!62 = !{!10, !15, i64 240}
!63 = !{!10, !14, i64 232}
!64 = !{i64 830}
!65 = distinct !{!65, !19}
!66 = distinct !{!66, !59}
!67 = distinct !{!67, !19}
!68 = distinct !{!68, !19}
!69 = distinct !{!69, !19}
!70 = !{!10, !11, i64 24}
!71 = distinct !{!71, !19}
!72 = distinct !{!72, !19}
!73 = distinct !{!73, !59}
!74 = distinct !{!74, !19}
!75 = distinct !{!75, !19}
