; ModuleID = 'gnn_mha_gat_v2_backward_f32.cu'
source_filename = "gnn_mha_gat_v2_backward_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_gnn_mha_gat_v2_backward_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, float }

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(write, argmem: readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_backward_zero_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_backward_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 168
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
  %16 = getelementptr inbounds i8, ptr %0, i64 176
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
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_backward_scores_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 192
  %3 = load i64, ptr %2, align 8, !tbaa !20
  %4 = getelementptr inbounds i8, ptr %0, i64 212
  %5 = load i32, ptr %4, align 4, !tbaa !21
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 200
  %14 = load i64, ptr %13, align 8
  %15 = getelementptr inbounds i8, ptr %0, i64 96
  %16 = load i64, ptr %15, align 8, !tbaa !22
  %17 = inttoptr i64 %16 to ptr
  %18 = getelementptr inbounds i8, ptr %0, i64 104
  %19 = load i64, ptr %18, align 8, !tbaa !23
  %20 = inttoptr i64 %19 to ptr
  %21 = getelementptr inbounds i8, ptr %0, i64 40
  %22 = load i64, ptr %21, align 8, !tbaa !24
  %23 = inttoptr i64 %22 to ptr
  %24 = getelementptr inbounds i8, ptr %0, i64 48
  %25 = load i64, ptr %24, align 8, !tbaa !25
  %26 = inttoptr i64 %25 to ptr
  %27 = getelementptr inbounds i8, ptr %0, i64 144
  %28 = load i64, ptr %27, align 8, !tbaa !26
  %29 = inttoptr i64 %28 to ptr
  %30 = getelementptr inbounds i8, ptr %0, i64 232
  %31 = load i32, ptr %30, align 8, !tbaa !27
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
  %48 = getelementptr inbounds i8, ptr %0, i64 220
  %49 = load i32, ptr %48, align 4, !tbaa !30
  %50 = icmp eq i32 %49, 4
  %51 = inttoptr i64 %47 to ptr
  %52 = getelementptr inbounds i8, ptr %0, i64 8
  %53 = load i64, ptr %52, align 8
  %54 = inttoptr i64 %53 to ptr
  %55 = getelementptr inbounds i8, ptr %0, i64 16
  %56 = load i64, ptr %55, align 8
  %57 = icmp eq i64 %56, 0
  %58 = inttoptr i64 %56 to ptr
  %59 = getelementptr inbounds i8, ptr %0, i64 184
  %60 = load i64, ptr %59, align 8
  %61 = mul i64 %14, %6
  %62 = getelementptr float, ptr %46, i64 %61
  %63 = icmp eq i64 %16, 0
  %64 = getelementptr inbounds i8, ptr %0, i64 216
  %65 = load i32, ptr %64, align 8
  %66 = icmp eq i32 %65, 0
  %67 = getelementptr inbounds i8, ptr %0, i64 224
  %68 = load i32, ptr %67, align 8
  %69 = zext i32 %68 to i64
  %70 = getelementptr inbounds i8, ptr %0, i64 208
  %71 = load i32, ptr %70, align 8
  %72 = zext i32 %71 to i64
  %73 = icmp eq i64 %19, 0
  %74 = getelementptr float, ptr %29, i64 %61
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
  %115 = icmp ugt i64 %111, %14
  %116 = select i1 %114, i1 true, i1 %115
  br i1 %116, label %331, label %117

117:                                              ; preds = %110
  %118 = icmp slt i64 %101, %111
  br i1 %118, label %119, label %124

119:                                              ; preds = %117
  %120 = mul i64 %91, %14
  %121 = mul i32 %65, %92
  %122 = mul i64 %89, %69
  %123 = getelementptr float, ptr %23, i64 %122
  br label %131

124:                                              ; preds = %227, %117
  %125 = phi float [ 0.000000e+00, %117 ], [ %228, %227 ]
  br i1 %118, label %126, label %331

126:                                              ; preds = %124
  %127 = mul i64 %91, %14
  %128 = mul i32 %65, %92
  %129 = mul i64 %89, %69
  %130 = getelementptr float, ptr %23, i64 %129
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
  %158 = icmp slt i64 %152, %14
  %159 = select i1 %157, i1 %158, i1 false
  br i1 %159, label %160, label %227

160:                                              ; preds = %154
  %161 = add i64 %152, %120
  %162 = getelementptr float, ptr %62, i64 %161
  %163 = load float, ptr %162, align 4, !tbaa !17
  br i1 %63, label %167, label %164

164:                                              ; preds = %160
  %165 = getelementptr inbounds float, ptr %17, i64 %161
  %166 = load float, ptr %165, align 4, !tbaa !17
  br label %167

167:                                              ; preds = %160, %164
  %168 = phi float [ %166, %164 ], [ 1.000000e+00, %160 ]
  br i1 %66, label %187, label %169

169:                                              ; preds = %167
  %170 = mul i64 %142, %72
  %171 = getelementptr float, ptr %26, i64 %170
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
  %219 = getelementptr inbounds float, ptr %20, i64 %161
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
  %257 = icmp slt i64 %251, %14
  %258 = select i1 %256, i1 %257, i1 false
  br i1 %258, label %259, label %328

259:                                              ; preds = %253
  %260 = add i64 %251, %127
  %261 = getelementptr float, ptr %62, i64 %260
  %262 = load float, ptr %261, align 4, !tbaa !17
  br i1 %63, label %266, label %263

263:                                              ; preds = %259
  %264 = getelementptr inbounds float, ptr %17, i64 %260
  %265 = load float, ptr %264, align 4, !tbaa !17
  br label %266

266:                                              ; preds = %259, %263
  %267 = phi float [ %265, %263 ], [ 1.000000e+00, %259 ]
  br i1 %66, label %286, label %268

268:                                              ; preds = %266
  %269 = mul i64 %241, %72
  %270 = getelementptr float, ptr %26, i64 %269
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
  %318 = getelementptr inbounds float, ptr %20, i64 %260
  %319 = load float, ptr %318, align 4, !tbaa !17
  br label %320

320:                                              ; preds = %286, %317
  %321 = phi float [ %319, %317 ], [ 0.000000e+00, %286 ]
  %322 = fadd float %288, %321
  %323 = fmul float %267, %322
  %324 = fsub float %323, %125
  %325 = fmul float %262, %324
  %326 = getelementptr inbounds float, ptr %29, i64 %260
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
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_backward_features_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_backward_params) align 8 %0) local_unnamed_addr #2 {
  %2 = getelementptr inbounds i8, ptr %0, i64 192
  %3 = load i64, ptr %2, align 8, !tbaa !20
  %4 = getelementptr inbounds i8, ptr %0, i64 208
  %5 = load i32, ptr %4, align 8, !tbaa !38
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 200
  %14 = load i64, ptr %13, align 8
  %15 = getelementptr inbounds i8, ptr %0, i64 80
  %16 = load i64, ptr %15, align 8, !tbaa !28
  %17 = inttoptr i64 %16 to ptr
  %18 = getelementptr inbounds i8, ptr %0, i64 88
  %19 = load i64, ptr %18, align 8, !tbaa !39
  %20 = inttoptr i64 %19 to ptr
  %21 = getelementptr inbounds i8, ptr %0, i64 144
  %22 = load i64, ptr %21, align 8, !tbaa !26
  %23 = inttoptr i64 %22 to ptr
  %24 = getelementptr inbounds i8, ptr %0, i64 40
  %25 = load i64, ptr %24, align 8, !tbaa !24
  %26 = inttoptr i64 %25 to ptr
  %27 = getelementptr inbounds i8, ptr %0, i64 72
  %28 = load i64, ptr %27, align 8, !tbaa !40
  %29 = inttoptr i64 %28 to ptr
  %30 = getelementptr inbounds i8, ptr %0, i64 112
  %31 = load i64, ptr %30, align 8, !tbaa !41
  %32 = inttoptr i64 %31 to ptr
  %33 = getelementptr inbounds i8, ptr %0, i64 120
  %34 = load i64, ptr %33, align 8, !tbaa !42
  %35 = inttoptr i64 %34 to ptr
  %36 = getelementptr inbounds i8, ptr %0, i64 128
  %37 = load i64, ptr %36, align 8, !tbaa !43
  %38 = inttoptr i64 %37 to ptr
  %39 = getelementptr inbounds i8, ptr %0, i64 136
  %40 = load i64, ptr %39, align 8, !tbaa !44
  %41 = inttoptr i64 %40 to ptr
  %42 = getelementptr inbounds i8, ptr %0, i64 152
  %43 = load i64, ptr %42, align 8, !tbaa !45
  %44 = inttoptr i64 %43 to ptr
  %45 = getelementptr inbounds i8, ptr %0, i64 160
  %46 = load i64, ptr %45, align 8, !tbaa !46
  %47 = inttoptr i64 %46 to ptr
  %48 = getelementptr inbounds i8, ptr %0, i64 232
  %49 = load i32, ptr %48, align 8, !tbaa !27
  %50 = icmp eq i32 %49, 0
  br i1 %50, label %51, label %56

51:                                               ; preds = %1
  %52 = getelementptr inbounds i8, ptr %0, i64 212
  %53 = load i32, ptr %52, align 4, !tbaa !21
  %54 = uitofp i32 %53 to float
  %55 = fdiv float 1.000000e+00, %54
  br label %56

56:                                               ; preds = %1, %51
  %57 = phi float [ %55, %51 ], [ 1.000000e+00, %1 ]
  %58 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %59 = zext nneg i32 %58 to i64
  %60 = mul nuw nsw i64 %59, %11
  %61 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %62 = zext nneg i32 %61 to i64
  %63 = add nuw nsw i64 %60, %62
  %64 = icmp ult i64 %63, %7
  br i1 %64, label %65, label %106

65:                                               ; preds = %56
  %66 = getelementptr inbounds i8, ptr %0, i64 216
  %67 = load i32, ptr %66, align 8, !tbaa !47
  %68 = getelementptr inbounds i8, ptr %0, i64 224
  %69 = load i32, ptr %68, align 8, !tbaa !48
  %70 = zext i32 %69 to i64
  %71 = load i64, ptr %0, align 8, !tbaa !29
  %72 = getelementptr inbounds i8, ptr %0, i64 220
  %73 = load i32, ptr %72, align 4, !tbaa !30
  %74 = icmp eq i32 %73, 4
  %75 = inttoptr i64 %71 to ptr
  %76 = getelementptr inbounds i8, ptr %0, i64 8
  %77 = load i64, ptr %76, align 8
  %78 = inttoptr i64 %77 to ptr
  %79 = getelementptr inbounds i8, ptr %0, i64 16
  %80 = load i64, ptr %79, align 8
  %81 = icmp eq i64 %80, 0
  %82 = inttoptr i64 %80 to ptr
  %83 = getelementptr inbounds i8, ptr %0, i64 184
  %84 = load i64, ptr %83, align 8
  %85 = getelementptr inbounds i8, ptr %0, i64 228
  %86 = load i32, ptr %85, align 4
  %87 = getelementptr inbounds i8, ptr %0, i64 244
  %88 = load float, ptr %87, align 4
  %89 = getelementptr inbounds i8, ptr %0, i64 212
  %90 = load i32, ptr %89, align 4
  %91 = zext i32 %90 to i64
  %92 = mul i64 %14, %91
  %93 = getelementptr float, ptr %17, i64 %92
  %94 = getelementptr inbounds i8, ptr %0, i64 96
  %95 = load i64, ptr %94, align 8
  %96 = icmp eq i64 %95, 0
  %97 = inttoptr i64 %95 to ptr
  %98 = getelementptr inbounds i8, ptr %0, i64 236
  %99 = load i32, ptr %98, align 4
  %100 = icmp eq i32 %99, 0
  %101 = icmp eq i64 %37, 0
  %102 = getelementptr inbounds i8, ptr %0, i64 240
  %103 = load i32, ptr %102, align 8
  %104 = icmp eq i32 %103, 0
  %105 = icmp eq i64 %40, 0
  br label %107

106:                                              ; preds = %267, %56
  ret void

107:                                              ; preds = %65, %267
  %108 = phi i64 [ %63, %65 ], [ %268, %267 ]
  %109 = freeze i64 %108
  %110 = freeze i64 %6
  %111 = udiv i64 %109, %110
  %112 = mul i64 %111, %110
  %113 = sub i64 %109, %112
  %114 = trunc nuw i64 %113 to i32
  %115 = freeze i32 %67
  %116 = udiv i32 %114, %115
  %117 = mul i32 %116, %115
  %118 = sub i32 %114, %117
  %119 = select i1 %50, i32 %118, i32 %114
  %120 = mul i64 %111, %70
  %121 = zext i32 %119 to i64
  %122 = getelementptr float, ptr %26, i64 %120
  %123 = getelementptr float, ptr %122, i64 %121
  %124 = load float, ptr %123, align 4, !tbaa !17
  br i1 %74, label %125, label %129

125:                                              ; preds = %107
  %126 = getelementptr inbounds i32, ptr %75, i64 %111
  %127 = load i32, ptr %126, align 4, !tbaa !31
  %128 = sext i32 %127 to i64
  br label %132

129:                                              ; preds = %107
  %130 = getelementptr inbounds i64, ptr %75, i64 %111
  %131 = load i64, ptr %130, align 8, !tbaa !32
  br label %132

132:                                              ; preds = %125, %129
  %133 = phi i64 [ %128, %125 ], [ %131, %129 ]
  %134 = add nuw i64 %111, 1
  br i1 %74, label %135, label %139

135:                                              ; preds = %132
  %136 = getelementptr inbounds i32, ptr %75, i64 %134
  %137 = load i32, ptr %136, align 4, !tbaa !31
  %138 = sext i32 %137 to i64
  br label %142

139:                                              ; preds = %132
  %140 = getelementptr inbounds i64, ptr %75, i64 %134
  %141 = load i64, ptr %140, align 8, !tbaa !32
  br label %142

142:                                              ; preds = %135, %139
  %143 = phi i64 [ %138, %135 ], [ %141, %139 ]
  %144 = icmp slt i64 %133, 0
  %145 = icmp slt i64 %143, %133
  %146 = or i1 %144, %145
  %147 = icmp ugt i64 %143, %14
  %148 = select i1 %146, i1 true, i1 %147
  br i1 %148, label %267, label %149

149:                                              ; preds = %142
  %150 = getelementptr float, ptr %20, i64 %113
  %151 = getelementptr float, ptr %44, i64 %113
  %152 = getelementptr float, ptr %32, i64 %113
  %153 = getelementptr float, ptr %38, i64 %113
  %154 = icmp slt i64 %133, %143
  br i1 %154, label %155, label %159

155:                                              ; preds = %149
  %156 = zext i32 %116 to i64
  %157 = mul i64 %14, %156
  %158 = getelementptr inbounds float, ptr %29, i64 %113
  br label %165

159:                                              ; preds = %248, %149
  %160 = phi float [ 0.000000e+00, %149 ], [ %249, %248 ]
  %161 = phi float [ 0.000000e+00, %149 ], [ %250, %248 ]
  %162 = mul i64 %111, %6
  %163 = getelementptr float, ptr %35, i64 %162
  %164 = getelementptr float, ptr %163, i64 %113
  br i1 %104, label %257, label %253

165:                                              ; preds = %155, %248
  %166 = phi float [ 0.000000e+00, %155 ], [ %250, %248 ]
  %167 = phi float [ 0.000000e+00, %155 ], [ %249, %248 ]
  %168 = phi i64 [ %133, %155 ], [ %251, %248 ]
  br i1 %74, label %169, label %173

169:                                              ; preds = %165
  %170 = getelementptr inbounds i32, ptr %78, i64 %168
  %171 = load i32, ptr %170, align 4, !tbaa !31
  %172 = sext i32 %171 to i64
  br label %176

173:                                              ; preds = %165
  %174 = getelementptr inbounds i64, ptr %78, i64 %168
  %175 = load i64, ptr %174, align 8, !tbaa !32
  br label %176

176:                                              ; preds = %169, %173
  %177 = phi i64 [ %172, %169 ], [ %175, %173 ]
  br i1 %81, label %186, label %178

178:                                              ; preds = %176
  br i1 %74, label %179, label %183

179:                                              ; preds = %178
  %180 = getelementptr inbounds i32, ptr %82, i64 %168
  %181 = load i32, ptr %180, align 4, !tbaa !31
  %182 = sext i32 %181 to i64
  br label %186

183:                                              ; preds = %178
  %184 = getelementptr inbounds i64, ptr %82, i64 %168
  %185 = load i64, ptr %184, align 8, !tbaa !32
  br label %186

186:                                              ; preds = %179, %183, %176
  %187 = phi i64 [ %168, %176 ], [ %182, %179 ], [ %185, %183 ]
  %188 = icmp slt i64 %177, 0
  br i1 %188, label %248, label %189

189:                                              ; preds = %186
  %190 = icmp slt i64 %177, %84
  %191 = icmp sgt i64 %187, -1
  %192 = and i1 %191, %190
  %193 = icmp slt i64 %187, %14
  %194 = select i1 %192, i1 %193, i1 false
  br i1 %194, label %195, label %248

195:                                              ; preds = %189
  %196 = add i64 %187, %157
  %197 = getelementptr inbounds float, ptr %23, i64 %196
  %198 = load float, ptr %197, align 4, !tbaa !17
  %199 = mul i64 %187, %6
  %200 = getelementptr float, ptr %150, i64 %199
  %201 = load float, ptr %200, align 4, !tbaa !17
  %202 = load float, ptr %158, align 4, !tbaa !17
  %203 = fmul float %198, %202
  switch i32 %86, label %221 [
    i32 1, label %204
    i32 2, label %207
    i32 3, label %210
    i32 4, label %213
    i32 5, label %217
    i32 6, label %218
  ]

204:                                              ; preds = %195
  %205 = fcmp ogt float %201, 0.000000e+00
  %206 = select i1 %205, float 1.000000e+00, float 0.000000e+00
  br label %221

207:                                              ; preds = %195
  %208 = fsub float 1.000000e+00, %201
  %209 = fmul float %201, %208
  br label %221

210:                                              ; preds = %195
  %211 = fmul float %201, %201
  %212 = fsub float 1.000000e+00, %211
  br label %221

213:                                              ; preds = %195
  %214 = fcmp oge float %201, 0.000000e+00
  %215 = fadd float %201, 1.000000e+00
  %216 = select i1 %214, float 1.000000e+00, float %215
  br label %221

217:                                              ; preds = %195
  br label %221

218:                                              ; preds = %195
  %219 = fcmp ult float %201, 0.000000e+00
  br i1 %219, label %220, label %221

220:                                              ; preds = %218
  br label %221

221:                                              ; preds = %195, %204, %207, %210, %213, %217, %218, %220
  %222 = phi float [ %88, %217 ], [ %216, %213 ], [ %212, %210 ], [ %209, %207 ], [ %206, %204 ], [ %88, %220 ], [ 1.000000e+00, %218 ], [ 1.000000e+00, %195 ]
  %223 = fmul float %203, %222
  %224 = getelementptr float, ptr %93, i64 %196
  %225 = load float, ptr %224, align 4, !tbaa !17
  br i1 %96, label %229, label %226

226:                                              ; preds = %221
  %227 = getelementptr inbounds float, ptr %97, i64 %196
  %228 = load float, ptr %227, align 4, !tbaa !17
  br label %229

229:                                              ; preds = %221, %226
  %230 = phi float [ %228, %226 ], [ 1.000000e+00, %221 ]
  %231 = fmul float %225, %230
  %232 = fmul float %57, %231
  %233 = fmul float %124, %232
  %234 = fadd float %223, %233
  br i1 %100, label %237, label %235

235:                                              ; preds = %229
  %236 = getelementptr float, ptr %151, i64 %199
  store float %234, ptr %236, align 4, !tbaa !17
  br label %241

237:                                              ; preds = %229
  %238 = mul i64 %177, %6
  %239 = getelementptr float, ptr %152, i64 %238
  %240 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %239, float %234) #4, !srcloc !49
  br label %241

241:                                              ; preds = %237, %235
  %242 = fadd float %166, %223
  br i1 %101, label %245, label %243

243:                                              ; preds = %241
  %244 = getelementptr float, ptr %153, i64 %199
  store float %223, ptr %244, align 4, !tbaa !17
  br label %245

245:                                              ; preds = %243, %241
  %246 = fmul float %198, %201
  %247 = fadd float %167, %246
  br label %248

248:                                              ; preds = %186, %189, %245
  %249 = phi float [ %247, %245 ], [ %167, %189 ], [ %167, %186 ]
  %250 = phi float [ %242, %245 ], [ %166, %189 ], [ %166, %186 ]
  %251 = add nuw nsw i64 %168, 1
  %252 = icmp slt i64 %251, %143
  br i1 %252, label %165, label %159, !llvm.loop !50

253:                                              ; preds = %159
  br i1 %100, label %255, label %254

254:                                              ; preds = %253
  store float %161, ptr %164, align 4, !tbaa !17
  br label %258

255:                                              ; preds = %253
  %256 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %164, float %161) #4, !srcloc !49
  br label %258

257:                                              ; preds = %159
  store float %161, ptr %164, align 4, !tbaa !17
  br label %258

258:                                              ; preds = %254, %255, %257
  br i1 %100, label %263, label %259

259:                                              ; preds = %258
  %260 = mul i64 %111, %6
  %261 = getelementptr float, ptr %47, i64 %260
  %262 = getelementptr float, ptr %261, i64 %113
  store float %160, ptr %262, align 4, !tbaa !17
  br label %267

263:                                              ; preds = %258
  br i1 %105, label %267, label %264

264:                                              ; preds = %263
  %265 = getelementptr inbounds float, ptr %41, i64 %113
  %266 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr nonnull %265, float %160) #4, !srcloc !49
  br label %267

267:                                              ; preds = %259, %264, %263, %142
  %268 = add i64 %108, %12
  %269 = icmp ult i64 %268, %7
  br i1 %269, label %107, label %106, !llvm.loop !51
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_backward_reduce_source_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 184
  %3 = load i64, ptr %2, align 8, !tbaa !52
  %4 = getelementptr inbounds i8, ptr %0, i64 208
  %5 = load i32, ptr %4, align 8, !tbaa !38
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 152
  %14 = load i64, ptr %13, align 8, !tbaa !45
  %15 = inttoptr i64 %14 to ptr
  %16 = getelementptr inbounds i8, ptr %0, i64 112
  %17 = load i64, ptr %16, align 8, !tbaa !41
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
  %28 = load i64, ptr %27, align 8, !tbaa !53
  %29 = getelementptr inbounds i8, ptr %0, i64 220
  %30 = load i32, ptr %29, align 4, !tbaa !30
  %31 = icmp eq i32 %30, 4
  %32 = inttoptr i64 %28 to ptr
  %33 = getelementptr inbounds i8, ptr %0, i64 200
  %34 = load i64, ptr %33, align 8
  %35 = getelementptr inbounds i8, ptr %0, i64 32
  %36 = load i64, ptr %35, align 8
  %37 = inttoptr i64 %36 to ptr
  %38 = getelementptr inbounds i8, ptr %0, i64 240
  %39 = load i32, ptr %38, align 8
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
  br i1 %101, label %78, label %76, !llvm.loop !54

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
  br i1 %111, label %42, label %41, !llvm.loop !55
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_backward_reduce_weights_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_backward_params) align 8 %0) local_unnamed_addr #1 {
  %2 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %3 = zext nneg i32 %2 to i64
  %4 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %5 = zext nneg i32 %4 to i64
  %6 = mul nuw nsw i64 %3, %5
  %7 = getelementptr inbounds i8, ptr %0, i64 160
  %8 = load i64, ptr %7, align 8, !tbaa !46
  %9 = inttoptr i64 %8 to ptr
  %10 = getelementptr inbounds i8, ptr %0, i64 136
  %11 = load i64, ptr %10, align 8, !tbaa !44
  %12 = inttoptr i64 %11 to ptr
  %13 = icmp eq i64 %11, 0
  br i1 %13, label %83, label %14

14:                                               ; preds = %1
  %15 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %16 = zext nneg i32 %15 to i64
  %17 = mul nuw nsw i64 %16, %5
  %18 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %19 = zext nneg i32 %18 to i64
  %20 = add nuw nsw i64 %17, %19
  %21 = getelementptr inbounds i8, ptr %0, i64 208
  %22 = load i32, ptr %21, align 8, !tbaa !38
  %23 = zext i32 %22 to i64
  %24 = icmp ult i64 %20, %23
  br i1 %24, label %25, label %83

25:                                               ; preds = %14
  %26 = getelementptr inbounds i8, ptr %0, i64 192
  %27 = load i64, ptr %26, align 8, !tbaa !20
  %28 = icmp sgt i64 %27, 0
  %29 = and i64 %27, 3
  %30 = icmp ult i64 %27, 4
  %31 = and i64 %27, 9223372036854775804
  %32 = icmp eq i64 %29, 0
  br label %33

33:                                               ; preds = %25, %52
  %34 = phi i64 [ %20, %25 ], [ %55, %52 ]
  %35 = getelementptr float, ptr %9, i64 %34
  br i1 %28, label %36, label %52

36:                                               ; preds = %33
  br i1 %30, label %37, label %57

37:                                               ; preds = %57, %36
  %38 = phi float [ poison, %36 ], [ %79, %57 ]
  %39 = phi i64 [ 0, %36 ], [ %80, %57 ]
  %40 = phi float [ 0.000000e+00, %36 ], [ %79, %57 ]
  br i1 %32, label %52, label %41

41:                                               ; preds = %37, %41
  %42 = phi i64 [ %49, %41 ], [ %39, %37 ]
  %43 = phi float [ %48, %41 ], [ %40, %37 ]
  %44 = phi i64 [ %50, %41 ], [ 0, %37 ]
  %45 = mul i64 %42, %23
  %46 = getelementptr float, ptr %35, i64 %45
  %47 = load float, ptr %46, align 4, !tbaa !17
  %48 = fadd float %43, %47
  %49 = add nuw nsw i64 %42, 1
  %50 = add i64 %44, 1
  %51 = icmp eq i64 %50, %29
  br i1 %51, label %52, label %41, !llvm.loop !56

52:                                               ; preds = %37, %41, %33
  %53 = phi float [ 0.000000e+00, %33 ], [ %38, %37 ], [ %48, %41 ]
  %54 = getelementptr inbounds float, ptr %12, i64 %34
  store float %53, ptr %54, align 4, !tbaa !17
  %55 = add nuw i64 %34, %6
  %56 = icmp ult i64 %55, %23
  br i1 %56, label %33, label %83, !llvm.loop !58

57:                                               ; preds = %36, %57
  %58 = phi i64 [ %80, %57 ], [ 0, %36 ]
  %59 = phi float [ %79, %57 ], [ 0.000000e+00, %36 ]
  %60 = phi i64 [ %81, %57 ], [ 0, %36 ]
  %61 = mul i64 %58, %23
  %62 = getelementptr float, ptr %35, i64 %61
  %63 = load float, ptr %62, align 4, !tbaa !17
  %64 = fadd float %59, %63
  %65 = or disjoint i64 %58, 1
  %66 = mul i64 %65, %23
  %67 = getelementptr float, ptr %35, i64 %66
  %68 = load float, ptr %67, align 4, !tbaa !17
  %69 = fadd float %64, %68
  %70 = or disjoint i64 %58, 2
  %71 = mul i64 %70, %23
  %72 = getelementptr float, ptr %35, i64 %71
  %73 = load float, ptr %72, align 4, !tbaa !17
  %74 = fadd float %69, %73
  %75 = or disjoint i64 %58, 3
  %76 = mul i64 %75, %23
  %77 = getelementptr float, ptr %35, i64 %76
  %78 = load float, ptr %77, align 4, !tbaa !17
  %79 = fadd float %74, %78
  %80 = add nuw nsw i64 %58, 4
  %81 = add i64 %60, 4
  %82 = icmp eq i64 %81, %31
  br i1 %82, label %37, label %57, !llvm.loop !59

83:                                               ; preds = %52, %14, %1
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #3

attributes #0 = { mustprogress nofree norecurse nosync nounwind memory(write, argmem: readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind }

!nvvm.annotations = !{!0, !1, !2, !3, !4}
!llvm.module.flags = !{!5, !6, !7}
!llvm.ident = !{!8}

!0 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_backward_zero_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_backward_scores_f32_v1, !"kernel", i32 1}
!2 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_backward_features_f32_v1, !"kernel", i32 1}
!3 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_backward_reduce_source_f32_v1, !"kernel", i32 1}
!4 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_backward_reduce_weights_f32_v1, !"kernel", i32 1}
!5 = !{i32 1, !"wchar_size", i32 4}
!6 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!7 = !{i32 7, !"frame-pointer", i32 2}
!8 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!9 = !{!10, !11, i64 168}
!10 = !{!"_ZTS40nvk_cudnn_gnn_mha_gat_v2_backward_params", !11, i64 0, !11, i64 8, !11, i64 16, !11, i64 24, !11, i64 32, !11, i64 40, !11, i64 48, !11, i64 56, !11, i64 64, !11, i64 72, !11, i64 80, !11, i64 88, !11, i64 96, !11, i64 104, !11, i64 112, !11, i64 120, !11, i64 128, !11, i64 136, !11, i64 144, !11, i64 152, !11, i64 160, !11, i64 168, !11, i64 176, !11, i64 184, !11, i64 192, !11, i64 200, !14, i64 208, !14, i64 212, !14, i64 216, !14, i64 220, !14, i64 224, !14, i64 228, !14, i64 232, !14, i64 236, !14, i64 240, !15, i64 244}
!11 = !{!"long long", !12, i64 0}
!12 = !{!"omnipotent char", !13, i64 0}
!13 = !{!"Simple C++ TBAA"}
!14 = !{!"int", !12, i64 0}
!15 = !{!"float", !12, i64 0}
!16 = !{!10, !11, i64 176}
!17 = !{!15, !15, i64 0}
!18 = distinct !{!18, !19}
!19 = !{!"llvm.loop.mustprogress"}
!20 = !{!10, !11, i64 192}
!21 = !{!10, !14, i64 212}
!22 = !{!10, !11, i64 96}
!23 = !{!10, !11, i64 104}
!24 = !{!10, !11, i64 40}
!25 = !{!10, !11, i64 48}
!26 = !{!10, !11, i64 144}
!27 = !{!10, !14, i64 232}
!28 = !{!10, !11, i64 80}
!29 = !{!10, !11, i64 0}
!30 = !{!10, !14, i64 220}
!31 = !{!14, !14, i64 0}
!32 = !{!11, !11, i64 0}
!33 = distinct !{!33, !19}
!34 = distinct !{!34, !19}
!35 = distinct !{!35, !19}
!36 = distinct !{!36, !19}
!37 = distinct !{!37, !19}
!38 = !{!10, !14, i64 208}
!39 = !{!10, !11, i64 88}
!40 = !{!10, !11, i64 72}
!41 = !{!10, !11, i64 112}
!42 = !{!10, !11, i64 120}
!43 = !{!10, !11, i64 128}
!44 = !{!10, !11, i64 136}
!45 = !{!10, !11, i64 152}
!46 = !{!10, !11, i64 160}
!47 = !{!10, !14, i64 216}
!48 = !{!10, !14, i64 224}
!49 = !{i64 617}
!50 = distinct !{!50, !19}
!51 = distinct !{!51, !19}
!52 = !{!10, !11, i64 184}
!53 = !{!10, !11, i64 24}
!54 = distinct !{!54, !19}
!55 = distinct !{!55, !19}
!56 = distinct !{!56, !57}
!57 = !{!"llvm.loop.unroll.disable"}
!58 = distinct !{!58, !19}
!59 = distinct !{!59, !19}
