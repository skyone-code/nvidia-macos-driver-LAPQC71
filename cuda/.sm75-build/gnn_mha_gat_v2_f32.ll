; ModuleID = 'gnn_mha_gat_v2_f32.cu'
source_filename = "gnn_mha_gat_v2_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_gnn_mha_gat_v2_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32, float }

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_scores_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 96
  %3 = load i64, ptr %2, align 8, !tbaa !6
  %4 = getelementptr inbounds i8, ptr %0, i64 116
  %5 = load i32, ptr %4, align 4, !tbaa !13
  %6 = zext i32 %5 to i64
  %7 = mul i64 %3, %6
  %8 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %9 = zext nneg i32 %8 to i64
  %10 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = zext nneg i32 %10 to i64
  %12 = mul nuw nsw i64 %9, %11
  %13 = getelementptr inbounds i8, ptr %0, i64 104
  %14 = load i64, ptr %13, align 8, !tbaa !14
  %15 = getelementptr inbounds i8, ptr %0, i64 72
  %16 = load i64, ptr %15, align 8, !tbaa !15
  %17 = inttoptr i64 %16 to ptr
  %18 = getelementptr inbounds i8, ptr %0, i64 80
  %19 = load i64, ptr %18, align 8, !tbaa !16
  %20 = inttoptr i64 %19 to ptr
  %21 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %22 = zext nneg i32 %21 to i64
  %23 = mul nuw nsw i64 %22, %11
  %24 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %25 = zext nneg i32 %24 to i64
  %26 = add nuw nsw i64 %23, %25
  %27 = icmp ult i64 %26, %7
  br i1 %27, label %28, label %77

28:                                               ; preds = %1
  %29 = load i64, ptr %0, align 8, !tbaa !17
  %30 = getelementptr inbounds i8, ptr %0, i64 124
  %31 = load i32, ptr %30, align 4, !tbaa !18
  %32 = icmp eq i32 %31, 4
  %33 = inttoptr i64 %29 to ptr
  %34 = getelementptr inbounds i8, ptr %0, i64 120
  %35 = load i32, ptr %34, align 8
  %36 = getelementptr inbounds i8, ptr %0, i64 48
  %37 = load i64, ptr %36, align 8
  %38 = inttoptr i64 %37 to ptr
  %39 = getelementptr inbounds i8, ptr %0, i64 8
  %40 = load i64, ptr %39, align 8
  %41 = inttoptr i64 %40 to ptr
  %42 = getelementptr inbounds i8, ptr %0, i64 16
  %43 = load i64, ptr %42, align 8
  %44 = icmp eq i64 %43, 0
  %45 = inttoptr i64 %43 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 88
  %47 = load i64, ptr %46, align 8
  %48 = icmp eq i32 %35, 0
  %49 = getelementptr inbounds i8, ptr %0, i64 24
  %50 = load i64, ptr %49, align 8
  %51 = inttoptr i64 %50 to ptr
  %52 = getelementptr inbounds i8, ptr %0, i64 32
  %53 = load i64, ptr %52, align 8
  %54 = inttoptr i64 %53 to ptr
  %55 = getelementptr inbounds i8, ptr %0, i64 112
  %56 = load i32, ptr %55, align 8
  %57 = zext i32 %56 to i64
  %58 = getelementptr inbounds i8, ptr %0, i64 40
  %59 = load i64, ptr %58, align 8
  %60 = icmp eq i64 %59, 0
  %61 = inttoptr i64 %59 to ptr
  %62 = getelementptr inbounds i8, ptr %0, i64 128
  %63 = load i32, ptr %62, align 8
  %64 = getelementptr inbounds i8, ptr %0, i64 136
  %65 = load float, ptr %64, align 8
  %66 = mul i64 %14, %6
  %67 = getelementptr float, ptr %17, i64 %66
  %68 = add i32 %35, -1
  %69 = and i32 %35, 1
  %70 = icmp eq i32 %68, 0
  %71 = and i32 %35, -2
  %72 = icmp eq i32 %69, 0
  %73 = and i32 %35, 1
  %74 = icmp eq i32 %68, 0
  %75 = and i32 %35, -2
  %76 = icmp eq i32 %73, 0
  br label %78

77:                                               ; preds = %361, %1
  ret void

78:                                               ; preds = %28, %361
  %79 = phi i64 [ %26, %28 ], [ %362, %361 ]
  %80 = freeze i64 %79
  %81 = freeze i64 %6
  %82 = udiv i64 %80, %81
  %83 = mul i64 %82, %81
  %84 = sub i64 %80, %83
  %85 = trunc nuw i64 %84 to i32
  br i1 %32, label %86, label %90

86:                                               ; preds = %78
  %87 = getelementptr inbounds i32, ptr %33, i64 %82
  %88 = load i32, ptr %87, align 4, !tbaa !19
  %89 = sext i32 %88 to i64
  br label %93

90:                                               ; preds = %78
  %91 = getelementptr inbounds i64, ptr %33, i64 %82
  %92 = load i64, ptr %91, align 8, !tbaa !20
  br label %93

93:                                               ; preds = %86, %90
  %94 = phi i64 [ %89, %86 ], [ %92, %90 ]
  %95 = add nuw i64 %82, 1
  br i1 %32, label %96, label %100

96:                                               ; preds = %93
  %97 = getelementptr inbounds i32, ptr %33, i64 %95
  %98 = load i32, ptr %97, align 4, !tbaa !19
  %99 = sext i32 %98 to i64
  br label %103

100:                                              ; preds = %93
  %101 = getelementptr inbounds i64, ptr %33, i64 %95
  %102 = load i64, ptr %101, align 8, !tbaa !20
  br label %103

103:                                              ; preds = %96, %100
  %104 = phi i64 [ %99, %96 ], [ %102, %100 ]
  %105 = icmp slt i64 %94, 0
  %106 = icmp slt i64 %104, %94
  %107 = or i1 %105, %106
  %108 = icmp ugt i64 %104, %14
  %109 = select i1 %107, i1 true, i1 %108
  %110 = icmp eq i64 %94, %104
  %111 = or i1 %110, %109
  br i1 %111, label %361, label %112

112:                                              ; preds = %103
  %113 = mul i32 %35, %85
  %114 = icmp slt i64 %94, %104
  br i1 %114, label %115, label %118

115:                                              ; preds = %112
  %116 = mul i64 %82, %57
  %117 = getelementptr float, ptr %54, i64 %116
  br label %122

118:                                              ; preds = %217, %112
  %119 = phi i1 [ false, %112 ], [ %218, %217 ]
  %120 = phi float [ 0xFFF0000000000000, %112 ], [ %219, %217 ]
  %121 = select i1 %119, float 0x7FF8000000000000, float %120
  br i1 %114, label %226, label %222

122:                                              ; preds = %115, %217
  %123 = phi float [ 0xFFF0000000000000, %115 ], [ %219, %217 ]
  %124 = phi i1 [ false, %115 ], [ %218, %217 ]
  %125 = phi i64 [ %94, %115 ], [ %220, %217 ]
  br i1 %32, label %126, label %130

126:                                              ; preds = %122
  %127 = getelementptr inbounds i32, ptr %41, i64 %125
  %128 = load i32, ptr %127, align 4, !tbaa !19
  %129 = sext i32 %128 to i64
  br label %133

130:                                              ; preds = %122
  %131 = getelementptr inbounds i64, ptr %41, i64 %125
  %132 = load i64, ptr %131, align 8, !tbaa !20
  br label %133

133:                                              ; preds = %126, %130
  %134 = phi i64 [ %129, %126 ], [ %132, %130 ]
  br i1 %44, label %143, label %135

135:                                              ; preds = %133
  br i1 %32, label %136, label %140

136:                                              ; preds = %135
  %137 = getelementptr inbounds i32, ptr %45, i64 %125
  %138 = load i32, ptr %137, align 4, !tbaa !19
  %139 = sext i32 %138 to i64
  br label %143

140:                                              ; preds = %135
  %141 = getelementptr inbounds i64, ptr %45, i64 %125
  %142 = load i64, ptr %141, align 8, !tbaa !20
  br label %143

143:                                              ; preds = %136, %140, %133
  %144 = phi i64 [ %125, %133 ], [ %139, %136 ], [ %142, %140 ]
  %145 = icmp slt i64 %134, 0
  br i1 %145, label %217, label %146

146:                                              ; preds = %143
  %147 = icmp slt i64 %134, %47
  %148 = icmp sgt i64 %144, -1
  %149 = and i1 %148, %147
  %150 = icmp ult i64 %144, %14
  %151 = select i1 %149, i1 %150, i1 false
  br i1 %151, label %152, label %217

152:                                              ; preds = %146
  br i1 %48, label %159, label %153

153:                                              ; preds = %152
  %154 = mul i64 %134, %57
  %155 = getelementptr float, ptr %51, i64 %154
  %156 = mul i64 %144, %57
  %157 = getelementptr float, ptr %61, i64 %156
  %158 = getelementptr float, ptr %20, i64 %156
  br label %162

159:                                              ; preds = %205, %152
  %160 = phi float [ 0.000000e+00, %152 ], [ %211, %205 ]
  %161 = fcmp uno float %160, 0.000000e+00
  br i1 %161, label %217, label %214

162:                                              ; preds = %153, %205
  %163 = phi float [ 0.000000e+00, %153 ], [ %211, %205 ]
  %164 = phi i32 [ 0, %153 ], [ %212, %205 ]
  %165 = add i32 %164, %113
  %166 = zext i32 %165 to i64
  %167 = getelementptr float, ptr %155, i64 %166
  %168 = load float, ptr %167, align 4, !tbaa !21
  %169 = getelementptr float, ptr %117, i64 %166
  %170 = load float, ptr %169, align 4, !tbaa !21
  %171 = fadd float %168, %170
  br i1 %60, label %176, label %172

172:                                              ; preds = %162
  %173 = getelementptr float, ptr %157, i64 %166
  %174 = load float, ptr %173, align 4, !tbaa !21
  %175 = fadd float %171, %174
  br label %176

176:                                              ; preds = %162, %172
  %177 = phi float [ %175, %172 ], [ %171, %162 ]
  switch i32 %63, label %205 [
    i32 1, label %178
    i32 2, label %181
    i32 3, label %186
    i32 4, label %193
    i32 5, label %199
    i32 6, label %201
  ]

178:                                              ; preds = %176
  %179 = fcmp ogt float %177, 0.000000e+00
  %180 = select i1 %179, float %177, float 0.000000e+00
  br label %205

181:                                              ; preds = %176
  %182 = fmul float %177, 0xBFF7154760000000
  %183 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %182) #3, !srcloc !22
  %184 = fadd float %183, 1.000000e+00
  %185 = fdiv float 1.000000e+00, %184
  br label %205

186:                                              ; preds = %176
  %187 = fmul float %177, -2.000000e+00
  %188 = fmul float %187, 0x3FF7154760000000
  %189 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %188) #3, !srcloc !22
  %190 = fadd float %189, 1.000000e+00
  %191 = fdiv float 2.000000e+00, %190
  %192 = fadd float %191, -1.000000e+00
  br label %205

193:                                              ; preds = %176
  %194 = fcmp ult float %177, 0.000000e+00
  br i1 %194, label %195, label %205

195:                                              ; preds = %193
  %196 = fmul float %177, 0x3FF7154760000000
  %197 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %196) #3, !srcloc !22
  %198 = fadd float %197, -1.000000e+00
  br label %205

199:                                              ; preds = %176
  %200 = fmul float %177, %65
  br label %205

201:                                              ; preds = %176
  %202 = fcmp ult float %177, 0.000000e+00
  br i1 %202, label %203, label %205

203:                                              ; preds = %201
  %204 = fmul float %177, %65
  br label %205

205:                                              ; preds = %176, %178, %181, %186, %193, %195, %199, %201, %203
  %206 = phi float [ %200, %199 ], [ %192, %186 ], [ %185, %181 ], [ %180, %178 ], [ %198, %195 ], [ %177, %193 ], [ %204, %203 ], [ %177, %201 ], [ %177, %176 ]
  %207 = getelementptr float, ptr %158, i64 %166
  store float %206, ptr %207, align 4, !tbaa !21
  %208 = getelementptr inbounds float, ptr %38, i64 %166
  %209 = load float, ptr %208, align 4, !tbaa !21
  %210 = fmul float %206, %209
  %211 = fadd float %163, %210
  %212 = add nuw i32 %164, 1
  %213 = icmp eq i32 %212, %35
  br i1 %213, label %159, label %162, !llvm.loop !23

214:                                              ; preds = %159
  %215 = fcmp ogt float %160, %123
  br i1 %215, label %216, label %217

216:                                              ; preds = %214
  br label %217

217:                                              ; preds = %216, %214, %159, %143, %146
  %218 = phi i1 [ true, %146 ], [ true, %143 ], [ %124, %216 ], [ %124, %214 ], [ true, %159 ]
  %219 = phi float [ %123, %146 ], [ %123, %143 ], [ %160, %216 ], [ %123, %214 ], [ %123, %159 ]
  %220 = add nuw nsw i64 %125, 1
  %221 = icmp slt i64 %220, %104
  br i1 %221, label %122, label %118, !llvm.loop !25

222:                                              ; preds = %289, %118
  %223 = phi float [ 0.000000e+00, %118 ], [ %290, %289 ]
  br i1 %114, label %224, label %361

224:                                              ; preds = %222
  %225 = mul i64 %84, %14
  br label %293

226:                                              ; preds = %118, %289
  %227 = phi i64 [ %291, %289 ], [ %94, %118 ]
  %228 = phi float [ %290, %289 ], [ 0.000000e+00, %118 ]
  br i1 %44, label %237, label %229

229:                                              ; preds = %226
  br i1 %32, label %230, label %234

230:                                              ; preds = %229
  %231 = getelementptr inbounds i32, ptr %45, i64 %227
  %232 = load i32, ptr %231, align 4, !tbaa !19
  %233 = sext i32 %232 to i64
  br label %237

234:                                              ; preds = %229
  %235 = getelementptr inbounds i64, ptr %45, i64 %227
  %236 = load i64, ptr %235, align 8, !tbaa !20
  br label %237

237:                                              ; preds = %230, %234, %226
  %238 = phi i64 [ %227, %226 ], [ %233, %230 ], [ %236, %234 ]
  %239 = icmp sgt i64 %238, -1
  %240 = icmp ult i64 %238, %14
  %241 = select i1 %239, i1 %240, i1 false
  br i1 %241, label %242, label %289

242:                                              ; preds = %237
  br i1 %48, label %283, label %243

243:                                              ; preds = %242
  %244 = mul i64 %238, %57
  %245 = getelementptr float, ptr %20, i64 %244
  br i1 %70, label %270, label %246

246:                                              ; preds = %243, %246
  %247 = phi float [ %266, %246 ], [ 0.000000e+00, %243 ]
  %248 = phi i32 [ %267, %246 ], [ 0, %243 ]
  %249 = phi i32 [ %268, %246 ], [ 0, %243 ]
  %250 = add i32 %248, %113
  %251 = zext i32 %250 to i64
  %252 = getelementptr float, ptr %245, i64 %251
  %253 = load float, ptr %252, align 4, !tbaa !21
  %254 = getelementptr inbounds float, ptr %38, i64 %251
  %255 = load float, ptr %254, align 4, !tbaa !21
  %256 = fmul float %253, %255
  %257 = fadd float %247, %256
  %258 = or disjoint i32 %248, 1
  %259 = add i32 %258, %113
  %260 = zext i32 %259 to i64
  %261 = getelementptr float, ptr %245, i64 %260
  %262 = load float, ptr %261, align 4, !tbaa !21
  %263 = getelementptr inbounds float, ptr %38, i64 %260
  %264 = load float, ptr %263, align 4, !tbaa !21
  %265 = fmul float %262, %264
  %266 = fadd float %257, %265
  %267 = add nuw i32 %248, 2
  %268 = add i32 %249, 2
  %269 = icmp eq i32 %268, %71
  br i1 %269, label %270, label %246, !llvm.loop !26

270:                                              ; preds = %246, %243
  %271 = phi float [ poison, %243 ], [ %266, %246 ]
  %272 = phi float [ 0.000000e+00, %243 ], [ %266, %246 ]
  %273 = phi i32 [ 0, %243 ], [ %267, %246 ]
  br i1 %72, label %283, label %274

274:                                              ; preds = %270
  %275 = add i32 %273, %113
  %276 = zext i32 %275 to i64
  %277 = getelementptr float, ptr %245, i64 %276
  %278 = load float, ptr %277, align 4, !tbaa !21
  %279 = getelementptr inbounds float, ptr %38, i64 %276
  %280 = load float, ptr %279, align 4, !tbaa !21
  %281 = fmul float %278, %280
  %282 = fadd float %272, %281
  br label %283

283:                                              ; preds = %274, %270, %242
  %284 = phi float [ 0.000000e+00, %242 ], [ %271, %270 ], [ %282, %274 ]
  %285 = fsub float %284, %121
  %286 = fmul float %285, 0x3FF7154760000000
  %287 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %286) #3, !srcloc !22
  %288 = fadd float %228, %287
  br label %289

289:                                              ; preds = %237, %283
  %290 = phi float [ %288, %283 ], [ %228, %237 ]
  %291 = add nuw nsw i64 %227, 1
  %292 = icmp slt i64 %291, %104
  br i1 %292, label %226, label %222, !llvm.loop !27

293:                                              ; preds = %224, %358
  %294 = phi i64 [ %94, %224 ], [ %359, %358 ]
  br i1 %44, label %303, label %295

295:                                              ; preds = %293
  br i1 %32, label %296, label %300

296:                                              ; preds = %295
  %297 = getelementptr inbounds i32, ptr %45, i64 %294
  %298 = load i32, ptr %297, align 4, !tbaa !19
  %299 = sext i32 %298 to i64
  br label %303

300:                                              ; preds = %295
  %301 = getelementptr inbounds i64, ptr %45, i64 %294
  %302 = load i64, ptr %301, align 8, !tbaa !20
  br label %303

303:                                              ; preds = %296, %300, %293
  %304 = phi i64 [ %294, %293 ], [ %299, %296 ], [ %302, %300 ]
  %305 = icmp sgt i64 %304, -1
  %306 = icmp ult i64 %304, %14
  %307 = select i1 %305, i1 %306, i1 false
  br i1 %307, label %308, label %358

308:                                              ; preds = %303
  %309 = add i64 %304, %225
  br i1 %48, label %350, label %310

310:                                              ; preds = %308
  %311 = mul i64 %304, %57
  %312 = getelementptr float, ptr %20, i64 %311
  br i1 %74, label %337, label %313

313:                                              ; preds = %310, %313
  %314 = phi float [ %333, %313 ], [ 0.000000e+00, %310 ]
  %315 = phi i32 [ %334, %313 ], [ 0, %310 ]
  %316 = phi i32 [ %335, %313 ], [ 0, %310 ]
  %317 = add i32 %315, %113
  %318 = zext i32 %317 to i64
  %319 = getelementptr float, ptr %312, i64 %318
  %320 = load float, ptr %319, align 4, !tbaa !21
  %321 = getelementptr inbounds float, ptr %38, i64 %318
  %322 = load float, ptr %321, align 4, !tbaa !21
  %323 = fmul float %320, %322
  %324 = fadd float %314, %323
  %325 = or disjoint i32 %315, 1
  %326 = add i32 %325, %113
  %327 = zext i32 %326 to i64
  %328 = getelementptr float, ptr %312, i64 %327
  %329 = load float, ptr %328, align 4, !tbaa !21
  %330 = getelementptr inbounds float, ptr %38, i64 %327
  %331 = load float, ptr %330, align 4, !tbaa !21
  %332 = fmul float %329, %331
  %333 = fadd float %324, %332
  %334 = add nuw i32 %315, 2
  %335 = add i32 %316, 2
  %336 = icmp eq i32 %335, %75
  br i1 %336, label %337, label %313, !llvm.loop !26

337:                                              ; preds = %313, %310
  %338 = phi float [ poison, %310 ], [ %333, %313 ]
  %339 = phi float [ 0.000000e+00, %310 ], [ %333, %313 ]
  %340 = phi i32 [ 0, %310 ], [ %334, %313 ]
  br i1 %76, label %350, label %341

341:                                              ; preds = %337
  %342 = add i32 %340, %113
  %343 = zext i32 %342 to i64
  %344 = getelementptr float, ptr %312, i64 %343
  %345 = load float, ptr %344, align 4, !tbaa !21
  %346 = getelementptr inbounds float, ptr %38, i64 %343
  %347 = load float, ptr %346, align 4, !tbaa !21
  %348 = fmul float %345, %347
  %349 = fadd float %339, %348
  br label %350

350:                                              ; preds = %341, %337, %308
  %351 = phi float [ 0.000000e+00, %308 ], [ %338, %337 ], [ %349, %341 ]
  %352 = getelementptr inbounds float, ptr %17, i64 %309
  store float %351, ptr %352, align 4, !tbaa !21
  %353 = fsub float %351, %121
  %354 = fmul float %353, 0x3FF7154760000000
  %355 = tail call noundef float asm sideeffect "ex2.approx.ftz.f32 $0, $1;", "=f,f"(float %354) #3, !srcloc !22
  %356 = fdiv float %355, %223
  %357 = getelementptr float, ptr %67, i64 %309
  store float %356, ptr %357, align 4, !tbaa !21
  br label %358

358:                                              ; preds = %303, %350
  %359 = add nuw nsw i64 %294, 1
  %360 = icmp slt i64 %359, %104
  br i1 %360, label %293, label %361, !llvm.loop !28

361:                                              ; preds = %358, %222, %103
  %362 = add i64 %79, %12
  %363 = icmp ult i64 %362, %7
  br i1 %363, label %78, label %77, !llvm.loop !29
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_mha_gat_v2_output_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_mha_gat_v2_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 132
  %3 = load i32, ptr %2, align 4, !tbaa !30
  %4 = icmp eq i32 %3, 0
  %5 = getelementptr inbounds i8, ptr %0, i64 112
  %6 = load i32, ptr %5, align 8
  %7 = getelementptr inbounds i8, ptr %0, i64 120
  %8 = load i32, ptr %7, align 8
  %9 = select i1 %4, i32 %8, i32 %6
  %10 = getelementptr inbounds i8, ptr %0, i64 96
  %11 = load i64, ptr %10, align 8, !tbaa !6
  %12 = zext i32 %9 to i64
  %13 = mul i64 %11, %12
  %14 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %15 = zext nneg i32 %14 to i64
  %16 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = mul nuw nsw i64 %15, %17
  %19 = getelementptr inbounds i8, ptr %0, i64 104
  %20 = load i64, ptr %19, align 8, !tbaa !14
  %21 = getelementptr inbounds i8, ptr %0, i64 56
  %22 = load i64, ptr %21, align 8, !tbaa !31
  %23 = inttoptr i64 %22 to ptr
  %24 = getelementptr inbounds i8, ptr %0, i64 24
  %25 = load i64, ptr %24, align 8, !tbaa !32
  %26 = inttoptr i64 %25 to ptr
  %27 = getelementptr inbounds i8, ptr %0, i64 64
  %28 = load i64, ptr %27, align 8, !tbaa !33
  %29 = inttoptr i64 %28 to ptr
  %30 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %31 = zext nneg i32 %30 to i64
  %32 = mul nuw nsw i64 %31, %17
  %33 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %34 = zext nneg i32 %33 to i64
  %35 = add nuw nsw i64 %32, %34
  %36 = icmp ult i64 %35, %13
  br i1 %36, label %37, label %64

37:                                               ; preds = %1
  %38 = getelementptr inbounds i8, ptr %0, i64 72
  %39 = load i64, ptr %38, align 8, !tbaa !15
  %40 = inttoptr i64 %39 to ptr
  %41 = load i64, ptr %0, align 8, !tbaa !17
  %42 = getelementptr inbounds i8, ptr %0, i64 124
  %43 = load i32, ptr %42, align 4, !tbaa !18
  %44 = icmp eq i32 %43, 4
  %45 = inttoptr i64 %41 to ptr
  %46 = getelementptr inbounds i8, ptr %0, i64 116
  %47 = load i32, ptr %46, align 4
  %48 = getelementptr inbounds i8, ptr %0, i64 8
  %49 = load i64, ptr %48, align 8
  %50 = inttoptr i64 %49 to ptr
  %51 = getelementptr inbounds i8, ptr %0, i64 16
  %52 = load i64, ptr %51, align 8
  %53 = icmp eq i64 %52, 0
  %54 = inttoptr i64 %52 to ptr
  %55 = getelementptr inbounds i8, ptr %0, i64 88
  %56 = load i64, ptr %55, align 8
  %57 = zext i32 %47 to i64
  %58 = mul i64 %20, %57
  %59 = getelementptr float, ptr %40, i64 %58
  %60 = icmp eq i64 %22, 0
  %61 = zext i32 %6 to i64
  %62 = zext i32 %8 to i64
  %63 = uitofp i32 %47 to float
  br label %65

64:                                               ; preds = %175, %1
  ret void

65:                                               ; preds = %37, %175
  %66 = phi i64 [ %35, %37 ], [ %178, %175 ]
  %67 = freeze i64 %66
  %68 = freeze i64 %12
  %69 = udiv i64 %67, %68
  %70 = mul i64 %69, %68
  %71 = sub i64 %67, %70
  %72 = trunc nuw i64 %71 to i32
  br i1 %44, label %73, label %77

73:                                               ; preds = %65
  %74 = getelementptr inbounds i32, ptr %45, i64 %69
  %75 = load i32, ptr %74, align 4, !tbaa !19
  %76 = sext i32 %75 to i64
  br label %80

77:                                               ; preds = %65
  %78 = getelementptr inbounds i64, ptr %45, i64 %69
  %79 = load i64, ptr %78, align 8, !tbaa !20
  br label %80

80:                                               ; preds = %73, %77
  %81 = phi i64 [ %76, %73 ], [ %79, %77 ]
  %82 = add nuw i64 %69, 1
  br i1 %44, label %83, label %87

83:                                               ; preds = %80
  %84 = getelementptr inbounds i32, ptr %45, i64 %82
  %85 = load i32, ptr %84, align 4, !tbaa !19
  %86 = sext i32 %85 to i64
  br label %90

87:                                               ; preds = %80
  %88 = getelementptr inbounds i64, ptr %45, i64 %82
  %89 = load i64, ptr %88, align 8, !tbaa !20
  br label %90

90:                                               ; preds = %83, %87
  %91 = phi i64 [ %86, %83 ], [ %89, %87 ]
  %92 = icmp slt i64 %81, 0
  %93 = icmp slt i64 %91, %81
  %94 = or i1 %92, %93
  %95 = icmp ugt i64 %91, %20
  %96 = select i1 %94, i1 true, i1 %95
  br i1 %96, label %175, label %97

97:                                               ; preds = %90
  br i1 %4, label %100, label %98

98:                                               ; preds = %97
  %99 = udiv i32 %72, %8
  br label %100

100:                                              ; preds = %97, %98
  %101 = phi i32 [ %99, %98 ], [ 0, %97 ]
  %102 = add nuw i32 %101, 1
  %103 = select i1 %4, i32 %47, i32 %102
  %104 = icmp ult i32 %101, %103
  br i1 %104, label %105, label %118

105:                                              ; preds = %100
  %106 = urem i32 %72, %8
  %107 = icmp slt i64 %81, %91
  %108 = zext i32 %106 to i64
  %109 = getelementptr float, ptr %26, i64 %108
  br label %110

110:                                              ; preds = %105, %122
  %111 = phi float [ 0.000000e+00, %105 ], [ %124, %122 ]
  %112 = phi i32 [ %101, %105 ], [ %125, %122 ]
  br i1 %107, label %113, label %122

113:                                              ; preds = %110
  %114 = zext i32 %112 to i64
  %115 = mul i64 %20, %114
  %116 = mul nuw i64 %114, %62
  %117 = getelementptr float, ptr %109, i64 %116
  br label %127

118:                                              ; preds = %122, %100
  %119 = phi float [ 0.000000e+00, %100 ], [ %124, %122 ]
  %120 = fdiv float %119, %63
  %121 = select i1 %4, float %120, float %119
  br label %175

122:                                              ; preds = %171, %110
  %123 = phi float [ 0.000000e+00, %110 ], [ %172, %171 ]
  %124 = fadd float %111, %123
  %125 = add nuw i32 %112, 1
  %126 = icmp eq i32 %125, %103
  br i1 %126, label %118, label %110, !llvm.loop !34

127:                                              ; preds = %113, %171
  %128 = phi i64 [ %81, %113 ], [ %173, %171 ]
  %129 = phi float [ 0.000000e+00, %113 ], [ %172, %171 ]
  br i1 %44, label %130, label %134

130:                                              ; preds = %127
  %131 = getelementptr inbounds i32, ptr %50, i64 %128
  %132 = load i32, ptr %131, align 4, !tbaa !19
  %133 = sext i32 %132 to i64
  br label %137

134:                                              ; preds = %127
  %135 = getelementptr inbounds i64, ptr %50, i64 %128
  %136 = load i64, ptr %135, align 8, !tbaa !20
  br label %137

137:                                              ; preds = %130, %134
  %138 = phi i64 [ %133, %130 ], [ %136, %134 ]
  br i1 %53, label %147, label %139

139:                                              ; preds = %137
  br i1 %44, label %140, label %144

140:                                              ; preds = %139
  %141 = getelementptr inbounds i32, ptr %54, i64 %128
  %142 = load i32, ptr %141, align 4, !tbaa !19
  %143 = sext i32 %142 to i64
  br label %147

144:                                              ; preds = %139
  %145 = getelementptr inbounds i64, ptr %54, i64 %128
  %146 = load i64, ptr %145, align 8, !tbaa !20
  br label %147

147:                                              ; preds = %140, %144, %137
  %148 = phi i64 [ %128, %137 ], [ %143, %140 ], [ %146, %144 ]
  %149 = icmp slt i64 %138, 0
  br i1 %149, label %171, label %150

150:                                              ; preds = %147
  %151 = icmp slt i64 %138, %56
  %152 = icmp sgt i64 %148, -1
  %153 = and i1 %152, %151
  %154 = icmp ult i64 %148, %20
  %155 = select i1 %153, i1 %154, i1 false
  br i1 %155, label %156, label %171

156:                                              ; preds = %150
  %157 = add i64 %148, %115
  %158 = getelementptr float, ptr %59, i64 %157
  %159 = load float, ptr %158, align 4, !tbaa !21
  br i1 %60, label %164, label %160

160:                                              ; preds = %156
  %161 = getelementptr inbounds float, ptr %23, i64 %157
  %162 = load float, ptr %161, align 4, !tbaa !21
  %163 = fmul float %159, %162
  br label %164

164:                                              ; preds = %160, %156
  %165 = phi float [ %163, %160 ], [ %159, %156 ]
  %166 = mul i64 %138, %61
  %167 = getelementptr float, ptr %117, i64 %166
  %168 = load float, ptr %167, align 4, !tbaa !21
  %169 = fmul float %165, %168
  %170 = fadd float %129, %169
  br label %171

171:                                              ; preds = %147, %150, %164
  %172 = phi float [ %170, %164 ], [ %129, %150 ], [ %129, %147 ]
  %173 = add nuw nsw i64 %128, 1
  %174 = icmp slt i64 %173, %91
  br i1 %174, label %127, label %122, !llvm.loop !35

175:                                              ; preds = %90, %118
  %176 = phi float [ %121, %118 ], [ 0x7FF8000000000000, %90 ]
  %177 = getelementptr inbounds float, ptr %29, i64 %66
  store float %176, ptr %177, align 4, !tbaa !21
  %178 = add i64 %66, %18
  %179 = icmp ult i64 %178, %13
  br i1 %179, label %65, label %64, !llvm.loop !36
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { convergent nounwind }

!nvvm.annotations = !{!0, !1}
!llvm.module.flags = !{!2, !3, !4}
!llvm.ident = !{!5}

!0 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_scores_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_gnn_mha_gat_v2_output_f32_v1, !"kernel", i32 1}
!2 = !{i32 1, !"wchar_size", i32 4}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!6 = !{!7, !8, i64 96}
!7 = !{!"_ZTS31nvk_cudnn_gnn_mha_gat_v2_params", !8, i64 0, !8, i64 8, !8, i64 16, !8, i64 24, !8, i64 32, !8, i64 40, !8, i64 48, !8, i64 56, !8, i64 64, !8, i64 72, !8, i64 80, !8, i64 88, !8, i64 96, !8, i64 104, !11, i64 112, !11, i64 116, !11, i64 120, !11, i64 124, !11, i64 128, !11, i64 132, !12, i64 136}
!8 = !{!"long long", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!"int", !9, i64 0}
!12 = !{!"float", !9, i64 0}
!13 = !{!7, !11, i64 116}
!14 = !{!7, !8, i64 104}
!15 = !{!7, !8, i64 72}
!16 = !{!7, !8, i64 80}
!17 = !{!7, !8, i64 0}
!18 = !{!7, !11, i64 124}
!19 = !{!11, !11, i64 0}
!20 = !{!8, !8, i64 0}
!21 = !{!12, !12, i64 0}
!22 = !{i64 523}
!23 = distinct !{!23, !24}
!24 = !{!"llvm.loop.mustprogress"}
!25 = distinct !{!25, !24}
!26 = distinct !{!26, !24}
!27 = distinct !{!27, !24}
!28 = distinct !{!28, !24}
!29 = distinct !{!29, !24}
!30 = !{!7, !11, i64 132}
!31 = !{!7, !8, i64 56}
!32 = !{!7, !8, i64 24}
!33 = !{!7, !8, i64 64}
!34 = distinct !{!34, !24}
!35 = distinct !{!35, !24}
!36 = distinct !{!36, !24}
