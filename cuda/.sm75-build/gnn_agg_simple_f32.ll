; ModuleID = 'gnn_agg_simple_f32.cu'
source_filename = "gnn_agg_simple_f32.cu"
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%struct.nvk_cudnn_gnn_agg_params = type { i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32, i32, i32, i32, i32 }

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define dso_local void @nvk_cudnn_gnn_agg_simple_forward_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_agg_params) align 8 %0) local_unnamed_addr #0 {
  %2 = getelementptr inbounds i8, ptr %0, i64 120
  %3 = load i32, ptr %2, align 8
  %4 = getelementptr inbounds i8, ptr %0, i64 124
  %5 = load i32, ptr %4, align 4
  %6 = add i32 %5, %3
  %7 = getelementptr inbounds i8, ptr %0, i64 128
  %8 = load i32, ptr %7, align 8, !tbaa !6
  %9 = add i32 %6, %8
  %10 = zext i32 %9 to i64
  %11 = getelementptr inbounds i8, ptr %0, i64 104
  %12 = load i64, ptr %11, align 8, !tbaa !12
  %13 = mul i64 %12, %10
  %14 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %15 = zext nneg i32 %14 to i64
  %16 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %17 = zext nneg i32 %16 to i64
  %18 = mul nuw nsw i64 %15, %17
  %19 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %20 = zext nneg i32 %19 to i64
  %21 = mul nuw nsw i64 %20, %17
  %22 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %23 = zext nneg i32 %22 to i64
  %24 = add nuw nsw i64 %21, %23
  %25 = icmp ult i64 %24, %13
  br i1 %25, label %26, label %68

26:                                               ; preds = %1
  %27 = load i64, ptr %0, align 8, !tbaa !13
  %28 = getelementptr inbounds i8, ptr %0, i64 132
  %29 = load i32, ptr %28, align 4, !tbaa !14
  %30 = icmp eq i32 %29, 4
  %31 = inttoptr i64 %27 to ptr
  %32 = getelementptr inbounds i8, ptr %0, i64 112
  %33 = load i64, ptr %32, align 8
  %34 = zext i32 %3 to i64
  %35 = zext i32 %5 to i64
  %36 = add nuw nsw i64 %35, %34
  %37 = getelementptr inbounds i8, ptr %0, i64 40
  %38 = load i64, ptr %37, align 8
  %39 = inttoptr i64 %38 to ptr
  %40 = zext i32 %8 to i64
  %41 = getelementptr inbounds i8, ptr %0, i64 48
  %42 = load i64, ptr %41, align 8
  %43 = inttoptr i64 %42 to ptr
  %44 = getelementptr inbounds i8, ptr %0, i64 136
  %45 = load i32, ptr %44, align 8
  %46 = icmp eq i32 %45, 2
  %47 = select i1 %46, float 0xFFF0000000000000, float 0x7FF0000000000000
  %48 = getelementptr inbounds i8, ptr %0, i64 16
  %49 = load i64, ptr %48, align 8
  %50 = icmp eq i64 %49, 0
  %51 = inttoptr i64 %49 to ptr
  %52 = getelementptr inbounds i8, ptr %0, i64 8
  %53 = load i64, ptr %52, align 8
  %54 = inttoptr i64 %53 to ptr
  %55 = getelementptr inbounds i8, ptr %0, i64 96
  %56 = load i64, ptr %55, align 8
  %57 = getelementptr inbounds i8, ptr %0, i64 24
  %58 = load i64, ptr %57, align 8
  %59 = getelementptr inbounds i8, ptr %0, i64 32
  %60 = load i64, ptr %59, align 8
  %61 = and i32 %45, -2
  %62 = icmp eq i32 %61, 2
  %63 = icmp eq i32 %45, 1
  %64 = getelementptr inbounds i8, ptr %0, i64 56
  %65 = load i64, ptr %64, align 8
  %66 = zext i32 %6 to i64
  %67 = inttoptr i64 %65 to ptr
  br label %69

68:                                               ; preds = %202, %1
  ret void

69:                                               ; preds = %26, %202
  %70 = phi i64 [ %24, %26 ], [ %203, %202 ]
  %71 = freeze i64 %70
  %72 = freeze i64 %10
  %73 = udiv i64 %71, %72
  %74 = mul i64 %73, %72
  %75 = sub i64 %71, %74
  br i1 %30, label %76, label %80

76:                                               ; preds = %69
  %77 = getelementptr inbounds i32, ptr %31, i64 %73
  %78 = load i32, ptr %77, align 4, !tbaa !15
  %79 = sext i32 %78 to i64
  br label %83

80:                                               ; preds = %69
  %81 = getelementptr inbounds i64, ptr %31, i64 %73
  %82 = load i64, ptr %81, align 8, !tbaa !16
  br label %83

83:                                               ; preds = %76, %80
  %84 = phi i64 [ %79, %76 ], [ %82, %80 ]
  %85 = add nuw i64 %73, 1
  br i1 %30, label %86, label %90

86:                                               ; preds = %83
  %87 = getelementptr inbounds i32, ptr %31, i64 %85
  %88 = load i32, ptr %87, align 4, !tbaa !15
  %89 = sext i32 %88 to i64
  br label %93

90:                                               ; preds = %83
  %91 = getelementptr inbounds i64, ptr %31, i64 %85
  %92 = load i64, ptr %91, align 8, !tbaa !16
  br label %93

93:                                               ; preds = %86, %90
  %94 = phi i64 [ %89, %86 ], [ %92, %90 ]
  %95 = icmp slt i64 %84, 0
  %96 = icmp slt i64 %94, %84
  %97 = or i1 %95, %96
  %98 = icmp sgt i64 %94, %33
  %99 = select i1 %97, i1 true, i1 %98
  br i1 %99, label %100, label %102

100:                                              ; preds = %93
  %101 = getelementptr inbounds float, ptr %43, i64 %70
  store float 0x7FF8000000000000, ptr %101, align 4, !tbaa !17
  br label %202

102:                                              ; preds = %93
  %103 = icmp ult i64 %75, %36
  br i1 %103, label %104, label %195

104:                                              ; preds = %102
  %105 = icmp ult i64 %75, %34
  %106 = icmp slt i64 %84, %94
  br i1 %106, label %107, label %116

107:                                              ; preds = %104
  %108 = select i1 %105, i64 0, i64 %34
  %109 = sub nsw i64 %75, %108
  %110 = select i1 %105, i64 %56, i64 %33
  %111 = select i1 %105, i64 %58, i64 %60
  %112 = select i1 %105, i32 %3, i32 %5
  %113 = inttoptr i64 %111 to ptr
  %114 = zext i32 %112 to i64
  %115 = getelementptr float, ptr %113, i64 %109
  br label %122

116:                                              ; preds = %170, %104
  %117 = phi i1 [ false, %104 ], [ %171, %170 ]
  %118 = phi i1 [ false, %104 ], [ %172, %170 ]
  %119 = phi i64 [ -1, %104 ], [ %173, %170 ]
  %120 = phi float [ %47, %104 ], [ %174, %170 ]
  %121 = phi float [ 0.000000e+00, %104 ], [ %175, %170 ]
  br i1 %62, label %178, label %189

122:                                              ; preds = %107, %170
  %123 = phi float [ 0.000000e+00, %107 ], [ %175, %170 ]
  %124 = phi float [ %47, %107 ], [ %174, %170 ]
  %125 = phi i64 [ -1, %107 ], [ %173, %170 ]
  %126 = phi i1 [ false, %107 ], [ %172, %170 ]
  %127 = phi i1 [ false, %107 ], [ %171, %170 ]
  %128 = phi i64 [ %84, %107 ], [ %176, %170 ]
  br i1 %105, label %129, label %137

129:                                              ; preds = %122
  br i1 %30, label %130, label %134

130:                                              ; preds = %129
  %131 = getelementptr inbounds i32, ptr %54, i64 %128
  %132 = load i32, ptr %131, align 4, !tbaa !15
  %133 = sext i32 %132 to i64
  br label %146

134:                                              ; preds = %129
  %135 = getelementptr inbounds i64, ptr %54, i64 %128
  %136 = load i64, ptr %135, align 8, !tbaa !16
  br label %146

137:                                              ; preds = %122
  br i1 %50, label %146, label %138

138:                                              ; preds = %137
  br i1 %30, label %139, label %143

139:                                              ; preds = %138
  %140 = getelementptr inbounds i32, ptr %51, i64 %128
  %141 = load i32, ptr %140, align 4, !tbaa !15
  %142 = sext i32 %141 to i64
  br label %146

143:                                              ; preds = %138
  %144 = getelementptr inbounds i64, ptr %51, i64 %128
  %145 = load i64, ptr %144, align 8, !tbaa !16
  br label %146

146:                                              ; preds = %143, %139, %134, %130, %137
  %147 = phi i64 [ %128, %137 ], [ %133, %130 ], [ %136, %134 ], [ %142, %139 ], [ %145, %143 ]
  %148 = icmp sgt i64 %147, -1
  %149 = icmp slt i64 %147, %110
  %150 = select i1 %148, i1 %149, i1 false
  br i1 %150, label %151, label %170

151:                                              ; preds = %146
  %152 = mul i64 %147, %114
  %153 = getelementptr float, ptr %115, i64 %152
  %154 = load float, ptr %153, align 4, !tbaa !17
  br i1 %62, label %155, label %168

155:                                              ; preds = %151
  %156 = fcmp uno float %154, 0.000000e+00
  br i1 %156, label %157, label %160

157:                                              ; preds = %155
  %158 = select i1 %127, i64 %125, i64 %128
  %159 = select i1 %127, float %124, float %154
  br label %170

160:                                              ; preds = %155
  br i1 %127, label %170, label %161

161:                                              ; preds = %160
  br i1 %126, label %162, label %167

162:                                              ; preds = %161
  br i1 %46, label %163, label %165

163:                                              ; preds = %162
  %164 = fcmp ogt float %154, %124
  br i1 %164, label %167, label %170

165:                                              ; preds = %162
  %166 = fcmp olt float %154, %124
  br i1 %166, label %167, label %170

167:                                              ; preds = %165, %163, %161
  br label %170

168:                                              ; preds = %151
  %169 = fadd float %123, %154
  br label %170

170:                                              ; preds = %157, %168, %160, %163, %165, %167, %146
  %171 = phi i1 [ %127, %146 ], [ true, %160 ], [ false, %167 ], [ false, %163 ], [ false, %165 ], [ %127, %168 ], [ true, %157 ]
  %172 = phi i1 [ %126, %146 ], [ %126, %160 ], [ true, %167 ], [ true, %163 ], [ true, %165 ], [ %126, %168 ], [ %126, %157 ]
  %173 = phi i64 [ %125, %146 ], [ %125, %160 ], [ %128, %167 ], [ %125, %163 ], [ %125, %165 ], [ %125, %168 ], [ %158, %157 ]
  %174 = phi float [ %124, %146 ], [ %124, %160 ], [ %154, %167 ], [ %124, %163 ], [ %124, %165 ], [ %124, %168 ], [ %159, %157 ]
  %175 = phi float [ %123, %146 ], [ %123, %160 ], [ %123, %167 ], [ %123, %163 ], [ %123, %165 ], [ %169, %168 ], [ %123, %157 ]
  %176 = add nuw nsw i64 %128, 1
  %177 = icmp slt i64 %176, %94
  br i1 %177, label %122, label %116, !llvm.loop !19

178:                                              ; preds = %116
  %179 = select i1 %118, i1 true, i1 %117
  %180 = select i1 %179, float %120, float 0x7FF8000000000000
  %181 = getelementptr inbounds float, ptr %43, i64 %70
  store float %180, ptr %181, align 4, !tbaa !17
  %182 = mul i64 %73, %66
  %183 = add i64 %182, %75
  br i1 %30, label %184, label %187

184:                                              ; preds = %178
  %185 = trunc i64 %119 to i32
  %186 = getelementptr inbounds i32, ptr %67, i64 %183
  store i32 %185, ptr %186, align 4, !tbaa !15
  br label %202

187:                                              ; preds = %178
  %188 = getelementptr inbounds i64, ptr %67, i64 %183
  store i64 %119, ptr %188, align 8, !tbaa !16
  br label %202

189:                                              ; preds = %116
  %190 = sub nsw i64 %94, %84
  %191 = sitofp i64 %190 to float
  %192 = fdiv float %121, %191
  %193 = select i1 %63, float %192, float %121
  %194 = getelementptr inbounds float, ptr %43, i64 %70
  store float %193, ptr %194, align 4, !tbaa !17
  br label %202

195:                                              ; preds = %102
  %196 = sub nsw i64 %75, %36
  %197 = mul i64 %73, %40
  %198 = getelementptr float, ptr %39, i64 %197
  %199 = getelementptr float, ptr %198, i64 %196
  %200 = load float, ptr %199, align 4, !tbaa !17
  %201 = getelementptr inbounds float, ptr %43, i64 %70
  store float %200, ptr %201, align 4, !tbaa !17
  br label %202

202:                                              ; preds = %187, %184, %189, %195, %100
  %203 = add i64 %70, %18
  %204 = icmp ult i64 %203, %13
  br i1 %204, label %69, label %68, !llvm.loop !21
}

; Function Attrs: convergent mustprogress norecurse nounwind
define dso_local void @nvk_cudnn_gnn_agg_simple_backward_f32_v1(ptr nocapture noundef readonly byval(%struct.nvk_cudnn_gnn_agg_params) align 8 %0) local_unnamed_addr #1 {
  %2 = getelementptr inbounds i8, ptr %0, i64 120
  %3 = load i32, ptr %2, align 8, !tbaa !22
  %4 = getelementptr inbounds i8, ptr %0, i64 124
  %5 = load i32, ptr %4, align 4, !tbaa !23
  %6 = add i32 %5, %3
  %7 = getelementptr inbounds i8, ptr %0, i64 128
  %8 = load i32, ptr %7, align 8, !tbaa !6
  %9 = add i32 %6, %8
  %10 = zext i32 %9 to i64
  %11 = zext i32 %6 to i64
  %12 = getelementptr inbounds i8, ptr %0, i64 112
  %13 = getelementptr inbounds i8, ptr %0, i64 136
  %14 = load i32, ptr %13, align 8
  %15 = and i32 %14, -2
  %16 = icmp eq i32 %15, 2
  %17 = getelementptr inbounds i8, ptr %0, i64 104
  %18 = load i64, ptr %17, align 8
  %19 = load i64, ptr %12, align 8
  %20 = select i1 %16, i64 %18, i64 %19
  %21 = mul i64 %20, %11
  %22 = zext i32 %8 to i64
  %23 = mul i64 %18, %22
  %24 = add i64 %21, %23
  %25 = tail call noundef range(i32 1, -2147483648) i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %26 = zext nneg i32 %25 to i64
  %27 = tail call noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %28 = zext nneg i32 %27 to i64
  %29 = mul nuw nsw i64 %26, %28
  %30 = tail call noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %31 = zext nneg i32 %30 to i64
  %32 = mul nuw nsw i64 %31, %28
  %33 = tail call noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %34 = zext nneg i32 %33 to i64
  %35 = add nuw nsw i64 %32, %34
  %36 = icmp ult i64 %35, %24
  br i1 %36, label %37, label %73

37:                                               ; preds = %1
  %38 = getelementptr inbounds i8, ptr %0, i64 64
  %39 = load i64, ptr %38, align 8
  %40 = inttoptr i64 %39 to ptr
  %41 = zext i32 %3 to i64
  %42 = zext i32 %5 to i64
  %43 = getelementptr float, ptr %40, i64 %41
  %44 = getelementptr float, ptr %43, i64 %42
  %45 = getelementptr inbounds i8, ptr %0, i64 88
  %46 = load i64, ptr %45, align 8
  %47 = inttoptr i64 %46 to ptr
  %48 = icmp sgt i64 %18, 0
  %49 = load i64, ptr %0, align 8
  %50 = getelementptr inbounds i8, ptr %0, i64 132
  %51 = load i32, ptr %50, align 4
  %52 = icmp eq i32 %51, 4
  %53 = inttoptr i64 %49 to ptr
  %54 = icmp eq i32 %14, 1
  %55 = getelementptr inbounds i8, ptr %0, i64 16
  %56 = load i64, ptr %55, align 8
  %57 = icmp eq i64 %56, 0
  %58 = inttoptr i64 %56 to ptr
  %59 = getelementptr inbounds i8, ptr %0, i64 80
  %60 = load i64, ptr %59, align 8
  %61 = inttoptr i64 %60 to ptr
  %62 = getelementptr inbounds i8, ptr %0, i64 8
  %63 = load i64, ptr %62, align 8
  %64 = inttoptr i64 %63 to ptr
  %65 = getelementptr inbounds i8, ptr %0, i64 96
  %66 = load i64, ptr %65, align 8
  %67 = getelementptr inbounds i8, ptr %0, i64 72
  %68 = load i64, ptr %67, align 8
  %69 = inttoptr i64 %68 to ptr
  %70 = getelementptr inbounds i8, ptr %0, i64 56
  %71 = load i64, ptr %70, align 8
  %72 = inttoptr i64 %71 to ptr
  br label %74

73:                                               ; preds = %282, %1
  ret void

74:                                               ; preds = %37, %282
  %75 = phi i64 [ %35, %37 ], [ %283, %282 ]
  %76 = icmp ult i64 %75, %21
  br i1 %76, label %77, label %268

77:                                               ; preds = %74
  %78 = freeze i64 %75
  %79 = freeze i64 %11
  %80 = udiv i64 %78, %79
  %81 = mul i64 %80, %79
  %82 = sub i64 %78, %81
  br i1 %16, label %83, label %167

83:                                               ; preds = %77
  br i1 %52, label %84, label %88

84:                                               ; preds = %83
  %85 = getelementptr inbounds i32, ptr %53, i64 %80
  %86 = load i32, ptr %85, align 4, !tbaa !15
  %87 = sext i32 %86 to i64
  br label %91

88:                                               ; preds = %83
  %89 = getelementptr inbounds i64, ptr %53, i64 %80
  %90 = load i64, ptr %89, align 8, !tbaa !16
  br label %91

91:                                               ; preds = %84, %88
  %92 = phi i64 [ %87, %84 ], [ %90, %88 ]
  %93 = add nuw i64 %80, 1
  br i1 %52, label %94, label %98

94:                                               ; preds = %91
  %95 = getelementptr inbounds i32, ptr %53, i64 %93
  %96 = load i32, ptr %95, align 4, !tbaa !15
  %97 = sext i32 %96 to i64
  br label %101

98:                                               ; preds = %91
  %99 = getelementptr inbounds i64, ptr %53, i64 %93
  %100 = load i64, ptr %99, align 8, !tbaa !16
  br label %101

101:                                              ; preds = %94, %98
  %102 = phi i64 [ %97, %94 ], [ %100, %98 ]
  %103 = mul i64 %80, %11
  %104 = add i64 %103, %82
  br i1 %52, label %105, label %109

105:                                              ; preds = %101
  %106 = getelementptr inbounds i32, ptr %72, i64 %104
  %107 = load i32, ptr %106, align 4, !tbaa !15
  %108 = sext i32 %107 to i64
  br label %112

109:                                              ; preds = %101
  %110 = getelementptr inbounds i64, ptr %72, i64 %104
  %111 = load i64, ptr %110, align 8, !tbaa !16
  br label %112

112:                                              ; preds = %105, %109
  %113 = phi i64 [ %108, %105 ], [ %111, %109 ]
  %114 = icmp sgt i64 %92, -1
  %115 = icmp sge i64 %102, %92
  %116 = and i1 %114, %115
  %117 = icmp sle i64 %102, %19
  %118 = select i1 %116, i1 %117, i1 false
  %119 = icmp sge i64 %113, %92
  %120 = and i1 %119, %118
  %121 = icmp slt i64 %113, %102
  %122 = and i1 %121, %120
  br i1 %122, label %123, label %282

123:                                              ; preds = %112
  %124 = mul i64 %80, %10
  %125 = getelementptr float, ptr %40, i64 %124
  %126 = getelementptr float, ptr %125, i64 %82
  %127 = load float, ptr %126, align 4, !tbaa !17
  %128 = icmp ult i64 %82, %41
  br i1 %128, label %129, label %147

129:                                              ; preds = %123
  br i1 %52, label %130, label %134

130:                                              ; preds = %129
  %131 = getelementptr inbounds i32, ptr %64, i64 %113
  %132 = load i32, ptr %131, align 4, !tbaa !15
  %133 = sext i32 %132 to i64
  br label %137

134:                                              ; preds = %129
  %135 = getelementptr inbounds i64, ptr %64, i64 %113
  %136 = load i64, ptr %135, align 8, !tbaa !16
  br label %137

137:                                              ; preds = %130, %134
  %138 = phi i64 [ %133, %130 ], [ %136, %134 ]
  %139 = icmp sgt i64 %138, -1
  %140 = icmp slt i64 %138, %66
  %141 = select i1 %139, i1 %140, i1 false
  br i1 %141, label %142, label %282

142:                                              ; preds = %137
  %143 = mul i64 %138, %41
  %144 = getelementptr float, ptr %69, i64 %143
  %145 = getelementptr float, ptr %144, i64 %82
  %146 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %145, float %127) #3, !srcloc !24
  br label %282

147:                                              ; preds = %123
  br i1 %57, label %156, label %148

148:                                              ; preds = %147
  br i1 %52, label %149, label %153

149:                                              ; preds = %148
  %150 = getelementptr inbounds i32, ptr %58, i64 %113
  %151 = load i32, ptr %150, align 4, !tbaa !15
  %152 = sext i32 %151 to i64
  br label %156

153:                                              ; preds = %148
  %154 = getelementptr inbounds i64, ptr %58, i64 %113
  %155 = load i64, ptr %154, align 8, !tbaa !16
  br label %156

156:                                              ; preds = %153, %149, %147
  %157 = phi i64 [ %113, %147 ], [ %152, %149 ], [ %155, %153 ]
  %158 = icmp sgt i64 %157, -1
  %159 = icmp slt i64 %157, %19
  %160 = select i1 %158, i1 %159, i1 false
  br i1 %160, label %161, label %282

161:                                              ; preds = %156
  %162 = mul i64 %157, %42
  %163 = sub nsw i64 %82, %41
  %164 = getelementptr float, ptr %61, i64 %163
  %165 = getelementptr float, ptr %164, i64 %162
  %166 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %165, float %127) #3, !srcloc !24
  br label %282

167:                                              ; preds = %77
  br i1 %48, label %168, label %188

168:                                              ; preds = %167, %182
  %169 = phi i64 [ %186, %182 ], [ 0, %167 ]
  %170 = phi i64 [ %185, %182 ], [ %18, %167 ]
  %171 = sub nsw i64 %170, %169
  %172 = sdiv i64 %171, 2
  %173 = add nsw i64 %172, %169
  %174 = add i64 %173, 1
  br i1 %52, label %175, label %179

175:                                              ; preds = %168
  %176 = getelementptr inbounds i32, ptr %53, i64 %174
  %177 = load i32, ptr %176, align 4, !tbaa !15
  %178 = sext i32 %177 to i64
  br label %182

179:                                              ; preds = %168
  %180 = getelementptr inbounds i64, ptr %53, i64 %174
  %181 = load i64, ptr %180, align 8, !tbaa !16
  br label %182

182:                                              ; preds = %175, %179
  %183 = phi i64 [ %178, %175 ], [ %181, %179 ]
  %184 = icmp sgt i64 %183, %80
  %185 = select i1 %184, i64 %173, i64 %170
  %186 = select i1 %184, i64 %169, i64 %174
  %187 = icmp slt i64 %186, %185
  br i1 %187, label %168, label %188, !llvm.loop !25

188:                                              ; preds = %182, %167
  %189 = phi i64 [ 0, %167 ], [ %186, %182 ]
  %190 = icmp slt i64 %189, %18
  br i1 %190, label %191, label %282

191:                                              ; preds = %188
  br i1 %52, label %192, label %196

192:                                              ; preds = %191
  %193 = getelementptr inbounds i32, ptr %53, i64 %189
  %194 = load i32, ptr %193, align 4, !tbaa !15
  %195 = sext i32 %194 to i64
  br label %199

196:                                              ; preds = %191
  %197 = getelementptr inbounds i64, ptr %53, i64 %189
  %198 = load i64, ptr %197, align 8, !tbaa !16
  br label %199

199:                                              ; preds = %192, %196
  %200 = phi i64 [ %195, %192 ], [ %198, %196 ]
  %201 = add nsw i64 %189, 1
  br i1 %52, label %202, label %206

202:                                              ; preds = %199
  %203 = getelementptr inbounds i32, ptr %53, i64 %201
  %204 = load i32, ptr %203, align 4, !tbaa !15
  %205 = sext i32 %204 to i64
  br label %209

206:                                              ; preds = %199
  %207 = getelementptr inbounds i64, ptr %53, i64 %201
  %208 = load i64, ptr %207, align 8, !tbaa !16
  br label %209

209:                                              ; preds = %202, %206
  %210 = phi i64 [ %205, %202 ], [ %208, %206 ]
  %211 = icmp sgt i64 %200, -1
  %212 = icmp sgt i64 %210, %200
  %213 = and i1 %211, %212
  %214 = icmp sle i64 %210, %19
  %215 = select i1 %213, i1 %214, i1 false
  %216 = icmp sge i64 %80, %200
  %217 = select i1 %215, i1 %216, i1 false
  %218 = icmp slt i64 %80, %210
  %219 = and i1 %218, %217
  br i1 %219, label %220, label %282

220:                                              ; preds = %209
  %221 = mul i64 %189, %10
  %222 = getelementptr float, ptr %40, i64 %221
  %223 = getelementptr float, ptr %222, i64 %82
  %224 = load float, ptr %223, align 4, !tbaa !17
  %225 = sub nsw i64 %210, %200
  %226 = sitofp i64 %225 to float
  %227 = fdiv float %224, %226
  %228 = select i1 %54, float %227, float %224
  %229 = icmp ult i64 %82, %41
  br i1 %229, label %230, label %248

230:                                              ; preds = %220
  br i1 %52, label %231, label %235

231:                                              ; preds = %230
  %232 = getelementptr inbounds i32, ptr %64, i64 %80
  %233 = load i32, ptr %232, align 4, !tbaa !15
  %234 = sext i32 %233 to i64
  br label %238

235:                                              ; preds = %230
  %236 = getelementptr inbounds i64, ptr %64, i64 %80
  %237 = load i64, ptr %236, align 8, !tbaa !16
  br label %238

238:                                              ; preds = %231, %235
  %239 = phi i64 [ %234, %231 ], [ %237, %235 ]
  %240 = icmp sgt i64 %239, -1
  %241 = icmp slt i64 %239, %66
  %242 = select i1 %240, i1 %241, i1 false
  br i1 %242, label %243, label %282

243:                                              ; preds = %238
  %244 = mul i64 %239, %41
  %245 = getelementptr float, ptr %69, i64 %244
  %246 = getelementptr float, ptr %245, i64 %82
  %247 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %246, float %228) #3, !srcloc !24
  br label %282

248:                                              ; preds = %220
  br i1 %57, label %257, label %249

249:                                              ; preds = %248
  br i1 %52, label %250, label %254

250:                                              ; preds = %249
  %251 = getelementptr inbounds i32, ptr %58, i64 %80
  %252 = load i32, ptr %251, align 4, !tbaa !15
  %253 = sext i32 %252 to i64
  br label %257

254:                                              ; preds = %249
  %255 = getelementptr inbounds i64, ptr %58, i64 %80
  %256 = load i64, ptr %255, align 8, !tbaa !16
  br label %257

257:                                              ; preds = %254, %250, %248
  %258 = phi i64 [ %80, %248 ], [ %253, %250 ], [ %256, %254 ]
  %259 = icmp sgt i64 %258, -1
  %260 = icmp slt i64 %258, %19
  %261 = select i1 %259, i1 %260, i1 false
  br i1 %261, label %262, label %282

262:                                              ; preds = %257
  %263 = mul i64 %258, %42
  %264 = sub nsw i64 %82, %41
  %265 = getelementptr float, ptr %61, i64 %264
  %266 = getelementptr float, ptr %265, i64 %263
  %267 = tail call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %266, float %228) #3, !srcloc !24
  br label %282

268:                                              ; preds = %74
  %269 = sub i64 %75, %21
  %270 = freeze i64 %269
  %271 = freeze i64 %22
  %272 = udiv i64 %270, %271
  %273 = mul i64 %272, %271
  %274 = sub i64 %270, %273
  %275 = mul i64 %272, %10
  %276 = getelementptr float, ptr %44, i64 %275
  %277 = getelementptr float, ptr %276, i64 %274
  %278 = load float, ptr %277, align 4, !tbaa !17
  %279 = mul i64 %272, %22
  %280 = getelementptr float, ptr %47, i64 %279
  %281 = getelementptr float, ptr %280, i64 %274
  store float %278, ptr %281, align 4, !tbaa !17
  br label %282

282:                                              ; preds = %188, %243, %238, %262, %257, %209, %112, %156, %161, %137, %142, %268
  %283 = add i64 %75, %29
  %284 = icmp ult i64 %283, %24
  br i1 %284, label %74, label %73, !llvm.loop !26
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2

attributes #0 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #1 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_75" "target-features"="+ptx42,+sm_75" "uniform-work-group-size"="true" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { convergent nounwind }

!nvvm.annotations = !{!0, !1}
!llvm.module.flags = !{!2, !3, !4}
!llvm.ident = !{!5}

!0 = !{ptr @nvk_cudnn_gnn_agg_simple_forward_f32_v1, !"kernel", i32 1}
!1 = !{ptr @nvk_cudnn_gnn_agg_simple_backward_f32_v1, !"kernel", i32 1}
!2 = !{i32 1, !"wchar_size", i32 4}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"clang version 19.1.7 (/Users/runner/work/llvm-project/llvm-project/clang cd708029e0b2869e80abe31ddb175f7c35361f90)"}
!6 = !{!7, !11, i64 128}
!7 = !{!"_ZTS24nvk_cudnn_gnn_agg_params", !8, i64 0, !8, i64 8, !8, i64 16, !8, i64 24, !8, i64 32, !8, i64 40, !8, i64 48, !8, i64 56, !8, i64 64, !8, i64 72, !8, i64 80, !8, i64 88, !8, i64 96, !8, i64 104, !8, i64 112, !11, i64 120, !11, i64 124, !11, i64 128, !11, i64 132, !11, i64 136, !11, i64 140}
!8 = !{!"long long", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!"int", !9, i64 0}
!12 = !{!7, !8, i64 104}
!13 = !{!7, !8, i64 0}
!14 = !{!7, !11, i64 132}
!15 = !{!11, !11, i64 0}
!16 = !{!8, !8, i64 0}
!17 = !{!18, !18, i64 0}
!18 = !{!"float", !9, i64 0}
!19 = distinct !{!19, !20}
!20 = !{!"llvm.loop.mustprogress"}
!21 = distinct !{!21, !20}
!22 = !{!7, !11, i64 120}
!23 = !{!7, !11, i64 124}
!24 = !{i64 506}
!25 = distinct !{!25, !20}
!26 = distinct !{!26, !20}
