; ModuleID = 'nvmtl-air'
source_filename = "fs_comp_blit"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx15.8.0"

%struct.COut = type { <4 x float>, <2 x float>, i32, [4 x i8], <2 x float>, [8 x i8], <3 x float> }
%struct._mslBufferSizes = type { i32 }
%struct.Comp = type { %"struct.metal::matrix", <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float>, <4 x float> }
%"struct.metal::matrix" = type { [4 x <4 x float>] }

; Function Attrs: convergent nofree nounwind
define <{ <4 x float> }> @fs_comp_blit(<2 x float> %varyings.0, i32 %varyings.1, <2 x float> %varyings.2, <3 x float> %varyings.3, <4 x float> noundef %pos, ptr addrspace(1) noundef readonly align 16 captures(none) dereferenceable(192) "air-buffer-no-alias" %comps, ptr addrspace(2) readonly captures(none) %lin.coerce, ptr addrspace(1) %tex.coerce, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %_buffer_sizes) local_unnamed_addr #0 {
entry:
  %in = alloca %struct.COut, align 16
  %0 = bitcast ptr %in to ptr
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %0) #4
  %pos2 = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 0
  store <4 x float> %pos, ptr %pos2, align 16, !tbaa !29
  %local3 = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 1
  store <2 x float> %varyings.0, ptr %local3, align 16, !tbaa !29
  %idx5 = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 2
  store i32 %varyings.1, ptr %idx5, align 8, !tbaa !32
  %arrayinit.begin = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 3, i64 0
  %arrayinit.end = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 3, i64 4
  br label %arrayinit.body

arrayinit.body:                                   ; preds = %arrayinit.body, %entry
  %arrayinit.cur = phi ptr [ %arrayinit.begin, %entry ], [ %arrayinit.next, %arrayinit.body ]
  store i8 0, ptr %arrayinit.cur, align 1, !tbaa !29
  %arrayinit.next = getelementptr inbounds i8, ptr %arrayinit.cur, i64 1
  %arrayinit.done = icmp eq ptr %arrayinit.next, %arrayinit.end
  br i1 %arrayinit.done, label %arrayinit.end7, label %arrayinit.body

arrayinit.end7:                                   ; preds = %arrayinit.body
  %arrayinit.begin10 = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 5, i64 0
  %arrayinit.end11 = getelementptr inbounds %struct.COut, ptr %in, i64 0, i32 5, i64 8
  br label %arrayinit.body12

arrayinit.body12:                                 ; preds = %arrayinit.body12, %arrayinit.end7
  %arrayinit.cur13 = phi ptr [ %arrayinit.begin10, %arrayinit.end7 ], [ %arrayinit.next14, %arrayinit.body12 ]
  store i8 0, ptr %arrayinit.cur13, align 1, !tbaa !29
  %arrayinit.next14 = getelementptr inbounds i8, ptr %arrayinit.cur13, i64 1
  %arrayinit.done15 = icmp eq ptr %arrayinit.next14, %arrayinit.end11
  br i1 %arrayinit.done15, label %arrayinit.end16, label %arrayinit.body12

arrayinit.end16:                                  ; preds = %arrayinit.body12
  %1 = load i32, ptr %idx5, align 8, !tbaa !32
  %size0 = getelementptr inbounds %struct._mslBufferSizes, ptr addrspace(2) %_buffer_sizes, i64 0, i32 0
  %2 = load i32, ptr addrspace(2) %size0, align 4, !tbaa !35, !alias.scope !37, !noalias !40
  %sub20 = add i32 %2, -192
  %div = udiv i32 %sub20, 192
  %3 = call i32 @air.min.u.i32(i32 %1, i32 %div) #5
  %idxprom = zext i32 %3 to i64
  %c.sroa.3.0..sroa_idx33 = getelementptr inbounds [1 x %struct.Comp], ptr addrspace(1) %comps, i64 0, i64 %idxprom, i32 2
  %c.sroa.3.0.copyload = load <4 x float>, ptr addrspace(1) %c.sroa.3.0..sroa_idx33, align 16, !tbaa.struct !44, !alias.scope !45, !noalias !46
  %c.sroa.538.0..sroa_idx39 = getelementptr inbounds [1 x %struct.Comp], ptr addrspace(1) %comps, i64 0, i64 %idxprom, i32 7
  %c.sroa.538.0.copyload = load <4 x float>, ptr addrspace(1) %c.sroa.538.0..sroa_idx39, align 16, !tbaa.struct !47, !alias.scope !45, !noalias !46
  %c.sroa.6.0..sroa_idx41 = getelementptr inbounds [1 x %struct.Comp], ptr addrspace(1) %comps, i64 0, i64 %idxprom, i32 8
  %c.sroa.6.0.copyload = load <4 x float>, ptr addrspace(1) %c.sroa.6.0..sroa_idx41, align 16, !tbaa.struct !48, !alias.scope !45, !noalias !46
  %4 = load <2 x float>, ptr %local3, align 16, !tbaa !29
  %5 = shufflevector <4 x float> %c.sroa.3.0.copyload, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %sub22 = fsub fast <2 x float> %4, %5
  %6 = shufflevector <4 x float> %c.sroa.3.0.copyload, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %7 = shufflevector <4 x float> %c.sroa.6.0.copyload, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %8 = fmul fast <2 x float> %sub22, %7
  %mul = fdiv fast <2 x float> %8, %6
  %9 = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %tex.coerce, ptr addrspace(2) readonly captures(none) %lin.coerce, <2 x float> %mul, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #6, !alias.scope !49, !noalias !50
  %10 = extractvalue { <4 x float>, i8 } %9, 0
  %splat.splat = shufflevector <4 x float> %c.sroa.538.0.copyload, <4 x float> poison, <4 x i32> zeroinitializer
  %mul27 = fmul fast <4 x float> %splat.splat, %10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %0) #4
  %11 = insertvalue <{ <4 x float> }> undef, <4 x float> %mul27, 0
  ret <{ <4 x float> }> %11
}

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(argmem: read)
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none), ptr addrspace(2) readonly captures(none), <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr #1

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare i32 @air.min.u.i32(i32, i32) local_unnamed_addr #2

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #3

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #3

attributes #0 = { convergent nofree nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { convergent mustprogress nofree nounwind willreturn memory(argmem: read) }
attributes #2 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #4 = { nounwind }
attributes #5 = { nounwind willreturn memory(none) }
attributes #6 = { convergent nounwind willreturn memory(argmem: read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7}
!llvm.ident = !{!8}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!air.fragment = !{!14}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 7, !"air.max_device_buffers", i32 31}
!3 = !{i32 7, !"air.max_constant_buffers", i32 31}
!4 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!5 = !{i32 7, !"air.max_textures", i32 128}
!6 = !{i32 7, !"air.max_read_write_textures", i32 8}
!7 = !{i32 7, !"air.max_samplers", i32 16}
!8 = !{!"Apple metal version 32023.622 (metalfe-32023.622)"}
!9 = !{i32 2, i32 7, i32 0}
!10 = !{!"Metal", i32 3, i32 2, i32 0}
!11 = !{!"air.compile.denorms_disable"}
!12 = !{!"air.compile.fast_math_enable"}
!13 = !{!"air.compile.framebuffer_fetch_enable"}
!14 = !{ptr @fs_comp_blit, !15, !17}
!15 = !{!16}
!16 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"member"}
!17 = !{!18, !19, !20, !21, !22, !23, !25, !26, !27}
!18 = !{i32 0, !"air.fragment_input", !"user(loc0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"local"}
!19 = !{i32 1, !"air.fragment_input", !"user(loc1)", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"idx"}
!20 = !{i32 2, !"air.fragment_input", !"user(loc2)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"edge", !"air.arg_unused"}
!21 = !{i32 3, !"air.fragment_input", !"user(loc3)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float3", !"air.arg_name", !"dev", !"air.arg_unused"}
!22 = !{i32 4, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!23 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 192, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !24, !"air.arg_type_size", i32 192, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Comp", !"air.arg_name", !"comps"}
!24 = !{i32 0, i32 64, i32 0, !"float4x4", !"m", i32 64, i32 16, i32 0, !"float4", !"quad_", i32 80, i32 16, i32 0, !"float4", !"src", i32 96, i32 16, i32 0, !"float4", !"shape", i32 112, i32 16, i32 0, !"float4", !"sr0_", i32 128, i32 16, i32 0, !"float4", !"sr1_", i32 144, i32 16, i32 0, !"float4", !"mask", i32 160, i32 16, i32 0, !"float4", !"params", i32 176, i32 16, i32 0, !"float4", !"extra"}
!25 = !{i32 6, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"lin"}
!26 = !{i32 7, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!27 = !{i32 8, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !28, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"_mslBufferSizes", !"air.arg_name", !"_buffer_sizes"}
!28 = !{i32 0, i32 4, i32 0, !"uint", !"size0"}
!29 = !{!30, !30, i64 0}
!30 = !{!"omnipotent char", !31, i64 0}
!31 = !{!"Simple C++ TBAA"}
!32 = !{!33, !34, i64 24}
!33 = !{!"_ZTS4COut", !30, i64 0, !30, i64 16, !34, i64 24, !30, i64 28, !30, i64 32, !30, i64 40, !30, i64 48}
!34 = !{!"int", !30, i64 0}
!35 = !{!36, !34, i64 0}
!36 = !{!"_ZTS15_mslBufferSizes", !34, i64 0}
!37 = !{!38}
!38 = distinct !{!38, !39, !"air-alias-scope-arg(8)"}
!39 = distinct !{!39, !"air-alias-scopes(fs_comp_blit)"}
!40 = !{!41, !42, !43}
!41 = distinct !{!41, !39, !"air-alias-scope-arg(5)"}
!42 = distinct !{!42, !39, !"air-alias-scope-samplers"}
!43 = distinct !{!43, !39, !"air-alias-scope-textures"}
!44 = !{i64 0, i64 16, !29, i64 16, i64 16, !29, i64 32, i64 16, !29, i64 48, i64 16, !29, i64 64, i64 16, !29, i64 80, i64 16, !29, i64 96, i64 16, !29}
!45 = !{!41}
!46 = !{!42, !43, !38}
!47 = !{i64 0, i64 16, !29, i64 16, i64 16, !29}
!48 = !{i64 0, i64 16, !29}
!49 = !{!42, !43}
!50 = !{!41, !38}
