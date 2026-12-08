#pragma once
#include "MeshSuiteNativeUtilities.h"
#include "DynamicRHI.h"
#include "HAL/PlatformTime.h"
#include "Misc/Parse.h"

namespace MeshSuiteNative
{
inline bool GNativeBenchmark = false;
inline bool GSaveBenchmarkImage = false;
inline bool GNativeResidentBuffers = false;
inline bool GNativeRadixSort = false;
inline bool GNativeGpuSort = false;
inline bool GNativeGpuOutput = false;
inline bool GNativeProfileStages = false;
inline bool GNativeMergePath = false;
inline bool GNativeEngineRadix = false;
inline bool GNativeMeshTileCull = false;
inline bool GNativeMeshDepthFirst = false;
inline bool GNativeMeshFusedDownsample = false;
inline bool GNativeMeshCacheProjection = false;
inline bool GNativeMeshCompactRecords = false;
inline bool GNativeMeshAlignedBlend = false;
inline bool GNativeMeshTerminalSolid = false;
inline bool GNativeMeshCentroid4x = false;
inline const TCHAR* NativeGpuSortAlgorithm()
{
    if (GNativeMeshDepthFirst) return TEXT("triangle_depth_first_radix");
    if (GNativeEngineRadix) return TEXT("engine_stable_radix");
    return GNativeMergePath ? TEXT("shared_merge_path") : TEXT("per_item_binary_search");
}
struct FNativeFrameTiming
{
    double Started = 0, WallMs = 0, CpuSortStarted = 0, CpuSortMs = 0;
    double PrepareWallMs = 0, DrawStarted = 0, DrawWallMs = 0;
    double KeySortMs = 0;
    TArray<double> GpuStagesMs;
    TMap<FString,double> ProfileValues;
};
inline FNativeFrameTiming GNativeFrame;
inline void BeginNativeFrame()
{
    if (!GNativeBenchmark) return;
    GNativeFrame = FNativeFrameTiming();
    GNativeFrame.Started = FPlatformTime::Seconds();
}
inline void BeginNativeSort()
{
    if (GNativeBenchmark)
    {
        GNativeFrame.CpuSortStarted = FPlatformTime::Seconds();
        GNativeFrame.PrepareWallMs = (GNativeFrame.CpuSortStarted-GNativeFrame.Started)*1000;
    }
}
inline void EndNativeSort()
{
    if (GNativeBenchmark)
    {
        GNativeFrame.DrawStarted = FPlatformTime::Seconds();
        GNativeFrame.CpuSortMs = (GNativeFrame.DrawStarted-GNativeFrame.CpuSortStarted)*1000;
    }
}
inline void EndNativeFrame()
{
    if (GNativeBenchmark)
    {
        const double Finished = FPlatformTime::Seconds();
        GNativeFrame.WallMs = (Finished-GNativeFrame.Started)*1000;
        GNativeFrame.DrawWallMs = (Finished-GNativeFrame.DrawStarted)*1000;
    }
}

inline FRDGBufferSRVRef ResidentFloats(FRDGBuilder& Graph, const TCHAR* Name,
    const TArray<uint8>& Data, TRefCountPtr<FRDGPooledBuffer>& Resident)
{
    if (!GNativeResidentBuffers) return UploadFloats(Graph,Name,Data);
    if (Resident.IsValid()) return Graph.CreateSRV(Graph.RegisterExternalBuffer(Resident));
    const float Zero=0;
    auto Buffer=CreateStructuredBuffer(Graph,Name,sizeof(float),FMath::Max(1,Data.Num()/int32(sizeof(float))),
        Data.IsEmpty() ? static_cast<const void*>(&Zero) : Data.GetData(),Data.IsEmpty() ? sizeof(float) : Data.Num());
    Graph.QueueBufferExtraction(Buffer,&Resident);
    return Graph.CreateSRV(Buffer);
}

// Timestamp passes bracket each compute graph, before its output readbacks.
// Includes graph barriers/scheduling, and any uploads scheduled within that interval.
// These two GPU intervals exclude the intervening CPU binning/sorting stall.
class FNativeGpuTimer
{
    FRenderQueryRHIRef Start, Finish;
public:
    explicit FNativeGpuTimer(FRDGBuilder& Graph)
    {
        if (!GNativeBenchmark || !GSupportsTimestampRenderQueries) return;
        Start = RHICreateRenderQuery(RQT_AbsoluteTime);
        Finish = RHICreateRenderQuery(RQT_AbsoluteTime);
        if (!Start.IsValid() || !Finish.IsValid()) return;
        // Parameterless passes require None; RDG adds NeverCull implicitly.
        Graph.AddPass(RDG_EVENT_NAME("MeshSuiteTimingStart"), ERDGPassFlags::None,
            [Query=Start](FRHICommandList& Commands) { Commands.EndRenderQuery(Query); });
    }
    void End(FRDGBuilder& Graph)
    {
        if (!Start.IsValid() || !Finish.IsValid()) return;
        Graph.AddPass(RDG_EVENT_NAME("MeshSuiteTimingEnd"), ERDGPassFlags::None,
            [Query=Finish](FRHICommandList& Commands) { Commands.EndRenderQuery(Query); });
    }
    void Resolve(FRHICommandListImmediate& Commands)
    {
        if (!GNativeBenchmark) return;
        uint64 A=0, B=0;
        Commands.ImmediateFlush(EImmediateFlushType::FlushRHIThread);
        const bool Valid = Start.IsValid() && Finish.IsValid() &&
            RHIGetRenderQueryResult(Start, A, true) && RHIGetRenderQueryResult(Finish, B, true) && B>A;
        GNativeFrame.GpuStagesMs.Add(Valid ? double(B-A)/1000.0 : -1.0);
    }
};

// Optional diagnostic timestamps. Resolve only after the graph has finished;
// do not introduce synchronization between the measured GPU stages.
class FNativeProfileTimer
{
    FRenderQueryRHIRef Start, Finish;
    FString Name;
public:
    FNativeProfileTimer(FRDGBuilder& Graph,const TCHAR* InName) : Name(InName)
    {
        if (!GNativeBenchmark || !GNativeProfileStages || !GSupportsTimestampRenderQueries) return;
        Start=RHICreateRenderQuery(RQT_AbsoluteTime);
        Finish=RHICreateRenderQuery(RQT_AbsoluteTime);
        if (!Start.IsValid() || !Finish.IsValid()) return;
        Graph.AddPass(RDG_EVENT_NAME("MeshProfileStart_%s",InName),ERDGPassFlags::None,
            [Query=Start](FRHICommandList& Commands) { Commands.EndRenderQuery(Query); });
    }
    void End(FRDGBuilder& Graph)
    {
        if (!Start.IsValid() || !Finish.IsValid()) return;
        Graph.AddPass(RDG_EVENT_NAME("MeshProfileEnd_%s",*Name),ERDGPassFlags::None,
            [Query=Finish](FRHICommandList& Commands) { Commands.EndRenderQuery(Query); });
    }
    void Resolve(FRHICommandListImmediate& Commands)
    {
        if (!GNativeBenchmark || !GNativeProfileStages) return;
        uint64 A=0,B=0;
        const bool Valid=Start.IsValid() && Finish.IsValid() &&
            RHIGetRenderQueryResult(Start,A,true) && RHIGetRenderQueryResult(Finish,B,true) && B>=A;
        GNativeFrame.ProfileValues.Add(Name,Valid ? double(B-A)/1000.0 : -1.0);
    }
};

template<typename RenderCallback>
int32 RunNativeBenchmark(const FString& Params, const FString& Input, const FString& Output, RenderCallback Render)
{
    int32 Warmup=1, Iterations=3, MaxViews=0;
    FParse::Value(*Params, TEXT("Warmup="), Warmup);
    FParse::Value(*Params, TEXT("Iterations="), Iterations);
    FParse::Value(*Params, TEXT("MaxViews="), MaxViews);
    GNativeResidentBuffers=FParse::Param(*Params,TEXT("ResidentBuffers"));
    GNativeRadixSort=FParse::Param(*Params,TEXT("RadixSort"));
    GNativeGpuSort=FParse::Param(*Params,TEXT("GpuSort"));
    GNativeGpuOutput=FParse::Param(*Params,TEXT("GpuOutput"));
    GNativeProfileStages=FParse::Param(*Params,TEXT("ProfileStages"));
    GNativeMergePath=FParse::Param(*Params,TEXT("MergePath"));
    GNativeEngineRadix=FParse::Param(*Params,TEXT("EngineRadix"));
    GNativeMeshTileCull=FParse::Param(*Params,TEXT("MeshTileCull"));
    GNativeMeshDepthFirst=FParse::Param(*Params,TEXT("MeshDepthFirst"));
    GNativeMeshFusedDownsample=FParse::Param(*Params,TEXT("MeshFusedDownsample"));
    GNativeMeshCacheProjection=FParse::Param(*Params,TEXT("MeshCacheProjection"));
    GNativeMeshCompactRecords=FParse::Param(*Params,TEXT("MeshCompactRecords"));
    GNativeMeshAlignedBlend=FParse::Param(*Params,TEXT("MeshAlignedBlend"));
    GNativeMeshCentroid4x=FParse::Param(*Params,TEXT("MeshCentroid4x"));
    GNativeMeshTerminalSolid=GNativeMeshCentroid4x || FParse::Param(*Params,TEXT("OpaqueZBuffer")) ||
        FParse::Param(*Params,TEXT("MeshTerminalSolid"));
    if (GNativeGpuSort && (!GNativeResidentBuffers || GNativeRadixSort)) return 1;
    if (GNativeGpuOutput && !GNativeGpuSort && !GNativeMeshTerminalSolid) return 1;
    TSharedPtr<FJsonObject> Batch;
    const TArray<TSharedPtr<FJsonValue>>* Views=nullptr;
    if (Warmup<1 || Warmup>100 || Iterations<1 || Iterations>1000 || MaxViews<0 ||
        !ReadJson(FPaths::Combine(Input,TEXT("batch.json")),Batch) ||
        !Batch->TryGetArrayField(TEXT("views"),Views) || Views->IsEmpty() ||
        Views->Num()!=Batch->GetIntegerField(TEXT("view_count")) || FPaths::DirectoryExists(Output) ||
        !IFileManager::Get().MakeDirectory(*Output,true)) return 1;
    const int32 Count=MaxViews>0 ? FMath::Min(MaxViews,Views->Num()) : Views->Num();
    auto Report=MakeShared<FJsonObject>();
    Report->SetStringField(TEXT("gpu_adapter"),GRHIAdapterName);
    Report->SetStringField(TEXT("method"),Batch->GetStringField(TEXT("method")));
    Report->SetStringField(TEXT("checkpoint_sha256"),Batch->GetStringField(TEXT("checkpoint_sha256")));
    const FString Method=Batch->GetStringField(TEXT("method"));
    if (GNativeMeshCentroid4x && Method!=TEXT("mesh-splatting")) return 1;
    if (GNativeMeshTerminalSolid && (GNativeGpuSort || GNativeRadixSort ||
        !GNativeResidentBuffers || !GNativeGpuOutput)) return 1;
    Report->SetBoolField(TEXT("mesh_terminal_solid"),GNativeMeshTerminalSolid);
    Report->SetBoolField(TEXT("opaque_zbuffer"),GNativeMeshTerminalSolid);
    Report->SetBoolField(TEXT("mesh_centroid_4x"),GNativeMeshCentroid4x);
    if (GNativeMergePath && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort)) return 1;
    if (GNativeEngineRadix && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort || GNativeMergePath)) return 1;
    if (GNativeMeshTileCull && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort)) return 1;
    if (GNativeMeshDepthFirst && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort ||
        GNativeEngineRadix || GNativeMergePath)) return 1;
    if (GNativeMeshFusedDownsample && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort)) return 1;
    if (GNativeMeshCacheProjection && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort)) return 1;
    if (GNativeMeshCompactRecords && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort)) return 1;
    if (GNativeMeshAlignedBlend && !GNativeMeshCompactRecords) return 1;
    Report->SetBoolField(TEXT("mesh_fused_downsample"),GNativeMeshFusedDownsample);
    Report->SetBoolField(TEXT("mesh_cache_projection"),GNativeMeshCacheProjection);
    Report->SetBoolField(TEXT("mesh_compact_records"),GNativeMeshCompactRecords);
    Report->SetBoolField(TEXT("mesh_aligned_blend"),GNativeMeshAlignedBlend);
    Report->SetBoolField(TEXT("mesh_tile_cull"),GNativeMeshTileCull);
    Report->SetStringField(TEXT("gpu_merge_algorithm"),NativeGpuSortAlgorithm());
    if (GNativeProfileStages && (Method!=TEXT("mesh-splatting") || !GNativeGpuSort)) return 1;
    Report->SetBoolField(TEXT("profile_stages"),GNativeProfileStages);
    const bool GpuMethod=Method==TEXT("triangle-splatting") || Method==TEXT("mesh-splatting") || Method==TEXT("2dts") || Method==TEXT("diffsoup");
    if (GNativeResidentBuffers && !GpuMethod) return 1;
    if (GNativeResidentBuffers && Method!=TEXT("triangle-splatting") && !GNativeGpuSort && !GNativeMeshTerminalSolid) return 1;
    if (GNativeRadixSort && Batch->GetStringField(TEXT("method"))!=TEXT("triangle-splatting")) return 1;
    if (GNativeGpuSort && !GpuMethod) return 1;
    Report->SetBoolField(TEXT("resident_buffers"),GNativeResidentBuffers);
    Report->SetBoolField(TEXT("gpu_sort"),GNativeGpuSort);
    Report->SetStringField(TEXT("output_mode"),GNativeMeshTerminalSolid ? TEXT("gpu_texture") :
        (GNativeGpuOutput ? TEXT("gpu_buffer") : TEXT("cpu_rgba")));
    Report->SetStringField(TEXT("measurement_kind"),TEXT("serialized frame latency; not overlapping throughput or viewport presentation"));
    Report->SetBoolField(TEXT("timed_image_readback"),!GNativeGpuOutput);
    Report->SetNumberField(TEXT("post_timing_image_readbacks_per_view"),GNativeGpuOutput ? 1 : 0);
    Report->SetStringField(TEXT("cpu_sort_algorithm"),GNativeMeshTerminalSolid ? TEXT("none_hardware_depth") :
        (GNativeGpuSort ? TEXT("none_gpu_merge") : (GNativeRadixSort ? TEXT("stable_radix_uint64") : TEXT("comparison_sort"))));
    Report->SetNumberField(TEXT("expected_views"),Count);
    Report->SetNumberField(TEXT("warmup_per_view"),Warmup);
    Report->SetNumberField(TEXT("iterations_per_view"),Iterations);
    Report->SetStringField(TEXT("gpu_scope"),TEXT("Sum of two GPU timestamp intervals around compute graphs; includes barriers/scheduling and in-interval uploads; excludes CPU sort and output readbacks. Not full renderer FPS."));
    Report->SetStringField(TEXT("wall_scope"),TEXT("CPU weights/camera ready to final image readback complete; includes allocations, uploads, required prepared-data readback, CPU binning/sort, synchronization, GPU work, final image readback and timer overhead. Excludes model load, reference loading, UE startup, file writes and Python comparison."));
    Report->SetStringField(TEXT("implementation"),GNativeResidentBuffers ?
        TEXT("Triangle resident model buffers and GPU prepared-buffer reuse; CPU sorting, required prepared-data/image readbacks and diagnostic shader writes retained.") :
        TEXT("Development pipeline baseline: CPU sorting, repeated GPU uploads, diagnostic shader writes retained; CPU probes and diagnostic readbacks disabled."));
    if (GNativeGpuSort)
    {
        Report->SetStringField(TEXT("implementation"),TEXT("Resident model, GPU scan/duplication/block bitonic/global merge/ranges; 16-byte count readback and final RGBA readback retained; original prepare/blend equations unchanged."));
        Report->SetStringField(TEXT("gpu_scope"),TEXT("Two timestamp intervals: prepare/count/scan, then emit/GPU sort/ranges/blend. gpu_draw_ms includes GPU sorting. Excludes count/image readbacks and intervening CPU work; not full renderer FPS."));
    }
    if (GNativeGpuOutput)
    {
        Report->SetStringField(TEXT("implementation"),TEXT("GPU sorting and resident model; image retained as a GPU buffer. Still reads 16-byte counts and waits for GPU completion each frame. Last image per view is read back only after the timed interval for validation."));
        Report->SetStringField(TEXT("wall_scope"),TEXT("CPU weights/camera ready to image GPU-buffer completion; includes graph allocations, 16-byte count readback, sorting, GPU work, synchronization and timer overhead. Excludes final image transfer to CPU, UE startup, model/reference load, file writes, validation and viewport display."));
    }
    if (GNativeMeshTerminalSolid)
    {
        Report->SetNumberField(TEXT("render_scaling"),1);
        const TCHAR* Appearance = Method==TEXT("diffsoup") ?
            TEXT("DiffSoup lattice features, view encoding and ColorMLP.") :
            TEXT("Learned SH color evaluated with the native method's view direction.");
        Report->SetStringField(TEXT("implementation"),FString(TEXT(
            "Experimental opaque Z-buffer: resident model, one hardware raster pass with depth writes, no blending or alpha test, linear RGBA8 at evaluation resolution. ")) + Appearance);
        Report->SetStringField(TEXT("gpu_scope"),TEXT("Single GPU interval around the hardware raster pass, including target clears and drawing."));
        Report->SetStringField(TEXT("wall_scope"),TEXT("CPU weights and camera ready to GPU texture complete; includes graph setup, hardware draw and GPU completion wait. UE startup, model load, image readback and viewport presentation are outside timing."));
    }
    if (GNativeMeshCentroid4x)
    {
        Report->SetNumberField(TEXT("render_scaling"),4);
        Report->SetStringField(TEXT("implementation"),TEXT("MeshSplatting with resident geometry and full SH, triangle-centroid hardware depth, 4x float rasterization and 4x4 area resolve."));
        Report->SetStringField(TEXT("gpu_scope"),TEXT("One GPU interval around target clears, centroid-depth rasterization and area resolve."));
        Report->SetStringField(TEXT("wall_scope"),TEXT("CPU weights and camera ready to resolved GPU texture complete; includes graph setup, draw, area resolve and GPU completion wait. Excludes startup, model load, image readback, file output and display."));
    }
    if (Method==TEXT("mesh-splatting") && GNativeGpuSort)
    {
        Report->SetNumberField(TEXT("render_scaling"),4);
        Report->SetNumberField(TEXT("prepared_record_bytes"),GNativeMeshCompactRecords ? 128 : 192);
        Report->SetStringField(TEXT("gpu_scope"),TEXT("Two timestamp intervals: vertex SH/4x prepare/count/scan, then emit/GPU sort/ranges/4x blend/4x4 area downsample. gpu_draw_ms includes sort and downsample; excludes count/image readbacks."));
        Report->SetStringField(TEXT("implementation"),GNativeGpuOutput ?
            TEXT("Mesh full indexed topology, resident weights, per-vertex SH, native sigma/opacity, 4x resolution, GPU sort/blend, 4x4 area downsample; low-resolution result retained on GPU. Count readback and per-frame waits retained; validation image copied after timing.") :
            TEXT("Mesh full indexed topology, resident weights, per-vertex SH, native sigma/opacity, 4x resolution, GPU sort/blend, 4x4 area downsample and final low-resolution RGBA readback."));
        if (GNativeMeshDepthFirst)
            Report->SetStringField(TEXT("gpu_scope"),TEXT("Two timestamp intervals: vertex SH/4x prepare/count/triangle depth radix/scan, then emit compact tile/source pairs/tile radix/ranges/4x blend/area downsample. Excludes count/image readbacks."));
        if (GNativeMeshFusedDownsample)
        {
            Report->SetStringField(TEXT("implementation"),Report->GetStringField(TEXT("implementation")) +
                TEXT(" Blend and area downsample share a compute pass and use tile-local shared memory."));
        }
        if (GNativeMeshCacheProjection)
        {
            Report->SetStringField(TEXT("implementation"),Report->GetStringField(TEXT("implementation")) +
                TEXT(" Mesh corners reuse per-vertex screen projections produced with vertex SH; triangle centers still project individually."));
        }
        if (GNativeMeshCompactRecords)
        {
            Report->SetStringField(TEXT("implementation"),Report->GetStringField(TEXT("implementation")) +
                TEXT(" Prepared triangle stride is 128 bytes; per-view sigma is passed directly to blending."));
        }
        if (GNativeMeshAlignedBlend)
        {
            Report->SetStringField(TEXT("implementation"),Report->GetStringField(TEXT("implementation")) +
                TEXT(" Blending expands compact fields to float4 in tile shared memory."));
        }
    }
    if (Method==TEXT("2dts") && GNativeGpuSort)
    {
        Report->SetNumberField(TEXT("render_scaling"),1);
        Report->SetStringField(TEXT("gpu_scope"),TEXT("Two timestamp intervals: native 2DTS gamma/vertex rescale/SH prepare/count/scan, then emit/GPU sort/ranges/ray-plane coverage/alpha blend. gpu_draw_ms includes GPU sorting; excludes count/image readbacks."));
        Report->SetStringField(TEXT("implementation"),GNativeGpuOutput ?
            TEXT("2DTS resident model, original gamma/rescale/opacity/culling, sort_level 0, GPU scan/sort, original ray-plane intersection and barycentric coverage/alpha blend; GPU-buffer output, count readback and waits retained, validation image read back after timing.") :
            TEXT("2DTS resident model, original gamma/rescale/opacity/culling, sort_level 0, GPU scan/sort, original ray-plane intersection and barycentric coverage/alpha blend, final RGBA readback."));
    }
    if (Method==TEXT("diffsoup") && GNativeGpuSort)
    {
        Report->SetStringField(TEXT("gpu_scope"),TEXT("Two timestamp intervals: clip/bounds/count/scan, then emit/GPU tile-face sort/ranges/alpha-tested nearest-depth raster/lattice features/SH2/ColorMLP. gpu_draw_ms includes sort, raster and shading; excludes count/image readbacks."));
        Report->SetStringField(TEXT("implementation"),GNativeGpuOutput ?
            TEXT("DiffSoup full model, resident geometry/alpha/features/MLP, GPU tile/source-ID sort, original packed-depth/source-ID raster and ColorMLP; GPU-buffer output. Count readback/waits and MLP diagnostic shader writes retained. Last image read after timing; no native raster input.") :
            TEXT("DiffSoup full model, resident geometry/alpha/features/MLP, GPU tile/source-ID sort, original packed-depth/source-ID raster and ColorMLP; final RGBA readback. MLP diagnostic shader writes retained; no native raster input."));
    }
    TArray<TSharedPtr<FJsonValue>> Samples;
    GNativeBenchmark=true;
    for (int32 Index=0;Index<Count;++Index)
    {
        const auto View=(*Views)[Index]->AsObject();
        const FString Directory=View->GetStringField(TEXT("directory"));
        for (int32 Repeat=-Warmup;Repeat<Iterations;++Repeat)
        {
            GSaveBenchmarkImage=Repeat==Iterations-1;
            const int32 Result=Render(FPaths::Combine(Input,Directory),FPaths::Combine(Output,Directory));
            if (Result!=0) { GNativeBenchmark=false; return Result; }
            if (Repeat<0) continue;
            const int32 ExpectedGpuStages=GNativeMeshTerminalSolid ? 1 : 2;
            if (GNativeFrame.WallMs<=0 || !FMath::IsFinite(GNativeFrame.WallMs) ||
                GNativeFrame.GpuStagesMs.Num()!=ExpectedGpuStages) { GNativeBenchmark=false; return 1; }
            auto Sample=MakeShared<FJsonObject>();
            Sample->SetStringField(TEXT("view"),View->GetStringField(TEXT("view")));
            Sample->SetStringField(TEXT("directory"),Directory);
            Sample->SetNumberField(TEXT("iteration"),Repeat);
            Sample->SetNumberField(TEXT("pipeline_wall_ms"),GNativeFrame.WallMs);
            Sample->SetNumberField(TEXT("prepare_upload_readback_wall_ms"),GNativeFrame.PrepareWallMs);
            Sample->SetNumberField(TEXT("draw_upload_readback_wall_ms"),GNativeFrame.DrawWallMs);
            Sample->SetNumberField(TEXT("cpu_binning_sort_ms"),GNativeFrame.CpuSortMs);
            if (GNativeProfileStages)
                for (const auto& Value : GNativeFrame.ProfileValues)
                    Sample->SetNumberField(Value.Key,Value.Value);
            if (Batch->GetStringField(TEXT("method"))==TEXT("triangle-splatting"))
                Sample->SetNumberField(TEXT("cpu_key_sort_ms"),GNativeFrame.KeySortMs);
            const double Prepare=GNativeMeshTerminalSolid ? 0.0 : GNativeFrame.GpuStagesMs[0];
            const double Draw=GNativeFrame.GpuStagesMs.Last();
            const bool Valid=(GNativeMeshTerminalSolid || Prepare>0) && Draw>0;
            Sample->SetBoolField(TEXT("gpu_timestamps_valid"),Valid);
            if (Valid)
            {
                Sample->SetNumberField(TEXT("gpu_prepare_ms"),Prepare);
                Sample->SetNumberField(TEXT("gpu_draw_ms"),Draw);
                Sample->SetNumberField(TEXT("gpu_total_ms"),Prepare+Draw);
            }
            Samples.Add(MakeShared<FJsonValueObject>(Sample));
        }
        Report->SetNumberField(TEXT("completed_views"),Index+1);
        Report->SetArrayField(TEXT("samples"),Samples);
        Report->SetStringField(TEXT("status"),Index+1==Count ? TEXT("complete_requires_quality_check") : TEXT("in_progress"));
        FString Text; FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Text));
        if (!FFileHelper::SaveStringToFile(Text,*FPaths::Combine(Output,TEXT("benchmark_result.json")),
            FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) { GNativeBenchmark=false; return 1; }
        UE_LOG(LogMeshSuiteNative,Display,TEXT("BENCHMARK [%02d/%02d] %s: %d measured frames"),
            Index+1,Count,*View->GetStringField(TEXT("view")),Iterations);
    }
    GNativeBenchmark=false;
    return 0;
}
}
