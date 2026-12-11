#include "MeshSuiteGpuBinning.h"
#include "MeshSuiteMeshEngineRadix.h"
#include "Misc/Optional.h"

static int32 RenderMeshGpuView(const FString& Output,const TSharedPtr<FJsonObject>& Reference,
    int32 Count,int32 Vertices,int32 OutputWidth,int32 OutputHeight,float Sigma,int32 Degree,int32 Coefficients,const FVector3f& CameraCenter,
    const FVector4f* ViewColumns,const FVector4f* ProjectionColumns,const FVector3f& Background,FMeshWeights& Weights)
{
    const int32 Width=OutputWidth*4,Height=OutputHeight*4;
    const uint32 GridX=FMath::DivideAndRoundUp(Width,16),GridY=FMath::DivideAndRoundUp(Height,16);
    const uint32 PreparedStride=GNativeMeshCompactRecords ? 128u : 192u;
    TRefCountPtr<FRDGPooledBuffer> PreparedGPU,OffsetsGPU,SortedTrianglesGPU,FinalImageGPU;
    TArray<uint8> Totals,Image;
    bool OK=false;
    BeginNativeFrame();
    ENQUEUE_RENDER_COMMAND(MeshGpuPrepareBins)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        auto PositionSRV=ResidentFloats(Graph,TEXT("MeshPositions"),Weights.Positions,Weights.GPUPositions);
        auto VertexBuffer=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Vertices),TEXT("MeshVertexColours"));
        auto* V=Graph.AllocParameters<FMeshVerticesCS::FParameters>();
        V->VertexCount=Vertices; V->ShDegree=Degree; V->ShCoefficientCount=Coefficients; V->CameraCenter=CameraCenter;
        V->Positions=PositionSRV;
        V->ShDC=ResidentFloats(Graph,TEXT("MeshShDC"),Weights.ShDC,Weights.GPUShDC);
        V->ShRest=ResidentFloats(Graph,TEXT("MeshShRest"),Weights.ShRest,Weights.GPUShRest);
        V->VertexColours=Graph.CreateUAV(VertexBuffer);
        FRDGBufferRef ProjectedVertices=nullptr;
        if (GNativeMeshCacheProjection)
        {
            ProjectedVertices=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(8,Vertices),TEXT("MeshVertexProjections"));
            V->Width=Width; V->Height=Height;
            V->ProjectionColumn0=ProjectionColumns[0]; V->ProjectionColumn1=ProjectionColumns[1]; V->ProjectionColumn3=ProjectionColumns[3];
            V->ProjectedVertexOutput=Graph.CreateUAV(ProjectedVertices);
        }
        FMeshVerticesCS::FPermutationDomain VertexPermutation;
        VertexPermutation.Set<FMeshVerticesCS::FCacheProjection>(GNativeMeshCacheProjection);
        TShaderMapRef<FMeshVerticesCS> VertexShader(GetGlobalShaderMap(GMaxRHIFeatureLevel),VertexPermutation);
        const uint32 VertexGroups=FMath::DivideAndRoundUp(uint32(Vertices),64u);
        FNativeProfileTimer VertexTimer(Graph,TEXT("gpu_profile_vertex_sh_ms"));
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("MeshGpuVertices"),VertexShader,V,
            FIntVector(FMath::Min(65535u,VertexGroups),FMath::DivideAndRoundUp(VertexGroups,65535u),1));
        VertexTimer.End(Graph);
        auto Prepared=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(PreparedStride,Count),TEXT("MeshGpuPrepared"));
        auto* P=Graph.AllocParameters<FMeshPrepareCS::FParameters>();
        P->TriangleCount=Count; P->Width=Width; P->Height=Height; P->Sigma=Sigma;
        P->ViewColumn0=ViewColumns[0]; P->ViewColumn1=ViewColumns[1]; P->ViewColumn2=ViewColumns[2];
        P->ProjectionColumn0=ProjectionColumns[0]; P->ProjectionColumn1=ProjectionColumns[1]; P->ProjectionColumn3=ProjectionColumns[3];
        P->Positions=PositionSRV;
        P->Indices=ResidentFloats(Graph,TEXT("MeshIndices"),Weights.Indices,Weights.GPUIndices);
        P->TriangleOpacity=ResidentFloats(Graph,TEXT("MeshOpacity"),Weights.Opacity,Weights.GPUOpacity);
        P->VertexColours=Graph.CreateUAV(VertexBuffer); P->PreparedOutput=Graph.CreateUAV(Prepared);
        if (ProjectedVertices)
            P->ProjectedVertices=Graph.CreateSRV(ProjectedVertices);
        FMeshPrepareCS::FPermutationDomain PreparePermutation;
        PreparePermutation.Set<FMeshPrepareCS::FCacheProjection>(GNativeMeshCacheProjection);
        PreparePermutation.Set<FMeshPrepareCS::FCompactRecord>(GNativeMeshCompactRecords);
        TShaderMapRef<FMeshPrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel),PreparePermutation);
        const uint32 PrepareGroups=FMath::DivideAndRoundUp(uint32(Count),64u);
        FNativeProfileTimer ProjectionTimer(Graph,TEXT("gpu_profile_triangle_projection_ms"));
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("MeshPrepareForGpuBins"),Shader,P,
            FIntVector(FMath::Min(65535u,PrepareGroups),FMath::DivideAndRoundUp(PrepareGroups,65535u),1));
        ProjectionTimer.End(Graph);
        auto Counts=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Count),TEXT("MeshGpuCounts"));
        auto Meta=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,4),TEXT("MeshGpuTotals"));
        FNativeProfileTimer CountTimer(Graph,TEXT("gpu_profile_tile_count_ms"));
        AddClearUAVPass(Graph,Graph.CreateUAV(Meta),0u);
        auto* C=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
        C->ItemCount=Count; C->GeometryKind=0; C->GridX=GridX; C->GridY=GridY; C->PreparedInput=Graph.CreateSRV(Prepared);
        C->OutputCounts=Graph.CreateUAV(Counts); C->Meta=Graph.CreateUAV(Meta);
        AddTriangleBinPass(Graph,0,C,Count,true);
        CountTimer.End(Graph);
        FNativeProfileTimer DepthTimer(Graph,TEXT("gpu_profile_triangle_depth_sort_ms"));
        if (GNativeMeshDepthFirst)
        {
            // Stable depth ordering starts from source IDs and is inherited
            // by the stable tile sort after duplication.
            const FMeshRadixBuffers Depth(Graph,Count);
            auto* Keys=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
            Keys->ItemCount=Count;
            Keys->PreparedInput=Graph.CreateSRV(Prepared);
            Keys->InputCounts=Graph.CreateSRV(Counts);
            Keys->RadixKeys=Graph.CreateUAV(Depth.Keys[0],PF_R32_UINT);
            Keys->RadixValues=Graph.CreateUAV(Depth.Values[0],PF_R32_UINT);
            AddTriangleBinPass(Graph,9,Keys,Count,true);
            const int32 DepthIndex=AddMeshEngineSort(Graph,Depth,0,0xffffffffu,Count);
            auto SortedTriangles=Depth.Values[DepthIndex];
            auto SortedCounts=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Count),TEXT("MeshGpuDepthSortedCounts"));
            auto* Gather=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
            Gather->ItemCount=Count;
            Gather->InputCounts=Graph.CreateSRV(Counts);
            Gather->SortedValues=Graph.CreateSRV(SortedTriangles,PF_R32_UINT);
            Gather->OutputCounts=Graph.CreateUAV(SortedCounts);
            AddTriangleBinPass(Graph,10,Gather,Count,true);
            Graph.QueueBufferExtraction(SortedTriangles,&SortedTrianglesGPU);
            Counts=SortedCounts;
        }
        DepthTimer.End(Graph);
        FNativeProfileTimer ScanTimer(Graph,TEXT("gpu_profile_prefix_scan_ms"));
        auto Offsets=ScanTriangleBinCounts(Graph,Counts,Count,Meta,true);
        auto* T=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
        T->ItemCount=Count; T->InputCounts=Graph.CreateSRV(Counts); T->InputOffsets=Graph.CreateSRV(Offsets); T->Meta=Graph.CreateUAV(Meta);
        AddTriangleBinPass(Graph,3,T,1,true);
        ScanTimer.End(Graph);
        Graph.QueueBufferExtraction(Prepared,&PreparedGPU);
        Graph.QueueBufferExtraction(Offsets,&OffsetsGPU);
        Timer.End(Graph);
        OK=ReadbackBuffer(Commands,Graph,Meta,16,Totals);
        Timer.Resolve(Commands);
        VertexTimer.Resolve(Commands);
        ProjectionTimer.Resolve(Commands);
        CountTimer.Resolve(Commands);
        DepthTimer.Resolve(Commands);
        ScanTimer.Resolve(Commands);
    });
    FlushRenderingCommands();
    if (!OK || Totals.Num()!=16) return 1;
    const uint32* Meta=reinterpret_cast<const uint32*>(Totals.GetData());
    const uint32 Entries=Meta[0],Visible=Meta[1];
    if (Meta[2]!=0 || Entries>uint32(MAX_int32/16))
    {
        UE_LOG(LogMeshSuiteNative,Error,TEXT("GPU binning rejected invalid geometry or oversized tile list (%u, flags %u)"),Entries,Meta[2]);
        return 1;
    }
    BeginNativeSort();
    EndNativeSort(); // No CPU binning or sorting in this path.
    if (GNativeProfileStages)
    {
        uint32 MergePasses=0;
        for (uint32 Run=256;Run<Entries;Run*=2) ++MergePasses;
        GNativeFrame.ProfileValues.Add(TEXT("profile_tile_entries"),Entries);
        GNativeFrame.ProfileValues.Add(TEXT("profile_visible_triangles"),Visible);
        const bool Radix=GNativeEngineRadix || GNativeMeshDepthFirst;
        GNativeFrame.ProfileValues.Add(TEXT("profile_merge_passes"),Radix ? 0 : MergePasses);
        GNativeFrame.ProfileValues.Add(TEXT("profile_sort_pair_bytes"),GNativeMeshDepthFirst ? 0 : double(Entries)*32);
        GNativeFrame.ProfileValues.Add(TEXT("profile_prepared_bytes"),double(Count)*PreparedStride);
        GNativeFrame.ProfileValues.Add(TEXT("profile_high_image_bytes"),GNativeMeshFusedDownsample ? 0 : double(Width)*Height*16);
        GNativeFrame.ProfileValues.Add(TEXT("profile_resident_model_bytes"),
            double(Weights.Positions.Num())+Weights.Indices.Num()+Weights.Opacity.Num()+Weights.ShDC.Num()+Weights.ShRest.Num());
        GNativeFrame.ProfileValues.Add(TEXT("profile_radix_scratch_bytes"),Radix ?
            (double(Entries)+(GNativeMeshDepthFirst ? Count : 0))*16 : 0);
        const uint32 TileMask=MeshRadixTileMask(GridX*GridY);
        GNativeFrame.ProfileValues.Add(TEXT("profile_radix_digit_passes"),Radix ?
            MeshEngineSortPassCount(0xffffffffu)+MeshEngineSortPassCount(TileMask) : 0);
        GNativeFrame.ProfileValues.Add(TEXT("profile_render_width"),Width);
        GNativeFrame.ProfileValues.Add(TEXT("profile_render_height"),Height);
    }
    ENQUEUE_RENDER_COMMAND(MeshGpuSortBlend)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        auto Prepared=Graph.RegisterExternalBuffer(PreparedGPU);
        auto Offsets=Graph.RegisterExternalBuffer(OffsetsGPU);
        auto Order=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,FMath::Max(1u,Entries)),TEXT("MeshGpuOrder"));
        auto Ranges=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(8,GridX*GridY),TEXT("MeshGpuRanges"));
        AddClearUAVPass(Graph,Graph.CreateUAV(Ranges),0u);
        FRDGBufferRef A=nullptr,B=nullptr;
        TOptional<FMeshRadixBuffers> Compact;
        FNativeProfileTimer EmitTimer(Graph,TEXT("gpu_profile_emit_ms"));
        if (Entries>0)
        {
            auto* E=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
            E->TriangleCount=Count; E->GridX=GridX; E->PreparedInput=Graph.CreateSRV(Prepared);
            E->InputOffsets=Graph.CreateSRV(Offsets);
            if (GNativeMeshDepthFirst)
            {
                Compact.Emplace(Graph,Entries);
                E->SortedValues=Graph.CreateSRV(Graph.RegisterExternalBuffer(SortedTrianglesGPU),PF_R32_UINT);
                E->RadixKeys=Graph.CreateUAV(Compact->Keys[0],PF_R32_UINT);
                E->RadixValues=Graph.CreateUAV(Compact->Values[0],PF_R32_UINT);
                AddTriangleBinPass(Graph,11,E,Count,true);
            }
            else
            {
                A=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Entries),TEXT("MeshGpuEntriesA"));
                B=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Entries),TEXT("MeshGpuEntriesB"));
                E->OutputEntries=Graph.CreateUAV(A);
                AddTriangleBinPass(Graph,4,E,Count,true);
            }
        }
        EmitTimer.End(Graph);
        FNativeProfileTimer SortTimer(Graph,TEXT("gpu_profile_sort_ms"));
        FNativeProfileTimer BlockSortTimer(Graph,TEXT("gpu_profile_block_sort_ms"));
        if (Entries>0 && !GNativeEngineRadix && !GNativeMeshDepthFirst)
        {
            auto* S=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
            S->ItemCount=Entries; S->InputEntries=Graph.CreateSRV(A); S->OutputEntries=Graph.CreateUAV(B);
            AddTriangleBinPass(Graph,5,S,Entries,true);
            Swap(A,B);
        }
        BlockSortTimer.End(Graph);
        FNativeProfileTimer MergeTimer(Graph,TEXT("gpu_profile_global_merge_ms"));
        if (Entries>0 && !GNativeEngineRadix && !GNativeMeshDepthFirst)
        {
            for (uint32 WidthRun=256;WidthRun<Entries;WidthRun*=2)
            {
                auto* M=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
                M->ItemCount=Entries; M->MergeWidth=WidthRun; M->InputEntries=Graph.CreateSRV(A); M->OutputEntries=Graph.CreateUAV(B);
                AddTriangleBinPass(Graph,GNativeMergePath ? 8 : 6,M,Entries,true);
                Swap(A,B);
            }
        }
        MergeTimer.End(Graph);
        FNativeProfileTimer RadixTimer(Graph,TEXT("gpu_profile_engine_radix_ms"));
        int32 TileIndex=0;
        if (Compact.IsSet())
            TileIndex=AddMeshEngineSort(Graph,Compact.GetValue(),0,MeshRadixTileMask(GridX*GridY),Entries);
        else if (Entries>0 && GNativeEngineRadix)
            A=SortMeshEngineRadix(Graph,A,B,Entries,GridX*GridY);
        RadixTimer.End(Graph);
        SortTimer.End(Graph);
        FNativeProfileTimer RangesTimer(Graph,TEXT("gpu_profile_ranges_ms"));
        if (Entries>0)
        {
            auto* R=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
            R->ItemCount=Entries; R->Order=Graph.CreateUAV(Order); R->Ranges=Graph.CreateUAV(Ranges);
            if (Compact.IsSet())
            {
                R->SortedKeys=Graph.CreateSRV(Compact->Keys[TileIndex],PF_R32_UINT);
                R->SortedValues=Graph.CreateSRV(Compact->Values[TileIndex],PF_R32_UINT);
                AddTriangleBinPass(Graph,12,R,Entries,true);
            }
            else
            {
                R->InputEntries=Graph.CreateSRV(A);
                AddTriangleBinPass(Graph,7,R,Entries,true);
            }
        }
        RangesTimer.End(Graph);
        auto LowImage=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,OutputWidth*OutputHeight),TEXT("MeshGpuDownsampled"));
        FNativeProfileTimer BlendTimer(Graph,TEXT("gpu_profile_blend_ms"));
        auto BlendImage=LowImage;
        if (!GNativeMeshFusedDownsample)
            BlendImage=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Width*Height),TEXT("MeshGpuImage"));
        auto Diagnostic=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,GridX*GridY*4),TEXT("MeshGpuBlendDiagnostic"));
        auto* P=Graph.AllocParameters<FMeshBlendCS::FParameters>();
        P->Width=Width; P->Height=Height; P->BackgroundRGB=Background; P->Sigma=Sigma;
        P->PreparedInput=Graph.CreateSRV(Prepared); P->TriangleOrder=Graph.CreateSRV(Order); P->TileRanges=Graph.CreateSRV(Ranges);
        P->ImageOutput=Graph.CreateUAV(BlendImage); P->BlendDiagnostics=Graph.CreateUAV(Diagnostic);
        FMeshBlendCS::FPermutationDomain BlendPermutation;
        BlendPermutation.Set<FMeshBlendCS::FFusedDownsample>(GNativeMeshFusedDownsample);
        BlendPermutation.Set<FMeshBlendCS::FCompactRecord>(GNativeMeshCompactRecords);
        BlendPermutation.Set<FMeshBlendCS::FAlignedShared>(GNativeMeshAlignedBlend);
        TShaderMapRef<FMeshBlendCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel),BlendPermutation);
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("MeshGpuSortedBlend"),Shader,P,FIntVector(GridX,GridY,1));
        BlendTimer.End(Graph);
        FNativeProfileTimer DownsampleTimer(Graph,TEXT("gpu_profile_downsample_ms"));
        if (!GNativeMeshFusedDownsample)
        {
            auto* D=Graph.AllocParameters<FMeshDownsampleCS::FParameters>();
            D->Width=Width; D->OutputWidth=OutputWidth; D->OutputHeight=OutputHeight;
            D->HighImage=Graph.CreateSRV(BlendImage); D->ImageOutput=Graph.CreateUAV(LowImage);
            TShaderMapRef<FMeshDownsampleCS> DownShader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("MeshGpuAreaDownsample"),DownShader,D,
                FIntVector(FMath::DivideAndRoundUp(OutputWidth,8),FMath::DivideAndRoundUp(OutputHeight,8),1));
        }
        DownsampleTimer.End(Graph);
        Timer.End(Graph);
        if (GNativeGpuOutput)
        {
            // Extraction keeps the image pass alive without transferring pixels to CPU.
            Graph.QueueBufferExtraction(LowImage,&FinalImageGPU);
            Graph.Execute();
            SubmitMeshSuiteWorkAndWait(Commands);
            OK=FinalImageGPU.IsValid();
        }
        else
        {
            OK=ReadbackBuffer(Commands,Graph,LowImage,OutputWidth*OutputHeight*16,Image);
        }
        Timer.Resolve(Commands);
        EmitTimer.Resolve(Commands);
        SortTimer.Resolve(Commands);
        BlockSortTimer.Resolve(Commands);
        MergeTimer.Resolve(Commands);
        RadixTimer.Resolve(Commands);
        RangesTimer.Resolve(Commands);
        BlendTimer.Resolve(Commands);
        DownsampleTimer.Resolve(Commands);
    });
    FlushRenderingCommands();
    if (!OK) return 1;
    EndNativeFrame();
    if (GNativeBenchmark && !GSaveBenchmarkImage) return 0;
    if (GNativeGpuOutput)
    {
        // Validate the actual last measured image; no rerender, and no update to
        // the captured frame timers. This transfer is explicitly outside timing.
        ENQUEUE_RENDER_COMMAND(MeshGpuOutputValidation)([&](FRHICommandListImmediate& Commands)
        {
            FRDGBuilder Graph(Commands);
            auto SavedImage=Graph.RegisterExternalBuffer(FinalImageGPU);
            OK=ReadbackBuffer(Commands,Graph,SavedImage,OutputWidth*OutputHeight*16,Image);
        });
        FlushRenderingCommands();
        if (!OK) return 1;
    }
    if (!IFileManager::Get().MakeDirectory(*Output,true) ||
        !FFileHelper::SaveArrayToFile(Image,*FPaths::Combine(Output,TEXT("ue_rgba.f32")))) return 1;
    auto Report=MakeShared<FJsonObject>();
    Report->SetStringField(TEXT("method"),TEXT("mesh-splatting"));
    Report->SetStringField(TEXT("view"),Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"),Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetNumberField(TEXT("triangle_count"),Count);
    Report->SetNumberField(TEXT("vertex_count"),Vertices);
    Report->SetNumberField(TEXT("render_scaling"),4);
    Report->SetBoolField(TEXT("mesh_fused_downsample"),GNativeMeshFusedDownsample);
    Report->SetBoolField(TEXT("mesh_cache_projection"),GNativeMeshCacheProjection);
    Report->SetNumberField(TEXT("prepared_record_bytes"),PreparedStride);
    Report->SetBoolField(TEXT("mesh_aligned_blend"),GNativeMeshAlignedBlend);
    Report->SetStringField(TEXT("downsample"),TEXT("4x4 area average"));
    Report->SetNumberField(TEXT("width"),OutputWidth);
    Report->SetNumberField(TEXT("height"),OutputHeight);
    Report->SetNumberField(TEXT("visible_triangles"),Visible);
    Report->SetNumberField(TEXT("tile_entries"),Entries);
    Report->SetStringField(TEXT("output_mode"),GNativeGpuOutput ? TEXT("gpu_buffer") : TEXT("cpu_rgba"));
    Report->SetStringField(TEXT("sorting"),GNativeMeshDepthFirst ?
        TEXT("Stable triangle depth radix, compact tile/source pairs, stable tile radix") :
        TEXT("GPU prefix scan, duplication and tile/depth/source-ID sort"));
    Report->SetStringField(TEXT("gpu_merge_algorithm"),NativeGpuSortAlgorithm());
    FString Text; FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Text));
    return FFileHelper::SaveStringToFile(Text,*FPaths::Combine(Output,TEXT("render_result.json")),
        FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) ? 0 : 1;
}
