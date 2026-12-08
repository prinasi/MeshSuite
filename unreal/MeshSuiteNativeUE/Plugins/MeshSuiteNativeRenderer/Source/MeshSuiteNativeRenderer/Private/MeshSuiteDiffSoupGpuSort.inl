#include "MeshSuiteGpuBinning.h"

static FRDGBufferRef AddDiffSoupGpuPrepare(FRDGBuilder& Graph, int32 Count, int32 Width, int32 Height,
    const FVector4f* MVP, FDiffSoupWeights& Weights, TRefCountPtr<FRDGPooledBuffer>& PreparedGPU,
    TRefCountPtr<FRDGPooledBuffer>& OffsetsGPU)
{
    const uint32 GridX = FMath::DivideAndRoundUp(Width, 16), GridY = FMath::DivideAndRoundUp(Height, 16);
    auto Prepared=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(96,Count),TEXT("DiffGpuPrepared"));
    auto* P=Graph.AllocParameters<FDiffPrepareCS::FParameters>();
    P->TriangleCount=Count; P->Width=Width; P->Height=Height;
    P->MVPColumn0=MVP[0]; P->MVPColumn1=MVP[1]; P->MVPColumn2=MVP[2]; P->MVPColumn3=MVP[3];
    P->Positions=ResidentFloats(Graph,TEXT("DiffPositions"),Weights.Positions,Weights.GPUPositions);
    P->Indices=ResidentFloats(Graph,TEXT("DiffIndices"),Weights.Indices,Weights.GPUIndices);
    P->PreparedOutput=Graph.CreateUAV(Prepared);
    TShaderMapRef<FDiffPrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("DiffPrepareForGpuBins"),Shader,P,
        FComputeShaderUtils::GetGroupCountWrapped(Count,64));
    auto Counts=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Count),TEXT("DiffGpuCounts"));
    auto Meta=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,4),TEXT("DiffGpuTotals"));
    AddClearUAVPass(Graph,Graph.CreateUAV(Meta),0u);
    auto* C=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
    C->ItemCount=Count; C->GeometryKind=3; C->GridX=GridX; C->GridY=GridY; C->PreparedInput=Graph.CreateSRV(Prepared);
    C->OutputCounts=Graph.CreateUAV(Counts); C->Meta=Graph.CreateUAV(Meta);
    AddTriangleBinPass(Graph,0,C,Count);
    auto Offsets=ScanTriangleBinCounts(Graph,Counts,Count,Meta);
    auto* T=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
    T->ItemCount=Count; T->InputCounts=Graph.CreateSRV(Counts); T->InputOffsets=Graph.CreateSRV(Offsets); T->Meta=Graph.CreateUAV(Meta);
    AddTriangleBinPass(Graph,3,T,1);
    Graph.QueueBufferExtraction(Prepared,&PreparedGPU);
    Graph.QueueBufferExtraction(Offsets,&OffsetsGPU);
    return Meta;
}

static FRDGBufferRef AddDiffSoupGpuDraw(FRDGBuilder& Graph, int32 Count, int32 Width, int32 Height,
    int32 Level, int32 Samples, uint32 Entries, const FVector4f* Inverse, const FVector3f& Background,
    FDiffSoupWeights& Weights, const TRefCountPtr<FRDGPooledBuffer>& PreparedGPU,
    const TRefCountPtr<FRDGPooledBuffer>& OffsetsGPU)
{
    const uint32 GridX = FMath::DivideAndRoundUp(Width, 16), GridY = FMath::DivideAndRoundUp(Height, 16);
    auto Prepared=Graph.RegisterExternalBuffer(PreparedGPU);
    auto Offsets=Graph.RegisterExternalBuffer(OffsetsGPU);
    auto Order=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,FMath::Max(1u,Entries)),TEXT("DiffGpuOrder"));
    auto Ranges=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(8,GridX*GridY),TEXT("DiffGpuRanges"));
    AddClearUAVPass(Graph,Graph.CreateUAV(Ranges),0u);
    if (Entries>0)
    {
        auto A=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Entries),TEXT("DiffGpuEntriesA"));
        auto B=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Entries),TEXT("DiffGpuEntriesB"));
        auto* E=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
        E->TriangleCount=Count; E->GridX=GridX; E->PreparedInput=Graph.CreateSRV(Prepared);
        E->InputOffsets=Graph.CreateSRV(Offsets); E->OutputEntries=Graph.CreateUAV(A);
        AddTriangleBinPass(Graph,4,E,Count);
        auto* S=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
        S->ItemCount=Entries; S->InputEntries=Graph.CreateSRV(A); S->OutputEntries=Graph.CreateUAV(B);
        AddTriangleBinPass(Graph,5,S,Entries);
        Swap(A,B);
        for (uint32 WidthRun=256;WidthRun<Entries;WidthRun*=2)
        {
            auto* M=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
            M->ItemCount=Entries; M->MergeWidth=WidthRun; M->InputEntries=Graph.CreateSRV(A); M->OutputEntries=Graph.CreateUAV(B);
            AddTriangleBinPass(Graph,6,M,Entries);
            Swap(A,B);
        }
        auto* R=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
        R->ItemCount=Entries; R->InputEntries=Graph.CreateSRV(A); R->Order=Graph.CreateUAV(Order); R->Ranges=Graph.CreateUAV(Ranges);
        AddTriangleBinPass(Graph,7,R,Entries);
    }
    auto Raster=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Width*Height),TEXT("DiffGpuRaster"));
    auto* R=Graph.AllocParameters<FDiffRasterCS::FParameters>();
    R->Width=Width; R->Height=Height; R->Level=Level; R->Samples=Samples;
    R->PreparedInput=Graph.CreateSRV(Prepared); R->TriangleOrder=Graph.CreateSRV(Order); R->TileRanges=Graph.CreateSRV(Ranges);
    R->Alpha=ResidentFloats(Graph,TEXT("DiffAlpha"),Weights.Alpha,Weights.GPUAlpha);
    R->RasterOutput=Graph.CreateUAV(Raster);
    const FIntVector Groups(FMath::DivideAndRoundUp(Width,8),FMath::DivideAndRoundUp(Height,8),1);
    TShaderMapRef<FDiffRasterCS> RasterShader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("DiffGpuAlphaDepthRaster"),RasterShader,R,Groups);
    auto ImageBuffer=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Width*Height),TEXT("DiffGpuImage"));
    auto MlpInputs=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Width*Height*16),TEXT("DiffGpuMlpInputs"));
    auto* S=Graph.AllocParameters<FDiffShadeCS::FParameters>();
    S->Width=Width; S->Height=Height; S->Level=Level; S->Samples=Samples;
    S->InverseColumn0=Inverse[0]; S->InverseColumn1=Inverse[1]; S->InverseColumn2=Inverse[2]; S->InverseColumn3=Inverse[3];
    S->BackgroundRGB=Background; S->RasterInput=Graph.CreateSRV(Raster);
    S->Features=ResidentFloats(Graph,TEXT("DiffFeatures"),Weights.Features,Weights.GPUFeatures);
    S->Weight0=ResidentFloats(Graph,TEXT("DiffWeight0"),Weights.Weights[0],Weights.GPUWeights[0]);
    S->Bias0=ResidentFloats(Graph,TEXT("DiffBias0"),Weights.Biases[0],Weights.GPUBiases[0]);
    S->Weight1=ResidentFloats(Graph,TEXT("DiffWeight1"),Weights.Weights[1],Weights.GPUWeights[1]);
    S->Bias1=ResidentFloats(Graph,TEXT("DiffBias1"),Weights.Biases[1],Weights.GPUBiases[1]);
    S->Weight2=ResidentFloats(Graph,TEXT("DiffWeight2"),Weights.Weights[2],Weights.GPUWeights[2]);
    S->Bias2=ResidentFloats(Graph,TEXT("DiffBias2"),Weights.Biases[2],Weights.GPUBiases[2]);
    S->ImageOutput=Graph.CreateUAV(ImageBuffer); S->MlpInputOutput=Graph.CreateUAV(MlpInputs);
    TShaderMapRef<FDiffShadeCS> ShadeShader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("DiffGpuFeaturesViewEncodingColorMlp"),ShadeShader,S,Groups);
    return ImageBuffer;
}

static int32 RenderDiffSoupGpuView(const FString& Output,const TSharedPtr<FJsonObject>& Reference,
    int32 Count,int32 Width,int32 Height,int32 Level,int32 Samples,const FVector4f* MVP,
    const FVector4f* Inverse,const FVector3f& Background,FDiffSoupWeights& Weights)
{
    TRefCountPtr<FRDGPooledBuffer> PreparedGPU,OffsetsGPU,FinalImageGPU;
    TArray<uint8> Totals,Image;
    bool OK=false;
    BeginNativeFrame();
    ENQUEUE_RENDER_COMMAND(DiffGpuPrepareBins)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        auto Meta = AddDiffSoupGpuPrepare(Graph, Count, Width, Height, MVP, Weights, PreparedGPU, OffsetsGPU);
        Timer.End(Graph);
        OK=ReadbackBuffer(Commands,Graph,Meta,16,Totals);
        Timer.Resolve(Commands);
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
    ENQUEUE_RENDER_COMMAND(DiffGpuSortRasterShade)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        auto ImageBuffer = AddDiffSoupGpuDraw(Graph, Count, Width, Height, Level, Samples, Entries,
            Inverse, Background, Weights, PreparedGPU, OffsetsGPU);
        Timer.End(Graph);
        if (GNativeGpuOutput)
        {
            // Extraction keeps the image pass alive without transferring pixels to CPU.
            Graph.QueueBufferExtraction(ImageBuffer,&FinalImageGPU);
            Graph.Execute();
            Commands.SubmitAndBlockUntilGPUIdle();
            OK=FinalImageGPU.IsValid();
        }
        else
        {
            OK=ReadbackBuffer(Commands,Graph,ImageBuffer,Width*Height*16,Image);
        }
        Timer.Resolve(Commands);
    });
    FlushRenderingCommands();
    if (!OK) return 1;
    EndNativeFrame();
    if (GNativeBenchmark && !GSaveBenchmarkImage) return 0;
    if (GNativeGpuOutput)
    {
        // Validate the actual last measured image; no rerender, and no update to
        // the captured frame timers. This transfer is explicitly outside timing.
        ENQUEUE_RENDER_COMMAND(DiffGpuOutputValidation)([&](FRHICommandListImmediate& Commands)
        {
            FRDGBuilder Graph(Commands);
            auto SavedImage=Graph.RegisterExternalBuffer(FinalImageGPU);
            OK=ReadbackBuffer(Commands,Graph,SavedImage,Width*Height*16,Image);
        });
        FlushRenderingCommands();
        if (!OK) return 1;
    }
    if (!IFileManager::Get().MakeDirectory(*Output,true) ||
        !FFileHelper::SaveArrayToFile(Image,*FPaths::Combine(Output,TEXT("ue_rgba.f32")))) return 1;
    auto Report=MakeShared<FJsonObject>();
    Report->SetStringField(TEXT("method"),TEXT("diffsoup"));
    Report->SetStringField(TEXT("view"),Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"),Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetNumberField(TEXT("triangle_count"),Count);
    Report->SetStringField(TEXT("main_render"),TEXT("UE model projection, alpha test, nearest packed-depth fragment, lattice features, view SH2, ColorMLP; no native raster input"));
    Report->SetNumberField(TEXT("width"),Width);
    Report->SetNumberField(TEXT("height"),Height);
    Report->SetNumberField(TEXT("visible_triangles"),Visible);
    Report->SetNumberField(TEXT("tile_entries"),Entries);
    Report->SetStringField(TEXT("output_mode"),GNativeGpuOutput ? TEXT("gpu_buffer") : TEXT("cpu_rgba"));
    Report->SetStringField(TEXT("sorting"),TEXT("GPU scan/duplication/merge; tile and source face ID. Packed-depth nearest-fragment selection remains in original raster shader."));
    FString Text; FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Text));
    return FFileHelper::SaveStringToFile(Text,*FPaths::Combine(Output,TEXT("render_result.json")),
        FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) ? 0 : 1;
}
