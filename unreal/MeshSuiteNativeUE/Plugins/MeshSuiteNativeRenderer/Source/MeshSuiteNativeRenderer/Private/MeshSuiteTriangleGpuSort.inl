// Included after the existing Triangle shaders and weight structure are defined.
#include "MeshSuiteGpuBinning.h"
IMPLEMENT_GLOBAL_SHADER(FTriangleGpuBinsCS,"/MeshSuiteNative/TriangleGpuSort.usf","Main",SF_Compute);

static FRDGBufferRef AddTriangleGpuPrepare(FRDGBuilder& Graph, int32 Count, int32 Width, int32 Height,
    int32 Degree, int32 Coefficients, const FVector3f& CameraCenter, const FVector4f* ViewColumns,
    const FVector4f* ProjectionColumns, FTriangleWeights& Weights, TRefCountPtr<FRDGPooledBuffer>& PreparedGPU,
    TRefCountPtr<FRDGPooledBuffer>& OffsetsGPU)
{
    const uint32 GridX = FMath::DivideAndRoundUp(Width, 16), GridY = FMath::DivideAndRoundUp(Height, 16);
    auto Prepared=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(96,Count),TEXT("TriangleGpuPrepared"));
    auto* P=Graph.AllocParameters<FTrianglePrepareCS::FParameters>();
    P->TriangleCount=Count; P->Width=Width; P->Height=Height; P->ShDegree=Degree; P->ShCoefficientCount=Coefficients;
    P->CameraCenter=CameraCenter;
    P->ViewColumn0=ViewColumns[0]; P->ViewColumn1=ViewColumns[1]; P->ViewColumn2=ViewColumns[2];
    P->ProjectionColumn0=ProjectionColumns[0]; P->ProjectionColumn1=ProjectionColumns[1]; P->ProjectionColumn3=ProjectionColumns[3];
    P->Positions=ResidentFloats(Graph,TEXT("TrianglePositions"),Weights.Positions,Weights.GPUPositions);
    P->OpacityLogits=ResidentFloats(Graph,TEXT("TriangleOpacity"),Weights.Opacity,Weights.GPUOpacity);
    P->SigmaLogits=ResidentFloats(Graph,TEXT("TriangleSigma"),Weights.Sigma,Weights.GPUSigma);
    P->ShDC=ResidentFloats(Graph,TEXT("TriangleShDC"),Weights.ShDC,Weights.GPUShDC);
    P->ShRest=ResidentFloats(Graph,TEXT("TriangleShRest"),Weights.ShRest,Weights.GPUShRest);
    P->PreparedOutput=Graph.CreateUAV(Prepared);
    TShaderMapRef<FTrianglePrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TrianglePrepareForGpuBins"),Shader,P,
        FComputeShaderUtils::GetGroupCountWrapped(Count,64));
    auto Counts=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Count),TEXT("TriangleGpuCounts"));
    auto Meta=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,4),TEXT("TriangleGpuTotals"));
    AddClearUAVPass(Graph,Graph.CreateUAV(Meta),0u);
    auto* C=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
    C->ItemCount=Count; C->GeometryKind=0; C->GridX=GridX; C->GridY=GridY; C->PreparedInput=Graph.CreateSRV(Prepared);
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

static FRDGBufferRef AddTriangleGpuDraw(FRDGBuilder& Graph, int32 Count, int32 Width, int32 Height,
    uint32 Entries, const FVector3f& Background, const TRefCountPtr<FRDGPooledBuffer>& PreparedGPU,
    const TRefCountPtr<FRDGPooledBuffer>& OffsetsGPU)
{
    const uint32 GridX = FMath::DivideAndRoundUp(Width, 16), GridY = FMath::DivideAndRoundUp(Height, 16);
    auto Prepared=Graph.RegisterExternalBuffer(PreparedGPU);
    auto Offsets=Graph.RegisterExternalBuffer(OffsetsGPU);
    auto Order=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,FMath::Max(1u,Entries)),TEXT("TriangleGpuOrder"));
    auto Ranges=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(8,GridX*GridY),TEXT("TriangleGpuRanges"));
    AddClearUAVPass(Graph,Graph.CreateUAV(Ranges),0u);
    if (Entries>0)
    {
        auto A=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Entries),TEXT("TriangleGpuEntriesA"));
        auto B=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Entries),TEXT("TriangleGpuEntriesB"));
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
    auto ImageBuffer=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Width*Height),TEXT("TriangleGpuImage"));
    auto Diagnostic=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,GridX*GridY*4),TEXT("TriangleGpuBlendDiagnostic"));
    auto* P=Graph.AllocParameters<FTriangleBlendCS::FParameters>();
    P->Width=Width; P->Height=Height; P->BackgroundRGB=Background;
    P->PreparedInput=Graph.CreateSRV(Prepared); P->TriangleOrder=Graph.CreateSRV(Order); P->TileRanges=Graph.CreateSRV(Ranges);
    P->ImageOutput=Graph.CreateUAV(ImageBuffer); P->BlendDiagnostics=Graph.CreateUAV(Diagnostic);
    TShaderMapRef<FTriangleBlendCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TriangleGpuSortedBlend"),Shader,P,FIntVector(GridX,GridY,1));
    return ImageBuffer;
}

static int32 RenderTriangleGpuView(const FString& Output,const TSharedPtr<FJsonObject>& Reference,
    int32 Count,int32 Width,int32 Height,int32 Degree,int32 Coefficients,const FVector3f& CameraCenter,
    const FVector4f* ViewColumns,const FVector4f* ProjectionColumns,const FVector3f& Background,FTriangleWeights& Weights)
{
    TRefCountPtr<FRDGPooledBuffer> PreparedGPU,OffsetsGPU,FinalImageGPU;
    TArray<uint8> Totals,Image;
    bool OK=false;
    BeginNativeFrame();
    ENQUEUE_RENDER_COMMAND(TriangleGpuPrepareBins)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        auto Meta = AddTriangleGpuPrepare(Graph, Count, Width, Height, Degree, Coefficients, CameraCenter,
            ViewColumns, ProjectionColumns, Weights, PreparedGPU, OffsetsGPU);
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
    ENQUEUE_RENDER_COMMAND(TriangleGpuSortBlend)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        auto ImageBuffer = AddTriangleGpuDraw(Graph, Count, Width, Height, Entries, Background,
            PreparedGPU, OffsetsGPU);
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
        ENQUEUE_RENDER_COMMAND(TriangleGpuOutputValidation)([&](FRHICommandListImmediate& Commands)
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
    Report->SetStringField(TEXT("method"),TEXT("triangle-splatting"));
    Report->SetStringField(TEXT("view"),Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"),Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetNumberField(TEXT("triangle_count"),Count);
    Report->SetNumberField(TEXT("width"),Width);
    Report->SetNumberField(TEXT("height"),Height);
    Report->SetNumberField(TEXT("visible_triangles"),Visible);
    Report->SetNumberField(TEXT("tile_entries"),Entries);
    Report->SetStringField(TEXT("output_mode"),GNativeGpuOutput ? TEXT("gpu_buffer") : TEXT("cpu_rgba"));
    Report->SetStringField(TEXT("sorting"),TEXT("GPU prefix scan, duplication, block bitonic and global merge; tile/depth/source ID"));
    FString Text; FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Text));
    return FFileHelper::SaveStringToFile(Text,*FPaths::Combine(Output,TEXT("render_result.json")),
        FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) ? 0 : 1;
}
