#include "MeshSuiteDiffSoupCommandlet.h"
#include "MeshSuiteContinuousTriangle.h"
#include "MeshSuiteNativeUtilities.h"
#include "MeshSuiteNativeBenchmark.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "HAL/PlatformTime.h"
#include "Misc/Parse.h"
#include "ShaderParameterStruct.h"
#include "ShaderCompilerCore.h"

using namespace MeshSuiteNative;

class FDiffPrepareCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FDiffPrepareCS);
    SHADER_USE_PARAMETER_STRUCT(FDiffPrepareCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, TriangleCount)
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(FVector4f, MVPColumn0)
        SHADER_PARAMETER(FVector4f, MVPColumn1)
        SHADER_PARAMETER(FVector4f, MVPColumn2)
        SHADER_PARAMETER(FVector4f, MVPColumn3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Indices)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<PreparedDiff>, PreparedOutput)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    { return IsFeatureLevelSupported(P.Platform, ERHIFeatureLevel::SM5); }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& P, FShaderCompilerEnvironment& E)
    { FGlobalShader::ModifyCompilationEnvironment(P,E); E.SetDefine(TEXT("DIFF_STAGE"),0); }
};

class FDiffRasterCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FDiffRasterCS);
    SHADER_USE_PARAMETER_STRUCT(FDiffRasterCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(uint32, Level)
        SHADER_PARAMETER(uint32, Samples)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<PreparedDiff>, PreparedInput)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, TriangleOrder)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint2>, TileRanges)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Alpha)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, RasterOutput)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    { return IsFeatureLevelSupported(P.Platform, ERHIFeatureLevel::SM5); }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& P, FShaderCompilerEnvironment& E)
    { FGlobalShader::ModifyCompilationEnvironment(P,E); E.SetDefine(TEXT("DIFF_STAGE"),1); }
};

class FDiffShadeCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FDiffShadeCS);
    SHADER_USE_PARAMETER_STRUCT(FDiffShadeCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(uint32, Level)
        SHADER_PARAMETER(uint32, Samples)
        SHADER_PARAMETER(FVector4f, InverseColumn0)
        SHADER_PARAMETER(FVector4f, InverseColumn1)
        SHADER_PARAMETER(FVector4f, InverseColumn2)
        SHADER_PARAMETER(FVector4f, InverseColumn3)
        SHADER_PARAMETER(FVector3f, BackgroundRGB)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, RasterInput)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Features)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight0)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias0)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight1)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias1)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight2)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias2)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, ImageOutput)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float>, MlpInputOutput)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    { return IsFeatureLevelSupported(P.Platform, ERHIFeatureLevel::SM5); }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& P, FShaderCompilerEnvironment& E)
    { FGlobalShader::ModifyCompilationEnvironment(P,E); E.SetDefine(TEXT("DIFF_STAGE"),2); }
};

IMPLEMENT_GLOBAL_SHADER(FDiffPrepareCS,"/MeshSuiteNative/DiffSoup.usf","PrepareDiff",SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FDiffRasterCS,"/MeshSuiteNative/DiffSoup.usf","RasterDiff",SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FDiffShadeCS,"/MeshSuiteNative/DiffSoup.usf","ShadeDiff",SF_Compute);

namespace
{
bool CopyReady(FRHIGPUBufferReadback& Readback, uint32 Bytes, TArray<uint8>& Result)
{
    if (!Readback.IsReady()) return false;
    void* Memory=Readback.Lock(Bytes);
    if (!Memory) return false;
    Result.SetNumUninitialized(Bytes);
    FMemory::Memcpy(Result.GetData(),Memory,Bytes);
    Readback.Unlock();
    return true;
}
}

UMeshSuiteDiffSoupCommandlet::UMeshSuiteDiffSoupCommandlet()
{
    IsClient=false; IsServer=false; IsEditor=true; LogToConsole=true; ShowErrorCount=true;
}

struct FDiffSoupWeights
{
    FString ManifestFile;
    TArray<uint8> Positions,Indices,Features,Alpha,Weights[3],Biases[3];
    TRefCountPtr<FRDGPooledBuffer> GPUPositions,GPUIndices,GPUFeatures,GPUAlpha,GPUWeights[3],GPUBiases[3];
};

#include "MeshSuiteDiffSoupGpuSort.inl"
#include "MeshSuiteDiffSoupOpaque.inl"

static bool LoadDiffSoupWeights(const FString& ManifestFile, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Vertices, int32 Samples, FDiffSoupWeights& Shared)
{
    const FString ModelRoot=FPaths::GetPath(ManifestFile);
    auto& Positions=Shared.Positions;
    auto& Indices=Shared.Indices;
    auto& Features=Shared.Features;
    auto& Alpha=Shared.Alpha;
    auto& Weights=Shared.Weights;
    auto& Biases=Shared.Biases;
    if (Shared.ManifestFile != ManifestFile)
    {
        Shared.GPUPositions.SafeRelease(); Shared.GPUIndices.SafeRelease();
        Shared.GPUFeatures.SafeRelease(); Shared.GPUAlpha.SafeRelease();
        for (int32 Layer=0;Layer<3;++Layer) { Shared.GPUWeights[Layer].SafeRelease(); Shared.GPUBiases[Layer].SafeRelease(); }

        if (!ReadFloatBuffer(ModelRoot,Manifest,TEXT("positions"),int64(Vertices)*3,Positions) ||
            !ReadFloatBuffer(ModelRoot,Manifest,TEXT("features"),int64(Count)*Samples*7,Features) ||
            !ReadFloatBuffer(ModelRoot,Manifest,TEXT("alpha"),int64(Count)*Samples,Alpha)) return false;
        const auto IndexInfo=Manifest->GetObjectField(TEXT("buffers"))->GetObjectField(TEXT("indices"));
        if (IndexInfo->GetStringField(TEXT("dtype"))!=TEXT("int32") ||
            !FFileHelper::LoadFileToArray(Indices,*FPaths::Combine(ModelRoot,IndexInfo->GetStringField(TEXT("file")))) ||
            Indices.Num()!=Count*12) return false;
        const int32* IndexValues=reinterpret_cast<const int32*>(Indices.GetData());
        for (int32 I=0;I<Count*3;++I) if (IndexValues[I]<0 || IndexValues[I]>=Vertices) return false;
        const auto Mapping=Manifest->GetObjectField(TEXT("rendering"))->GetObjectField(TEXT("color_mlp_buffers"));
        for (int32 Layer=0;Layer<3;++Layer)
        {
            const FString Prefix=FString::Printf(TEXT("mlp.%d"),Layer*2);
            if (!ReadFloatBuffer(ModelRoot,Manifest,Mapping->GetStringField(Prefix+TEXT(".weight")),Layer==2?48:256,Weights[Layer]) ||
                !ReadFloatBuffer(ModelRoot,Manifest,Mapping->GetStringField(Prefix+TEXT(".bias")),Layer==2?3:16,Biases[Layer])) return false;
        }
        Shared.ManifestFile=ManifestFile;
        if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display,TEXT("Loaded shared DiffSoup weights from %s"),*ManifestFile);
    }
    return true;
}

static bool LoadContinuousDiffSoupWeights(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Vertices, const TArray<TSharedPtr<FJsonObject>>& References,
    int32& Level, int32& Samples, FDiffSoupWeights& Weights, bool bAllowFlippedOutput = false)
{
    if (References.IsEmpty())
        return false;
    Level = References[0]->GetObjectField(TEXT("native_runtime"))->GetIntegerField(TEXT("level"));
    if (Count > (1 << 24) || Level < 0 || Level > 8)
        return false;
    const int32 Resolution = 1 << Level;
    Samples = (Resolution + 1) * (Resolution + 2) / 2;
    if (FMath::Max(int64(Vertices)*3, int64(Count)*Samples*7) > MAX_int32 / int32(sizeof(float)))
        return false;
    for (const auto& Ref : References)
    {
        const auto Runtime = Ref->GetObjectField(TEXT("native_runtime"));
        if (Runtime->GetIntegerField(TEXT("level")) != Level ||
            Runtime->GetIntegerField(TEXT("vertex_count")) != Vertices ||
            Runtime->GetIntegerField(TEXT("feature_dim")) != 7 ||
            Runtime->GetIntegerField(TEXT("mlp_input_dim")) != 16 ||
            Runtime->GetBoolField(TEXT("stochastic")) || (!bAllowFlippedOutput && Runtime->GetBoolField(TEXT("output_y_flipped"))) ||
            Runtime->GetNumberField(TEXT("alpha_threshold")) != 0.5)
            return false;
    }

    return LoadDiffSoupWeights(ManifestPath, Manifest, Count, Vertices, Samples, Weights);
}

#include "MeshSuiteUnityDiffSoup.inl"

bool LoadContinuousDiffSoup(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Vertices, const TArray<TSharedPtr<FJsonObject>>& References, FContinuousSplatDraw& Draw)
{
    int32 Level = 0, Samples = 0;
    const auto Weights = MakeShared<FDiffSoupWeights, ESPMode::ThreadSafe>();
    if (!LoadContinuousDiffSoupWeights(ManifestPath, Manifest, Count, Vertices, References, Level, Samples, *Weights))
        return false;
    Draw = [Weights, Count, Level, Samples](FRHICommandListImmediate& Commands, int32, FIntPoint Size,
        const FVector3f&, const FVector4f* Inverse, const FVector4f* MVP, const FVector3f& Background,
        TRefCountPtr<FRDGPooledBuffer>& Output)
    {
        TRefCountPtr<FRDGPooledBuffer> Prepared, Offsets;
        TArray<uint8> Totals;
        {
            FRDGBuilder Graph(Commands);
            auto Meta = AddDiffSoupGpuPrepare(Graph, Count, Size.X, Size.Y, MVP, *Weights, Prepared, Offsets);
            if (!ReadbackBuffer(Commands, Graph, Meta, 16, Totals) || Totals.Num() != 16)
                return false;
        }
        const auto* Meta = reinterpret_cast<const uint32*>(Totals.GetData());
        if (Meta[2] != 0 || Meta[0] > uint32(MAX_int32 / 16))
            return false;
        FRDGBuilder Graph(Commands);
        auto Image = AddDiffSoupGpuDraw(Graph, Count, Size.X, Size.Y, Level, Samples, Meta[0],
            Inverse, Background, *Weights, Prepared, Offsets);
        Graph.QueueBufferExtraction(Image, &Output);
        Graph.Execute();
        return Output.IsValid();
    };
    return true;
}

static int32 RenderDiffSoupView(const FString& Input, const FString& Output,
    const FString& ReferenceRasterFile, FDiffSoupWeights& Shared)
{
    if (FPaths::DirectoryExists(Output)) return 1;
    TSharedPtr<FJsonObject> Reference,Manifest;
    if (!ReadJson(FPaths::Combine(Input,TEXT("reference.json")),Reference)) return 1;
    FString ManifestFile=FPaths::ConvertRelativePathToFull(FPaths::Combine(Input,Reference->GetStringField(TEXT("model"))));
    FPaths::CollapseRelativeDirectories(ManifestFile);
    if (!ReadJson(ManifestFile,Manifest)) return 1;
    const auto Runtime=Reference->GetObjectField(TEXT("native_runtime"));
    const int32 Count=Reference->GetIntegerField(TEXT("triangle_count"));
    const int32 Vertices=Runtime->GetIntegerField(TEXT("vertex_count"));
    const int32 Width=Reference->GetIntegerField(TEXT("width")), Height=Reference->GetIntegerField(TEXT("height"));
    const int32 Level=Runtime->GetIntegerField(TEXT("level"));
    // The raster stores 1-based face IDs as float32.
    if (Reference->GetStringField(TEXT("method"))!=TEXT("diffsoup") ||
        Manifest->GetStringField(TEXT("method"))!=TEXT("diffsoup") ||
        Count<=0 || Count>(1<<24) || Vertices<=0 || Width<=0 || Height<=0 ||
        int64(Width)*Height>MAX_int32/64 || Level<0 || Level>8 ||
        Runtime->GetIntegerField(TEXT("feature_dim"))!=7 || Runtime->GetIntegerField(TEXT("mlp_input_dim"))!=16 ||
        Runtime->GetBoolField(TEXT("stochastic")) || Runtime->GetBoolField(TEXT("output_y_flipped")) ||
        Runtime->GetNumberField(TEXT("alpha_threshold"))!=0.5 ||
        Manifest->GetObjectField(TEXT("source"))->GetStringField(TEXT("checkpoint_sha256"))!=Reference->GetStringField(TEXT("checkpoint_sha256")))
    {
        UE_LOG(LogMeshSuiteNative,Error,TEXT("Unsupported or inconsistent DiffSoup input"));
        return 1;
    }
    const int32 Resolution=1<<Level, Samples=(Resolution+1)*(Resolution+2)/2, Pixels=Width*Height;
    if (FMath::Max(int64(Vertices)*3, int64(Count)*Samples*7)>MAX_int32/int32(sizeof(float)))
    {
        UE_LOG(LogMeshSuiteNative,Error,TEXT("DiffSoup positions or features exceed the native buffer size limit"));
        return 1;
    }
    FVector4f MVP[4],Inverse[4]; FVector3f Background;
    if (!ReadColumns(Reference,TEXT("mvp"),MVP) || !ReadColumns(Reference,TEXT("mvp_inverse"),Inverse) ||
        !ReadVector(Reference,TEXT("background_rgb"),Background)) return 1;
    if (!LoadDiffSoupWeights(ManifestFile, Manifest, Count, Vertices, Samples, Shared)) return 1;
    auto& Positions=Shared.Positions;
    auto& Indices=Shared.Indices;
    auto& Features=Shared.Features;
    auto& Alpha=Shared.Alpha;
    auto& Weights=Shared.Weights;
    auto& Biases=Shared.Biases;
    TArray<uint8> ReferenceRaster;
    if (GNativeMeshTerminalSolid)
        return RenderDiffSoupOpaqueView(Output,Reference,Count,Width,Height,Level,Samples,MVP,Inverse,Background,Shared);
    if (GNativeGpuSort)
        return RenderDiffSoupGpuView(Output,Reference,Count,Width,Height,Level,Samples,MVP,Inverse,Background,Shared);

    if (!ReferenceRasterFile.IsEmpty() &&
        (!FFileHelper::LoadFileToArray(ReferenceRaster,*ReferenceRasterFile) || ReferenceRaster.Num()!=Pixels*16)) return 1;
    const double Started=FPlatformTime::Seconds();
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display,TEXT("Preparing DiffSoup: %d faces, %dx%d, lattice level %d; features 7, MLP 16-16-16-3"),Count,Width,Height,Level);
    TArray<uint8> Prepared; bool OK=false;
    BeginNativeFrame();
    ENQUEUE_RENDER_COMMAND(DiffPrepare)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
            FNativeGpuTimer GpuTimer(Graph);
        auto* P=Graph.AllocParameters<FDiffPrepareCS::FParameters>();
        P->TriangleCount=Count; P->Width=Width; P->Height=Height;
        P->MVPColumn0=MVP[0]; P->MVPColumn1=MVP[1]; P->MVPColumn2=MVP[2]; P->MVPColumn3=MVP[3];
        P->Positions=UploadFloats(Graph,TEXT("DiffPositions"),Positions);
        auto IndexBuffer=CreateStructuredBuffer(Graph,TEXT("DiffIndices"),4,Count*3,Indices.GetData(),Indices.Num());
        P->Indices=Graph.CreateSRV(IndexBuffer);
        auto PreparedBuffer=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(96,Count),TEXT("DiffPrepared"));
        P->PreparedOutput=Graph.CreateUAV(PreparedBuffer);
        TShaderMapRef<FDiffPrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("DiffPrepare"),Shader,P,
            FComputeShaderUtils::GetGroupCountWrapped(Count,64));
        GpuTimer.End(Graph);
        OK=ReadbackBuffer(Commands,Graph,PreparedBuffer,Count*96,Prepared);
        GpuTimer.Resolve(Commands);
    });
    FlushRenderingCommands();
    if (!OK) return 1;
    BeginNativeSort();
    const int32 GridX=FMath::DivideAndRoundUp(Width,16),GridY=FMath::DivideAndRoundUp(Height,16);
    const FVector4f* Records=reinterpret_cast<const FVector4f*>(Prepared.GetData());
    int32 Visible=0; int64 EntryCount=0;
    for (int32 Face=0;Face<Count;++Face)
    {
        if (Records[Face*6+4].W==0) continue;
        const FVector4f Rect=Records[Face*6+5];
        if (Rect.ContainsNaN() || Rect.X<0 || Rect.Y<0 || Rect.Z>GridX || Rect.W>GridY || Rect.Z<=Rect.X || Rect.W<=Rect.Y) return 1;
        EntryCount+=int64(Rect.Z-Rect.X)*int64(Rect.W-Rect.Y); ++Visible;
    }
    if (EntryCount>MAX_int32/int64(sizeof(FTileEntry))) return 1;
    TArray<FTileEntry> Entries; Entries.Reserve(EntryCount);
    for (int32 Face=0;Face<Count;++Face)
    {
        if (Records[Face*6+4].W==0) continue;
        const FVector4f Rect=Records[Face*6+5];
        for (int32 Y=int32(Rect.Y);Y<int32(Rect.W);++Y)
            for (int32 X=int32(Rect.X);X<int32(Rect.Z);++X)
                Entries.Add({(uint64(Y*GridX+X)<<32)|uint32(Face),uint32(Face)});
    }
    Algo::Sort(Entries,[](const FTileEntry& A,const FTileEntry& B){return A.Key<B.Key;});
    TArray<uint32> Order; Order.SetNumUninitialized(FMath::Max(1,Entries.Num()));
    if (Entries.IsEmpty()) Order[0]=0;
    TArray<FUintVector2> Ranges; Ranges.Init(FUintVector2(0,0),GridX*GridY);
    for (int32 I=0;I<Entries.Num();++I)
    {
        const uint32 Tile=Entries[I].Key>>32; Order[I]=Entries[I].Triangle;
        if (I==0 || Entries[I-1].Key>>32!=Tile) Ranges[Tile].X=I;
        if (I+1==Entries.Num() || Entries[I+1].Key>>32!=Tile) Ranges[Tile].Y=I+1;
    }
    Entries.Empty();
    EndNativeSort();
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display,TEXT("Rasterizing %d visible faces, %lld tile entries on UE GPU"),Visible,EntryCount);
    TArray<uint8> Image,Raster,MlpInputs,DiagnosticImage;
    OK=false;
    ENQUEUE_RENDER_COMMAND(DiffRasterShade)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
            FNativeGpuTimer GpuTimer(Graph);
        auto* P=Graph.AllocParameters<FDiffRasterCS::FParameters>();
        P->Width=Width; P->Height=Height; P->Level=Level; P->Samples=Samples;
        P->PreparedInput=Graph.CreateSRV(CreateStructuredBuffer(Graph,TEXT("DiffPreparedInput"),96,Count,Prepared.GetData(),Prepared.Num()));
        P->TriangleOrder=Graph.CreateSRV(CreateStructuredBuffer(Graph,TEXT("DiffOrder"),4,Order.Num(),Order.GetData(),Order.Num()*4));
        P->TileRanges=Graph.CreateSRV(CreateStructuredBuffer(Graph,TEXT("DiffRanges"),8,Ranges.Num(),Ranges.GetData(),Ranges.Num()*8));
        P->Alpha=UploadFloats(Graph,TEXT("DiffAlpha"),Alpha);
        auto RasterBuffer=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Pixels),TEXT("DiffRaster"));
        P->RasterOutput=Graph.CreateUAV(RasterBuffer);
        TShaderMapRef<FDiffRasterCS> RasterShader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
        const FIntVector Groups(FMath::DivideAndRoundUp(Width,8),FMath::DivideAndRoundUp(Height,8),1);
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("DiffRaster"),RasterShader,P,Groups);
        auto FeatureSRV=UploadFloats(Graph,TEXT("DiffFeatures"),Features);
        FRDGBufferSRVRef WeightSRV[3],BiasSRV[3];
        for (int32 I=0;I<3;++I)
        {
            WeightSRV[I]=UploadFloats(Graph,TEXT("DiffWeight"),Weights[I]);
            BiasSRV[I]=UploadFloats(Graph,TEXT("DiffBias"),Biases[I]);
        }
        auto AddShade=[&](FRDGBufferRef InputRaster,FRDGBufferRef& OutputImage,FRDGBufferRef& OutputInputs)
        {
            auto* S=Graph.AllocParameters<FDiffShadeCS::FParameters>();
            S->Width=Width; S->Height=Height; S->Level=Level; S->Samples=Samples;
            S->InverseColumn0=Inverse[0]; S->InverseColumn1=Inverse[1]; S->InverseColumn2=Inverse[2]; S->InverseColumn3=Inverse[3];
            S->BackgroundRGB=Background; S->RasterInput=Graph.CreateSRV(InputRaster); S->Features=FeatureSRV;
            S->Weight0=WeightSRV[0]; S->Bias0=BiasSRV[0]; S->Weight1=WeightSRV[1]; S->Bias1=BiasSRV[1]; S->Weight2=WeightSRV[2]; S->Bias2=BiasSRV[2];
            OutputImage=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16,Pixels),TEXT("DiffImage"));
            OutputInputs=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Pixels*16),TEXT("DiffMlpInputs"));
            S->ImageOutput=Graph.CreateUAV(OutputImage); S->MlpInputOutput=Graph.CreateUAV(OutputInputs);
            TShaderMapRef<FDiffShadeCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("DiffShade"),Shader,S,Groups);
        };
        FRDGBufferRef ImageBuffer=nullptr,InputBuffer=nullptr;
        AddShade(RasterBuffer,ImageBuffer,InputBuffer);
        FRHIGPUBufferReadback RasterReadback(TEXT("DiffRasterReadback")),InputReadback(TEXT("DiffInputReadback")),DiagnosticReadback(TEXT("DiffDiagnosticReadback"));
        if (!GNativeBenchmark) AddEnqueueCopyPass(Graph,&RasterReadback,RasterBuffer,Pixels*16);
        if (!GNativeBenchmark) AddEnqueueCopyPass(Graph,&InputReadback,InputBuffer,Pixels*64);
        if (!ReferenceRaster.IsEmpty())
        {
            // Independent diagnostic only. This buffer never feeds the main image.
            auto NativeRaster=CreateStructuredBuffer(Graph,TEXT("DiffReferenceRasterDiagnostic"),16,Pixels,ReferenceRaster.GetData(),ReferenceRaster.Num());
            FRDGBufferRef DiagImage=nullptr,DiagInput=nullptr;
            AddShade(NativeRaster,DiagImage,DiagInput);
            AddEnqueueCopyPass(Graph,&DiagnosticReadback,DiagImage,Pixels*16);
        }
        GpuTimer.End(Graph);
        OK=ReadbackBuffer(Commands,Graph,ImageBuffer,Pixels*16,Image);
        GpuTimer.Resolve(Commands);
        if (!GNativeBenchmark && OK) OK=CopyReady(RasterReadback,Pixels*16,Raster) && CopyReady(InputReadback,Pixels*64,MlpInputs);
        if (OK && !ReferenceRaster.IsEmpty()) OK=CopyReady(DiagnosticReadback,Pixels*16,DiagnosticImage);
    });
    FlushRenderingCommands();
    if (!OK) return 1;
    EndNativeFrame();
    if (GNativeBenchmark && !GSaveBenchmarkImage) return 0;
    if (!IFileManager::Get().MakeDirectory(*Output,true)) return 1;
    if (!FFileHelper::SaveArrayToFile(Image,*FPaths::Combine(Output,TEXT("ue_rgba.f32"))) ||
        (!GNativeBenchmark && !FFileHelper::SaveArrayToFile(Raster,*FPaths::Combine(Output,TEXT("ue_raster.f32")))) ||
        (!GNativeBenchmark && !FFileHelper::SaveArrayToFile(MlpInputs,*FPaths::Combine(Output,TEXT("ue_mlp_input.f32"))))) return 1;
    if (!DiagnosticImage.IsEmpty() && !FFileHelper::SaveArrayToFile(DiagnosticImage,*FPaths::Combine(Output,TEXT("reference_raster_ue_rgba.f32")))) return 1;
    auto Report=MakeShared<FJsonObject>();
    Report->SetStringField(TEXT("method"),TEXT("diffsoup"));
    Report->SetStringField(TEXT("view"),Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"),Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetNumberField(TEXT("triangle_count"),Count); Report->SetNumberField(TEXT("visible_triangles"),Visible);
    Report->SetNumberField(TEXT("tile_entries"),EntryCount);
    Report->SetStringField(TEXT("main_render"),TEXT("UE projection, alpha-tested nearest-depth rasterization, feature interpolation, view SH2 encoding, ColorMLP"));
    Report->SetStringField(TEXT("tie_rule"),TEXT("packed float32(z+2), then stable source face ID; native compacted-index ties may differ"));
    Report->SetBoolField(TEXT("reference_raster_diagnostic_only"),!DiagnosticImage.IsEmpty());
    Report->SetNumberField(TEXT("development_wall_seconds"),FPlatformTime::Seconds()-Started);
    FString Text; FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Text));
    if (!FFileHelper::SaveStringToFile(Text,*FPaths::Combine(Output,TEXT("render_result.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) return 1;
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display,TEXT("Saved raw UE output to %s"),*Output);
    return 0;
}

int32 UMeshSuiteDiffSoupCommandlet::Main(const FString& Params)
{
    FString Input, Output, ReferenceRasterFile, ReferenceRasterRoot;
    if (!FParse::Value(*Params, TEXT("Input="), Input) ||
        !FParse::Value(*Params, TEXT("Output="), Output))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Required arguments: -Input=<reference directory> -Output=<new directory>"));
        return 1;
    }
    Input = FPaths::ConvertRelativePathToFull(Input);
    Output = FPaths::ConvertRelativePathToFull(Output);
    FParse::Value(*Params, TEXT("ReferenceRaster="), ReferenceRasterFile);
    FParse::Value(*Params, TEXT("ReferenceRasterRoot="), ReferenceRasterRoot);
    FDiffSoupWeights Weights;
    if (FParse::Param(*Params, TEXT("Benchmark")))
        return RunNativeBenchmark(Params, Input, Output,
            [&](const FString& ViewInput, const FString& ViewOutput) { return RenderDiffSoupView(ViewInput, ViewOutput, FString(), Weights); });
    if (!FParse::Param(*Params, TEXT("Batch")))
        return RenderDiffSoupView(Input, Output, ReferenceRasterFile, Weights);

    TSharedPtr<FJsonObject> Batch;
    if (!ReadJson(FPaths::Combine(Input, TEXT("batch.json")), Batch)) return 1;
    const TArray<TSharedPtr<FJsonValue>>* Views = nullptr;
    if (!Batch->TryGetArrayField(TEXT("views"), Views) || Views->IsEmpty() ||
        Views->Num() != Batch->GetIntegerField(TEXT("view_count")) ||
        FPaths::DirectoryExists(Output) || !IFileManager::Get().MakeDirectory(*Output, true))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid batch manifest or output directory"));
        return 1;
    }
    auto Progress = MakeShared<FJsonObject>();
    Progress->SetStringField(TEXT("checkpoint_sha256"), Batch->GetStringField(TEXT("checkpoint_sha256")));
    Progress->SetNumberField(TEXT("expected_views"), Views->Num());
    TArray<TSharedPtr<FJsonValue>> Completed;
    for (int32 Index = 0; Index < Views->Num(); ++Index)
    {
        const auto View = (*Views)[Index]->AsObject();
        const FString Directory = View->GetStringField(TEXT("directory"));
        UE_LOG(LogMeshSuiteNative, Display, TEXT("BATCH [%02d/%02d] %s"), Index+1, Views->Num(),
            *View->GetStringField(TEXT("view")));
        const FString Diagnostic = ReferenceRasterRoot.IsEmpty() ? FString() :
            FPaths::Combine(ReferenceRasterRoot, Directory, TEXT("native_raster.f32"));
        const int32 Result = RenderDiffSoupView(
            FPaths::Combine(Input, Directory), FPaths::Combine(Output, Directory), Diagnostic, Weights);
        Progress->SetStringField(TEXT("status"), Result == 0 ? TEXT("in_progress") : TEXT("failed"));
        if (Result == 0) Completed.Add((*Views)[Index]);
        Progress->SetArrayField(TEXT("completed_views"), Completed);
        if (Result != 0) Progress->SetStringField(TEXT("failed_view"), View->GetStringField(TEXT("view")));
        if (Index+1 == Views->Num() && Result == 0)
            Progress->SetStringField(TEXT("status"), TEXT("rendered_requires_reference_comparison"));
        FString Text;
        FJsonSerializer::Serialize(Progress, TJsonWriterFactory<>::Create(&Text));
        if (!FFileHelper::SaveStringToFile(Text, *FPaths::Combine(Output, TEXT("batch_result.json")),
            FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) return 1;
        if (Result != 0) return Result;
    }
    return 0;
}
