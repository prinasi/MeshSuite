#include "MeshSuiteMeshCommandlet.h"

#include "Algo/Sort.h"
#include "Dom/JsonObject.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "GlobalShader.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "ShaderParameterStruct.h"
#include "ShaderCompilerCore.h"

#include "MeshSuiteNativeUtilities.h"
#include "MeshSuiteNativeBenchmark.h"


using namespace MeshSuiteNative;

class FMeshPrepareCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshPrepareCS);
    SHADER_USE_PARAMETER_STRUCT(FMeshPrepareCS, FGlobalShader);
    class FCacheProjection : SHADER_PERMUTATION_BOOL("MESH_CACHE_VERTEX_PROJECTION");
    class FCompactRecord : SHADER_PERMUTATION_BOOL("MESH_COMPACT_RECORD");
    using FPermutationDomain = TShaderPermutationDomain<FCacheProjection, FCompactRecord>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, TriangleCount)
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(FVector4f, ViewColumn0)
        SHADER_PARAMETER(FVector4f, ViewColumn1)
        SHADER_PARAMETER(FVector4f, ViewColumn2)
        SHADER_PARAMETER(FVector4f, ProjectionColumn0)
        SHADER_PARAMETER(FVector4f, ProjectionColumn1)
        SHADER_PARAMETER(FVector4f, ProjectionColumn3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER(float, Sigma)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Indices)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, TriangleOpacity)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float2>, ProjectedVertices)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, VertexColours)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<PreparedTriangle>, PreparedOutput)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
    static void ModifyCompilationEnvironment(
        const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("MESH_STAGE"), 1);
    }
};

class FMeshBlendCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshBlendCS);
    SHADER_USE_PARAMETER_STRUCT(FMeshBlendCS, FGlobalShader);
    class FFusedDownsample : SHADER_PERMUTATION_BOOL("MESH_FUSED_DOWNSAMPLE");
    class FCompactRecord : SHADER_PERMUTATION_BOOL("MESH_COMPACT_RECORD");
    class FAlignedShared : SHADER_PERMUTATION_BOOL("MESH_ALIGN_BLEND_SHARED");
    using FPermutationDomain = TShaderPermutationDomain<FFusedDownsample, FCompactRecord, FAlignedShared>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(FVector3f, BackgroundRGB)
        SHADER_PARAMETER(float, Sigma)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<PreparedTriangle>, PreparedInput)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, TriangleOrder)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint2>, TileRanges)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, ImageOutput)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, BlendDiagnostics)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        const FPermutationDomain Permutation(Parameters.PermutationId);
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5) &&
            (!Permutation.Get<FAlignedShared>() || Permutation.Get<FCompactRecord>());
    }
    static void ModifyCompilationEnvironment(
        const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("MESH_STAGE"), 2);
    }
};

class FMeshVerticesCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshVerticesCS);
    SHADER_USE_PARAMETER_STRUCT(FMeshVerticesCS, FGlobalShader);
    class FCacheProjection : SHADER_PERMUTATION_BOOL("MESH_CACHE_VERTEX_PROJECTION");
    using FPermutationDomain = TShaderPermutationDomain<FCacheProjection>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, VertexCount)
        SHADER_PARAMETER(uint32, ShDegree)
        SHADER_PARAMETER(uint32, ShCoefficientCount)
        SHADER_PARAMETER(FVector3f, CameraCenter)
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(FVector4f, ProjectionColumn0)
        SHADER_PARAMETER(FVector4f, ProjectionColumn1)
        SHADER_PARAMETER(FVector4f, ProjectionColumn3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShDC)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShRest)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, VertexColours)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float2>, ProjectedVertexOutput)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    { return IsFeatureLevelSupported(P.Platform, ERHIFeatureLevel::SM5); }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& P, FShaderCompilerEnvironment& E)
    { FGlobalShader::ModifyCompilationEnvironment(P, E); E.SetDefine(TEXT("MESH_STAGE"), 0); }
};
class FMeshDownsampleCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshDownsampleCS);
    SHADER_USE_PARAMETER_STRUCT(FMeshDownsampleCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, OutputWidth)
        SHADER_PARAMETER(uint32, OutputHeight)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, HighImage)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, ImageOutput)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    { return IsFeatureLevelSupported(P.Platform, ERHIFeatureLevel::SM5); }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& P, FShaderCompilerEnvironment& E)
    { FGlobalShader::ModifyCompilationEnvironment(P, E); E.SetDefine(TEXT("MESH_STAGE"), 3); }
};
IMPLEMENT_GLOBAL_SHADER(FMeshVerticesCS, "/MeshSuiteNative/MeshSplatting.usf", "PrepareVertices", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FMeshDownsampleCS, "/MeshSuiteNative/MeshSplatting.usf", "DownsampleImage", SF_Compute);

IMPLEMENT_GLOBAL_SHADER(FMeshPrepareCS, "/MeshSuiteNative/MeshSplatting.usf", "PrepareTriangles", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FMeshBlendCS, "/MeshSuiteNative/MeshSplatting.usf", "BlendTriangles", SF_Compute);

namespace
{
struct FMeshWeights
{
    FString ManifestFile;
    TArray<uint8> Positions, Indices, Opacity, ShDC, ShRest;
    TRefCountPtr<FRDGPooledBuffer> GPUPositions,GPUIndices,GPUOpacity,GPUShDC,GPUShRest;
};

FVector4f CompositePixelCPU(const FVector4f* Records, const TArray<uint32>& Order,
                          const FUintVector2 Range, int32 X, int32 Y, FVector3f Background)
{
    FVector3f RGB = FVector3f::ZeroVector;
    float Transmittance = 1;
    for (uint32 Index = Range.X; Index < Range.Y; ++Index)
    {
        const FVector4f* Triangle = Records + Order[Index]*12;
        float Maximum = -FLT_MAX;
        for (int32 Edge = 0; Edge < 3; ++Edge)
            Maximum = FMath::Max(Maximum, Triangle[Edge].X*X + Triangle[Edge].Y*Y + Triangle[Edge].Z);
        if (Maximum > 0) continue;
        const float Coverage = FMath::Max(0.0f, FMath::Pow(Maximum*Triangle[4].Y, Triangle[3].W));
        const float Alpha = FMath::Min(0.999f, Triangle[4].X*Coverage);
        if (Alpha < 1.0f/255.0f) continue;
        const float Remaining = Transmittance*(1-Alpha);
        if (Remaining < 0.0001f) break;
        const FVector2f V0(Triangle[7].X-Triangle[6].X, Triangle[7].Y-Triangle[6].Y);
        const FVector2f V1(Triangle[8].X-Triangle[6].X, Triangle[8].Y-Triangle[6].Y);
        const FVector2f V2(X-Triangle[6].X, Y-Triangle[6].Y);
        const float InvDen = 1.0f/(V0.X*V1.Y-V1.X*V0.Y);
        const float B0 = (V2.X*V1.Y-V1.X*V2.Y)*InvDen;
        const float B1 = (-V2.X*V0.Y+V0.X*V2.Y)*InvDen;
        FVector3f Colour = FVector3f::ZeroVector;
        for (int32 Channel = 0; Channel < 3; ++Channel)
            Colour[Channel] = (1-B0-B1)*Triangle[9][Channel]+B0*Triangle[10][Channel]+B1*Triangle[11][Channel];
        RGB += Colour*Alpha*Transmittance;
        Transmittance = Remaining;
    }
    RGB += Background*Transmittance;
    return FVector4f(RGB.X, RGB.Y, RGB.Z, 1-Transmittance);
}
}

UMeshSuiteMeshCommandlet::UMeshSuiteMeshCommandlet()
{
    IsClient = false;
    IsServer = false;
    IsEditor = true;
    LogToConsole = true;
    ShowErrorCount = true;
}

#include "MeshSuiteMeshGpuSort.inl"
#include "MeshSuiteMeshTerminalSolid.inl"
#include "MeshSuiteMeshContinuous.inl"

static int32 RenderMeshView(const FString& Input, const FString& Output, FMeshWeights& Weights)
{
    if (FPaths::DirectoryExists(Output))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Output already exists: %s"), *Output);
        return 1;
    }
    TSharedPtr<FJsonObject> Reference, Manifest;
    if (!ReadJson(FPaths::Combine(Input, TEXT("reference.json")), Reference)) return 1;
    FString ManifestFile = FPaths::Combine(Input, Reference->GetStringField(TEXT("model")));
    FPaths::CollapseRelativeDirectories(ManifestFile);
    if (!ReadJson(ManifestFile, Manifest)) return 1;
    const auto Rendering = Manifest->GetObjectField(TEXT("rendering"));
    const int32 Count = Reference->GetIntegerField(TEXT("triangle_count"));
    const int32 OutputWidth = Reference->GetIntegerField(TEXT("width"));
    const int32 OutputHeight = Reference->GetIntegerField(TEXT("height"));
    const auto Runtime = Reference->GetObjectField(TEXT("native_runtime"));
    const int32 Scaling = Runtime->GetIntegerField(TEXT("render_scaling"));
    const int32 Width = OutputWidth*4;
    const float Sigma = Runtime->GetNumberField(TEXT("sigma"));
    const int32 Vertices = Rendering->GetIntegerField(TEXT("source_vertex_count"));
    const int32 Height = OutputHeight*4;
    const int32 Degree = Reference->GetIntegerField(TEXT("active_sh_degree"));
    const auto RestShape = Manifest->GetObjectField(TEXT("buffers"))->GetObjectField(TEXT("sh_rest"))->GetArrayField(TEXT("shape"));
    if (RestShape.Num() != 3)
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("sh_rest shape must be [triangles, coefficients, 3]"));
        return 1;
    }
    const int32 Coefficients = int32(RestShape[1]->AsNumber()) + 1;
    if (Reference->GetStringField(TEXT("method")) != TEXT("mesh-splatting") ||
        Manifest->GetStringField(TEXT("method")) != TEXT("mesh-splatting") ||
        Count <= 0 || Count > MAX_int32/192 || Vertices <= 0 || Scaling != 4 ||
        Width != Runtime->GetIntegerField(TEXT("high_resolution_width")) ||
        Height != Runtime->GetIntegerField(TEXT("high_resolution_height")) ||
        !FMath::IsFinite(Sigma) || Sigma <= 0 ||
        !FMath::IsNearlyEqual(double(Sigma), Rendering->GetNumberField(TEXT("sigma")), 1e-9) || Width <= 0 || Height <= 0 ||
        int64(Width) * Height > MAX_int32 / 16 || Degree < 0 || Degree > 3 ||
        Coefficients < (Degree + 1) * (Degree + 1) ||
        Rendering->GetIntegerField(TEXT("primitive_count")) != Count ||
        Manifest->GetObjectField(TEXT("source"))->GetStringField(TEXT("checkpoint_sha256")) !=
            Reference->GetStringField(TEXT("checkpoint_sha256")))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Inconsistent or unsupported reference/weight metadata"));
        return 1;
    }
    FVector4f ViewColumns[4], ProjectionColumns[4];
    FVector3f CameraCenter = FVector3f::ZeroVector;
    FVector3f Background = FVector3f::ZeroVector;
    if (!ReadColumns(Reference, TEXT("world_view_transform"), ViewColumns) ||
        !ReadColumns(Reference, TEXT("full_proj_transform"), ProjectionColumns) ||
        !ReadVector(Reference, TEXT("camera_center"), CameraCenter) ||
        !ReadVector(Reference, TEXT("background_rgb"), Background))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid camera or background"));
        return 1;
    }
    const double Started = FPlatformTime::Seconds();
    const FString ModelRoot = FPaths::GetPath(ManifestFile);
    if (Weights.ManifestFile != ManifestFile)
    {
        FMeshWeights Loaded;
        if (!ReadFloatBuffer(ModelRoot, Manifest, TEXT("positions"), int64(Vertices)*3, Loaded.Positions) ||
            !ReadFloatBuffer(ModelRoot, Manifest, TEXT("triangle_opacity"), Count, Loaded.Opacity) ||
            !ReadFloatBuffer(ModelRoot, Manifest, TEXT("sh_dc"), int64(Vertices)*3, Loaded.ShDC) ||
            !ReadFloatBuffer(ModelRoot, Manifest, TEXT("sh_rest"), int64(Vertices)*(Coefficients-1)*3, Loaded.ShRest))
            return 1;
        const auto IndexInfo = Manifest->GetObjectField(TEXT("buffers"))->GetObjectField(TEXT("indices"));
        if (IndexInfo->GetStringField(TEXT("dtype")) != TEXT("int32") ||
            !FFileHelper::LoadFileToArray(Loaded.Indices, *FPaths::Combine(ModelRoot, IndexInfo->GetStringField(TEXT("file")))) ||
            Loaded.Indices.Num() != int64(Count)*12) return 1;
        const int32* IndexValues = reinterpret_cast<const int32*>(Loaded.Indices.GetData());
        for (int64 I = 0; I < int64(Count)*3; ++I)
            if (IndexValues[I] < 0 || IndexValues[I] >= Vertices) return 1;
        Loaded.ManifestFile = ManifestFile;
        Weights = MoveTemp(Loaded);
        if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Loaded shared weights from %s"), *ManifestFile);
    }
    auto& Positions = Weights.Positions;
    auto& Opacity = Weights.Opacity;
    auto& Indices = Weights.Indices;
    auto& ShDC = Weights.ShDC;
    auto& ShRest = Weights.ShRest;
    if (GNativeMeshCentroid4x && (Sigma > 1e-3f || Runtime->GetNumberField(TEXT("opacity_floor")) < 0.999))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Centroid-depth rasterization requires terminal-solid MeshSplatting weights"));
        return 1;
    }
    if (GNativeMeshTerminalSolid)
        return RenderOpaqueSHView(Output, Reference, Count, OutputWidth, OutputHeight,
            Degree, Coefficients, CameraCenter, ProjectionColumns, Background, Weights, EOpaqueSHGeometry::Mesh,
            [&](FRDGBuilder& Graph, FMeshTerminalSolidVS::FParameters& V)
            {
                V.Indices = ResidentFloats(Graph, TEXT("MeshIndices"), Weights.Indices, Weights.GPUIndices);
            }, GNativeMeshCentroid4x);
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Preparing %d triangles on the UE GPU (%dx%d, SH degree %d)"),
        Count, Width, Height, Degree);

    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display,
        TEXT("Native Mesh settings: 4x supersampling, sigma=%.9g, alpha cap=0.999, per-vertex SH, screen-space colour interpolation"), Sigma);
    if (GNativeGpuSort)
        return RenderMeshGpuView(Output, Reference, Count, Vertices, OutputWidth, OutputHeight, Sigma,
            Degree, Coefficients, CameraCenter, ViewColumns, ProjectionColumns, Background, Weights);

    TArray<uint8> Prepared;
    bool PreparedOK = false;
    BeginNativeFrame();
    ENQUEUE_RENDER_COMMAND(MeshSuitePrepare)(
        [&](FRHICommandListImmediate& Commands)
        {
            FRDGBuilder Graph(Commands);
            FNativeGpuTimer GpuTimer(Graph);
            auto PositionSRV = UploadFloats(Graph, TEXT("MeshPositions"), Positions);
            auto VertexBuffer = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16, Vertices), TEXT("MeshVertexColours"));
            auto* VertexParams = Graph.AllocParameters<FMeshVerticesCS::FParameters>();
            VertexParams->VertexCount = Vertices;
            VertexParams->ShDegree = Degree;
            VertexParams->ShCoefficientCount = Coefficients;
            VertexParams->CameraCenter = CameraCenter;
            VertexParams->Positions = PositionSRV;
            VertexParams->ShDC = UploadFloats(Graph, TEXT("MeshShDC"), ShDC);
            VertexParams->ShRest = UploadFloats(Graph, TEXT("MeshShRest"), ShRest);
            VertexParams->VertexColours = Graph.CreateUAV(VertexBuffer);
            const FMeshVerticesCS::FPermutationDomain VertexPermutation;
            TShaderMapRef<FMeshVerticesCS> VertexShader(GetGlobalShaderMap(GMaxRHIFeatureLevel), VertexPermutation);
            const int32 VertexGroups = FMath::DivideAndRoundUp(Vertices, 64);
            FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshVertices"), VertexShader, VertexParams,
                FIntVector(FMath::Min(65535, VertexGroups), FMath::DivideAndRoundUp(VertexGroups, 65535), 1));
            auto* Parameters = Graph.AllocParameters<FMeshPrepareCS::FParameters>();
            Parameters->TriangleCount = Count;
            Parameters->Width = Width;
            Parameters->Height = Height;
            Parameters->ViewColumn0 = ViewColumns[0];
            Parameters->ViewColumn1 = ViewColumns[1];
            Parameters->ViewColumn2 = ViewColumns[2];
            Parameters->ProjectionColumn0 = ProjectionColumns[0];
            Parameters->ProjectionColumn1 = ProjectionColumns[1];
            Parameters->ProjectionColumn3 = ProjectionColumns[3];
            Parameters->Positions = PositionSRV;
            auto IndexBuffer = CreateStructuredBuffer(Graph, TEXT("MeshIndices"), 4, Count*3, Indices.GetData(), Indices.Num());
            Parameters->Indices = Graph.CreateSRV(IndexBuffer);
            Parameters->TriangleOpacity = UploadFloats(Graph, TEXT("MeshOpacity"), Opacity);
            Parameters->Sigma = Sigma;
            Parameters->VertexColours = Graph.CreateUAV(VertexBuffer);
            auto Buffer = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(192, Count), TEXT("MeshSuitePrepared"));
            Parameters->PreparedOutput = Graph.CreateUAV(Buffer);
            const FMeshPrepareCS::FPermutationDomain PreparePermutation;
            TShaderMapRef<FMeshPrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel), PreparePermutation);
            FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshSuitePrepare"), Shader,
                Parameters, FIntVector(FMath::Min(65535, FMath::DivideAndRoundUp(Count, 64)),
                    FMath::DivideAndRoundUp(FMath::DivideAndRoundUp(Count, 64), 65535), 1));
            GpuTimer.End(Graph);
            PreparedOK = ReadbackBuffer(Commands, Graph, Buffer, Count*192, Prepared);
            GpuTimer.Resolve(Commands);
        });
    FlushRenderingCommands();
    if (!PreparedOK) return 1;
    const double PreprocessFinished = FPlatformTime::Seconds();
    BeginNativeSort();

    const int32 GridX = FMath::DivideAndRoundUp(Width, 16);
    const int32 GridY = FMath::DivideAndRoundUp(Height, 16);
    const FVector4f* Records = reinterpret_cast<const FVector4f*>(Prepared.GetData());
    TArray<FTileEntry> Entries;
    int32 Visible = 0;
    int64 EntryCount = 0;
    for (int32 Triangle = 0; Triangle < Count; ++Triangle)
    {
        const FVector4f& Properties = Records[Triangle*12 + 4];
        if (Properties.W == 0) continue;
        const FVector4f& Edge0 = Records[Triangle*12];
        const FVector4f& Edge1 = Records[Triangle*12+1];
        const FVector4f& Edge2 = Records[Triangle*12+2];
        if ((Edge0.X == 0 && Edge0.Y == 0) ||
            (Edge1.X == 0 && Edge1.Y == 0) ||
            (Edge2.X == 0 && Edge2.Y == 0))
        {
            UE_LOG(LogMeshSuiteNative, Error,
                TEXT("Prepared triangle %d has an unwritten edge; stopping before blending"), Triangle);
            return 1;
        }
        const FVector4f& Rect = Records[Triangle*12 + 5];
        if (!FMath::IsFinite(Properties.Z) || Properties.Z <= 0 ||
            Rect.ContainsNaN() || Rect.X < 0 || Rect.Y < 0 ||
            Rect.Z > GridX || Rect.W > GridY || Rect.Z <= Rect.X || Rect.W <= Rect.Y)
        {
            UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid prepared triangle: %d"), Triangle);
            return 1;
        }
        EntryCount += int64(Rect.Z - Rect.X) * int64(Rect.W - Rect.Y);
        ++Visible;
    }
    if (EntryCount > MAX_int32 / int64(sizeof(FTileEntry)))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Tile list exceeds this single-view prototype's array limit"));
        return 1;
    }
    Entries.Reserve(EntryCount);
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Sorting %lld tile entries from %d visible triangles on CPU"), EntryCount, Visible);
    for (int32 Triangle = 0; Triangle < Count; ++Triangle)
    {
        if (Records[Triangle*12 + 4].W == 0) continue;
        const FVector4f& Rect = Records[Triangle*12 + 5];
        uint32 DepthBits;
        FMemory::Memcpy(&DepthBits, &Records[Triangle*12 + 4].Z, sizeof(uint32));
        for (int32 Y = int32(Rect.Y); Y < int32(Rect.W); ++Y)
            for (int32 X = int32(Rect.X); X < int32(Rect.Z); ++X)
                Entries.Add({(uint64(Y*GridX + X) << 32) | DepthBits, uint32(Triangle)});
    }
    // CUDA CUB radix sort is stable. The triangle ID resolves equal depth keys
    // in the original primitive order used by duplicateWithKeys().
    Algo::Sort(Entries, [](const FTileEntry& A, const FTileEntry& B)
    {
        return A.Key < B.Key || (A.Key == B.Key && A.Triangle < B.Triangle);
    });
    TArray<uint32> Order;
    Order.SetNumUninitialized(FMath::Max(1, Entries.Num()));
    if (Entries.IsEmpty()) Order[0] = 0;
    TArray<FUintVector2> Ranges;
    Ranges.Init(FUintVector2(0, 0), GridX*GridY);
    for (int32 Index = 0; Index < Entries.Num(); ++Index)
    {
        const uint32 Tile = Entries[Index].Key >> 32;
        Order[Index] = Entries[Index].Triangle;
        if (Index == 0 || (Entries[Index-1].Key >> 32) != Tile) Ranges[Tile].X = Index;
        if (Index+1 == Entries.Num() || (Entries[Index+1].Key >> 32) != Tile) Ranges[Tile].Y = Index+1;
    }
    Entries.Empty();
    TArray<TSharedPtr<FJsonValue>> Probes;
    for (int32 Row = 1; !GNativeBenchmark && Row <= 3; ++Row)
    {
        for (int32 Column = 1; Column <= 3; ++Column)
        {
            const int32 X = OutputWidth*Column/4, Y = OutputHeight*Row/4;
            const FUintVector2 Range = Ranges[(Y*4/16)*GridX + X*4/16];
            FVector4f Expected(0, 0, 0, 0);
            for (int32 DY = 0; DY < 4; ++DY)
                for (int32 DX = 0; DX < 4; ++DX)
                {
                    const int32 HX = X*4+DX, HY = Y*4+DY;
                    Expected += CompositePixelCPU(Records, Order, Ranges[(HY/16)*GridX+HX/16], HX, HY, Background);
                }
            Expected /= 16.0f;
            auto Probe = MakeShared<FJsonObject>();
            Probe->SetNumberField(TEXT("x"), X);
            Probe->SetNumberField(TEXT("y"), Y);
            Probe->SetNumberField(TEXT("range_start"), Range.X);
            Probe->SetNumberField(TEXT("range_end"), Range.Y);
            TArray<TSharedPtr<FJsonValue>> RGBA;
            for (int32 Channel = 0; Channel < 4; ++Channel)
                RGBA.Add(MakeShared<FJsonValueNumber>(Expected[Channel]));
            Probe->SetArrayField(TEXT("cpu_rgba"), RGBA);
            Probes.Add(MakeShared<FJsonValueObject>(Probe));
            if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("CPU probe (%d,%d): candidates=%u RGBA=(%.6f,%.6f,%.6f,%.6f)"),
                X, Y, Range.Y-Range.X, Expected.X, Expected.Y, Expected.Z, Expected.W);
        }
    }
    EndNativeSort();
    const double SortFinished = FPlatformTime::Seconds();
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Blending the image on the UE GPU"));
    TArray<uint8> Image;
    TArray<uint8> Diagnostics;
    bool ImageOK = false;
    ENQUEUE_RENDER_COMMAND(MeshSuiteBlend)(
        [&](FRHICommandListImmediate& Commands)
        {
            FRDGBuilder Graph(Commands);
            FNativeGpuTimer GpuTimer(Graph);
            auto* Parameters = Graph.AllocParameters<FMeshBlendCS::FParameters>();
            Parameters->Width = Width;
            Parameters->Height = Height;
            Parameters->BackgroundRGB = Background;
            auto PreparedBuffer = CreateStructuredBuffer(Graph, TEXT("MeshSuitePreparedInput"),
                192, Count, Prepared.GetData(), Prepared.Num());
            Parameters->PreparedInput = Graph.CreateSRV(PreparedBuffer);
            auto OrderBuffer = CreateStructuredBuffer(Graph, TEXT("MeshSuiteOrder"),
                sizeof(uint32), Order.Num(), Order.GetData(), Order.Num()*sizeof(uint32));
            Parameters->TriangleOrder = Graph.CreateSRV(OrderBuffer);
            auto RangesBuffer = CreateStructuredBuffer(Graph, TEXT("MeshSuiteRanges"),
                sizeof(FUintVector2), Ranges.Num(), Ranges.GetData(), Ranges.Num()*sizeof(FUintVector2));
            Parameters->TileRanges = Graph.CreateSRV(RangesBuffer);
            auto ImageBuffer = Graph.CreateBuffer(
                FRDGBufferDesc::CreateStructuredDesc(sizeof(FVector4f), Width*Height), TEXT("MeshSuiteImage"));
            Parameters->ImageOutput = Graph.CreateUAV(ImageBuffer);
            auto DiagnosticBuffer = Graph.CreateBuffer(
                FRDGBufferDesc::CreateStructuredDesc(sizeof(FVector4f), GridX*GridY*4), TEXT("MeshSuiteBlendDiagnostics"));
            Parameters->BlendDiagnostics = Graph.CreateUAV(DiagnosticBuffer);
            FRHIGPUBufferReadback DiagnosticReadback(TEXT("MeshSuiteDiagnosticReadback"));
            const FMeshBlendCS::FPermutationDomain BlendPermutation;
            TShaderMapRef<FMeshBlendCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel), BlendPermutation);
            FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshSuiteBlend"), Shader,
                Parameters, FIntVector(GridX, GridY, 1));
            if (!GNativeBenchmark) AddEnqueueCopyPass(Graph, &DiagnosticReadback, DiagnosticBuffer, GridX*GridY*64);
            auto LowImage = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16, OutputWidth*OutputHeight), TEXT("MeshDownsampled"));
            auto* DownParams = Graph.AllocParameters<FMeshDownsampleCS::FParameters>();
            DownParams->Width = Width;
            DownParams->OutputWidth = OutputWidth;
            DownParams->OutputHeight = OutputHeight;
            DownParams->HighImage = Graph.CreateSRV(ImageBuffer);
            DownParams->ImageOutput = Graph.CreateUAV(LowImage);
            TShaderMapRef<FMeshDownsampleCS> DownShader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshAreaDownsample"), DownShader, DownParams,
                FIntVector(FMath::DivideAndRoundUp(OutputWidth, 8), FMath::DivideAndRoundUp(OutputHeight, 8), 1));
            GpuTimer.End(Graph);
            ImageOK = ReadbackBuffer(Commands, Graph, LowImage, OutputWidth*OutputHeight*16, Image);
            GpuTimer.Resolve(Commands);
            if (!GNativeBenchmark && ImageOK && DiagnosticReadback.IsReady())
            {
                const uint32 Bytes = GridX*GridY*64;
                void* Memory = DiagnosticReadback.Lock(Bytes);
                if (Memory)
                {
                    Diagnostics.SetNumUninitialized(Bytes);
                    FMemory::Memcpy(Diagnostics.GetData(), Memory, Bytes);
                    DiagnosticReadback.Unlock();
                }
            }
        });
    FlushRenderingCommands();
    if (!ImageOK) return 1;
    const FVector4f* ImagePixels = reinterpret_cast<const FVector4f*>(Image.GetData());
    for (auto& ProbeValue : Probes)
    {
        auto Probe = ProbeValue->AsObject();
        const int32 X = Probe->GetIntegerField(TEXT("x")), Y = Probe->GetIntegerField(TEXT("y"));
        TArray<TSharedPtr<FJsonValue>> RGBA;
        for (int32 Channel = 0; Channel < 4; ++Channel)
            RGBA.Add(MakeShared<FJsonValueNumber>(ImagePixels[Y*OutputWidth+X][Channel]));
        Probe->SetArrayField(TEXT("gpu_rgba"), RGBA);
    }
    const double Finished = FPlatformTime::Seconds();
    EndNativeFrame();
    if (GNativeBenchmark && !GSaveBenchmarkImage) return 0;
    if (!IFileManager::Get().MakeDirectory(*Output, true) ||
        !FFileHelper::SaveArrayToFile(Image, *FPaths::Combine(Output, TEXT("ue_rgba.f32"))))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Could not save the raw UE image to %s"), *Output);
        return 1;
    }
    auto Report = MakeShared<FJsonObject>();
    Report->SetArrayField(TEXT("pixel_probes"), Probes);
    if (!Diagnostics.IsEmpty())
    {
        if (!FFileHelper::SaveArrayToFile(Diagnostics, *FPaths::Combine(Output, TEXT("blend_diagnostics.f32")))) return 1;
        const int32 Tile = (Height/2/16)*GridX + Width/2/16;
        const FVector4f* Values = reinterpret_cast<const FVector4f*>(Diagnostics.GetData()) + Tile*4;
        if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display,
            TEXT("GPU centre tile: dimensions=(%.0f,%.0f) range=(%.0f,%.0f) firstID=%.0f opacity=%.6f phi=%.6f sigma=%.6f"),
            Values[0].X, Values[0].Y, Values[0].Z, Values[0].W,
            Values[1].X, Values[1].Y, Values[1].Z, Values[1].W);
    }
    Report->SetStringField(TEXT("status"), TEXT("rendered_requires_reference_comparison"));
    Report->SetStringField(TEXT("method"), TEXT("mesh-splatting"));
    Report->SetStringField(TEXT("view"), Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"), Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetNumberField(TEXT("width"), OutputWidth);
    Report->SetNumberField(TEXT("render_scaling"), 4);
    Report->SetNumberField(TEXT("sigma"), Sigma);
    Report->SetNumberField(TEXT("high_resolution_width"), Width);
    Report->SetNumberField(TEXT("high_resolution_height"), Height);
    Report->SetStringField(TEXT("downsample"), TEXT("4x4 area average"));
    Report->SetNumberField(TEXT("height"), OutputHeight);
    Report->SetNumberField(TEXT("triangle_count"), Count);
    Report->SetNumberField(TEXT("vertex_count"), Vertices);
    Report->SetNumberField(TEXT("opacity_floor"), Runtime->GetNumberField(TEXT("opacity_floor")));
    Report->SetNumberField(TEXT("alpha_upper_bound"), 0.999);
    Report->SetStringField(TEXT("colour"), TEXT("per-vertex full SH, screen-space barycentric interpolation"));
    Report->SetNumberField(TEXT("visible_triangles"), Visible);
    Report->SetNumberField(TEXT("tile_entries"), EntryCount);
    Report->SetStringField(TEXT("preprocessing"), TEXT("UE compute shader"));
    Report->SetStringField(TEXT("sorting"), TEXT("CPU tile ID, float32 depth bits, primitive ID"));
    Report->SetStringField(TEXT("compositing"), TEXT("UE compute shader, front-to-back"));
    Report->SetStringField(TEXT("output_layout"), TEXT("little-endian float32 HWC RGBA, native image code values"));
    Report->SetNumberField(TEXT("load_preprocess_readback_seconds"), PreprocessFinished-Started);
    Report->SetNumberField(TEXT("cpu_sort_seconds"), SortFinished-PreprocessFinished);
    Report->SetNumberField(TEXT("upload_blend_readback_seconds"), Finished-SortFinished);
    FString ReportText;
    FJsonSerializer::Serialize(Report, TJsonWriterFactory<>::Create(&ReportText));
    if (!FFileHelper::SaveStringToFile(ReportText, *FPaths::Combine(Output, TEXT("render_result.json")),
        FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) return 1;
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Saved raw UE output to %s"), *Output);
    return 0;
}

int32 UMeshSuiteMeshCommandlet::Main(const FString& Params)
{
    FString Input, Output;
    if (!FParse::Value(*Params, TEXT("Input="), Input) ||
        !FParse::Value(*Params, TEXT("Output="), Output))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Required arguments: -Input=<reference directory> -Output=<new directory>"));
        return 1;
    }
    Input = FPaths::ConvertRelativePathToFull(Input);
    Output = FPaths::ConvertRelativePathToFull(Output);
    FMeshWeights Weights;
    if (FParse::Param(*Params, TEXT("Benchmark")))
        return RunNativeBenchmark(Params, Input, Output,
            [&](const FString& ViewInput, const FString& ViewOutput) { return RenderMeshView(ViewInput, ViewOutput, Weights); });
    if (!FParse::Param(*Params, TEXT("Batch")))
        return RenderMeshView(Input, Output, Weights);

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
        const int32 Result = RenderMeshView(
            FPaths::Combine(Input, Directory), FPaths::Combine(Output, Directory), Weights);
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
