#include "MeshSuiteD2TSCommandlet.h"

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
#include "MeshSuiteOpaqueSH.h"


using namespace MeshSuiteNative;

class FD2TSPrepareCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FD2TSPrepareCS);
    SHADER_USE_PARAMETER_STRUCT(FD2TSPrepareCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, TriangleCount)
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(uint32, ShDegree)
        SHADER_PARAMETER(uint32, ShCoefficientCount)
        SHADER_PARAMETER(FVector3f, CameraCenter)
        SHADER_PARAMETER(FVector4f, ViewColumn0)
        SHADER_PARAMETER(FVector4f, ViewColumn1)
        SHADER_PARAMETER(FVector4f, ViewColumn2)
        SHADER_PARAMETER(FVector4f, ProjectionColumn0)
        SHADER_PARAMETER(FVector4f, ProjectionColumn1)
        SHADER_PARAMETER(FVector4f, ProjectionColumn2)
        SHADER_PARAMETER(FVector4f, ProjectionColumn3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, OpacityLogits)
        SHADER_PARAMETER(float, Gamma)
        SHADER_PARAMETER(float, VertexRescale)
        SHADER_PARAMETER(float, OpacityFloor)
        SHADER_PARAMETER(float, SteThreshold)
        SHADER_PARAMETER(uint32, BackCulling)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShDC)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShRest)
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
        Environment.SetDefine(TEXT("PREPROCESS"), 1);
    }
};

class FD2TSBlendCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FD2TSBlendCS);
    SHADER_USE_PARAMETER_STRUCT(FD2TSBlendCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(float, TanFovX)
        SHADER_PARAMETER(float, TanFovY)
        SHADER_PARAMETER(FVector3f, BackgroundRGB)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<PreparedTriangle>, PreparedInput)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, TriangleOrder)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint2>, TileRanges)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, ImageOutput)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, BlendDiagnostics)
    END_SHADER_PARAMETER_STRUCT()

    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
    static void ModifyCompilationEnvironment(
        const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("PREPROCESS"), 0);
    }
};

IMPLEMENT_GLOBAL_SHADER(FD2TSPrepareCS, "/MeshSuiteNative/D2TS.usf", "PrepareTriangles", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FD2TSBlendCS, "/MeshSuiteNative/D2TS.usf", "BlendTriangles", SF_Compute);

namespace
{
struct FD2TSWeights
{
    FString ManifestFile;
    TArray<uint8> Positions, Opacity, ShDC, ShRest;
    TRefCountPtr<FRDGPooledBuffer> GPUPositions,GPUOpacity,GPUShDC,GPUShRest;
};

FVector4f CompositePixelCPU(const FVector4f* Records, const TArray<uint32>& Order,
    const FUintVector2 Range, int32 X, int32 Y, FVector3f Background, int32 Width, int32 Height, float TanX, float TanY)
{
    FVector3f RGB=FVector3f::ZeroVector;
    const FVector3f Ray(TanX*(2.0f*X-Width+1.0f)/Width, TanY*(2.0f*Y-Height+1.0f)/Height, 1);
    float T=1;
    for (uint32 I=Range.X; I<Range.Y; ++I)
    {
        const FVector4f* R=Records+Order[I]*6;
        const FVector3f V0(R[0].X,R[0].Y,R[0].Z), V1(R[1].X,R[1].Y,R[1].Z), V2(R[2].X,R[2].Y,R[2].Z);
        const FVector3f N=FVector3f::CrossProduct(V1-V0,V2-V0);
        const float Den=FVector3f::DotProduct(Ray,N);
        if (FMath::Abs(Den)<1e-8f) continue;
        const float Depth=FVector3f::DotProduct(V0,N)/Den;
        if (Depth<0) continue;
        const FVector3f P=Depth*Ray, P0=V0-P, P1=V1-P, P2=V2-P;
        const float InvN=1.0f/N.SizeSquared();
        const float A0=FVector3f::DotProduct(FVector3f::CrossProduct(P1,P2),N)*InvN;
        const float A1=FVector3f::DotProduct(FVector3f::CrossProduct(P2,P0),N)*InvN;
        const float Ecc=1.0f-3.0f*FMath::Min(A0,FMath::Min(A1,1.0f-A0-A1));
        if (Ecc<0 || Ecc>10) continue;
        const float G=FMath::Exp(-0.5f*FMath::Pow(Ecc,2.0f*R[3].W));
        if (G<1.0f/255.0f) continue;
        const float Alpha=FMath::Min(0.99f,R[4].X*G);
        RGB+=FVector3f(R[3].X,R[3].Y,R[3].Z)*(Alpha*T);
        T*=1-Alpha;
        if (T<=1e-4f) break;
    }
    RGB+=Background*T;
    return FVector4f(RGB.X,RGB.Y,RGB.Z,1-T);
}
}

UMeshSuiteD2TSCommandlet::UMeshSuiteD2TSCommandlet()
{
    IsClient = false;
    IsServer = false;
    IsEditor = true;
    LogToConsole = true;
    ShowErrorCount = true;
}

#include "MeshSuiteD2TSGpuSort.inl"
#include "MeshSuiteContinuousTriangle.h"

namespace
{
struct FD2TSViewSettings
{
    float Gamma, Rescale, Floor, Threshold, TanX, TanY;
    bool bBackCulling;
};

bool ReadD2TSViewSettings(const TSharedPtr<FJsonObject>& Reference, int32 Count, FD2TSViewSettings& Settings)
{
    const TSharedPtr<FJsonObject>* Runtime = nullptr;
    if (!Reference->TryGetObjectField(TEXT("native_runtime"), Runtime) ||
        (*Runtime)->GetIntegerField(TEXT("sort_level")) != 0 ||
        (*Runtime)->GetBoolField(TEXT("vertex_color")) ||
        (*Runtime)->GetIntegerField(TEXT("primitive_count")) != Count)
        return false;
    const auto& Json = **Runtime;
    const auto Threshold = Json.TryGetField(TEXT("ste_threshold"));
    Settings = {float(Json.GetNumberField(TEXT("gamma"))), float(Json.GetNumberField(TEXT("gamma_vertex_rescale"))),
        float(Json.GetNumberField(TEXT("opacity_floor"))),
        Threshold.IsValid() && Threshold->Type != EJson::Null ? float(Threshold->AsNumber()) : -1.0f,
        float(Json.GetNumberField(TEXT("tan_fovx"))), float(Json.GetNumberField(TEXT("tan_fovy"))),
        Json.GetBoolField(TEXT("back_culling"))};
    return FMath::IsFinite(Settings.Gamma) && Settings.Gamma > 0 &&
        FMath::IsFinite(Settings.Rescale) && Settings.Rescale > 0 &&
        FMath::IsFinite(Settings.Floor) && Settings.Floor >= 0 && Settings.Floor <= 1 &&
        FMath::IsFinite(Settings.TanX) && Settings.TanX > 0 &&
        FMath::IsFinite(Settings.TanY) && Settings.TanY > 0;
}

bool LoadD2TSWeights(const FString& ManifestFile, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Coefficients, FD2TSWeights& Weights)
{
    if (Weights.ManifestFile == ManifestFile)
        return true;
    const FString ModelRoot = FPaths::GetPath(ManifestFile);
    FD2TSWeights Loaded;
    if (!ReadFloatBuffer(ModelRoot, Manifest, TEXT("positions"), int64(Count)*9, Loaded.Positions) ||
        !ReadFloatBuffer(ModelRoot, Manifest, TEXT("opacity_logits"), Count, Loaded.Opacity) ||
        !ReadFloatBuffer(ModelRoot, Manifest, TEXT("sh_dc"), int64(Count)*3, Loaded.ShDC) ||
        !ReadFloatBuffer(ModelRoot, Manifest, TEXT("sh_rest"), int64(Count)*(Coefficients-1)*3, Loaded.ShRest))
        return false;
    Loaded.ManifestFile = ManifestFile;
    Weights = MoveTemp(Loaded);
    return true;
}
}

bool LoadContinuousD2TS(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Degree, int32 Coefficients,
    const TArray<TSharedPtr<FJsonObject>>& References, FContinuousSplatDraw& Draw)
{
    if (Count > MAX_int32 / 96 || int64(Count)*(Coefficients-1)*3 > MAX_int32 / int32(sizeof(float)))
        return false;
    TArray<FD2TSViewSettings> Views;
    for (const auto& Reference : References)
        if (!ReadD2TSViewSettings(Reference, Count, Views.AddDefaulted_GetRef()))
            return false;
    auto Weights = MakeShared<FD2TSWeights, ESPMode::ThreadSafe>();
    if (!LoadD2TSWeights(ManifestPath, Manifest, Count, Coefficients, *Weights))
        return false;
    Draw = [Weights, Views = MoveTemp(Views), Count, Degree, Coefficients](
        FRHICommandListImmediate& Commands, int32 ViewIndex, FIntPoint Size, const FVector3f& Camera,
        const FVector4f* View, const FVector4f* Projection, const FVector3f& Background,
        TRefCountPtr<FRDGPooledBuffer>& Output)
    {
        const auto& Settings = Views[ViewIndex];
        TRefCountPtr<FRDGPooledBuffer> Prepared, Offsets;
        TArray<uint8> Totals;
        {
            FRDGBuilder Graph(Commands);
            const auto Meta = AddD2TSGpuPrepare(Graph, Count, Size.X, Size.Y, Degree, Coefficients, Camera,
                View, Projection, *Weights, Settings.Gamma, Settings.Rescale, Settings.Floor,
                Settings.Threshold, Settings.bBackCulling, Prepared, Offsets);
            if (!ReadbackBuffer(Commands, Graph, Meta, 16, Totals))
                return false;
        }
        const auto* Meta = reinterpret_cast<const uint32*>(Totals.GetData());
        if (Meta[2] != 0 || Meta[0] > uint32(MAX_int32/16))
        {
            UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid 2DTS GPU tile totals: %u, flags %u"), Meta[0], Meta[2]);
            return false;
        }
        FRDGBuilder Graph(Commands);
        const auto Image = AddD2TSGpuDraw(Graph, Count, Size.X, Size.Y, Meta[0], Background,
            Settings.TanX, Settings.TanY, Prepared, Offsets);
        Graph.QueueBufferExtraction(Image, &Output);
        Graph.Execute();
        return Output.IsValid();
    };
    return true;
}

static int32 RenderD2TSView(const FString& Input, const FString& Output, FD2TSWeights& Weights)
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
    const int32 Width = Reference->GetIntegerField(TEXT("width"));
    const int32 Height = Reference->GetIntegerField(TEXT("height"));
    const int32 Degree = Reference->GetIntegerField(TEXT("active_sh_degree"));
    FD2TSViewSettings Settings;
    if (!ReadD2TSViewSettings(Reference, Count, Settings))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid 2DTS runtime settings"));
        return 1;
    }
    const auto [Gamma, Rescale, Floor, Threshold, TanX, TanY, BackCulling] = Settings;
    const auto RestShape = Manifest->GetObjectField(TEXT("buffers"))->GetObjectField(TEXT("sh_rest"))->GetArrayField(TEXT("shape"));
    if (RestShape.Num() != 3)
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("sh_rest shape must be [triangles, coefficients, 3]"));
        return 1;
    }
    const int32 Coefficients = int32(RestShape[1]->AsNumber()) + 1;
    if (Reference->GetStringField(TEXT("method")) != TEXT("2dts") ||
        Manifest->GetStringField(TEXT("method")) != TEXT("2dts") ||
        Count <= 0 || Count > MAX_int32 / 96 || Width <= 0 || Height <= 0 ||
        int64(Width) * Height > MAX_int32 / 16 || Degree < 0 || Degree > 3 ||
        Coefficients < (Degree + 1) * (Degree + 1) ||
        int64(Count) * (Coefficients - 1) * 3 > MAX_int32 / int32(sizeof(float)) ||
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
        !ReadColumns(Reference, TEXT("projection_matrix"), ProjectionColumns) ||
        !ReadVector(Reference, TEXT("camera_center"), CameraCenter) ||
        !ReadVector(Reference, TEXT("background_rgb"), Background))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid camera or background"));
        return 1;
    }
    const double Started = FPlatformTime::Seconds();
    if (Weights.ManifestFile != ManifestFile)
    {
        if (!LoadD2TSWeights(ManifestFile, Manifest, Count, Coefficients, Weights))
            return 1;
        if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Loaded shared weights from %s"), *ManifestFile);
    }
    auto& Positions = Weights.Positions;
    auto& Opacity = Weights.Opacity;
    auto& ShDC = Weights.ShDC;
    auto& ShRest = Weights.ShRest;
    if (!GNativeBenchmark) UE_LOG(LogMeshSuiteNative, Display, TEXT("Preparing %d triangles on the UE GPU (%dx%d, SH degree %d)"),
        Count, Width, Height, Degree);

    if (GNativeMeshTerminalSolid)
        return RenderOpaqueSHView(Output, Reference, Count, Width, Height, Degree, Coefficients,
            CameraCenter, ProjectionColumns, Background, Weights, EOpaqueSHGeometry::D2TS,
            [&](FRDGBuilder&, FMeshTerminalSolidVS::FParameters& V)
            {
                V.ViewColumn0 = ViewColumns[0];
                V.ViewColumn1 = ViewColumns[1];
                V.ViewColumn2 = ViewColumns[2];
                V.ViewColumn3 = ViewColumns[3];
                V.VertexRescale = Rescale;
            });
    if (GNativeGpuSort)
        return RenderD2TSGpuView(Output, Reference, Count, Width, Height, Degree, Coefficients,
            CameraCenter, ViewColumns, ProjectionColumns, Background, Weights,
            Gamma, Rescale, Floor, Threshold, BackCulling, TanX, TanY);

    TArray<uint8> Prepared;
    bool PreparedOK = false;
    BeginNativeFrame();
    ENQUEUE_RENDER_COMMAND(MeshSuitePrepare)(
        [&](FRHICommandListImmediate& Commands)
        {
            FRDGBuilder Graph(Commands);
            FNativeGpuTimer GpuTimer(Graph);
            auto* Parameters = Graph.AllocParameters<FD2TSPrepareCS::FParameters>();
            Parameters->TriangleCount = Count;
            Parameters->Width = Width;
            Parameters->Height = Height;
            Parameters->ShDegree = Degree;
            Parameters->ShCoefficientCount = Coefficients;
            Parameters->CameraCenter = CameraCenter;
            Parameters->ViewColumn0 = ViewColumns[0];
            Parameters->ViewColumn1 = ViewColumns[1];
            Parameters->ViewColumn2 = ViewColumns[2];
            Parameters->ProjectionColumn0 = ProjectionColumns[0];
            Parameters->ProjectionColumn1 = ProjectionColumns[1];
            Parameters->ProjectionColumn2 = ProjectionColumns[2];
            Parameters->ProjectionColumn3 = ProjectionColumns[3];
            Parameters->Positions = UploadFloats(Graph, TEXT("MeshSuitePositions"), Positions);
            Parameters->OpacityLogits = UploadFloats(Graph, TEXT("MeshSuiteOpacity"), Opacity);
            Parameters->Gamma = Gamma;
            Parameters->VertexRescale = Rescale;
            Parameters->OpacityFloor = Floor;
            Parameters->SteThreshold = Threshold;
            Parameters->BackCulling = BackCulling ? 1 : 0;
            Parameters->ShDC = UploadFloats(Graph, TEXT("MeshSuiteShDC"), ShDC);
            Parameters->ShRest = UploadFloats(Graph, TEXT("MeshSuiteShRest"), ShRest);
            auto Buffer = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(96, Count), TEXT("MeshSuitePrepared"));
            Parameters->PreparedOutput = Graph.CreateUAV(Buffer);
            TShaderMapRef<FD2TSPrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshSuitePrepare"), Shader,
                Parameters, FComputeShaderUtils::GetGroupCountWrapped(Count, 64));
            GpuTimer.End(Graph);
            PreparedOK = ReadbackBuffer(Commands, Graph, Buffer, Count*96, Prepared);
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
        const FVector4f& Properties = Records[Triangle*6 + 4];
        if (Properties.W == 0) continue;
        const FVector4f& Rect = Records[Triangle*6 + 5];
        if (!FMath::IsFinite(Properties.Z) ||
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
        if (Records[Triangle*6 + 4].W == 0) continue;
        const FVector4f& Rect = Records[Triangle*6 + 5];
        uint32 DepthBits;
        FMemory::Memcpy(&DepthBits, &Records[Triangle*6 + 4].Z, sizeof(uint32));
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
            const int32 X = Width*Column/4, Y = Height*Row/4;
            const FUintVector2 Range = Ranges[(Y/16)*GridX + X/16];
            const FVector4f Expected = CompositePixelCPU(Records, Order, Range, X, Y, Background, Width, Height, TanX, TanY);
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
            auto* Parameters = Graph.AllocParameters<FD2TSBlendCS::FParameters>();
            Parameters->Width = Width;
            Parameters->Height = Height;
            Parameters->BackgroundRGB = Background;
            Parameters->TanFovX = TanX;
            Parameters->TanFovY = TanY;
            auto PreparedBuffer = CreateStructuredBuffer(Graph, TEXT("MeshSuitePreparedInput"),
                96, Count, Prepared.GetData(), Prepared.Num());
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
            TShaderMapRef<FD2TSBlendCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
            FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshSuiteBlend"), Shader,
                Parameters, FIntVector(GridX, GridY, 1));
            if (!GNativeBenchmark) AddEnqueueCopyPass(Graph, &DiagnosticReadback, DiagnosticBuffer, GridX*GridY*64);
            GpuTimer.End(Graph);
            ImageOK = ReadbackBuffer(Commands, Graph, ImageBuffer, Width*Height*16, Image);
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
            RGBA.Add(MakeShared<FJsonValueNumber>(ImagePixels[Y*Width+X][Channel]));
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
            TEXT("GPU centre tile: dimensions=(%.0f,%.0f) range=(%.0f,%.0f) firstID=%.0f opacity=%.6f depth=%.6f gamma=%.6f"),
            Values[0].X, Values[0].Y, Values[0].Z, Values[0].W,
            Values[1].X, Values[1].Y, Values[1].Z, Values[1].W);
    }
    Report->SetStringField(TEXT("status"), TEXT("rendered_requires_reference_comparison"));
    Report->SetStringField(TEXT("method"), TEXT("2dts"));
    Report->SetStringField(TEXT("view"), Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"), Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetNumberField(TEXT("width"), Width);
    Report->SetNumberField(TEXT("height"), Height);
    Report->SetNumberField(TEXT("triangle_count"), Count);
    Report->SetObjectField(TEXT("native_runtime"), Reference->GetObjectField(TEXT("native_runtime")));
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

int32 UMeshSuiteD2TSCommandlet::Main(const FString& Params)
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
    FD2TSWeights Weights;
    if (FParse::Param(*Params, TEXT("Benchmark")))
        return RunNativeBenchmark(Params, Input, Output,
            [&](const FString& ViewInput, const FString& ViewOutput) { return RenderD2TSView(ViewInput, ViewOutput, Weights); });
    if (!FParse::Param(*Params, TEXT("Batch")))
        return RenderD2TSView(Input, Output, Weights);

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
        const int32 Result = RenderD2TSView(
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
