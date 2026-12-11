#include "MeshSuiteUnityDepthOrder.h"

enum class EUnitySplatGeometry : uint32
{
    Triangle,
    D2TS,
    Mesh,
    D2TSSolid
};

class FUnitySplatGeometry : SHADER_PERMUTATION_INT("UNITY_GEOMETRY", 4);

class FUnitySplatVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FUnitySplatVS);
    SHADER_USE_PARAMETER_STRUCT(FUnitySplatVS, FGlobalShader);
    using FPermutationDomain = TShaderPermutationDomain<FUnitySplatGeometry>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FVector4f, ClipRow0)
        SHADER_PARAMETER(FVector4f, ClipRow1)
        SHADER_PARAMETER(FVector4f, ClipRow2)
        SHADER_PARAMETER(FVector4f, ClipRow3)
        SHADER_PARAMETER(FVector3f, CameraPosition)
        SHADER_PARAMETER(FVector2f, ScreenSize)
        SHADER_PARAMETER(uint32, ShDegree)
        SHADER_PARAMETER(float, Gamma)
        SHADER_PARAMETER(float, GammaVertexRescale)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Indices)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, TriangleOrder)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Opacity)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Sigma)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShDC)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShRest)
    END_SHADER_PARAMETER_STRUCT()
};

class FUnitySplatPS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FUnitySplatPS);
    SHADER_USE_PARAMETER_STRUCT(FUnitySplatPS, FGlobalShader);
    using FPermutationDomain = TShaderPermutationDomain<FUnitySplatGeometry>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(float, Gamma)
    END_SHADER_PARAMETER_STRUCT()
};

class FUnityAreaVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FUnityAreaVS);
    SHADER_USE_PARAMETER_STRUCT(FUnityAreaVS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
    END_SHADER_PARAMETER_STRUCT()
};

class FUnityAreaPS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FUnityAreaPS);
    SHADER_USE_PARAMETER_STRUCT(FUnityAreaPS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, SupersampledColor)
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FUnitySplatVS, "/MeshSuiteNative/UnityHardwareSplat.usf", "UnitySplatVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FUnitySplatPS, "/MeshSuiteNative/UnityHardwareSplat.usf", "UnitySplatPS", SF_Pixel);
IMPLEMENT_GLOBAL_SHADER(FUnityAreaVS, "/MeshSuiteNative/UnityHardwareSplat.usf", "UnityAreaVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FUnityAreaPS, "/MeshSuiteNative/UnityHardwareSplat.usf", "UnityAreaPS", SF_Pixel);

BEGIN_SHADER_PARAMETER_STRUCT(FUnitySplatPass, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FUnitySplatVS::FParameters, Vertex)
    SHADER_PARAMETER_STRUCT_INCLUDE(FUnitySplatPS::FParameters, Pixel)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

BEGIN_SHADER_PARAMETER_STRUCT(FUnityAreaPass, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FUnityAreaVS::FParameters, Vertex)
    SHADER_PARAMETER_STRUCT_INCLUDE(FUnityAreaPS::FParameters, Pixel)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

namespace
{
class FUnitySplatAsset
{
public:
    bool Load(const FString& Path, const TSharedPtr<FJsonObject>& Manifest, int32 Faces, int32 Vertices,
        EUnitySplatGeometry Geometry)
    {
        const FString Root = FPaths::GetPath(Path);
        const bool bMesh = Geometry == EUnitySplatGeometry::Mesh;
        const bool bSolid = bMesh || Geometry == EUnitySplatGeometry::D2TSSolid;
        const int32 ColorCount = bMesh ? Vertices : Faces;
        const auto IndexInfo = Manifest->GetObjectField(TEXT("buffers"))->GetObjectField(TEXT("indices"));
        if (!ReadFloatBuffer(Root, Manifest, TEXT("positions"), int64(Vertices) * 3, Positions) ||
            !ReadFloatBuffer(Root, Manifest, TEXT("sh_dc"), int64(ColorCount) * 3, DC) ||
            !ReadFloatBuffer(Root, Manifest, TEXT("sh_rest"), int64(ColorCount) * 45, Rest) ||
            IndexInfo->GetStringField(TEXT("dtype")) != TEXT("int32") ||
            !FFileHelper::LoadFileToArray(Indices, *FPaths::Combine(Root, IndexInfo->GetStringField(TEXT("file")))) ||
            Indices.Num() != int64(Faces) * 3 * sizeof(uint32))
            return false;
        if (!bSolid && !ReadFloatBuffer(Root, Manifest, TEXT("opacity_logits"), Faces, Opacity))
            return false;
        if (Geometry == EUnitySplatGeometry::Triangle &&
            !ReadFloatBuffer(Root, Manifest, TEXT("sigma_logits"), Faces, Sigma))
            return false;

        const auto* FaceIndices = reinterpret_cast<const uint32*>(Indices.GetData());
        const auto* Points = reinterpret_cast<const FVector3f*>(Positions.GetData());
        if (!bSolid)
            Centroids.SetNumUninitialized(Faces);
        for (int32 Face = 0; Face < Faces; ++Face)
        {
            const uint32* I = FaceIndices + Face * 3;
            if (I[0] >= uint32(Vertices) || I[1] >= uint32(Vertices) || I[2] >= uint32(Vertices))
                return false;
            if (!bSolid)
            {
                Centroids[Face] = (Points[I[0]] + Points[I[1]] + Points[I[2]]) / 3.0f;
                if (Centroids[Face].ContainsNaN())
                    return false;
            }
        }
        return true;
    }

    FRDGBufferSRVRef OrderFor(FRDGBuilder& Graph, const FVector3f& Camera, const FVector3f& Forward)
    {
        constexpr float UnityVectorEqualitySquared = 1e-10f;
        const bool bCached = GPUOrder && (Camera - LastCamera).SquaredLength() < UnityVectorEqualitySquared &&
            (Forward - LastForward).SquaredLength() < UnityVectorEqualitySquared;
        if (bCached)
            return Graph.CreateSRV(Graph.RegisterExternalBuffer(GPUOrder));

        TArray<uint32> IDs;
        TArray<MeshSuiteUnityDepth::FFaceDepth> DepthOrder;
        IDs.SetNumUninitialized(Centroids.Num());
        DepthOrder.SetNumUninitialized(Centroids.Num());
        for (int32 Face = 0; Face < Centroids.Num(); ++Face)
        {
            const float Depth = FVector3f::DotProduct(Centroids[Face] - Camera, Forward);
            DepthOrder[Face] = {Depth, uint32(Face)};
        }
        MeshSuiteUnityDepth::SortFaces(DepthOrder.GetData(), DepthOrder.Num());
        for (int32 I = 0; I < IDs.Num(); ++I)
            IDs[I] = DepthOrder[I].Face;
        LastCamera = Camera;
        LastForward = Forward;
        if (GPUOrder)
        {
            auto Buffer = Graph.RegisterExternalBuffer(GPUOrder);
            Graph.QueueBufferUpload(Buffer, IDs.GetData(), uint64(IDs.Num()) * sizeof(uint32));
            return Graph.CreateSRV(Buffer);
        }
        auto Buffer = CreateStructuredBuffer(Graph, TEXT("UnitySplatOrder"), IDs);
        Graph.QueueBufferExtraction(Buffer, &GPUOrder);
        return Graph.CreateSRV(Buffer);
    }

    TArray<uint8> Positions, Indices, Opacity, Sigma, DC, Rest;
    TRefCountPtr<FRDGPooledBuffer> GPUPositions, GPUIndices, GPUOpacity, GPUSigma, GPUDC, GPURest;

private:
    TArray<FVector3f> Centroids;
    TRefCountPtr<FRDGPooledBuffer> GPUOrder;
    FVector3f LastCamera = FVector3f::ZeroVector, LastForward = FVector3f::ZeroVector;
};

bool LoadUnitySplats(const FString& Path, const TSharedPtr<FJsonObject>& Manifest, int32 Faces, int32 Vertices,
    int32 Degree, int32 Coefficients, EUnitySplatGeometry Geometry, FUnityRasterDraw& Draw)
{
    constexpr int32 MeshScale = 4;
    if (Coefficients != 16)
        return false;
    const auto Settings = Manifest->GetObjectField(TEXT("rendering"));
    const bool bMesh = Geometry == EUnitySplatGeometry::Mesh;
    if (bMesh && !Settings->GetBoolField(TEXT("terminal_solid_eligible")))
        return false;
    float Gamma = 1.0f, GammaVertexRescale = 1.0f;
    if (Geometry == EUnitySplatGeometry::D2TS)
    {
        bool bTerminal = false;
        Settings->TryGetBoolField(TEXT("terminal_solid_eligible"), bTerminal);
        if (!Settings->TryGetNumberField(TEXT("gamma"), Gamma) ||
            !Settings->TryGetNumberField(TEXT("gamma_vertex_rescale"), GammaVertexRescale) ||
            !FMath::IsFinite(Gamma) || Gamma <= 0 || !FMath::IsFinite(GammaVertexRescale) || GammaVertexRescale <= 0)
            return false;
        if (bTerminal)
        {
            Geometry = EUnitySplatGeometry::D2TSSolid;
            GammaVertexRescale *= FMath::Pow(2.0f * FMath::Loge(2.0f), 0.5f / Gamma);
        }
    }
    const bool bSolidD2TS = Geometry == EUnitySplatGeometry::D2TSSolid;
    const auto Asset = MakeShared<FUnitySplatAsset, ESPMode::ThreadSafe>();
    if (!Asset->Load(Path, Manifest, Faces, Vertices, Geometry))
        return false;

    Draw = [Asset, Faces, Degree, Geometry, bMesh, bSolidD2TS, Gamma, GammaVertexRescale](FRDGBuilder& Graph,
        const FUnityRasterTargets& Targets, const FVector3f& Camera, const FVector3f& Forward,
        const FVector4f* ClipRows, FIntPoint& ActualSamples)
    {
        const FIntPoint Size = Targets.Color->Desc.Extent;

        auto* Pass = Graph.AllocParameters<FUnitySplatPass>();
        auto& V = Pass->Vertex;
        V.ClipRow0 = ClipRows[0];
        V.ClipRow1 = ClipRows[1];
        V.ClipRow2 = ClipRows[2];
        V.ClipRow3 = ClipRows[3];
        V.CameraPosition = Camera;
        V.ScreenSize = FVector2f(Size.X, Size.Y);
        V.ShDegree = Degree;
        V.Gamma = Gamma;
        V.GammaVertexRescale = GammaVertexRescale;
        V.Positions = ResidentFloats(Graph, TEXT("UnitySplatPositions"), Asset->Positions, Asset->GPUPositions);
        V.Indices = ResidentFloats(Graph, TEXT("UnitySplatIndices"), Asset->Indices, Asset->GPUIndices);
        V.ShDC = ResidentFloats(Graph, TEXT("UnitySplatSHDC"), Asset->DC, Asset->GPUDC);
        V.ShRest = ResidentFloats(Graph, TEXT("UnitySplatSHRest"), Asset->Rest, Asset->GPURest);
        if (!bMesh && !bSolidD2TS)
        {
            V.TriangleOrder = Asset->OrderFor(Graph, Camera, Forward);
            V.Opacity = ResidentFloats(Graph, TEXT("UnitySplatOpacity"), Asset->Opacity, Asset->GPUOpacity);
        }
        if (Geometry == EUnitySplatGeometry::Triangle)
            V.Sigma = ResidentFloats(Graph, TEXT("UnitySplatSigma"), Asset->Sigma, Asset->GPUSigma);
        Pass->Pixel.Gamma = Gamma;
        FUnitySplatVS::FPermutationDomain Permutation;
        Permutation.Set<FUnitySplatGeometry>(static_cast<int32>(Geometry));
        const auto* Shaders = GetGlobalShaderMap(GMaxRHIFeatureLevel);
        const TShaderMapRef<FUnitySplatVS> VS(Shaders, Permutation);
        const TShaderMapRef<FUnitySplatPS> PS(Shaders, Permutation);
        ClearUnusedGraphResources(VS, &V);
        ClearUnusedGraphResources(PS, &Pass->Pixel);

        if (bMesh)
        {
            const FIntPoint HighSize = Size * MeshScale;
            auto HighColor = Graph.CreateTexture(FRDGTextureDesc::Create2D(HighSize, PF_A32B32G32R32F,
                FClearValueBinding::Transparent, TexCreate_RenderTargetable | TexCreate_ShaderResource),
                TEXT("UnityMeshSupersampledColor"));
            auto HighDepth = Graph.CreateTexture(FRDGTextureDesc::Create2D(HighSize, PF_DepthStencil,
                FClearValueBinding::DepthFar, TexCreate_DepthStencilTargetable), TEXT("UnityMeshSupersampledDepth"));
            AddOpaqueRasterPass(Graph, Pass, HighColor, HighDepth, Faces, VS, PS, &Pass->Pixel);

            auto* Resolve = Graph.AllocParameters<FUnityAreaPass>();
            Resolve->Pixel.SupersampledColor = HighColor;
            AddOpaqueRasterPass(Graph, Resolve, Targets.Color, Targets.Depth, 2, TShaderMapRef<FUnityAreaVS>(Shaders),
                TShaderMapRef<FUnityAreaPS>(Shaders), &Resolve->Pixel, Targets.Resolve, nullptr, 0,
                &ActualSamples, EMeshSuiteRasterMode::Resolve);
        }
        else
        {
            const auto Mode = bSolidD2TS ? EMeshSuiteRasterMode::Opaque :
                (Geometry == EUnitySplatGeometry::Triangle ?
                    EMeshSuiteRasterMode::TriangleBlend : EMeshSuiteRasterMode::D2TSBlend);
            AddOpaqueRasterPass(Graph, Pass, Targets.Color, Targets.Depth, Faces, VS, PS, &Pass->Pixel,
                Targets.Resolve, nullptr, 0, &ActualSamples, Mode);
        }
    };
    return true;
}
}
