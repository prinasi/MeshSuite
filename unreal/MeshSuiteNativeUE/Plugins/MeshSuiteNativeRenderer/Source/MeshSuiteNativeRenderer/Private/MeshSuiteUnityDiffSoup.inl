class FUnityDiffSoupVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FUnityDiffSoupVS);
    SHADER_USE_PARAMETER_STRUCT(FUnityDiffSoupVS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FVector4f, ClipRow0)
        SHADER_PARAMETER(FVector4f, ClipRow1)
        SHADER_PARAMETER(FVector4f, ClipRow2)
        SHADER_PARAMETER(FVector4f, ClipRow3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Indices)
    END_SHADER_PARAMETER_STRUCT()
};

class FUnityDiffSoupPS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FUnityDiffSoupPS);
    SHADER_USE_PARAMETER_STRUCT(FUnityDiffSoupPS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FVector3f, CameraPosition)
        SHADER_PARAMETER(uint32, Level)
        SHADER_PARAMETER(uint32, Samples)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Features)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Alpha)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight0)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight1)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight2)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias0)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias1)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias2)
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FUnityDiffSoupVS, "/MeshSuiteNative/DiffSoupUnity.usf", "UnityDiffVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FUnityDiffSoupPS, "/MeshSuiteNative/DiffSoupUnity.usf", "UnityDiffPS", SF_Pixel);

BEGIN_SHADER_PARAMETER_STRUCT(FUnityDiffSoupPass, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FUnityDiffSoupVS::FParameters, Vertex)
    SHADER_PARAMETER_STRUCT_INCLUDE(FUnityDiffSoupPS::FParameters, Pixel)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

bool LoadUnityDiffSoup(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Vertices, const TArray<TSharedPtr<FJsonObject>>& References, FUnityRasterDraw& Draw)
{
    int32 Level = 0, Samples = 0;
    const auto Weights = MakeShared<FDiffSoupWeights, ESPMode::ThreadSafe>();
    if (!LoadContinuousDiffSoupWeights(ManifestPath, Manifest, Count, Vertices, References, Level, Samples, *Weights, true))
        return false;

    Draw = [Weights, Count, Level, Samples](FRDGBuilder& Graph, const FUnityRasterTargets& Targets,
        const FVector3f& Camera, const FVector3f&, const FVector4f* ClipRows, FIntPoint& ActualSamples)
    {
        auto* Pass = Graph.AllocParameters<FUnityDiffSoupPass>();
        auto& V = Pass->Vertex;
        V.ClipRow0 = ClipRows[0];
        V.ClipRow1 = ClipRows[1];
        V.ClipRow2 = ClipRows[2];
        V.ClipRow3 = ClipRows[3];
        V.Positions = ResidentFloats(Graph, TEXT("DiffPositions"), Weights->Positions, Weights->GPUPositions);
        V.Indices = ResidentFloats(Graph, TEXT("DiffIndices"), Weights->Indices, Weights->GPUIndices);
        auto& P = Pass->Pixel;
        P.CameraPosition = Camera;
        P.Level = Level;
        P.Samples = Samples;
        P.Features = ResidentFloats(Graph, TEXT("DiffFeatures"), Weights->Features, Weights->GPUFeatures);
        P.Alpha = ResidentFloats(Graph, TEXT("DiffAlpha"), Weights->Alpha, Weights->GPUAlpha);
        P.Weight0 = ResidentFloats(Graph, TEXT("DiffWeight0"), Weights->Weights[0], Weights->GPUWeights[0]);
        P.Weight1 = ResidentFloats(Graph, TEXT("DiffWeight1"), Weights->Weights[1], Weights->GPUWeights[1]);
        P.Weight2 = ResidentFloats(Graph, TEXT("DiffWeight2"), Weights->Weights[2], Weights->GPUWeights[2]);
        P.Bias0 = ResidentFloats(Graph, TEXT("DiffBias0"), Weights->Biases[0], Weights->GPUBiases[0]);
        P.Bias1 = ResidentFloats(Graph, TEXT("DiffBias1"), Weights->Biases[1], Weights->GPUBiases[1]);
        P.Bias2 = ResidentFloats(Graph, TEXT("DiffBias2"), Weights->Biases[2], Weights->GPUBiases[2]);
        const auto* Shaders = GetGlobalShaderMap(GMaxRHIFeatureLevel);
        AddOpaqueRasterPass(Graph, Pass, Targets.Color, Targets.Depth, Count,
            TShaderMapRef<FUnityDiffSoupVS>(Shaders), TShaderMapRef<FUnityDiffSoupPS>(Shaders),
            &P, Targets.Resolve, nullptr, 0, &ActualSamples);
    };
    return true;
}
