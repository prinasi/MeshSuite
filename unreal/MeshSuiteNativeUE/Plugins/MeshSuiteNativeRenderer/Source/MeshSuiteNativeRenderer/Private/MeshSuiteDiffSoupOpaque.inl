#include "MeshSuiteOpaqueRaster.h"

class FDiffOpaqueVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FDiffOpaqueVS);
    SHADER_USE_PARAMETER_STRUCT(FDiffOpaqueVS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FVector4f, MVPColumn0)
        SHADER_PARAMETER(FVector4f, MVPColumn1)
        SHADER_PARAMETER(FVector4f, MVPColumn2)
        SHADER_PARAMETER(FVector4f, MVPColumn3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Indices)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("DIFF_STAGE"), 3);
    }
};

class FDiffOpaquePS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FDiffOpaquePS);
    SHADER_USE_PARAMETER_STRUCT(FDiffOpaquePS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, Width)
        SHADER_PARAMETER(uint32, Height)
        SHADER_PARAMETER(uint32, Level)
        SHADER_PARAMETER(uint32, Samples)
        SHADER_PARAMETER(FVector4f, InverseColumn0)
        SHADER_PARAMETER(FVector4f, InverseColumn1)
        SHADER_PARAMETER(FVector4f, InverseColumn2)
        SHADER_PARAMETER(FVector4f, InverseColumn3)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Features)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight0)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias0)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight1)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias1)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weight2)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Bias2)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return FDiffOpaqueVS::ShouldCompilePermutation(Parameters);
    }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("DIFF_STAGE"), 3);
    }
};

IMPLEMENT_GLOBAL_SHADER(FDiffOpaqueVS, "/MeshSuiteNative/DiffSoup.usf", "DiffOpaqueVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FDiffOpaquePS, "/MeshSuiteNative/DiffSoup.usf", "DiffOpaquePS", SF_Pixel);

BEGIN_SHADER_PARAMETER_STRUCT(FDiffOpaquePassParameters, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FDiffOpaqueVS::FParameters, Vertex)
    SHADER_PARAMETER_STRUCT_INCLUDE(FDiffOpaquePS::FParameters, Pixel)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

static int32 RenderDiffSoupOpaqueView(const FString& Output, const TSharedPtr<FJsonObject>& Reference,
    int32 Count, int32 Width, int32 Height, int32 Level, int32 Samples,
    const FVector4f* MVP, const FVector4f* Inverse, const FVector3f& Background, FDiffSoupWeights& Shared)
{
    return RenderOpaqueRasterView(Output, Reference, Count, Width, Height, Background,
        [&](FRDGBuilder& Graph, FRDGTextureRef Color, FRDGTextureRef Depth)
        {
            auto* Pass = Graph.AllocParameters<FDiffOpaquePassParameters>();
            auto& V = Pass->Vertex;
            V.MVPColumn0 = MVP[0];
            V.MVPColumn1 = MVP[1];
            V.MVPColumn2 = MVP[2];
            V.MVPColumn3 = MVP[3];
            V.Positions = ResidentFloats(Graph, TEXT("DiffPositions"), Shared.Positions, Shared.GPUPositions);
            V.Indices = ResidentFloats(Graph, TEXT("DiffIndices"), Shared.Indices, Shared.GPUIndices);
            auto& P = Pass->Pixel;
            P.Width = Width;
            P.Height = Height;
            P.Level = Level;
            P.Samples = Samples;
            P.InverseColumn0 = Inverse[0];
            P.InverseColumn1 = Inverse[1];
            P.InverseColumn2 = Inverse[2];
            P.InverseColumn3 = Inverse[3];
            P.Features = ResidentFloats(Graph, TEXT("DiffFeatures"), Shared.Features, Shared.GPUFeatures);
            P.Weight0 = ResidentFloats(Graph, TEXT("DiffWeight0"), Shared.Weights[0], Shared.GPUWeights[0]);
            P.Weight1 = ResidentFloats(Graph, TEXT("DiffWeight1"), Shared.Weights[1], Shared.GPUWeights[1]);
            P.Weight2 = ResidentFloats(Graph, TEXT("DiffWeight2"), Shared.Weights[2], Shared.GPUWeights[2]);
            P.Bias0 = ResidentFloats(Graph, TEXT("DiffBias0"), Shared.Biases[0], Shared.GPUBiases[0]);
            P.Bias1 = ResidentFloats(Graph, TEXT("DiffBias1"), Shared.Biases[1], Shared.GPUBiases[1]);
            P.Bias2 = ResidentFloats(Graph, TEXT("DiffBias2"), Shared.Biases[2], Shared.GPUBiases[2]);
            const auto* ShaderMap = GetGlobalShaderMap(GMaxRHIFeatureLevel);
            TShaderMapRef<FDiffOpaqueVS> VS(ShaderMap);
            TShaderMapRef<FDiffOpaquePS> PS(ShaderMap);
            AddOpaqueRasterPass(Graph, Pass, Color, Depth, Count, VS, PS, &P);
        });
}
