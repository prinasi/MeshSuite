#pragma once

#include "DataDrivenShaderPlatformInfo.h"
#include "GlobalShader.h"
#include "MeshSuiteOpaqueRaster.h"
#include "ShaderCompilerCore.h"
#include "ShaderParameterStruct.h"

enum class EOpaqueSHGeometry : int32 { Mesh = 0, Triangle = 1, D2TS = 2 };

class FMeshTerminalSolidVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshTerminalSolidVS);
    SHADER_USE_PARAMETER_STRUCT(FMeshTerminalSolidVS, FGlobalShader);
    class FGeometry : SHADER_PERMUTATION_INT("TERMINAL_GEOMETRY", 3);
    class FCentroidDepth : SHADER_PERMUTATION_BOOL("TERMINAL_CENTROID_DEPTH");
    using FPermutationDomain = TShaderPermutationDomain<FGeometry, FCentroidDepth>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, ShDegree)
        SHADER_PARAMETER(uint32, ShCoefficientCount)
        SHADER_PARAMETER(FVector3f, CameraCenter)
        SHADER_PARAMETER(FVector4f, ProjectionColumn0)
        SHADER_PARAMETER(FVector4f, ProjectionColumn1)
        SHADER_PARAMETER(FVector4f, ProjectionColumn2)
        SHADER_PARAMETER(FVector4f, ProjectionColumn3)
        SHADER_PARAMETER(FVector4f, ViewColumn0)
        SHADER_PARAMETER(FVector4f, ViewColumn1)
        SHADER_PARAMETER(FVector4f, ViewColumn2)
        SHADER_PARAMETER(FVector4f, ViewColumn3)
        SHADER_PARAMETER(float, VertexRescale)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Positions)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Indices)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShDC)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, ShRest)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        const FPermutationDomain Permutation(Parameters.PermutationId);
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5) &&
            (!Permutation.Get<FCentroidDepth>() || Permutation.Get<FGeometry>() == int32(EOpaqueSHGeometry::Mesh));
    }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters,
        FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("MESH_STAGE"), 4);
    }
};

class FMeshTerminalSolidPS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshTerminalSolidPS);
    SHADER_USE_PARAMETER_STRUCT(FMeshTerminalSolidPS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters,
        FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("MESH_STAGE"), 4);
    }
};

class FMeshTerminalResolveCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshTerminalResolveCS);
    SHADER_USE_PARAMETER_STRUCT(FMeshTerminalResolveCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(uint32, OutputWidth)
        SHADER_PARAMETER(uint32, OutputHeight)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SupersampledColor)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, ResolvedColor)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
    }
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters,
        FShaderCompilerEnvironment& Environment)
    {
        FGlobalShader::ModifyCompilationEnvironment(Parameters, Environment);
        Environment.SetDefine(TEXT("MESH_STAGE"), 5);
    }
};

static FRDGTextureRef ResolveMeshTerminal4x(FRDGBuilder& Graph, FRDGTextureRef Color, FIntPoint Size)
{
    auto Resolved = Graph.CreateTexture(FRDGTextureDesc::Create2D(Size, PF_A32B32G32R32F,
        FClearValueBinding::None, TexCreate_ShaderResource | TexCreate_UAV), TEXT("MeshTerminalResolvedColor"));
    auto* Params = Graph.AllocParameters<FMeshTerminalResolveCS::FParameters>();
    Params->OutputWidth = Size.X;
    Params->OutputHeight = Size.Y;
    Params->SupersampledColor = Color;
    Params->ResolvedColor = Graph.CreateUAV(Resolved);
    TShaderMapRef<FMeshTerminalResolveCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
    FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("MeshTerminalAreaResolve"), Shader, Params,
        FIntVector(FMath::DivideAndRoundUp(Size.X, 8), FMath::DivideAndRoundUp(Size.Y, 8), 1));
    return Resolved;
}

BEGIN_SHADER_PARAMETER_STRUCT(FMeshTerminalSolidPassParameters, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FMeshTerminalSolidVS::FParameters, Vertex)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

template<typename FWeights>
static void AddOpaqueSHDraw(FRDGBuilder& Graph, FRDGTextureRef Color, FRDGTextureRef Depth,
    int32 Count, int32 Degree, int32 Coefficients, const FVector3f& CameraCenter,
    const FVector4f* ProjectionColumns, FWeights& Weights, EOpaqueSHGeometry Geometry,
    TFunctionRef<void(FRDGBuilder&, FMeshTerminalSolidVS::FParameters&)> BindGeometry, bool bCentroidDepth4x)
{
    auto* Pass = Graph.AllocParameters<FMeshTerminalSolidPassParameters>();
    auto& V = Pass->Vertex;
    V.ShDegree = Degree;
    V.ShCoefficientCount = Coefficients;
    V.CameraCenter = CameraCenter;
    V.ProjectionColumn0 = ProjectionColumns[0];
    V.ProjectionColumn1 = ProjectionColumns[1];
    V.ProjectionColumn2 = ProjectionColumns[2];
    V.ProjectionColumn3 = ProjectionColumns[3];
    V.Positions = MeshSuiteNative::ResidentFloats(Graph, TEXT("OpaquePositions"), Weights.Positions, Weights.GPUPositions);
    V.ShDC = MeshSuiteNative::ResidentFloats(Graph, TEXT("OpaqueShDC"), Weights.ShDC, Weights.GPUShDC);
    V.ShRest = MeshSuiteNative::ResidentFloats(Graph, TEXT("OpaqueShRest"), Weights.ShRest, Weights.GPUShRest);
    BindGeometry(Graph, V);
    FMeshTerminalSolidVS::FPermutationDomain Permutation;
    Permutation.Set<FMeshTerminalSolidVS::FGeometry>(int32(Geometry));
    Permutation.Set<FMeshTerminalSolidVS::FCentroidDepth>(bCentroidDepth4x);
    const auto* ShaderMap = GetGlobalShaderMap(GMaxRHIFeatureLevel);
    TShaderMapRef<FMeshTerminalSolidVS> VS(ShaderMap, Permutation);
    TShaderMapRef<FMeshTerminalSolidPS> PS(ShaderMap);
    AddOpaqueRasterPass(Graph, Pass, Color, Depth, Count, VS, PS);
}

template<typename FWeights>
static int32 RenderOpaqueSHView(const FString& Output, const TSharedPtr<FJsonObject>& Reference,
    int32 Count, int32 Width, int32 Height, int32 Degree, int32 Coefficients,
    const FVector3f& CameraCenter, const FVector4f* ProjectionColumns, const FVector3f& Background,
    FWeights& Weights, EOpaqueSHGeometry Geometry, TFunctionRef<void(FRDGBuilder&,
        FMeshTerminalSolidVS::FParameters&)> BindGeometry, bool bCentroidDepth4x = false)
{
    return RenderOpaqueRasterView(Output, Reference, Count, Width, Height, Background,
        [&](FRDGBuilder& Graph, FRDGTextureRef Color, FRDGTextureRef Depth)
        {
            AddOpaqueSHDraw(Graph, Color, Depth, Count, Degree, Coefficients, CameraCenter,
                ProjectionColumns, Weights, Geometry, BindGeometry, bCentroidDepth4x);
        }, bCentroidDepth4x ? ResolveMeshTerminal4x : nullptr);
}
